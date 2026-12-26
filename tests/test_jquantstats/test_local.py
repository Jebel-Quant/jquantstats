"""Pytest integration tests for the jquantstats FastAPI app (app.py).

Uses FastAPI's TestClient (in-process, no server subprocess required).
"""

import asyncio
import csv
import io
import math
import random
from collections import defaultdict, deque
from datetime import date, timedelta
from types import SimpleNamespace

import polars as pl
import pytest

pytest.importorskip("fastapi", reason="fastapi not installed (pip install jquantstats[api])")

from fastapi import HTTPException, UploadFile
from starlette.testclient import TestClient

from api.app import _request_log, app
from jquantstats import Portfolio
from jquantstats._reports._portfolio import _stats_table_html

# ── Constants ─────────────────────────────────────────────────────────────────

ASSETS = ["AAPL", "MSFT", "SPY"]
AUM = 1_000_000
SEED = 42
N_DAYS = 252


# ── Helpers ───────────────────────────────────────────────────────────────────


def _trading_days(n: int) -> list[date]:
    """Return the first n weekday dates starting from 2023-01-02."""
    days = []
    d = date(2023, 1, 2)
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _simulate_prices(n: int, start: float, daily_vol: float, seed_offset: int) -> list[float]:
    """Generate n synthetic daily prices via a log-normal random walk."""
    random.seed(SEED + seed_offset)
    prices = [start]
    for _ in range(n - 1):
        ret = random.gauss(0.0003, daily_vol)
        prices.append(round(prices[-1] * math.exp(ret), 4))
    return prices


def _to_csv_bytes(rows: list[dict]) -> bytes:
    """Serialize a list of dicts to CSV-encoded bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _fresh_rate_limit() -> None:
    """Forget earlier requests, so that the tests together stay below the API's rate limit."""
    _request_log.clear()


@pytest.fixture(scope="session")
def client() -> TestClient:
    """Create a session-scoped TestClient for the FastAPI app."""
    return TestClient(app)


@pytest.fixture(scope="session")
def csv_files() -> dict[str, bytes]:
    """Generate synthetic prices and cash-position CSVs."""
    days = _trading_days(N_DAYS)

    price_paths = {
        "AAPL": _simulate_prices(N_DAYS, start=150.0, daily_vol=0.015, seed_offset=0),
        "MSFT": _simulate_prices(N_DAYS, start=280.0, daily_vol=0.013, seed_offset=1),
        "SPY": _simulate_prices(N_DAYS, start=400.0, daily_vol=0.010, seed_offset=2),
    }

    random.seed(SEED + 99)
    cash_paths: dict[str, list[float]] = {a: [] for a in ASSETS}
    weights = {a: AUM / len(ASSETS) for a in ASSETS}
    for i in range(N_DAYS):
        if i % 63 == 0 and i > 0:
            noise = {a: random.uniform(-0.05, 0.05) for a in ASSETS}  # noqa: S311  # nosec B311
            total = sum(1 + noise[a] for a in ASSETS)
            weights = {a: AUM * (1 + noise[a]) / total for a in ASSETS}
        for a in ASSETS:
            cash_paths[a].append(round(weights[a], 2))

    prices_csv = _to_csv_bytes(
        [{"date": days[i].isoformat(), **{a: price_paths[a][i] for a in ASSETS}} for i in range(N_DAYS)]
    )
    positions_csv = _to_csv_bytes(
        [{"date": days[i].isoformat(), **{a: cash_paths[a][i] for a in ASSETS}} for i in range(N_DAYS)]
    )

    return {"prices": prices_csv, "positions": positions_csv}


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_health_check(client: TestClient) -> None:
    """GET / returns 200 with expected status payload."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "jquantstats API running"}


def test_report_returns_html(client: TestClient, csv_files: dict[str, bytes]) -> None:
    """POST /report returns a 200 HTML response."""
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


def test_report_html_is_non_empty(client: TestClient, csv_files: dict[str, bytes]) -> None:
    """POST /report returns a non-trivially-sized HTML report."""
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
    )
    assert len(response.text) > 1_000


@pytest.mark.parametrize("date_format", ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d"])
def test_report_uses_the_dates_in_the_upload(client: TestClient, date_format: str) -> None:
    """Weekly data gets every chart, and the same statistics as the library gives for real dates."""
    days = [date(2021, 1, 4) + timedelta(weeks=i) for i in range(120)]
    prices = pl.DataFrame({"date": days, "A": _simulate_prices(120, start=100.0, daily_vol=0.02, seed_offset=0)})
    positions = pl.DataFrame({"date": days, "A": [500_000.0] * 120})
    as_text = pl.col("date").cast(pl.Datetime).dt.strftime(date_format)
    files = {
        name: (f"{name}.csv", frame.with_columns(as_text).write_csv(), "text/csv")
        for name, frame in (("prices", prices), ("positions", positions))
    }
    response = client.post("/report", files=files)
    assert response.status_code == 200
    assert '<p class="chart-unavailable">' not in response.text
    expected = Portfolio.from_cash_position(prices=prices, cash_position=positions, aum=AUM)
    assert _stats_table_html(expected.stats.summary()) in response.text


@pytest.mark.parametrize("n", [3, 30])
@pytest.mark.parametrize("date_format", ["%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%d %b %Y", "%Y%m%d"])
def test_report_rejects_dates_it_does_not_recognise(client: TestClient, date_format: str, n: int) -> None:
    """Dates that are not year-first give a 400, also when every value could be day-first (n=3)."""
    days = [date(2021, 1, 1) + timedelta(days=i) for i in range(n)]
    text = [day.strftime(date_format) for day in days]
    prices = pl.DataFrame({"date": text, "A": _simulate_prices(n, start=100.0, daily_vol=0.02, seed_offset=0)})
    positions = pl.DataFrame({"date": text, "A": [500_000.0] * n})
    files = {
        name: (f"{name}.csv", frame.write_csv(), "text/csv")
        for name, frame in (("prices", prices), ("positions", positions))
    }
    response = client.post("/report", files=files)
    assert response.status_code == 400
    assert response.json()["detail"] == "the date column is not recognised as dates; use YYYY-MM-DD"


def test_report_accepts_custom_aum(client: TestClient, csv_files: dict[str, bytes]) -> None:
    """POST /report accepts an aum form field instead of the hardcoded default."""
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
        data={"aum": "500000"},
    )
    assert response.status_code == 200


def test_report_rejects_nonpositive_aum(client: TestClient, csv_files: dict[str, bytes]) -> None:
    """POST /report with aum <= 0 fails form validation with 422."""
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
        data={"aum": "0"},
    )
    assert response.status_code == 422


def test_report_invalid_csv_returns_400(client: TestClient) -> None:
    """POST /report with unparseable CSV content returns 400, not 500."""
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", b"", "text/csv"),
            "positions": ("positions.csv", b"", "text/csv"),
        },
    )
    assert response.status_code == 400


def test_report_inconsistent_data_returns_422(client: TestClient, csv_files: dict[str, bytes]) -> None:
    """POST /report with CSVs whose dates don't line up returns 422, not 500."""
    positions = b"date,UNKNOWN\n1999-01-04,100\n1999-01-05,100\n"
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", positions, "text/csv"),
        },
    )
    assert response.status_code == 422


def test_report_oversized_upload_returns_413(
    client: TestClient, csv_files: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /report with a file above the size limit returns 413."""
    import api.app as app_module

    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 16)
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
    )
    assert response.status_code == 413


@pytest.mark.parametrize(("excess_bytes", "expected_status"), [(0, 200), (1, 413)])
def test_report_upload_size_boundary(
    client: TestClient,
    csv_files: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
    excess_bytes: int,
    expected_status: int,
) -> None:
    """A file exactly at the size limit is accepted; one byte over returns 413."""
    import api.app as app_module

    largest = max(len(content) for content in csv_files.values())
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", largest - excess_bytes)
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
    )
    assert response.status_code == expected_status


def test_read_csv_never_reads_past_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """An oversized upload is rejected after reading at most one byte past the limit."""
    import api.app as app_module

    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 16)
    stream = io.BytesIO(b"x" * 1000)
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(app_module._read_csv(UploadFile(stream), "prices"))
    assert excinfo.value.status_code == 413
    assert stream.tell() == 17


def test_report_too_many_rows_returns_413(
    client: TestClient, csv_files: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /report with a CSV above the row limit returns 413."""
    import api.app as app_module

    monkeypatch.setattr(app_module, "MAX_ROWS", 10)
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
    )
    assert response.status_code == 413
    assert "rows" in response.json()["detail"]


def test_report_too_many_columns_returns_413(
    client: TestClient, csv_files: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /report with a CSV above the column limit returns 413."""
    import api.app as app_module

    monkeypatch.setattr(app_module, "MAX_COLUMNS", 2)
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
    )
    assert response.status_code == 413
    assert "columns" in response.json()["detail"]


@pytest.mark.parametrize("bad_aum", ["inf", "-inf", "nan", "1e308"])
def test_report_rejects_nonfinite_or_oversized_aum(
    client: TestClient, csv_files: dict[str, bytes], bad_aum: str
) -> None:
    """POST /report with non-finite or absurdly large aum fails validation with 422."""
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
        data={"aum": bad_aum},
    )
    assert response.status_code == 422


def test_report_parse_errors_do_not_echo_filename_or_internals(client: TestClient) -> None:
    """CSV parse errors identify uploads by field name, not client-supplied filename or parser internals."""
    response = client.post(
        "/report",
        files={
            "prices": ("../secret/path.csv", b"", "text/csv"),
            "positions": ("positions.csv", b"date,A\n2023-01-02,1.0\n", "text/csv"),
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "prices: file is not valid CSV"


def test_report_build_errors_are_generic(client: TestClient) -> None:
    """Report-build failures return a generic message without exception internals."""
    prices = b"date,A\n2023-01-02,100\n2023-01-03,101\n"
    positions = b"date,A\n2023-01-02,inf\n2023-01-03,100\n"  # an infinite position has no message of its own
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", prices, "text/csv"),
            "positions": ("positions.csv", positions, "text/csv"),
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "failed to build a report from the uploaded data"


_DATES = ("2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05")


@pytest.mark.parametrize(
    ("prices", "positions"),
    [
        pytest.param("A,B", "A,B", id="text-prices"),
        pytest.param("1,2", "x,y", id="text-positions"),
    ],
)
def test_report_unusable_values_return_400(client: TestClient, prices: str, positions: str) -> None:
    """Text where numbers belong is the client's mistake: 400."""
    files = {
        name: (f"{name}.csv", "\n".join(["date,A,B", *(f"{d},{row}" for d in _DATES)]).encode(), "text/csv")
        for name, row in (("prices", prices), ("positions", positions))
    }
    assert client.post("/report", files=files).status_code == 400


@pytest.mark.parametrize(
    ("dates", "asset", "position"),
    [
        pytest.param(_DATES, "OTHER", "1", id="asset-without-positions"),
        pytest.param(_DATES[::-1], "A", "1", id="dates-out-of-order"),
        pytest.param(_DATES, "A", "1e9", id="loses-more-than-its-capital"),
    ],
)
def test_report_inconsistent_portfolio_returns_400(
    client: TestClient, dates: tuple[str, ...], asset: str, position: str
) -> None:
    """Uploads that parse but do not describe a usable portfolio return 400, not 500."""
    prices = "\n".join(["date,A", *(f"{d},{p}" for d, p in zip(dates, (100, 90, 80, 70), strict=True))])
    positions = "\n".join([f"date,{asset}", *(f"{d},{position}" for d in dates)])
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", prices.encode(), "text/csv"),
            "positions": ("positions.csv", positions.encode(), "text/csv"),
        },
    )
    assert response.status_code == 400


def test_report_explains_a_complete_loss(client: TestClient) -> None:
    """A portfolio that loses its capital gets a 400 that points at ``aum`` (issue #1114)."""
    prices = "\n".join(["date,A", *(f"{d},{p}" for d, p in zip(_DATES, (100, 90, 80, 70), strict=True))])
    positions = "\n".join(["date,A", *(f"{d},6e6" for d in _DATES)])
    files = {
        "prices": ("prices.csv", prices.encode(), "text/csv"),
        "positions": ("positions.csv", positions.encode(), "text/csv"),
    }
    response = client.post("/report", files=files)
    assert response.status_code == 400
    assert "loses its whole capital; check that aum" in response.json()["detail"]


@pytest.mark.parametrize(
    ("prices", "positions", "expected"),
    [
        pytest.param("{0},1\n{1},2", "{0},x\n{1},y", "same asset columns", id="text-positions"),
        pytest.param("{0},x\n{1},y", "{0},1\n{1},1", "same asset columns", id="text-prices"),
        pytest.param("{0},x\n{1},y", "{0},x\n{1},y", "at least one asset column", id="text-in-both"),
        pytest.param("{0},1\n{1},\n{2},2", "{0},1", "price is missing, zero or infinite", id="missing-price"),
        pytest.param("{0},1\n{1},0\n{2},2", "{0},1", "price is missing, zero or infinite", id="zero-price"),
        pytest.param("{0},1\n{1},2\n{1},3", "{0},1", "only once", id="duplicate-price-date"),
        pytest.param("{0},1\n{1},2", "{0},1\n{0},2", "only once", id="duplicate-position-date"),
        pytest.param("{1},1\n{0},2", "{0},1", "ascending order", id="unsorted-prices"),
        pytest.param("{0},1\n{1},2", "{1},1\n{0},2", "ascending order", id="unsorted-positions"),
        pytest.param("", "", "prices must have at least two rows", id="no-rows"),
        pytest.param("{0},1", "{0},1", "prices must have at least two rows", id="one-price"),
        pytest.param("{0},1\n{1},3\n{2},1", "{0},9e6", "more than aum on one date", id="loss-above-aum"),
    ],
)
def test_report_explains_upload_mistakes(client: TestClient, prices: str, positions: str, expected: str) -> None:
    """Common mistakes get a 400 that says what to correct, without uploaded content (issue #1252)."""
    files = {
        name: (f"{name}.csv", f"date,SECRET\n{rows.format(*_DATES)}\n".encode(), "text/csv")
        for name, rows in (("prices", prices), ("positions", positions))
    }
    response = client.post("/report", files=files)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert expected in detail
    assert "SECRET" not in detail
    assert "2023" not in detail


def test_report_explains_positions_without_rows(client: TestClient) -> None:
    """A positions file with only a header is described as such (issue #1252)."""
    files = {
        "prices": ("prices.csv", b"date,A\n2023-01-02,1\n2023-01-03,2\n", "text/csv"),
        "positions": ("positions.csv", b"date,A\n", "text/csv"),
    }
    response = client.post("/report", files=files)
    assert response.status_code == 400
    assert response.json()["detail"] == "positions must have at least one row"


def test_report_explains_different_assets(client: TestClient) -> None:
    """Different asset columns in the two files are named as the reason (issue #1252)."""
    files = {
        name: (f"{name}.csv", f"date,{asset}\n2023-01-02,1\n2023-01-03,2\n".encode(), "text/csv")
        for name, asset in (("prices", "A"), ("positions", "B"))
    }
    response = client.post("/report", files=files)
    assert response.status_code == 400
    assert "must have the same asset columns" in response.json()["detail"]


def test_report_unexpected_error_returns_500(
    client: TestClient,
    csv_files: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A bug on our side is a logged 500 that does not leak its message (issue #1101)."""
    import api.app as app_module

    error = TypeError("secret internal detail")

    def _fail(**_kwargs: object) -> None:
        """Stand in for a bug inside the library."""
        raise error

    monkeypatch.setattr(app_module.Portfolio, "from_cash_position", _fail)
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", csv_files["prices"], "text/csv"),
            "positions": ("positions.csv", csv_files["positions"], "text/csv"),
        },
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "internal error while building the report"
    assert "secret" not in response.text
    assert any(r.exc_info and r.exc_info[1] is error for r in caplog.records)


def test_report_rate_limit_returns_429(
    client: TestClient, csv_files: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /report returns 429 once a client exceeds the rate limit."""
    import api.app as app_module

    monkeypatch.setattr(app_module, "RATE_LIMIT_MAX_REQUESTS", 1)
    app_module._request_log.clear()
    files = {
        "prices": ("prices.csv", csv_files["prices"], "text/csv"),
        "positions": ("positions.csv", csv_files["positions"], "text/csv"),
    }
    first = client.post("/report", files=files)
    second = client.post("/report", files=files)
    app_module._request_log.clear()
    assert first.status_code == 200
    assert second.status_code == 429


def test_rate_limit_window_evicts_old_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requests older than the window are evicted, so the client is no longer throttled."""
    import api.app as app_module

    monkeypatch.setattr(app_module, "RATE_LIMIT_MAX_REQUESTS", 1)
    monkeypatch.setattr(app_module, "RATE_LIMIT_WINDOW_SECONDS", 0.0)
    app_module._request_log.clear()
    app_module._request_log["testclient"].append(-1.0)  # stale entry, outside any window

    class _FakeClient:
        """Stand-in for starlette's request.client address."""

        host = "testclient"

    class _FakeRequest:
        """Stand-in for a starlette Request exposing only .client."""

        client = _FakeClient()

    app_module._enforce_rate_limit(_FakeRequest())  # stale entry evicted, no 429
    app_module._request_log.clear()


def test_rate_limit_forgets_expired_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clients without a request inside the window are removed; the others keep their history (issue #1102)."""
    import api.app as app_module

    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(app_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(app_module, "RATE_LIMIT_WINDOW_SECONDS", 60.0)
    monkeypatch.setattr(app_module, "RATE_LIMIT_MAX_REQUESTS", 1)
    monkeypatch.setattr(app_module, "_request_log", defaultdict(deque))
    monkeypatch.setattr(app_module, "_last_sweep", float("-inf"))

    def _call(host: str) -> None:
        """Send one request from *host* through the rate limiter."""
        app_module._enforce_rate_limit(SimpleNamespace(client=SimpleNamespace(host=host)))

    for i in range(5_000):
        _call(f"client-{i}")
    clock.now += 50.0
    _call("recent")
    assert len(app_module._request_log) == 5_001

    clock.now += 20.0  # the first 5,000 are now outside the window, "recent" is not
    _call("new")
    assert set(app_module._request_log) == {"recent", "new"}
    with pytest.raises(HTTPException) as excinfo:
        _call("recent")
    assert excinfo.value.status_code == 429


def test_cross_origin_requests_denied_by_default(client: TestClient) -> None:
    """Without JQS_CORS_ORIGINS configured, responses carry no CORS allow header."""
    response = client.get("/", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_report_requires_api_key_when_configured(
    client: TestClient, csv_files: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With JQS_API_KEY set, /report rejects missing/wrong keys with 401 and accepts the right one."""
    import api.app as app_module

    monkeypatch.setattr(app_module, "API_KEY", "sekret")
    files = {
        "prices": ("prices.csv", csv_files["prices"], "text/csv"),
        "positions": ("positions.csv", csv_files["positions"], "text/csv"),
    }
    missing = client.post("/report", files=files)
    wrong = client.post("/report", files=files, headers={"X-API-Key": "nope"})
    right = client.post("/report", files=files, headers={"X-API-Key": "sekret"})
    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert right.status_code == 200


def test_report_rejects_mismatched_dates(client: TestClient) -> None:
    """Same row counts but different dates must be rejected with 422, not silently aligned."""
    prices = b"date,A\n2023-01-02,100.0\n2023-01-03,101.0\n"
    positions = b"date,A\n2023-02-06,500.0\n2023-02-07,500.0\n"
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", prices, "text/csv"),
            "positions": ("positions.csv", positions, "text/csv"),
        },
    )
    assert response.status_code == 422
    assert "must also be in the prices" in response.json()["detail"]


def test_report_compares_dates_not_their_text(client: TestClient) -> None:
    """The same dates written in two year-first formats match."""
    days = _trading_days(30)
    prices = pl.DataFrame(
        {"date": days, "A": _simulate_prices(30, start=100.0, daily_vol=0.02, seed_offset=0)}
    ).write_csv()
    positions = pl.DataFrame({"date": [d.strftime("%Y/%m/%d") for d in days], "A": [500_000.0] * 30}).write_csv()
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", prices, "text/csv"),
            "positions": ("positions.csv", positions, "text/csv"),
        },
    )
    assert response.status_code == 200


def test_report_accepts_positions_that_skip_dates(client: TestClient) -> None:
    """Positions on a few dates are kept in between."""
    days = _trading_days(30)
    prices = pl.DataFrame({"date": days, "A": _simulate_prices(30, start=100.0, daily_vol=0.02, seed_offset=0)})
    positions = pl.DataFrame({"date": [days[0], days[20]], "A": [500_000.0, 200_000.0]})
    files = {
        "prices": ("prices.csv", prices.write_csv(), "text/csv"),
        "positions": ("positions.csv", positions.write_csv(), "text/csv"),
    }
    assert client.post("/report", files=files).status_code == 200


def test_report_rejects_partial_date_column(client: TestClient) -> None:
    """Only one upload having a 'date' column must be rejected with 422."""
    prices = b"date,A\n2023-01-02,100.0\n2023-01-03,101.0\n"
    positions = b"A\n500.0\n500.0\n"
    response = client.post(
        "/report",
        files={
            "prices": ("prices.csv", prices, "text/csv"),
            "positions": ("positions.csv", positions, "text/csv"),
        },
    )
    assert response.status_code == 422
    assert "both" in response.json()["detail"]
