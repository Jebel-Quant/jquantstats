"""Session-wide setup shared by every test package under ``tests/``.

Two concerns live here rather than in a narrower conftest, because both must
take effect before any test module is imported:

* the matplotlib backend selection and its font-cache warm-up, and
* restoration of the process-wide jquantstats plot backend between tests.
"""

import os

# Selected before matplotlib (or quantstats, which imports pyplot at module scope) is
# first imported; the environment variable alone does that, so matplotlib itself is
# not imported here. jquantstats never imports pyplot — test__plots/test_no_pyplot.py
# enforces that — but the comparison tests do, and on a headless runner an unset backend
# is a source of flakes. On macOS runners the default selection is the MacOSX backend,
# which is slow and occasionally flaky under xdist.
#
# matplotlib is optional (the `mpl` extra): rhiza's `test-minimal` CI job loads this
# conftest with the core dependencies only, so nothing here may require it.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest

import jquantstats


@pytest.fixture(autouse=True)
def _reset_plot_backend():
    """Restore the process-wide plot backend after every test.

    `jquantstats.set_plot_backend` is deliberately global, so a test that
    changes it would otherwise leak into every test scheduled after it in the
    same worker — including tests that never mention a backend at all.
    """
    saved = jquantstats.get_plot_backend()
    yield
    jquantstats.set_plot_backend(saved)


@pytest.fixture(autouse=True)
def _no_pyplot_leak():
    """Fail if library code registered a figure in pyplot's global manager.

    The matplotlib backend builds figures with `matplotlib.figure.Figure` so
    that nothing accumulates in pyplot's ``Gcf`` registry — the leak behind
    issue #628. A plain ``plt.close("all")`` teardown would quietly clean up a
    regression instead of reporting it, so the delta is asserted first and only
    then cleared. Without matplotlib there is no pyplot to leak into.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - only in the core-dependencies-only run
        yield
        return

    before = set(plt.get_fignums())
    yield
    leaked = set(plt.get_fignums()) - before
    plt.close("all")
    assert not leaked, (
        f"pyplot-managed figures {sorted(leaked)} leaked — build figures with "
        "matplotlib.figure.Figure(), not plt.figure()/plt.subplots()"
    )
