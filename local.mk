# Repo-owned make targets. The template's Makefile includes this file, and an explicit
# rule here wins over its catch-all, which forwards every other target to rhiza-task.

# Advisories that `make audit` accepts, each with the reason and when to remove it. Accept
# one only if no fixed release exists and the vulnerable code is not used here. Everything
# not listed still fails the audit.
#
# CVE-2026-137940 (pillow <= 13.0.0, moderate): dividing by -1 in PIL.ImageMath can crash
#   the process. pillow arrives through matplotlib (the `mpl` extra and the `test` group).
#   Neither this repo nor its installed dependencies use ImageMath. Remove once a fixed
#   pillow is released and locked: https://github.com/Jebel-Quant/jquantstats/issues/1084
AUDIT_IGNORE := CVE-2026-137940

AUDIT_REQUIREMENTS := _tests/audit-requirements.txt

# Same scope as rhiza-task's `audit` (every extra and group in uv.lock), which has no
# option for accepting an advisory. --no-deps: the export is already the full closure.
.PHONY: audit
audit: $(UVX) ## scan the locked dependencies for known advisories
	@mkdir -p $(dir $(AUDIT_REQUIREMENTS))
	$(UV) export --quiet --frozen --all-extras --all-groups --no-emit-project --format requirements-txt -o $(AUDIT_REQUIREMENTS)
	$(UVX) pip-audit --strict --disable-pip --no-deps -r $(AUDIT_REQUIREMENTS) $(addprefix --ignore-vuln ,$(AUDIT_IGNORE))
