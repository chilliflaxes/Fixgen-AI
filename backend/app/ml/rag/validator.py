"""Layer 4d — patch validation by actually running the test suite.

This is the differentiator. Almost no student project executes its generated
patches; it asserts that they look right. Here a candidate is applied to a COPY
of the repository and the project's own tests are run:

    failing before + passing after  ->  PLAUSIBLE (verified against the suite)
    passing before                  ->  the bug was not reproduced; inconclusive
    still failing / new failures    ->  REJECTED

The APR literature distinguishes *plausible* (compiles, tests pass) from
*correct* (a human confirmed the semantics). We report both separately, because
a plausible patch can still overfit the tests.

Isolation: the copy lives in a temp directory and the subprocess gets a stripped
environment with no proxy or credential variables. That is sufficient for a
local demo; `docker compose --profile sandbox` runs the same command inside a
network-less container, which is the answer to give when asked about running
model-generated code.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)

SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "HOME", "PYTHONHASHSEED")


def check_syntax(source: str, path: str) -> tuple[bool, str]:
    try:
        compile(source, path, "exec")
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} at line {exc.lineno}"


def select_tests(repo_path: Path, file_path: str) -> list[str]:
    """Run only the tests that cover the patched module.

    Running the whole suite would be wrong here: the seeded corpus contains
    several independent defects, so an unrelated failure elsewhere would mask a
    genuine red->green result for the file we actually patched. Scoping to
    tests/test_<module>.py is the same convention Defects4J uses when it runs a
    bug's trigger tests rather than the entire project.
    """
    stem = Path(file_path).stem
    candidates = [f"tests/test_{stem}.py", f"test_{stem}.py", f"tests/{stem}_test.py"]
    return [c for c in candidates if (repo_path / c).exists()]


def _run_pytest(cwd: Path, timeout: int, targets: list[str] | None = None) -> tuple[bool, str]:
    env = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
    env["PYTHONPATH"] = str(cwd)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-header", *(targets or [])],
            cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, "test run timed out"
    except FileNotFoundError as exc:
        return False, f"pytest not available: {exc}"
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, output[-4000:]


def validate_patch(
    repo_path: Path, file_path: str, new_source: str, timeout: int = 120
) -> dict:
    """Apply `new_source` to `file_path` inside a copy of `repo_path` and test."""
    repo_path = Path(repo_path)
    result = {
        "compiles": False, "tests_passed": False, "failed_before": None,
        "reproduced": False, "output": "", "skipped": False,
    }

    ok, err = check_syntax(new_source, file_path)
    result["compiles"] = ok
    if not ok:
        result["output"] = err
        return result

    if not repo_path.exists():
        result.update(skipped=True, output=f"repository not found: {repo_path}")
        return result

    with tempfile.TemporaryDirectory(prefix="fixgen_val_") as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(
            repo_path, work,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", ".git"),
        )
        target = work / file_path
        if not target.exists():
            result.update(skipped=True, output=f"target file not in repo: {file_path}")
            return result

        targets = select_tests(work, file_path)
        before_ok, before_out = _run_pytest(work, timeout, targets)
        result["failed_before"] = not before_ok
        result["reproduced"] = not before_ok

        target.write_text(new_source, encoding="utf-8")
        after_ok, after_out = _run_pytest(work, timeout, targets)
        result["tests_passed"] = after_ok
        result["tests_run"] = targets or ["<whole suite>"]
        result["output"] = (
            f"--- tests: {', '.join(targets) if targets else 'whole suite'} ---\n"
            f"--- test run BEFORE patch (expected to fail) ---\n{before_out.strip()[-1500:]}\n\n"
            f"--- test run AFTER patch ---\n{after_out.strip()[-1500:]}"
        )
    return result
