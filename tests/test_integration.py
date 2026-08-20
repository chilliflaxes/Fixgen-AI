"""Integration tests: the claims the project actually makes.

These are slower than the rest of the suite because they run pytest inside a
copy of the sandbox repo. That is the point — a patch nobody executed is not
evidence of anything.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.ml.rag.templates import TEMPLATES, apply_template, find_function, make_diff
from app.ml.rag.validator import validate_patch

ROOT = Path(__file__).resolve().parents[1]
SANDBOX = ROOT / "sandbox_project"

# Each seeded defect, the function that carries it, and the template that fixes it.
SEEDED_DEFECTS = [
    ("calcx/stats.py", "mean", "empty_input_guard"),
    ("calcx/evaluator.py", "divide", "zero_division_guard"),
    ("calcx/cache.py", "get", "missing_key_guard"),
    ("calcx/formatter.py", "format_result", "none_guard"),
    ("calcx/series.py", "nth_value", "bounds_guard"),
]


def test_the_sandbox_starts_out_broken():
    """If these tests passed before we touched anything, the repair result would
    be meaningless. The red state is the control condition."""
    import subprocess

    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "--no-header"],
        cwd=SANDBOX,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0, "the sandbox is supposed to fail before repair"
    assert "5 failed" in proc.stdout or "failed" in proc.stdout


@pytest.mark.parametrize("rel_path,function,template_key", SEEDED_DEFECTS)
def test_each_template_turns_its_failing_test_green(tmp_path, rel_path, function, template_key):
    work = tmp_path / "repo"
    shutil.copytree(SANDBOX, work, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))

    source_path = work / rel_path
    before = source_path.read_text()
    assert find_function(before, function), f"{function} not found in {rel_path}"

    after, _ = apply_template(before, function, TEMPLATES[template_key])
    assert make_diff(rel_path, before, after).strip(), "the template produced an empty diff"

    result = validate_patch(work, rel_path, after)
    assert result["failed_before"] is True, "this module's tests should have been red"
    assert result["compiles"] is True
    assert result["tests_passed"] is True, result.get("output", "")[-800:]


def test_a_nonsense_patch_is_caught_rather_than_shipped(tmp_path):
    """The validator's job is to say no. A patch that breaks the file has to come
    back as a failure, not as a candidate the reviewer has to catch by eye."""
    work = tmp_path / "repo"
    shutil.copytree(SANDBOX, work, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))

    rel = "calcx/stats.py"
    before = (work / rel).read_text()
    broken = before.replace("def mean(", "syntax error here\ndef mean(", 1)

    result = validate_patch(work, rel, broken)
    assert result["tests_passed"] is False
    assert result["compiles"] is False


def test_the_original_repo_is_never_modified(tmp_path):
    """Validation copies the repo. If it ever edited in place, one bad candidate
    would corrupt the codebase for every subsequent bug."""
    rel = "calcx/stats.py"
    original = (SANDBOX / rel).read_text()

    after, _ = apply_template(original, "mean", TEMPLATES["empty_input_guard"])
    validate_patch(SANDBOX, rel, after)

    assert (SANDBOX / rel).read_text() == original
