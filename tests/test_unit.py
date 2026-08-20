"""Unit tests: the pieces that carry a real risk of being silently wrong."""
from __future__ import annotations

import numpy as np
import pytest

from app.core.security import create_access_token, decode_token, hash_password, verify_password
from app.ml.feedback.bayesian import BetaPosterior, brier_score
from app.ml.localization.graph_builder import build_python_graph
from app.ml.preprocessing.cleaner import preprocess
from app.ml.preprocessing.extractor import extract
from app.ml.rag.patch_parser import DiffError, parse_diff
from app.ml.rag.templates import TEMPLATES, apply_template, find_function, pick_template


# ------------------------------------------------------------------ security
def test_password_hash_is_not_reversible_and_verifies():
    hashed = hash_password("TestPass@2026")
    assert hashed != "TestPass@2026"
    assert verify_password("TestPass@2026", hashed)
    assert not verify_password("wrong-password", hashed)


def test_same_password_hashes_differently_each_time():
    """bcrypt salts per hash. Two identical passwords must not collide in the
    database, or a leak would reveal which users share a password."""
    assert hash_password("same") != hash_password("same")


def test_token_round_trip_and_tamper_detection():
    token = create_access_token(subject="7", role="engineer")
    assert decode_token(token)["sub"] == "7"
    assert decode_token(token[:-3] + "aaa") is None  # tampered token yields nothing


# ------------------------------------------------------------- preprocessing
def test_code_is_split_from_prose_and_left_intact():
    """Stopword-stripping a stack trace destroys the only precise signal in the
    report. The cleaner must keep code verbatim."""
    result = preprocess(
        "Crash on export",
        "It fails every time.\n```\nfor x in values:\n    total = total / len(values)\n```",
        'File "calcx/stats.py", line 14, in mean',
    )
    assert "total / len(values)" in result["code_for_embedding"]
    assert "in" in result["code_for_embedding"]  # stopword survives inside code


def test_extractor_reads_python_frames_deepest_last():
    trace = (
        "Traceback (most recent call last):\n"
        '  File "app/jobs/report.py", line 118, in run\n'
        "    summary = build(rows)\n"
        '  File "calcx/stats.py", line 14, in mean\n'
        "    return total / len(values)\n"
        "ZeroDivisionError: division by zero"
    )
    meta = extract("Crash", "", [trace])
    assert meta["primary_exception"] == "ZeroDivisionError"
    # Frames keep the basename only: a trace from a deployed app carries paths
    # like /srv/app/... that will never match the repo's own layout, so the graph
    # is seeded on filename and function instead.
    assert meta["frames"][-1]["file"] == "stats.py"
    # The node key is what the graph is actually indexed by, so that is the
    # field the localiser depends on being right.
    assert meta["frames"][-1]["node_key"] == "calcx.stats:mean"


# ------------------------------------------------------------------ templates
def test_zero_division_template_guards_the_divisor_not_the_first_argument():
    """arg_index=-1 exists because the divisor is the LAST parameter. Guarding
    `a` instead of `b` would produce a patch that compiles and still crashes."""
    source = "def divide(a, b):\n    return a / b\n"
    assert find_function(source, "divide") is not None
    patched, _ = apply_template(source, "divide", TEMPLATES["zero_division_guard"])
    assert "if b == 0:" in patched
    ns: dict = {}
    exec(compile(patched, "<patched>", "exec"), ns)
    assert ns["divide"](4, 0) == 0.0
    assert ns["divide"](4, 2) == 2.0  # valid input still behaves


def test_template_selection_follows_the_exception_type():
    assert pick_template("KeyError", "cache lookup failed").key == "missing_key_guard"
    assert pick_template("TypeError", "NoneType has no attribute").key == "none_guard"


def test_diff_parser_rejects_an_oversized_patch():
    """A model that rewrites half the repo is not proposing a fix. The parser is
    the place that refuses, before anything touches disk."""
    huge = "--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,200 @@\n" + "".join(f"+line{i}\n" for i in range(200))
    with pytest.raises(DiffError):
        parse_diff(huge)


# ---------------------------------------------------------------- graph
def test_call_graph_excludes_tests_and_finds_real_edges(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "a.py").write_text("from pkg.b import helper\n\ndef caller():\n    return helper()\n")
    (pkg / "b.py").write_text("def helper():\n    return 1\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_a.py").write_text("def test_caller():\n    assert True\n")

    code_graph = build_python_graph(tmp_path)
    files = {node.file_path for node in code_graph.nodes.values()}
    assert not any("test" in f for f in files), "test files must never be fix targets"
    assert code_graph.stats["edges"] >= 1


# ---------------------------------------------------------------- bayesian
def test_beta_posterior_moves_toward_the_observed_rate():
    post = BetaPosterior(alpha=1.0, beta=1.0)
    for _ in range(60):
        post.update("accept")
    for _ in range(40):
        post.update("reject")
    assert 0.55 < post.mean < 0.65
    low, high = post.credible_interval()
    assert low < post.mean < high


def test_brier_score_punishes_confident_mistakes():
    confident_and_wrong = brier_score([(0.95, 0)])
    hedged_and_wrong = brier_score([(0.55, 0)])
    assert confident_and_wrong > hedged_and_wrong


def test_vector_normalisation_makes_dot_product_a_cosine():
    a = np.array([3.0, 4.0], dtype="float32")
    unit = a / np.linalg.norm(a)
    assert float(np.dot(unit, unit)) == pytest.approx(1.0, abs=1e-5)
