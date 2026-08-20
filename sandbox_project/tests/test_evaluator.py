import pytest

from calcx.evaluator import divide, evaluate


def test_simple_arithmetic():
    assert evaluate("2 + 3 * 4") == 14


def test_parentheses():
    assert evaluate("(2 + 3) * 4") == 20


def test_division_by_zero_returns_zero():
    # Reported as FGA-102: a zero denominator aborts the whole batch.
    assert divide(10, 0) == 0.0


def test_division_normal():
    assert divide(10, 4) == 2.5


def test_unknown_character_rejected():
    with pytest.raises(ValueError):
        evaluate("2 $ 3")
