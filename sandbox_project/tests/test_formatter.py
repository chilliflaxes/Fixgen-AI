from calcx.formatter import format_result, format_table


def test_format_result_basic():
    assert format_result("  42 ", "ms") == "42 ms"


def test_format_result_none_returns_empty_string():
    # Reported as FGA-104: a null value from an upstream service crashes rendering.
    assert format_result(None) == ""


def test_format_table():
    assert format_table([("a", "1"), ("bb", "2")]) == "a   1\nbb  2"
