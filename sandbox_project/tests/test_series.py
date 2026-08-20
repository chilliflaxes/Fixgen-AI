from calcx.series import moving_average, nth_value


def test_nth_value_in_range():
    assert nth_value([1, 2, 3], 1) == 2


def test_nth_value_out_of_range_returns_none():
    # Reported as FGA-105: an off-by-one at the boundary crashes the exporter.
    assert nth_value([1, 2, 3], 7) is None


def test_moving_average():
    assert moving_average([1, 2, 3], window=2) == [1.0, 1.5, 2.5]
