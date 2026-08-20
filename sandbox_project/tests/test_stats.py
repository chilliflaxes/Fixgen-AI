from calcx.stats import mean, median, variance


def test_mean_basic():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_of_empty_list_returns_zero():
    # Reported as FGA-101: aggregating an empty result set crashes the report job.
    assert mean([]) == 0.0


def test_variance():
    assert round(variance([2, 4, 4, 4, 5, 5, 7, 9]), 4) == 4.5714


def test_median_odd_and_even():
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 3, 2]) == 2.5
