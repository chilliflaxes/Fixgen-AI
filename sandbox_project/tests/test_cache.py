from calcx.cache import ResultCache


def test_put_and_get():
    cache = ResultCache()
    cache.put("2+2", 4.0)
    assert cache.get("2+2") == 4.0


def test_missing_key_returns_default():
    # Reported as FGA-103: a cache miss should not raise.
    cache = ResultCache()
    assert cache.get("never-stored", 0.0) == 0.0


def test_capacity_eviction():
    cache = ResultCache(capacity=2)
    cache.put("a", 1.0)
    cache.put("b", 2.0)
    cache.put("c", 3.0)
    assert cache.size() == 2
