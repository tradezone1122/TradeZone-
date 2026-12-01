import time
import pytest
from cache import LRUCache

def test_basic_eviction():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3 and len(c) == 2

def test_update_refreshes():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2); c.put("a", 10); c.put("c", 3)
    assert c.get("a") == 10 and c.get("b") is None

def test_falsy_values():
    c = LRUCache(1)
    c.put("z", 0)
    assert c.get("z") == 0

@pytest.mark.parametrize("cap", [0, -1])
def test_bad_capacity(cap):
    with pytest.raises(ValueError):
        LRUCache(cap)

def test_fast():
    c = LRUCache(50_000)
    t = time.perf_counter()
    for i in range(300_000):
        c.put(i, i)
        c.get(i - 7)
    assert time.perf_counter() - t < 3 and len(c) == 50_000
