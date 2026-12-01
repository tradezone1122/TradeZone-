import random, time
from dupes import find_duplicates

def test_order_and_uniqueness():
    assert find_duplicates([3, 1, 3, 2, 1, 3, 4]) == [3, 1]
    assert find_duplicates([]) == [] and find_duplicates([1, 2]) == []
    assert find_duplicates(["b", "a", "a", "b"]) == ["b", "a"]

SPEED = """
import random, sys, time
from dupes import find_duplicates
random.seed(7)
items = [random.randrange(150_000) for _ in range(200_000)]
t = time.perf_counter()
out = find_duplicates(items)
took = time.perf_counter() - t
seen = {}
for x in items:
    seen[x] = seen.get(x, 0) + 1
expected, done = [], set()
for x in items:
    if seen[x] > 1 and x not in done:
        done.add(x); expected.append(x)
assert out == expected, "wrong result on large input"
assert took < 1.5, f"took {took:.2f}s"
print("ok")
"""

def test_speed():
    import subprocess, sys, textwrap
    try:
        r = subprocess.run([sys.executable, "-c", textwrap.dedent(SPEED)], capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        raise AssertionError("find_duplicates took more than 10s on 200,000 items")
    assert r.returncode == 0, r.stderr[-1000:]
