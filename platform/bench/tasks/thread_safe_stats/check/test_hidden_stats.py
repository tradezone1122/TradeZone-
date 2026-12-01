import threading
from stats import Stats

def test_no_lost_updates():
    s = Stats()
    def work():
        for i in range(4000):
            s.record("k" + str(i % 3))
    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sum(s.snapshot().values()) == 32000

def test_snapshot_is_copy():
    s = Stats(); s.record("a")
    snap = s.snapshot(); s.record("a")
    assert snap == {"a": 1} and s.snapshot() == {"a": 2}
