"""VOID MEMORY SCHEDULER I/O tests (tools/vz_kimi_hub.py): coalesced runs, priority order, identical bytes."""
import os, sys, threading, time, unittest
import concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import vz_kimi_hub as H  # noqa: E402


class TestHubIO(unittest.TestCase):
    def test_coalesce_runs(self):
        sp = [("a", 100, 10, "x"), ("a", 110, 5, "y"), ("a", 120, 4, "z"), ("b", 0, 3, "w"), ("a", 0, 10, "v")]
        r = H.coalesce_runs(sp, 0)
        self.assertEqual([(x[0], x[1], x[2]) for x in r], [("a", 0, 10), ("a", 100, 115), ("a", 120, 124), ("b", 0, 3)])
        r = H.coalesce_runs(sp, 5)
        self.assertEqual([(x[0], x[1], x[2]) for x in r], [("a", 0, 10), ("a", 100, 124), ("b", 0, 3)])
        self.assertEqual(len(H.coalesce_runs(sp, -1)), 5)          # coalescing off: one run per tensor

    def test_priority_pool_order(self):
        pp = H.PriorityPool(1)
        gate = threading.Event()
        order = []
        first = pp.submit(1, gate.wait)                             # occupies the single worker
        time.sleep(0.05)
        fs = [pp.submit(1, order.append, "prefetch%d" % i) for i in range(3)] + [pp.submit(0, order.append, "demand")]
        gate.set()
        cf.wait([first] + fs)
        self.assertEqual(order[0], "demand")                        # overtook the queued prefetches
        self.assertEqual(order[1:], ["prefetch0", "prefetch1", "prefetch2"])

    def test_identical_bytes(self):
        blob = {"s1": os.urandom(1 << 16), "s2": os.urandom(4096)}
        T = {"t%d" % i: dict(shard="s1", off=o, n=n, dtype="U8", shape=[n])
             for i, (o, n) in enumerate([(0, 1000), (1000, 3000), (4000, 5), (9000, 20000)])}
        T["u"] = dict(shard="s2", off=10, n=100, dtype="U8", shape=[100])
        calls = []
        real = H.http_range

        def fake(name, a, b, tries=6):
            calls.append((name, a, b))
            return blob[name][a:b + 1]
        H.http_range = fake
        try:
            outs = []
            for co, pr in ((False, False), (True, False), (True, True), (False, True)):
                h = object.__new__(H.KimiHub)
                h.T, h.sha, h.bytes, h.seconds, h.reads, h.requests = T, {}, 0, 0.0, 0, 0
                h.lock, h.pool = threading.Lock(), cf.ThreadPoolExecutor(4)
                h.coalesce, h.priority, h.max_gap = co, pr, 0
                h.ppool = H.PriorityPool(4) if (co or pr) else None
                calls.clear()
                outs.append((h.raw_many(list(T)), len(calls)))
            for o, _ in outs[1:]:
                self.assertEqual(o, outs[0][0])
            for n, t in T.items():
                self.assertEqual(outs[0][0][n], blob[t["shard"]][t["off"]:t["off"] + t["n"]])
            self.assertEqual(outs[0][1], 5)                          # one request per tensor
            self.assertEqual(outs[1][1], 3)                          # t0+t1+t2 one run, t3, u
        finally:
            H.http_range = real


if __name__ == "__main__":
    unittest.main()
