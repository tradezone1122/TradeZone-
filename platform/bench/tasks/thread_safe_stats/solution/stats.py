import threading
import time


class Stats:
    def __init__(self):
        self.counts = {}
        self.last_seen = {}
        self._lock = threading.Lock()

    def _touch(self, key):
        self.last_seen[key] = time.monotonic()
        time.sleep(0)

    def record(self, key):
        with self._lock:
            current = self.counts.get(key, 0)
            self._touch(key)
            self.counts[key] = current + 1

    def snapshot(self):
        with self._lock:
            return dict(self.counts)
