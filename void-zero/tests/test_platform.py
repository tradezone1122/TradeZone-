"""VOID LOCAL AI CLOUD (tools/vz_platform.py) + PROJECT INTELLIGENCE (tools/vz_projects.py).

The HTTP interface is driven the way the page drives it (real server on 127.0.0.1, real requests): model import,
report, preparation job, load / generate / pause / unload, logs; project import, analysis, query, continuity; a task
that is KEPT (fix + test pass) and one that is ROLLED BACK with the failing symbol located. Security: token, Host
header, loopback-only bind, offline guard, no external references in the page."""
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
import vz_orchestrator as O  # noqa: E402
import vz_platform as VP  # noqa: E402
import vz_projects as P  # noqa: E402
from test_model_import import write_tiny  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "platform")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_project(d):
    """A small real git project: a module with a bug and a test that exposes it."""
    os.makedirs(os.path.join(d, "calc"))
    os.makedirs(os.path.join(d, "tests"))
    open(os.path.join(d, "calc", "__init__.py"), "w").write("")
    open(os.path.join(d, "calc", "stats.py"), "w").write(
        "def mean(xs):\n    return sum(xs) / len(xs)\n\n\ndef median(xs):\n    s = sorted(xs)\n"
        "    return s[len(s) // 2]\n")
    open(os.path.join(d, "calc", "report.py"), "w").write(
        "from calc.stats import mean, median\n\n\ndef summary(xs):\n    return {'mean': mean(xs), 'median': median(xs)}\n")
    open(os.path.join(d, "tests", "test_stats.py"), "w").write(
        "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
        "from calc.stats import mean, median\n\n\ndef test_mean():\n    assert mean([1, 2, 3]) == 2\n\n\n"
        "def test_median_odd():\n    assert median([3, 1, 2]) == 2\n")
    open(os.path.join(d, "tests", "test_report.py"), "w").write(
        "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
        "from calc.report import summary\n\n\ndef test_summary():\n    assert summary([1, 2, 3, 4])['mean'] == 2.5\n")
    for c in (["init", "-q"], ["add", "."], ["-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "commit", "-qm", "init"]):
        subprocess.run(["git", "-C", d, *c], check=True, capture_output=True)
    return d


class Platform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vzplat_")
        cls.model = write_tiny(os.path.join(cls.tmp, "tiny"), seed=5)
        cls.proj = make_project(os.path.join(cls.tmp, "proj"))
        cls.home = os.path.join(cls.tmp, "home")
        cls.port = free_port()
        box = {}
        cls.th = threading.Thread(target=VP.serve, kwargs=dict(home=cls.home, port=cls.port,
                                                                ready=lambda s: box.update(srv=s)), daemon=True)
        cls.th.start()
        for _ in range(200):
            if "srv" in box:
                break
            time.sleep(0.05)
        cls.srv = box["srv"]
        cls.token = cls.srv.platform.token
        cls.rec = {}

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.platform.orch.shutdown()
        os.makedirs(RESULTS, exist_ok=True)
        json.dump(cls.rec, open(os.path.join(RESULTS, "platform_api.json"), "w"), indent=1, default=str)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, method, path, body=None, token=True, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        h = {"Content-Type": "application/json", "Host": host or f"127.0.0.1:{self.port}"}
        if token:
            h["X-VOID-Token"] = self.token
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, (json.loads(data) if r.getheader("Content-Type", "").startswith("application/json") else data)

    def wait_job(self, jid, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            code, j = self.call("GET", f"/api/jobs/{jid}")
            if j["state"] != "running":
                return j
            time.sleep(0.2)
        raise TimeoutError(jid)

    def test_1_security(self):
        self.assertEqual(self.call("GET", "/api/health", token=False)[0], 401)
        self.assertEqual(self.call("GET", "/api/health", host="evil.example:80")[0], 403)
        with self.assertRaises(PermissionError):
            VP.serve(home=self.home, host="0.0.0.0", port=free_port())
        self.assertEqual(oct(os.stat(os.path.join(self.home, "token")).st_mode & 0o777), "0o600")
        code, page = self.call("GET", "/", token=False)
        self.assertEqual(code, 200)
        html = page.decode()
        self.assertNotIn("https://", html)
        self.assertNotIn("http://", html.replace("http://127.0.0.1", ""))   # no external script / font / image
        with self.assertRaises(PermissionError):                         # offline guard is active in this process
            socket.create_connection(("192.0.2.1", 80), timeout=1)

    def test_2_model_lifecycle_over_http(self):
        code, r = self.call("POST", "/api/models/import", {"path": self.model})
        self.assertEqual((code, r["status"], r["state"]), (200, "SUPPORTED", "COMPATIBILITY_CHECK"))
        mid = r["id"]
        code, rep = self.call("GET", f"/api/models/{mid}/report")
        self.assertEqual(rep["model_type"], "qwen2")
        j = self.wait_job(self.call("POST", f"/api/models/{mid}/prepare", {"wtype": "f32"})[1]["job"])
        self.assertEqual((j["state"], j["result"]), ("done", True))
        self.assertEqual(self.call("POST", f"/api/models/{mid}/load", {"max_seq": 256})[1]["state"], "RUNNING")
        code, g = self.call("POST", f"/api/models/{mid}/generate", {"prompt": "the quick brown", "max_new": 10})
        self.assertEqual((code, len(g["ids"])), (200, 10))
        self.call("POST", f"/api/models/{mid}/pause", {})
        self.assertEqual(self.call("POST", f"/api/models/{mid}/generate", {"prompt": "x", "max_new": 2})[0], 409)
        self.call("POST", f"/api/models/{mid}/resume", {})
        code, m = self.call("GET", f"/api/models/{mid}")
        self.assertGreater(m["live"]["rss"], 0)
        self.assertEqual(self.call("POST", f"/api/models/{mid}/unload", {})[1]["state"], "STOPPED")
        code, logs = self.call("GET", "/api/logs?n=200")
        self.assertIn("RUNNING", [e.get("state") for e in logs])
        code, res = self.call("GET", "/api/resources")
        self.assertGreater(res["ram_total"], 0)
        self.rec["model_http"] = {"generate_tok_s": g["tok_s"], "events": len(logs)}

    def test_3_bad_model_reported(self):
        d = os.path.join(self.tmp, "notamodel")
        os.makedirs(d, exist_ok=True)
        code, r = self.call("POST", "/api/models/import", {"path": d})
        self.assertEqual((r["status"], r["state"]), ("INVALID_MODEL_DIRECTORY", "FAILED"))
        self.assertEqual(self.call("POST", f"/api/models/{r['id']}/load", {})[0], 409)

    def test_4_project_analysis_and_continuity(self):
        pid = self.call("POST", "/api/projects/import", {"path": self.proj})[1]["id"]
        j = self.wait_job(self.call("POST", f"/api/projects/{pid}/analyze", {})[1]["job"])
        km = j["result"]["knowledge_map"]
        self.assertEqual(km["files"], 5)
        self.assertEqual(km["tests"]["count"], 2)
        self.assertIn(("calc/stats.py", 2), [tuple(x) for x in km["most_depended_on"]])
        q = self.call("POST", f"/api/projects/{pid}/query", {"q": "median"})[1]
        self.assertIn(["calc/stats.py", "function", 5], q["defs"])
        self.assertFalse(os.path.exists(os.path.join(self.proj, ".void")))   # nothing written into the project
        self.assertEqual(self.call("POST", "/api/projects/import", {"path": self.proj})[1]["id"], pid)  # same project
        self.rec["project"] = {"knowledge_map": km}

    def test_5_task_keep_and_rollback(self):
        pid = self.call("POST", "/api/projects/import", {"path": self.proj})[1]["id"]
        st = self.srv.platform.projects
        m = st.memory(pid)
        m.index()
        self.assertEqual(P.select_tests(m, ["calc/stats.py"]), ["tests/test_report.py", "tests/test_stats.py"])
        self.assertEqual(P.select_tests(m, ["calc/report.py"]), ["tests/test_report.py"])
        m.close()
        fix = {"goal": "median of an even-length list must average the two middle values",
               "edits": [{"path": "calc/stats.py", "old": "    return s[len(s) // 2]\n",
                          "new": "    n = len(s)\n    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2\n"},
                         {"path": "tests/test_median_even.py", "old": None,
                          "new": "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.dirname("
                                 "os.path.abspath(__file__))))\nfrom calc.stats import median\n\n\n"
                                 "def test_median_even():\n    assert median([4, 1, 3, 2]) == 2.5\n"}]}
        j = self.wait_job(self.call("POST", f"/api/projects/{pid}/task", fix)[1]["job"])
        r = j["result"]
        self.assertIsInstance(r, dict, j)
        self.assertEqual(r["status"], "KEEP", r.get("after"))
        self.assertEqual((r["baseline"]["passed"], r["after"]["passed"]), (3, 4))
        self.assertEqual(open(os.path.join(self.proj, "calc", "stats.py")).read().count("n % 2"), 0)  # user tree untouched
        bad = {"goal": "a wrong change must be rolled back",
               "edits": [{"path": "calc/stats.py", "old": "    return sum(xs) / len(xs)\n",
                          "new": "    return sum(xs) / (len(xs) + 1)\n"}]}
        b = self.wait_job(self.call("POST", f"/api/projects/{pid}/task", bad)[1]["job"])["result"]
        self.assertEqual(b["status"], "ROLLBACK")
        self.assertTrue(set(b["new_failures"]) >= {"tests/test_stats.py::test_mean", "tests/test_report.py::test_summary"})
        self.assertEqual({x["changed_function"] for x in b["suspects"]}, {"mean"})   # debugging: the changed function
        self.assertIn("test_mean", [d["symbol"] for d in b["debug"]])            # and the failing frames
        with self.assertRaises(RuntimeError):
            self.srv.platform.tasks.apply_patch(pid, b["id"])                # a rolled-back task cannot be applied
        self.srv.platform.tasks.apply_patch(pid, r["id"])                    # explicit apply of the kept task
        self.assertIn("n % 2", open(os.path.join(self.proj, "calc", "stats.py")).read())
        res = st.resume(pid)
        self.assertEqual([t["status"] for t in res["tasks"]][-2:], ["KEEP", "ROLLBACK"])
        self.assertTrue(any(f[0] == f"task:{r['id']}" for f in res["facts"]))
        self.rec["tasks"] = {"keep": {k: r[k] for k in ("id", "status", "new_failures")},
                             "keep_tests": {"baseline": r["baseline"]["passed"], "after": r["after"]["passed"]},
                             "rollback": {"new_failures": b["new_failures"], "debug": b["debug"],
                                          "suspects": b["suspects"]}}


class Offline(unittest.TestCase):
    def test_guard_refuses_outbound(self):
        p = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import vz_orchestrator as O, socket;"
                            "O.install_offline_guard()\ntry:\n socket.create_connection(('192.0.2.1', 443), timeout=1)\n"
                            "except PermissionError as e: print('REFUSED', e)" % os.path.join(ROOT, "tools")],
                           capture_output=True, text=True)
        self.assertIn("REFUSED", p.stdout)


if __name__ == "__main__":
    unittest.main()
