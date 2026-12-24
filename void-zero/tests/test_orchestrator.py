"""VOID RUNTIME ORCHESTRATOR (tools/vz_orchestrator.py): lifecycle, preparation + numerical validation, workers,
recovery, resources, multi-model isolation.

Tiny real-format checkpoints (transformers classes, random weights, f32: strict gate) run everywhere; the real local
models (Qwen2.5-0.5B, OLMo-1B, existing prepared VZM files) run when present. Results: results/platform/."""
import glob
import json
import os
import shutil
import signal
import struct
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
from test_model_import import write_tiny  # noqa: E402

MODELS = os.environ.get("VZ_MODELS", "/home/user/models")
RESULTS = os.path.join(ROOT, "results", "platform")
RECORD = {}


def wait_ckpt(home, mid, n, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for f in glob.glob(os.path.join(home, "ckpt", mid + "-*.json")):
            try:
                if len(json.load(open(f))["out"]) >= n:
                    return True
            except (ValueError, OSError):
                pass
        time.sleep(0.005)
    return False


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vzorch_")
        cls.a = write_tiny(os.path.join(cls.tmp, "tiny-a"), seed=1)
        cls.b = write_tiny(os.path.join(cls.tmp, "tiny-b"), cfg={"num_hidden_layers": 3}, seed=2)
        cls.home = os.path.join(cls.tmp, "home")
        cls.o = O.Orchestrator(cls.home, threads=2)
        cls.ida, _ = cls.o.import_model(cls.a)
        assert cls.o.prepare(cls.ida, "f32"), cls.o.get(cls.ida)
        cls.idb, _ = cls.o.import_model(cls.b)
        assert cls.o.prepare(cls.idb, "f32"), cls.o.get(cls.idb)

    @classmethod
    def tearDownClass(cls):
        cls.o.shutdown()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def tearDown(self):
        os.environ.pop("VZ_WORKER_CRASH_AFTER", None)
        for mid in (self.ida, self.idb):
            if self.o.get(mid)["state"] in ("RUNNING", "PAUSED"):
                self.o.unload(mid)

    def test_a_prepare_validated_strict(self):
        v = self.o.get(self.ida)["validation"]
        self.assertTrue(v["passed"])
        self.assertEqual(self.o.get(self.ida)["state"], "READY")
        self.assertLess(v["engine_correctness"]["rel_l2_max"], 1e-4)        # f32: exact pipeline
        self.assertEqual(v["quality_vs_fp32"]["top1"], 1.0)
        states = [h[1] for h in self.o.get(self.ida)["history"]]
        self.assertEqual(states, ["IMPORTED", "INSPECTING", "COMPATIBILITY_CHECK", "PREPARING", "READY"])
        RECORD["tiny_validation"] = v

    def test_b_lifecycle(self):
        o, mid = self.o, self.ida
        with self.assertRaises(O.TransitionError):
            o.generate(mid, "the quick", max_new=4)                         # READY, not loaded
        o.load(mid, max_seq=256)
        self.assertEqual(o.get(mid)["state"], "RUNNING")
        a = o.generate(mid, "the quick brown", max_new=12)
        self.assertEqual(len(a["ids"]), 12)
        o.pause(mid)
        with self.assertRaises(O.TransitionError):
            o.generate(mid, "the quick brown", max_new=12)
        o.resume(mid)
        self.assertEqual(o.generate(mid, "the quick brown", max_new=12)["ids"], a["ids"])
        o.unload(mid)
        self.assertEqual(o.get(mid)["state"], "STOPPED")
        self.assertIsNone(o.get(mid)["pid"])
        o.load(mid, max_seq=256)                                             # reload (G)
        self.assertEqual(o.generate(mid, "the quick brown", max_new=12)["ids"], a["ids"])
        o.restart(mid)
        self.assertEqual(o.generate(mid, "the quick brown", max_new=12)["ids"], a["ids"])
        o.unload(mid, kill=True)                                             # terminate
        self.assertEqual(o.get(mid)["state"], "STOPPED")
        with self.assertRaises(O.TransitionError):
            o.pause(mid)                                                     # STOPPED -> PAUSED not allowed

    def test_c_reference_generation(self):
        """Greedy tokens from the orchestrated engine = greedy tokens from PyTorch on the same f32 weights."""
        import torch
        from transformers import AutoModelForCausalLM
        import vz_lib as V
        tok = V.load_tokenizer(self.a)
        ids = tok.encode("VOID ZERO runs").ids
        ref = AutoModelForCausalLM.from_pretrained(self.a, dtype=torch.float32, attn_implementation="eager").eval()
        with torch.no_grad():
            g = ref.generate(torch.tensor([ids]), max_new_tokens=16, do_sample=False)[0, len(ids):].tolist()
        self.o.load(self.ida, max_seq=256)
        self.assertEqual(self.o.generate(self.ida, ids=ids, max_new=16)["ids"], g)

    def test_d_recovery_sigkill(self):
        o, mid = self.o, self.ida
        o.load(mid, max_seq=256)
        base = o.generate(mid, "the quick brown", max_new=40)["ids"]
        res = {}
        t = threading.Thread(target=lambda: res.update(a=o.generate(mid, "the quick brown", max_new=40, delay=0.02)))
        t.start()
        self.assertTrue(wait_ckpt(self.home, mid, 10))
        os.kill(o.workers[mid].pid, signal.SIGKILL)                          # real interruption
        t.join(120)
        a = res["a"]
        self.assertEqual(a["restarts"], 1)
        self.assertGreaterEqual(a["resumed_from"], 10)
        self.assertEqual(a["ids"], base)                                     # identical after recovery
        self.assertEqual(o.get(mid)["state"], "RUNNING")
        states = [h[1] for h in o.get(mid)["history"]]
        self.assertIn("RECOVERING", states)
        RECORD["tiny_recovery"] = {"resumed_from": a["resumed_from"], "identical": True}

    def test_e_crash_loop_fails(self):
        o, mid = self.o, self.idb
        o.load(mid, max_seq=256)
        os.environ["VZ_WORKER_CRASH_AFTER"] = "3"                            # every new worker dies at token 3
        o.unload(mid)
        o.load(mid, max_seq=256)
        with self.assertRaises(ConnectionError):
            o.generate(mid, "the quick", max_new=10, max_restarts=2)
        self.assertEqual(o.get(mid)["state"], "FAILED")
        os.environ.pop("VZ_WORKER_CRASH_AFTER")
        o.workers.pop(mid, None)
        o.load(mid, max_seq=256)                                             # FAILED -> LOADING (validated model)
        self.assertEqual(len(o.generate(mid, "the quick", max_new=10)["ids"]), 10)

    def test_f_resources(self):
        o, mid = self.o, self.ida
        r = O.discover(self.home)
        for k in ("cpus", "ram_total", "ram_budget", "disk_free", "store"):
            self.assertTrue(r[k], k)
        self.assertEqual(r["cpus"], len(os.sched_getaffinity(0)))
        RECORD["resources"] = r
        vzm = o.get(mid)["vzm_bytes"]
        before = o.get(mid)["state"]
        with self.assertRaises(MemoryError):
            o.load(mid, max_seq=256, budget=1 << 10)                         # 1 KiB: refused, state unchanged
        self.assertEqual(o.get(mid)["state"], before)
        G = 1 << 30                                                          # strategy choice (pure function)
        self.assertEqual(O.plan_load(4 * G, 1 * G, budget=24 * G, in_use=0)[0], "RAM")
        self.assertEqual(O.plan_load(26 * G, 1 * G, budget=24 * G, in_use=0)[0], "STREAM")
        self.assertEqual(O.plan_load(4 * G, 1 * G, budget=24 * G, in_use=18 * G)[0], "STREAM")  # others resident
        self.assertIsNone(O.plan_load(26 * G, 30 * G, budget=24 * G, in_use=0)[0])
        self.assertGreater(vzm, 0)
        o.load(mid, max_seq=256)
        ram = o.generate(mid, "the quick brown", max_new=12)["ids"]
        o.unload(mid)
        o.load(mid, max_seq=256, mode="STREAM")
        self.assertEqual(o.get(mid)["mode"], "STREAM")
        self.assertEqual(o.generate(mid, "the quick brown", max_new=12)["ids"], ram)

    def test_g_two_models_isolated(self):
        o = self.o
        o.load(self.ida, max_seq=256)
        o.load(self.idb, max_seq=256)
        seq_a = o.generate(self.ida, "the quick brown", max_new=16)["ids"]
        seq_b = o.generate(self.idb, "the quick brown", max_new=16)["ids"]
        self.assertNotEqual(seq_a, seq_b)                                    # two different models
        out = {}
        ts = [threading.Thread(target=lambda m=m: out.update({m: o.generate(m, "the quick brown", max_new=16)["ids"]}))
              for m in (self.ida, self.idb)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual((out[self.ida], out[self.idb]), (seq_a, seq_b))   # concurrent = sequential
        pa, pb = o.workers[self.ida].pid, o.workers[self.idb].pid
        self.assertNotEqual(pa, pb)
        os.kill(pa, signal.SIGKILL)                                          # error isolation
        time.sleep(0.2)
        self.assertEqual(o.generate(self.idb, "the quick brown", max_new=16)["ids"], seq_b)
        self.assertEqual(o.generate(self.ida, "the quick brown", max_new=16)["ids"], seq_a)   # A recovered

    def test_h_registry_survives_restart(self):
        o2 = O.Orchestrator(self.home)
        try:
            self.assertEqual(set(o2.models()) >= {self.ida, self.idb}, True)
            self.assertIn(o2.get(self.ida)["state"], ("READY", "STOPPED"))
            lines = open(o2.log_path).read().splitlines()
            self.assertTrue(lines and all(json.loads(x)["event"] for x in lines))
        finally:
            o2._stop.set()

    def test_i_validation_catches_wrong_weights(self):
        """Mutation: a VZM built from altered weights (valid header and checksums) must not reach READY."""
        bad_dir = os.path.join(self.tmp, "tiny-a-altered")
        shutil.copytree(self.a, bad_dir)
        st = os.path.join(bad_dir, "model.safetensors")
        n = struct.unpack("<Q", open(st, "rb").read(8))[0]
        hdr = json.loads(open(st, "rb").read(8 + n)[8:])
        a, b = hdr["model.layers.0.mlp.down_proj.weight"]["data_offsets"]
        with open(st, "r+b") as f:                                           # zero one FFN matrix
            f.seek(8 + n + a)
            f.write(b"\0" * (b - a))
        bad_vzm = os.path.join(self.tmp, "altered.vzm")
        import subprocess
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "vz_import.py"), bad_dir, bad_vzm, "--wtype",
                        "f32"], check=True, capture_output=True)
        mid, _ = self.o.import_model(self.a)
        self.assertFalse(self.o.prepare(mid, from_vzm=bad_vzm))
        self.assertEqual(self.o.get(mid)["state"], "FAILED")
        self.assertIn("numerical validation failed", self.o.get(mid)["error"])
        with self.assertRaises(O.TransitionError):
            self.o.load(mid)                                                 # never validated -> cannot load
        tampered = os.path.join(self.tmp, "tampered.vzm")                    # checksum path
        shutil.copy(self.o.get(self.ida)["vzm"], tampered)
        import vz_import
        e = [x for x in vz_import.read_vzm(tampered)[1] if x["name"] == "blk.0.wq"][0]
        with open(tampered, "r+b") as f:                                     # 8 bytes inside a tensor
            f.seek(e["offset"] + 64)
            f.write(b"\xff" * 8)
        mid2, _ = self.o.import_model(self.a)
        self.assertFalse(self.o.prepare(mid2, from_vzm=tampered))
        self.assertIn("checksum", self.o.get(mid2)["error"])
        RECORD["mutation"] = {"altered_weights": "FAILED (validation)", "tampered_bytes": "FAILED (checksum)"}

    def test_j_unsupported_never_prepared(self):
        d = os.path.join(self.tmp, "yarn")
        shutil.copytree(self.a, d)
        c = json.load(open(os.path.join(d, "config.json")))
        c["rope_scaling"] = {"rope_type": "yarn", "factor": 4.0}
        json.dump(c, open(os.path.join(d, "config.json"), "w"))
        mid, rep = self.o.import_model(d)
        self.assertEqual(rep["status"], "UNSUPPORTED")
        self.assertEqual(self.o.get(mid)["state"], "FAILED")
        with self.assertRaises(O.TransitionError):
            self.o.prepare(mid, "f32")

    def test_k_changed_directory_refused(self):
        d = os.path.join(self.tmp, "changing")
        shutil.copytree(self.a, d)
        mid, _ = self.o.import_model(d)
        time.sleep(1.1)
        open(os.path.join(d, "config.json"), "a").write(" ")
        self.assertFalse(self.o.prepare(mid, "f32"))
        self.assertIn("changed since inspection", self.o.get(mid)["error"])


REAL = [("Qwen2.5-0.5B", "qwen2.5-0.5b-q4.vzm"), ("OLMo-1B-0724", "olmo-1b-q4mix.vzm")]


@unittest.skipUnless(all(os.path.exists(os.path.join(MODELS, "vzm", v)) for _, v in REAL), "real models not present")
class RealModels(unittest.TestCase):
    """A-I on real checkpoints: import, detect, report, prepare (adopt the existing VZM after header + checksum
    checks), validate vs PyTorch fp32, load, run, unload / reload, recover, second model."""

    def test_real_flow(self):
        home = tempfile.mkdtemp(prefix="vzorch_real_")
        o = O.Orchestrator(home)
        out = {}
        try:
            ids = {}
            for name, vzm in REAL:
                mid, rep = o.import_model(os.path.join(MODELS, name))
                self.assertIn(rep["status"], ("SUPPORTED", "SUPPORTED_WITH_ADAPTATION"), rep["reasons"])
                t0 = time.time()
                ok = o.prepare(mid, from_vzm=os.path.join(MODELS, "vzm", vzm))
                self.assertTrue(ok, o.get(mid).get("error"))
                ids[name] = mid
                out[name] = {"compat": rep["status"], "arch": rep["architecture"], "params": rep["parameters"],
                             "tensors": rep["tensors"], "prepare_validate_s": time.time() - t0,
                             "validation": o.get(mid)["validation"]}
            q, m2 = ids["Qwen2.5-0.5B"], ids["OLMo-1B-0724"]
            o.load(q, max_seq=512)
            a = o.generate(q, "The capital of France is", max_new=24)
            self.assertIn("Paris", a["text"])
            out["Qwen2.5-0.5B"]["generate"] = {k: a[k] for k in ("text", "tok_s", "first_s")}
            res = {}
            t = threading.Thread(target=lambda: res.update(b=o.generate(q, "The capital of France is", max_new=24,
                                                                        delay=0.02)))
            t.start()
            self.assertTrue(wait_ckpt(home, q, 8))
            os.kill(o.workers[q].pid, signal.SIGKILL)
            t.join(300)
            self.assertEqual(res["b"]["ids"], a["ids"])
            out["Qwen2.5-0.5B"]["recovery"] = {"resumed_from": res["b"]["resumed_from"], "identical": True}
            o.load(m2, max_seq=512)                                          # second model, both resident
            b = o.generate(m2, "The capital of France is", max_new=24)
            self.assertIn("Paris", b["text"])
            out["OLMo-1B-0724"]["generate"] = {k: b[k] for k in ("text", "tok_s", "first_s")}
            out["two_resident_rss_mb"] = {n: o.stats(i)["rss"] / 2**20 for n, i in ids.items()}
            o.unload(q)
            o.load(q, max_seq=512)
            self.assertEqual(o.generate(q, "The capital of France is", max_new=24)["ids"], a["ids"])
            for i in ids.values():
                o.unload(i)
            out["offline"] = os.environ.get("VZ_TEST_NETNS") == "1"
            out["label"] = "CPU MEASURED"
            os.makedirs(RESULTS, exist_ok=True)
            json.dump(out, open(os.path.join(RESULTS, "real_models.json"), "w"), indent=1, default=str)
        finally:
            o.shutdown()
            shutil.rmtree(home, ignore_errors=True)


def tearDownModule():
    if RECORD:
        os.makedirs(RESULTS, exist_ok=True)
        json.dump(RECORD, open(os.path.join(RESULTS, "orchestrator_tiny.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    unittest.main()
