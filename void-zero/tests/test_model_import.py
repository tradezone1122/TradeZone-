"""VOID MODEL IMPORT MANAGER + COMPATIBILITY ENGINE (tools/vz_model_import.py).

Real model directories (Qwen2.5-0.5B, OLMo-1B, OLMoE-1B-7B) when present, plus small model directories written here
with real Hugging Face classes (random weights, real file formats) for the negative cases: missing files, wrong shapes,
unsupported operators, pickle weights, corrupt headers, malicious archives."""
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_model_import as mi  # noqa: E402

MODELS = os.environ.get("VZ_MODELS", "/home/user/models")
TINY_CFG = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 512,
            "max_position_embeddings": 512, "hidden_act": "silu", "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": True, "use_sliding_window": False, "torch_dtype": "float32"}


def write_tiny(d, cfg=None, seed=0, tokenizer=True):
    """A real Qwen2 checkpoint (transformers class, random weights) + a real BPE tokenizer.json, saved as safetensors."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = dict(TINY_CFG, **(cfg or {}))
    torch.manual_seed(seed)
    m = Qwen2ForCausalLM(Qwen2Config(**cfg)).eval()
    m.save_pretrained(d, safe_serialization=True)
    if tokenizer:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        tk = Tokenizer(models.BPE(unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tr = trainers.BpeTrainer(vocab_size=cfg["vocab_size"] - 16, special_tokens=["<unk>"],
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tk.train_from_iterator(["VOID ZERO runs models on its own engine. " * 20, "the quick brown fox " * 20], tr)
        tk.save(os.path.join(d, "tokenizer.json"))
    return d


class TinyModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vzmi_")
        cls.good = write_tiny(os.path.join(cls.tmp, "good"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def copy(self, name):
        d = os.path.join(self.tmp, name)
        shutil.copytree(self.good, d)
        return d

    def test_supported(self):
        r = mi.inspect(self.good)
        self.assertEqual(r["status"], "SUPPORTED", r["reasons"])
        self.assertEqual((r["model_type"], r["architecture"], r["format"]), ("qwen2", "Qwen2ForCausalLM", "safetensors"))
        self.assertEqual(r["unsupported_ops"], [])
        self.assertIn("qkv_bias", r["required_ops"])
        self.assertEqual(r["tokenizer"]["kind"], "tokenizers-json")
        self.assertNotIn("READY", json.dumps(r))                      # a report never declares READY

    def test_estimate_matches_converter(self):
        """Estimated VZM size per weight type vs the file the real converter writes."""
        r = mi.inspect(self.good)
        for w in ("f32", "q8", "q4"):
            out = os.path.join(self.tmp, f"tiny-{w}.vzm")
            p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "vz_import.py"), self.good, out,
                                "--wtype", w], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            real, est = os.path.getsize(out), r["estimates"][w]["vzm_bytes"]
            self.assertLess(abs(real - est) / real, 0.05, (w, real, est))

    def test_budget_selects_adaptation(self):
        r = mi.inspect(self.good, budget_bytes=1)
        self.assertEqual(r["status"], "SUPPORTED_WITH_ADAPTATION")
        self.assertTrue(any("stream mode" in a for a in r["adaptations"]))
        f32 = mi.inspect(self.good)["estimates"]["f32"]["ram_mode_bytes"]
        q8 = mi.inspect(self.good)["estimates"]["q8"]["ram_mode_bytes"]
        r = mi.inspect(self.good, budget_bytes=(f32 + q8) // 2)
        self.assertEqual(r["status"], "SUPPORTED_WITH_ADAPTATION")
        self.assertTrue(r["adaptations"][0].startswith("q8"))

    def test_no_tokenizer_partial(self):
        d = self.copy("notok")
        os.remove(os.path.join(d, "tokenizer.json"))
        r = mi.inspect(d)
        self.assertEqual(r["status"], "PARTIALLY_SUPPORTED")
        self.assertIn("tokenizer.json", r["missing_files"])

    def test_unsupported_operator(self):
        d = self.copy("yarn")
        c = json.load(open(os.path.join(d, "config.json")))
        c["rope_scaling"] = {"rope_type": "yarn", "factor": 4.0}
        json.dump(c, open(os.path.join(d, "config.json"), "w"))
        r = mi.inspect(d)
        self.assertEqual(r["status"], "UNSUPPORTED")
        self.assertEqual(r["unsupported_ops"], ["rope_scaling:yarn"])

    def test_unknown_architecture(self):
        d = self.copy("unknown")
        c = json.load(open(os.path.join(d, "config.json")))
        c["model_type"] = "mamba2"
        json.dump(c, open(os.path.join(d, "config.json"), "w"))
        self.assertEqual(mi.inspect(d)["status"], "UNSUPPORTED")

    def test_shape_mismatch_invalid(self):
        d = self.copy("shape")
        c = json.load(open(os.path.join(d, "config.json")))
        c["intermediate_size"] = 192                                   # config no longer matches the weights
        json.dump(c, open(os.path.join(d, "config.json"), "w"))
        r = mi.inspect(d)
        self.assertEqual(r["status"], "INVALID_MODEL_DIRECTORY")
        self.assertTrue(r["tensor_problems"]["shape_mismatch"])

    def test_corrupt_header_invalid(self):
        d = self.copy("corrupt")
        with open(os.path.join(d, "model.safetensors"), "r+b") as f:
            f.write((10 ** 12).to_bytes(8, "little"))                  # header length beyond the file
        self.assertEqual(mi.inspect(d)["status"], "INVALID_MODEL_DIRECTORY")

    def test_pickle_only_refused(self):
        d = os.path.join(self.tmp, "pickle")
        os.makedirs(d)
        shutil.copy(os.path.join(self.good, "config.json"), d)
        open(os.path.join(d, "pytorch_model.bin"), "wb").write(b"\x80\x04K\x01.")
        r = mi.inspect(d)
        self.assertEqual((r["status"], r["format"]), ("UNSUPPORTED", "pytorch-pickle"))

    def test_not_a_model(self):
        d = os.path.join(self.tmp, "empty")
        os.makedirs(d)
        self.assertEqual(mi.inspect(d)["status"], "INVALID_MODEL_DIRECTORY")
        self.assertEqual(mi.inspect(os.path.join(self.tmp, "does-not-exist"))["status"], "INVALID_MODEL_DIRECTORY")

    def test_custom_code_never_executed(self):
        d = self.copy("code")
        marker = os.path.join(self.tmp, "EXECUTED")
        open(os.path.join(d, "modeling_evil.py"), "w").write(f"open({marker!r}, 'w').write('x')\n")
        r = mi.inspect(d)
        self.assertEqual(r["status"], "SUPPORTED")
        self.assertIn("modeling_evil.py", r["files"]["custom_code"])
        self.assertFalse(os.path.exists(marker))

    def test_symlink_outside_ignored(self):
        d = self.copy("link")
        os.symlink("/etc/passwd", os.path.join(d, "vocab.json"))
        r = mi.inspect(d)
        self.assertTrue(any("outside" in w for w in r["warnings"]))

    def test_archives(self):
        good_tar = os.path.join(self.tmp, "good.tar")
        with tarfile.open(good_tar, "w") as t:
            t.add(self.good, arcname="model")
        r = mi.inspect(good_tar, work_dir=os.path.join(self.tmp, "x1"))
        self.assertEqual(r["status"], "SUPPORTED", r["reasons"])
        evil_zip = os.path.join(self.tmp, "evil.zip")
        with zipfile.ZipFile(evil_zip, "w") as z:
            z.writestr("../../escape.txt", "x")
        r = mi.inspect(evil_zip, work_dir=os.path.join(self.tmp, "x2"))
        self.assertEqual(r["status"], "INVALID_MODEL_DIRECTORY")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "escape.txt")))
        evil_tar = os.path.join(self.tmp, "evil.tar")
        with tarfile.open(evil_tar, "w") as t:
            i = tarfile.TarInfo("model/config.json")
            i.type, i.linkname = tarfile.SYMTYPE, "/etc/passwd"
            t.addfile(i)
        r = mi.inspect(evil_tar, work_dir=os.path.join(self.tmp, "x3"))
        self.assertIn("link", r["reasons"][0])
        bomb = os.path.join(self.tmp, "bomb.tar")
        with tarfile.open(bomb, "w") as t:
            i = tarfile.TarInfo("model/big.bin")
            i.size = 10
            t.addfile(i, io.BytesIO(b"0" * 10))
        with self.assertRaises(mi.UnsafeArchive):
            mi.safe_extract(bomb, os.path.join(self.tmp, "x4"), max_bytes=5)


@unittest.skipUnless(os.path.isdir(os.path.join(MODELS, "Qwen2.5-0.5B")), "local model directories not present")
class RealModels(unittest.TestCase):
    def test_real_directories(self):
        got = {}
        for d, want in (("Qwen2.5-0.5B", "SUPPORTED"), ("OLMo-1B-0724", None), ("OLMoE-1B-7B", None)):
            p = os.path.join(MODELS, d)
            if not os.path.isdir(p):
                continue
            r = mi.inspect(p, budget_bytes=24 << 30)                  # the target machine's 24 GB
            got[d] = r["status"]
            self.assertEqual(r["unsupported_ops"], [], d)
            self.assertIn(r["status"], ("SUPPORTED", "SUPPORTED_WITH_ADAPTATION"), (d, r["reasons"]))
        self.assertEqual(got["Qwen2.5-0.5B"], "SUPPORTED")
        if "OLMoE-1B-7B" in got:                                     # f32 26 GiB > 24 GB: needs Q8 / Q4
            self.assertEqual(got["OLMoE-1B-7B"], "SUPPORTED_WITH_ADAPTATION")

    def test_estimate_vs_existing_vzm(self):
        vzm = os.path.join(MODELS, "vzm", "qwen2.5-0.5b-q4.vzm")
        if not os.path.exists(vzm):
            self.skipTest("no prepared Qwen Q4 file")
        r = mi.inspect(os.path.join(MODELS, "Qwen2.5-0.5B"))
        real, est = os.path.getsize(vzm), r["estimates"]["q4"]["vzm_bytes"]
        self.assertLess(abs(real - est) / real, 0.05, (real, est))


if __name__ == "__main__":
    unittest.main()
