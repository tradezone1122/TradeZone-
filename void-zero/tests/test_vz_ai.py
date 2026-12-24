"""VOID AI Project Analyzer + Project Memory (tools/vz_ai.py), tested on THIS repository (real code, no fixtures
invented for the accuracy numbers).  Ground truth comes from independent tools: the C compiler's symbol table (gcc + nm),
Python's own pyclbr, and `git ls-files`.  Accuracy and timing are written to results/vz_ai/ (label: CPU)."""
import glob
import json
import os
import pyclbr
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_ai  # noqa: E402

OUT = os.path.join(ROOT, "results", "vz_ai")


def _save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


class RepoIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vzai_")
        git = subprocess.run(["git", "-C", ROOT, "ls-files", "-co", "--exclude-standard", "."],
                             capture_output=True, text=True, check=True).stdout.split()
        cls.git = sorted(p for p in git if os.path.isfile(os.path.join(ROOT, p)))
        cls.m = vz_ai.Memory(ROOT, os.path.join(cls.tmp, "m.db"))
        t = time.perf_counter()
        cls.st = cls.m.index()
        cls.full_s = time.perf_counter() - t

    results = {}          # written at the end, so the result files never change the tree while it is being indexed

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.results.items():
            _save(k, v)
        cls.m.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_scan_matches_git(self):
        mine = [r[0] for r in self.m.q("SELECT path FROM files ORDER BY path")]
        self.assertEqual(mine, self.git)
        self.assertEqual(self.st["errors"], [])

    def test_c_functions_vs_compiler(self):
        """Every function the compiler emits for src/*.c must be in the index (in the .c or a repo header it
        includes), and every indexed function of a .c file must be a compiler symbol."""
        if not shutil.which("gcc") or not shutil.which("nm"):
            self.skipTest("gcc / nm not available")
        tp = fp = fn = 0
        detail = {}
        for f in sorted(glob.glob(os.path.join(ROOT, "src", "*.c"))):
            rel = os.path.relpath(f, ROOT)
            o = os.path.join(self.tmp, os.path.basename(f) + ".o")
            r = subprocess.run(["gcc", "-O0", "-march=native", "-fopenmp", "-w", "-c", "-I", os.path.join(ROOT, "src"),
                                f, "-o", o], capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr.decode()[:400])
            nm = subprocess.run(["nm", "--defined-only", o], capture_output=True, text=True).stdout.split("\n")
            # names with a dot are compiler-generated (OpenMP outlined bodies): not in the source
            truth = {l.split()[2] for l in nm if len(l.split()) == 3 and l.split()[1] in "Tt" and "." not in l.split()[2]}
            own = {r[0] for r in self.m.q("SELECT name FROM symbols WHERE path=? AND kind='function'", rel)}
            hdr = {r[0] for h in self.m.deps(rel) for r in
                   self.m.q("SELECT name FROM symbols WHERE path=? AND kind='function'", h)}
            text = open(f).read() + "".join(open(os.path.join(ROOT, h)).read() for h in self.m.deps(rel))
            missed = truth - own - hdr
            # a definition produced by macro expansion has no literal name in the source: a known limit of static
            # text analysis, counted, not hidden; any LITERAL definition the index misses fails the test
            literal = sorted(n for n in missed if re.search(r"\b" + re.escape(n) + r"\s*\(", text))
            tp += len(truth & (own | hdr))
            fn += len(missed)
            fp += len(own - truth)
            detail[rel] = {"compiler": len(truth), "missed_literal": literal,
                           "missed_macro_generated": sorted(set(missed) - set(literal)), "extra": sorted(own - truth)}
        res = {"label": "CPU", "true_pos": tp, "false_pos": fp, "false_neg": fn,
               "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "files": detail}
        self.results["accuracy_c_functions.json"] = res
        self.assertEqual([d["missed_literal"] for d in detail.values() if d["missed_literal"]], [])
        self.assertEqual(fp, 0, detail)

    def test_python_defs_vs_pyclbr(self):
        """Top-level functions and classes of every tools/*.py module, compared with pyclbr (stdlib, independent)."""
        tp = fn = fp = 0
        bad = {}
        for f in sorted(glob.glob(os.path.join(ROOT, "tools", "*.py"))):
            rel = os.path.relpath(f, ROOT)
            try:
                tree = pyclbr.readmodule_ex(os.path.basename(f)[:-3], [os.path.dirname(f)])
            except Exception:                         # noqa: BLE001  (pyclbr cannot read it: skip, recorded)
                bad[rel] = "pyclbr failed"
                continue
            truth = {n for n, o in tree.items() if getattr(o, "module", None) == os.path.basename(f)[:-3]}
            mine = {r[0] for r in self.m.q("SELECT name FROM symbols WHERE path=? AND kind IN ('function','class')", rel)}
            tp += len(truth & mine)
            fn += len(truth - mine)
            if truth - mine:
                bad[rel] = sorted(truth - mine)
        self.results["accuracy_python_defs.json"] = ({"label": "CPU", "true_pos": tp, "false_neg": fn,
                                            "recall": tp / max(1, tp + fn), "unmatched": bad})
        self.assertEqual(fn, 0, bad)

    def test_known_relationships(self):
        m = self.m
        self.assertIn("tools/vz_lib.py", m.deps("tools/vz_generate.py"))
        self.assertIn("src/vz_llm.h", m.deps("src/vz_llm.c"))
        self.assertEqual(m.deps("rtl/vz_multi_engine2.sv"),
                         ["rtl/vz_engine2.sv", "rtl/vz_engine2_node.sv", "rtl/vz_mesh_vc.sv"])
        self.assertIn("tools/vz_generate.py", m.rdeps("tools/vz_lib.py"))
        src = open(os.path.join(ROOT, "src", "vz_llm.c")).read().splitlines()
        line = next(i + 1 for i, x in enumerate(src) if x.startswith("vz_llm *vz_llm_open_ex("))
        self.assertEqual(m.defs("vz_llm_open_ex"), [("src/vz_llm.c", "function", line)])
        # every call site of read_full in src/vz_llm.c, compared with a plain text search of the file
        src = open(os.path.join(ROOT, "src", "vz_llm.c")).read().split("\n")
        grep = sorted(i + 1 for i, l in enumerate(src) if "read_full(" in l and "static int read_full" not in l)
        mine = sorted(r[2] for r in m.callers("read_full") if r[0] == "src/vz_llm.c")
        self.assertEqual(mine, grep)
        ram = next(i + 1 for i, l in enumerate(src) if "read_full(m->fd, m->all" in l)   # the RAM-mode whole-file read
        self.assertIn(("vz_llm_open_ex", ram), [(r[1], r[2]) for r in m.callers("read_full")])

    def test_facts_status(self):
        m = self.m
        m.add_fact("loader.read_full", "vz_llm_open_ex ignores the read_full result in RAM mode", "verified",
                   "src/vz_llm.c:550")
        m.add_fact("kimi.size", "the whole model needs about 1.56 TB of unit memory", "assumption")
        self.assertEqual(m.facts("kimi.size")[0][2], "assumption")
        with self.assertRaises(ValueError):
            m.add_fact("x", "y", "true")                    # unknown status rejected
        with self.assertRaises(ValueError):
            m.add_fact("x", "y", "verified")                # a verified fact must name its source
        self.assertEqual(m.stats()["facts"], {"assumption": 1, "verified": 1})

    def test_incremental_unchanged(self):
        t = time.perf_counter()
        st = self.m.index()
        inc_s = time.perf_counter() - t
        self.assertEqual(st["processed"], 0)
        self.assertEqual(st["unchanged"], st["files"])
        s = self.m.stats()
        self.results["index_bench.json"] = ({"label": "CPU (this container, 4 vCPU)", "repo": "void-zero",
                                   "files": s["files"], "parsed": s["parsed"], "symbols": s["symbols"],
                                   "file_edges": s["file_edges"], "calls": s["calls"],
                                   "full_index_s": round(self.full_s, 3), "reindex_no_change_s": round(inc_s, 3),
                                   "db_bytes": os.path.getsize(self.m.db)})


class Incremental(unittest.TestCase):
    """A copy of real repository files in a scratch directory (not a git tree: exercises the directory walk)."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="vzai_inc_")
        for rel in ["tools/vz_lib.py", "tools/vz_generate.py", "src/vz_llm.c", "src/vz_llm.h", "rtl/vz_engine2.sv"]:
            os.makedirs(os.path.join(self.d, os.path.dirname(rel)), exist_ok=True)
            shutil.copy(os.path.join(ROOT, rel), os.path.join(self.d, rel))
        self.m = vz_ai.Memory(self.d)

    def tearDown(self):
        self.m.close()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_change_add_remove(self):
        m = self.m
        self.assertEqual(m.index()["processed"], 5)
        self.assertEqual(m.index()["processed"], 0)
        self.assertEqual(m.deps("tools/vz_generate.py"), ["tools/vz_lib.py"])
        # change one file: only that file is parsed again, and the new definition and call appear
        p = os.path.join(self.d, "tools", "vz_lib.py")
        with open(p, "a") as f:
            f.write("\n\ndef vz_ai_probe():\n    return load_tokenizer\n\n\ndef vz_ai_probe2():\n    vz_ai_probe()\n")
        st = m.index()
        self.assertEqual((st["processed"], st["unchanged"]), (1, 4))
        self.assertEqual(m.defs("vz_ai_probe2")[0][0], "tools/vz_lib.py")
        self.assertEqual(m.callers("vz_ai_probe"), [("tools/vz_lib.py", "vz_ai_probe2", m.defs("vz_ai_probe2")[0][2] + 1)])
        # add a file that imports vz_lib: a new reverse dependency
        with open(os.path.join(self.d, "tools", "new_tool.py"), "w") as f:
            f.write("import vz_lib\n")
        self.assertEqual(m.index()["processed"], 1)
        self.assertIn("tools/new_tool.py", m.rdeps("tools/vz_lib.py"))
        # remove a file: its rows and the edges that pointed to it are gone (the index only)
        os.remove(os.path.join(self.d, "tools", "vz_lib.py"))
        st = m.index()
        self.assertEqual(st["removed"], 1)
        self.assertEqual(m.defs("vz_ai_probe"), [])
        self.assertEqual(m.deps("tools/vz_generate.py"), [])
        # memory survives a restart (persistent): reopen and query
        m.close()
        self.m = vz_ai.Memory(self.d)
        self.assertIn("tools/new_tool.py", [r[0] for r in self.m.q("SELECT path FROM files")])

    def test_parse_error_recorded(self):
        with open(os.path.join(self.d, "tools", "broken.py"), "w") as f:
            f.write("def (:\n")
        st = self.m.index()
        self.assertTrue(any(e.startswith("tools/broken.py: SyntaxError") for e in st["errors"]), st["errors"])
        self.assertEqual(self.m.q("SELECT parsed FROM files WHERE path='tools/broken.py'"), [(0,)])


if __name__ == "__main__":
    unittest.main()
