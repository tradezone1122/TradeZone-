#!/usr/bin/env python3
"""VOID PROJECT INTELLIGENCE — project import, knowledge map, continuity, and a verified task engine.

Built on tools/vz_ai.py (project memory: files, symbols, references, calls, facts in SQLite). Adds:

  ProjectStore   VZ_HOME/projects.json + one memory database per project under VZ_HOME/projects/<id>/
                 (nothing is written into the user's project; nothing from it is executed during import/analysis)
  knowledge map  languages, build systems, test layout, entry points, most-depended-on files, git state
  continuity     task history and session notes persist in the store; a reopened project resumes from them
  task engine    goal + exact edits  ->  plan (affected files, reverse dependencies, selected tests)
                 -> isolated git worktree at HEAD -> baseline run of the selected tests -> apply edits -> build
                 -> run tests -> verdict KEEP (no new failures) / ROLLBACK, patch saved; the user's working tree is
                 changed only by apply_patch(), and only when the verdict is KEEP
  debugging      failing test output -> file:line frames -> the enclosing symbols from project memory

Running a project's own build and tests IS executing the project's code: it happens only inside the task's
worktree, only for commands the caller passes or the build system the plan names, never during import.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_ai  # noqa: E402

BUILD_FILES = {"Makefile": "make", "CMakeLists.txt": "cmake", "pyproject.toml": "python", "setup.py": "python",
               "package.json": "npm", "Cargo.toml": "cargo", "go.mod": "go", "build.gradle": "gradle", "pom.xml": "maven"}


def git(root, *args, check=True):
    return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, check=check).stdout.strip()


class ProjectStore:
    def __init__(self, home):
        self.home = home
        os.makedirs(os.path.join(home, "projects"), exist_ok=True)
        self.path = os.path.join(home, "projects.json")
        self.data = json.load(open(self.path)) if os.path.exists(self.path) else {"projects": {}}

    def _save(self):
        tmp = self.path + ".tmp"
        json.dump(self.data, open(tmp, "w"), indent=1, default=str)
        os.replace(tmp, self.path)

    def import_project(self, root):
        root = os.path.realpath(root)
        if not os.path.isdir(root):
            raise FileNotFoundError(root)
        for pid, p in self.data["projects"].items():                  # same directory -> same project (continuity)
            if p["root"] == root:
                return pid
        pid = re.sub(r"[^a-z0-9._-]", "-", os.path.basename(root).lower())[:40] + "-" + uuid.uuid4().hex[:6]
        d = os.path.join(self.home, "projects", pid)
        os.makedirs(os.path.join(d, "tasks"))
        self.data["projects"][pid] = {"root": root, "dir": d, "imported_at": time.time(), "tasks": [], "notes": []}
        self._save()
        return pid

    def get(self, pid):
        return self.data["projects"][pid]

    def memory(self, pid):
        return vz_ai.Memory(self.get(pid)["root"], db=os.path.join(self.get(pid)["dir"], "memory.db"))

    def analyze(self, pid):
        p = self.get(pid)
        m = self.memory(pid)
        try:
            idx = m.index()
            st = m.stats()
            km = knowledge_map(p["root"], m)
        finally:
            m.close()
        p["last_analysis"] = {"t": time.time(), "index": idx, "stats": st}
        json.dump(km, open(os.path.join(p["dir"], "knowledge_map.json"), "w"), indent=1, default=str)
        self._save()
        return {"index": idx, "stats": st, "knowledge_map": km}

    def note(self, pid, text):
        self.get(pid)["notes"].append([time.time(), text])
        self._save()

    def resume(self, pid):
        """What a new session needs to continue: last analysis, open / recent tasks, notes, verified facts."""
        p = self.get(pid)
        m = self.memory(pid)
        try:
            facts = m.facts()
        finally:
            m.close()
        return {"root": p["root"], "last_analysis": p.get("last_analysis"), "tasks": p["tasks"][-10:],
                "notes": p["notes"][-10:], "facts": facts[-20:],
                "head": git(p["root"], "rev-parse", "HEAD", check=False)}


def knowledge_map(root, m):
    files = [r[0] for r in m.q("SELECT path FROM files")]
    builds = sorted({f"{f} ({BUILD_FILES[os.path.basename(f)]})" for f in files if os.path.basename(f) in BUILD_FILES
                     and f.count("/") <= 1})
    tests = [f for f in files if re.search(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.(py|go|c)$)", f)]
    entry = [r[0] for r in m.q("SELECT DISTINCT path FROM symbols WHERE name IN ('main', '__main__')")]
    central = m.q("SELECT target, COUNT(DISTINCT path) c FROM refs WHERE target IS NOT NULL AND target<>path "
                  "GROUP BY target ORDER BY c DESC LIMIT 15")
    head = git(root, "rev-parse", "--short", "HEAD", check=False)
    return {"root": root, "files": len(files), "languages": m.stats()["by_lang"], "build": builds,
            "tests": {"count": len(tests), "dirs": sorted({os.path.dirname(t) or "." for t in tests})[:20]},
            "entry_points": entry[:40], "most_depended_on": central,
            "git": {"head": head, "branch": git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False),
                    "dirty_files": len([x for x in git(root, "status", "--porcelain", check=False).splitlines() if x])}}


# ------------------------------------------------------------------ tests: selection, running, parsing

def _reverse_closure(m, start, depth):
    seen, frontier = set(start), set(start)
    for _ in range(depth):
        nxt = set()
        for f in frontier:
            nxt |= set(m.rdeps(f))
        frontier = nxt - seen
        seen |= nxt
    return seen


def select_tests(m, changed, test_glob=r"(^|/)tests?/test_[^/]*\.py$", depth=6):
    """Test files that reach a changed file through the reference graph (imports / includes / loads), searched
    backwards up to `depth` steps. A C file is loaded by Python through a shared library, not imported, so for C
    changes the search also starts from the Python files that name one of the changed file's exported (vz_*)
    functions - the ctypes bindings."""
    reach = _reverse_closure(m, changed, depth)
    c_changed = [f for f in changed if f.endswith((".c", ".h"))]
    if c_changed:
        exported = {r[0] for f in c_changed for r in m.q("SELECT name FROM symbols WHERE path=?", f)
                    if r[0].startswith("vz_")}
        pat = re.compile(r"\b(" + "|".join(map(re.escape, sorted(exported))) + r")\b") if exported else None
        binding = set()
        for (path,) in m.q("SELECT path FROM files WHERE lang='python'"):
            try:
                if pat and pat.search(open(os.path.join(m.root, path), errors="replace").read()):
                    binding.add(path)
            except OSError:
                pass
        reach |= _reverse_closure(m, binding, depth)
    return sorted(f for f in reach if re.search(test_glob, f))


def parse_results(out):
    """pytest / unittest summary -> counts + failing test ids."""
    r = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "failing": []}
    m = re.findall(r"(\d+) (passed|failed|error|errors|skipped)", out.split("\n")[-1] if out else "")
    for line in out.splitlines()[::-1]:
        if re.search(r"=+ .*(passed|failed|error).* in [\d.]+s", line) or re.match(r"\d+ (passed|failed)", line):
            m = re.findall(r"(\d+) (passed|failed|errors?|skipped)", line)
            break
    for n, k in m:
        r["errors" if k.startswith("error") else k] += int(n)
    r["failing"] = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M)))
    return r


def run_tests(cwd, tests, timeout=3600, env=None):
    if not tests:
        return {"cmd": None, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "failing": [], "seconds": 0.0,
                "returncode": 0}
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", *tests]
    t0 = time.time()
    env = dict(env or os.environ, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    out = p.stdout + p.stderr
    res = parse_results(out)
    res.update(cmd=" ".join(cmd), seconds=time.time() - t0, returncode=p.returncode, tail=out[-3000:])
    return res


def debug_failures(m, output, root):
    """Traceback frames inside the project -> (file, line, enclosing symbol)."""
    out = []
    for f, ln in re.findall(r'File "([^"]+)", line (\d+)', output) + re.findall(r"^([\w./-]+\.py):(\d+): ", output, re.M):
        rel = os.path.relpath(os.path.realpath(f), root) if os.path.isabs(f) else f
        rel = re.sub(r"^.*?/(tests?|tools|src)/", r"\1/", rel) if rel.startswith("..") else rel
        sym = m.q("SELECT name, kind, line FROM symbols WHERE path=? AND line<=? ORDER BY line DESC LIMIT 1", rel, int(ln))
        out.append({"file": rel, "line": int(ln), "symbol": sym[0][0] if sym else None})
    uniq = []
    for x in out:
        if x not in uniq:
            uniq.append(x)
    return uniq[-10:]


def suspects(m, root, edits, failing):
    """Functions the change touched (enclosing symbol of each replaced span, from project memory of the original
    tree) that the failing tests reach through the call graph (up to 4 calls deep)."""
    touched = set()
    for e in edits:
        if e.get("old") is None:
            continue
        src = open(os.path.join(root, e["path"]), errors="replace").read()
        i = src.find(e["old"])
        if i < 0:
            continue
        first = src.count("\n", 0, i) + 1
        last = first + e["old"].count("\n")
        for ln in range(first, last + 1):
            r = m.q("SELECT name FROM symbols WHERE path=? AND line<=? AND kind IN ('function','method') "
                    "ORDER BY line DESC LIMIT 1", e["path"], ln)
            if r:
                touched.add(r[0][0].split(".")[-1])
    out = []
    for t in failing:
        fn = t.split("::")[-1].split("[")[0]
        reach, frontier = set(), {fn}
        for _ in range(4):
            nxt = set()
            for f in frontier:
                nxt |= set(m.callees(f))
            frontier = nxt - reach
            reach |= nxt
        for s in sorted(touched & {x.split(".")[-1] for x in reach}):
            out.append({"test": t, "changed_function": s})
    return out


# ------------------------------------------------------------------ task engine

class TaskEngine:
    def __init__(self, store):
        self.store = store

    def plan(self, pid, goal, edits, build=None, tests=None):
        m = self.store.memory(pid)
        try:
            m.index()
            changed = sorted({e["path"] for e in edits})
            affected = sorted({r for f in changed for r in m.rdeps(f)})
            sel = tests if tests is not None else select_tests(m, changed)
            sel += [e["path"] for e in edits if e.get("old") is None and re.search(r"test_[^/]*\.py$", e["path"])
                    and e["path"] not in sel]
        finally:
            m.close()
        root = self.store.get(pid)["root"]
        if build is None:
            build = ["make", "-s", "build/libvoidzero.so"] if any(f.endswith((".c", ".h")) for f in changed) and \
                os.path.exists(os.path.join(root, "Makefile")) else None
        return {"goal": goal, "changed": changed, "reverse_deps": affected, "tests": sel, "build": build,
                "steps": ["create isolated worktree at HEAD", "baseline: build + run selected tests",
                          "apply edits (exact, unique matches)", "build", "run selected tests",
                          "verdict: KEEP if no new failures and new tests pass, else ROLLBACK", "save patch"]}

    def run(self, pid, goal, edits, build=None, tests=None, timeout=3600, env=None):
        p = self.store.get(pid)
        root = p["root"]
        tid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        tdir = os.path.join(p["dir"], "tasks", tid)
        os.makedirs(tdir)
        plan = self.plan(pid, goal, edits, build, tests)
        rec = {"id": tid, "goal": goal, "plan": plan, "started": time.time(), "status": "RUNNING"}
        p["tasks"].append({"id": tid, "goal": goal, "status": "RUNNING"})
        self.store._save()
        top = git(root, "rev-parse", "--show-toplevel")
        sub = os.path.relpath(root, top)
        wt = os.path.join(tdir, "worktree")
        git(top, "worktree", "add", "--detach", wt, "HEAD")
        wroot = os.path.join(wt, sub) if sub != "." else wt
        try:
            new_tests = [e["path"] for e in edits if e.get("old") is None]
            base_tests = [t for t in plan["tests"] if t not in new_tests]
            rec["baseline_build"] = self._build(wroot, plan["build"])
            rec["baseline"] = run_tests(wroot, base_tests, timeout, env)
            rec["edits"] = self._apply(wroot, edits)
            rec["build_result"] = self._build(wroot, plan["build"])
            rec["after"] = run_tests(wroot, plan["tests"], timeout, env)
            base_fail = set(rec["baseline"]["failing"])
            new_fail = [t for t in rec["after"]["failing"] if t not in base_fail]
            ok = (rec["build_result"]["ok"] and not new_fail and rec["after"]["errors"] == 0 and
                  rec["after"]["passed"] > 0 and rec["after"]["returncode"] in (0, 5) or
                  (rec["build_result"]["ok"] and not new_fail and set(rec["after"]["failing"]) <= base_fail and
                   rec["after"]["passed"] > 0))
            rec["new_failures"] = new_fail
            if not ok:
                m = self.store.memory(pid)
                try:
                    rec["debug"] = debug_failures(m, rec["after"].get("tail", "") + rec["build_result"].get("out", ""),
                                                  wroot)
                    rec["suspects"] = suspects(m, root, edits, rec["after"]["failing"])
                finally:
                    m.close()
            created = [os.path.join(wroot, e["path"]) for e in edits if e.get("old") is None]
            if created:                                       # only files the edits created (never build / cache output)
                subprocess.run(["git", "-C", wt, "add", "-N", "--", *created], capture_output=True)
            patch = subprocess.run(["git", "-C", wt, "diff", "HEAD", "--", sub if sub != "." else "."],
                                   capture_output=True, text=True).stdout
            open(os.path.join(tdir, "change.patch"), "w").write(patch)
            rec["patch"] = os.path.join(tdir, "change.patch")
            rec["status"] = "KEEP" if ok else "ROLLBACK"
        except Exception as e:                                        # noqa: BLE001  (recorded, never hidden)
            rec["status"] = "ERROR"
            rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            rec["finished"] = time.time()
            subprocess.run(["git", "-C", top, "worktree", "remove", "--force", wt], capture_output=True)
            json.dump(rec, open(os.path.join(tdir, "task.json"), "w"), indent=1, default=str)
            for t in p["tasks"]:
                if t["id"] == tid:
                    t["status"] = rec["status"]
            self.store._save()
            m = self.store.memory(pid)
            try:
                m.add_fact(f"task:{tid}", f"{goal} -> {rec['status']}", "verified",
                           os.path.relpath(os.path.join(tdir, "task.json"), self.store.home))
            finally:
                m.close()
        return rec

    @staticmethod
    def _apply(wroot, edits):
        done = []
        for e in edits:
            path = os.path.join(wroot, e["path"])
            if not os.path.realpath(path).startswith(os.path.realpath(wroot) + os.sep):
                raise ValueError(f"edit outside the project: {e['path']}")
            if e.get("old") is None:
                if os.path.exists(path):
                    raise FileExistsError(e["path"])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").write(e["new"])
                done.append({"path": e["path"], "created": True})
                continue
            src = open(path).read()
            n = src.count(e["old"])
            if n != 1:
                raise ValueError(f"{e['path']}: expected exactly one match, found {n}")
            open(path, "w").write(src.replace(e["old"], e["new"]))
            done.append({"path": e["path"], "replaced": True})
        return done

    @staticmethod
    def _build(wroot, build):
        if not build:
            return {"ok": True, "cmd": None}
        t0 = time.time()
        p = subprocess.run(build, cwd=wroot, capture_output=True, text=True, timeout=1800)
        return {"ok": p.returncode == 0, "cmd": " ".join(build), "seconds": time.time() - t0,
                "out": (p.stdout + p.stderr)[-2000:]}

    def apply_patch(self, pid, tid):
        """Apply a KEEP task's patch to the user's working tree (explicit call only)."""
        p = self.store.get(pid)
        rec = json.load(open(os.path.join(p["dir"], "tasks", tid, "task.json")))
        if rec["status"] != "KEEP":
            raise RuntimeError(f"task {tid} is {rec['status']}: not applied")
        top = git(p["root"], "rev-parse", "--show-toplevel")
        subprocess.run(["git", "-C", top, "apply", "--check", rec["patch"]], check=True, capture_output=True)
        subprocess.run(["git", "-C", top, "apply", rec["patch"]], check=True, capture_output=True)
        return rec["patch"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="VOID project intelligence")
    ap.add_argument("--home", default=os.environ.get("VZ_HOME") or os.path.expanduser("~/.void-zero"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("import"); s.add_argument("root")
    s = sub.add_parser("analyze"); s.add_argument("id")
    s = sub.add_parser("resume"); s.add_argument("id")
    s = sub.add_parser("task"); s.add_argument("id"); s.add_argument("spec", help="JSON file: {goal, edits, tests?}")
    a = ap.parse_args()
    st = ProjectStore(a.home)
    if a.cmd == "import":
        print(st.import_project(a.root))
    elif a.cmd == "analyze":
        print(json.dumps(st.analyze(a.id), indent=1, default=str))
    elif a.cmd == "resume":
        print(json.dumps(st.resume(a.id), indent=1, default=str))
    elif a.cmd == "task":
        spec = json.load(open(a.spec))
        r = TaskEngine(st).run(a.id, spec["goal"], spec["edits"], tests=spec.get("tests"))
        print(json.dumps({k: r.get(k) for k in ("id", "status", "new_failures", "patch", "error")}, indent=1))
