#!/usr/bin/env python3
"""VOID AI — Project Analyzer + Project Memory, v0 (Phase 3 of docs/VOID_AI_MASTER_ARCHITECTURE.md).

Scans a repository, classifies every file, extracts definitions, file dependencies and a call graph, and keeps the
result in a persistent SQLite memory that is updated INCREMENTALLY: a file is parsed again only when its content hash
changed; removed files are dropped from the index (the index only, never the file).  A small fact store keeps
project knowledge with an explicit status, so verified facts are never mixed with assumptions.

What it understands (exact where marked, heuristic otherwise — no model is involved, this is static analysis):
  python      ast: imports (exact), functions / classes (exact), calls by name (heuristic: not type-resolved)
  c / h       #include "..." (exact), function definitions and calls by name (heuristic: regex + brace depth)
  sv / v      module definitions (exact), module instantiations (resolved against the indexed modules)
  js / ts     import ... from / require() (exact for relative paths)
  markdown    relative links (exact)
  other       classified by extension, hashed, not parsed

    python3 tools/vz_ai.py index  <repo> [--db PATH]          # full first time, incremental afterwards
    python3 tools/vz_ai.py query  <repo> deps|rdeps|defs|callers|callees|search|stats [ARG]
    python3 tools/vz_ai.py fact   <repo> add verified|assumption KEY TEXT [--source S] | list [KEY]
Default memory: <repo>/.void/memory.db
"""
import argparse
import ast
import bisect
import hashlib
import json
import os
import posixpath
import re
import sqlite3
import subprocess
import sys
import time

LANG = {".py": "python", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp", ".sv": "sv", ".v": "sv",
        ".svh": "sv", ".js": "js", ".mjs": "js", ".cjs": "js", ".jsx": "js", ".ts": "ts", ".tsx": "ts",
        ".md": "markdown", ".json": "json", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml", ".sh": "shell",
        ".ys": "yosys", ".tcl": "tcl", ".xdc": "constraints", ".sdc": "constraints", ".void": "void-lang",
        ".html": "html", ".css": "css", ".sql": "sql", ".go": "go", ".rs": "rust", ".java": "java", ".php": "php",
        ".rb": "ruby", ".txt": "text", ".csv": "data", ".log": "log"}
KIND = {"python": "code", "c": "code", "cpp": "code", "sv": "hdl", "js": "code", "ts": "code", "go": "code",
        "rust": "code", "java": "code", "php": "code", "ruby": "code", "shell": "script", "yosys": "script",
        "tcl": "script", "void-lang": "code", "markdown": "doc", "text": "doc", "json": "data", "data": "data",
        "log": "data", "yaml": "config", "toml": "config", "constraints": "config", "sql": "schema",
        "html": "web", "css": "web"}
SPECIAL = {"Makefile": "make", "Dockerfile": "docker", "package.json": "json", "requirements.txt": "text"}
MAX_PARSE = 2 << 20          # files above 2 MiB are hashed and classified, not parsed
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".void", ".venv", "venv", "build", "dist"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, lang TEXT, kind TEXT, size INT, lines INT, sha1 TEXT,
                                 parsed INT, indexed_at REAL);
CREATE TABLE IF NOT EXISTS symbols(path TEXT, name TEXT, kind TEXT, line INT);
CREATE TABLE IF NOT EXISTS refs(path TEXT, kind TEXT, raw TEXT, line INT, target TEXT);
CREATE TABLE IF NOT EXISTS calls(path TEXT, caller TEXT, callee TEXT, line INT);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, key TEXT, text TEXT,
                                 status TEXT CHECK(status IN ('verified','assumption')), source TEXT, created REAL);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS i_sym ON symbols(name); CREATE INDEX IF NOT EXISTS i_sym_p ON symbols(path);
CREATE INDEX IF NOT EXISTS i_ref ON refs(path); CREATE INDEX IF NOT EXISTS i_ref_t ON refs(target);
CREATE INDEX IF NOT EXISTS i_call ON calls(callee); CREATE INDEX IF NOT EXISTS i_call_p ON calls(path);
"""


# ------------------------------------------------------------------ scanning

def list_files(root):
    """Repository files: `git ls-files` (tracked + untracked, not ignored) inside a git work tree, else a walk."""
    try:
        out = subprocess.run(["git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z", "."],
                             capture_output=True, check=True).stdout
        paths = [p for p in out.decode("utf-8", "replace").split("\0") if p]
        return sorted(p for p in paths if os.path.isfile(os.path.join(root, p)))
    except (OSError, subprocess.CalledProcessError):
        res = []
        for d, dirs, fs in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            res += [os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for f in fs]
        return sorted(res)


def classify(path):
    base = posixpath.basename(path)
    lang = SPECIAL.get(base) or LANG.get(posixpath.splitext(base)[1].lower(), "other")
    return lang, KIND.get(lang, "other")


# ------------------------------------------------------------------ extraction (one file -> symbols, refs, calls)

def _strip_c(src):
    """Blank comments and string/char literals, keeping newlines so line numbers stay right."""
    def keep_nl(m):
        return re.sub(r"[^\n]", " ", m.group(0))
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', keep_nl, src, flags=re.S)


def _py(src):
    t = ast.parse(src)
    syms, refs, calls = [], [], []
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            refs += [("import", a.name, n.lineno) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mod = "." * n.level + (n.module or "")
            refs.append(("import", mod, n.lineno))
            if not n.module:                         # from . import x
                refs += [("import", "." * n.level + a.name, n.lineno) for a in n.names]
    def visit(node, owner):
        for c in ast.iter_child_nodes(node):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(c, ast.ClassDef) else ("method" if owner and owner[1] == "class" else "function")
                name = f"{owner[0]}.{c.name}" if owner and owner[1] == "class" else c.name
                syms.append((name, kind, c.lineno))
                visit(c, (name, "class" if kind == "class" else "function"))
            else:
                if isinstance(c, ast.Call):
                    f = c.func
                    callee = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                    if callee:
                        calls.append((owner[0] if owner else "<module>", callee, c.lineno))
                visit(c, owner)
    visit(t, None)
    return syms, refs, calls


C_KW = {"if", "for", "while", "switch", "return", "sizeof", "do", "else", "case", "defined", "typedef", "struct",
        "union", "enum", "static_assert", "_Static_assert", "__attribute__", "alignof", "_Alignof", "__typeof__"}


def _lines(s):
    nl = [i for i, ch in enumerate(s) if ch == "\n"]
    return lambda p: bisect.bisect_left(nl, p) + 1


def _c(src):
    s = _strip_c(src)
    line_at = _lines(s)
    syms, refs, calls = [], [], []
    for m in re.finditer(r'^[ \t]*#[ \t]*include[ \t]*([<"])([^">\n]+)[">]', src, re.M):
        refs.append(("include" if m.group(1) == '"' else "sysinclude", m.group(2), line_at(m.start())))
    for m in re.finditer(r'^[ \t]*#[ \t]*define[ \t]+(\w+)', s, re.M):
        syms.append((m.group(1), "macro", line_at(m.start())))
    # blank preprocessor lines (with continuations) so macro bodies cannot unbalance the braces
    s = re.sub(r'^[ \t]*#(?:[^\n]*\\\n)*[^\n]*', lambda m: re.sub(r"[^\n]", " ", m.group(0)), s, flags=re.M)
    depth, cur, stmt = 0, None, 0
    for m in re.finditer(r'[{};]|\b([A-Za-z_]\w*)\s*\(', s):
        g = m.group(0)
        if g == "{":
            if depth == 0:
                head = s[stmt:m.start()]
                fm = re.search(r'\b([A-Za-z_]\w*)\s*\((?:[^()]|\([^()]*\))*\)\s*$', head)
                if fm and fm.group(1) not in C_KW and "=" not in head[:fm.start()]:
                    cur = fm.group(1)
                    syms.append((cur, "function", line_at(stmt + fm.start(1))))
            depth += 1
        elif g == "}":
            depth = max(0, depth - 1)
            if depth == 0:
                cur, stmt = None, m.end()
        elif g == ";":
            if depth == 0:
                stmt = m.end()
        elif depth and cur and m.group(1) not in C_KW:
            calls.append((cur, m.group(1), line_at(m.start())))
    return syms, refs, calls


def _sv(src):
    s = _strip_c(src)
    syms, refs = [], []
    for m in re.finditer(r'^\s*(module|interface|package)\s+(?:automatic\s+)?(\w+)', s, re.M):
        syms.append((m.group(2), m.group(1), s.count("\n", 0, m.start()) + 1))
    inst = re.compile(r'\b([A-Za-z_]\w*)\s*(?:#\s*\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))?\s+([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)?\(')
    for m in inst.finditer(s):
        refs.append(("instance", m.group(1), s.count("\n", 0, m.start()) + 1))
    for m in re.finditer(r'^\s*`include\s+"([^"]+)"', src, re.M):
        refs.append(("include", m.group(1), src.count("\n", 0, m.start()) + 1))
    return syms, refs, []


def _js(src):
    refs = []
    for m in re.finditer(r'''(?:\bimport\s+(?:[^'"]*?\sfrom\s+)?|\brequire\s*\(\s*|\bimport\s*\(\s*)['"]([^'"]+)['"]''', src):
        refs.append(("import", m.group(1), src.count("\n", 0, m.start()) + 1))
    syms = [(m.group(1) or m.group(2), "function", src.count("\n", 0, m.start()) + 1)
            for m in re.finditer(r'\bfunction\s+(\w+)|\b(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>', src)]
    syms += [(m.group(1), "class", src.count("\n", 0, m.start()) + 1) for m in re.finditer(r'\bclass\s+(\w+)', src)]
    return syms, refs, []


def _md(src):
    refs = []
    for m in re.finditer(r'\]\(([^)\s#]+)(?:#[^)]*)?\)', src):
        t = m.group(1)
        if not re.match(r'[a-z]+:', t):
            refs.append(("link", t, src.count("\n", 0, m.start()) + 1))
    return [], refs, []


PARSERS = {"python": _py, "c": _c, "cpp": _c, "sv": _sv, "js": _js, "ts": _js, "markdown": _md}


def extract(lang, text):
    p = PARSERS.get(lang)
    if not p:
        return [], [], [], None
    try:
        a, b, c = p(text)
        return a, b, c, None
    except (SyntaxError, ValueError, RecursionError) as e:          # recorded, never hidden
        return [], [], [], f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ memory

class Memory:
    def __init__(self, root, db=None):
        self.root = os.path.abspath(root)
        self.db = db or os.path.join(self.root, ".void", "memory.db")
        os.makedirs(os.path.dirname(self.db), exist_ok=True)
        self.c = sqlite3.connect(self.db)
        self.c.executescript(SCHEMA)

    def close(self):
        self.c.close()

    # -- indexing
    def index(self):
        t0 = time.perf_counter()
        files = list_files(self.root)
        known = dict(self.c.execute("SELECT path, sha1 FROM files"))
        st = {"files": len(files), "processed": 0, "unchanged": 0, "removed": 0, "errors": []}
        cur = self.c.cursor()
        for p in files:
            fp = os.path.join(self.root, p)
            try:
                data = open(fp, "rb").read()
            except OSError as e:
                st["errors"].append(f"{p}: {e}")
                continue
            h = hashlib.sha1(data).hexdigest()
            if known.get(p) == h:
                st["unchanged"] += 1
                continue
            self._drop(cur, p)
            lang, kind = classify(p)
            binary = b"\0" in data[:8192]
            parsed, syms, refs, calls = 0, [], [], []
            if not binary and len(data) <= MAX_PARSE and lang in PARSERS:
                syms, refs, calls, err = extract(lang, data.decode("utf-8", "replace"))
                if err:
                    st["errors"].append(f"{p}: {err}")
                else:
                    parsed = 1
            if binary:
                kind = "binary"
            cur.execute("INSERT INTO files VALUES(?,?,?,?,?,?,?,?)",
                        (p, lang, kind, len(data), 0 if binary else data.count(b"\n"), h, parsed, time.time()))
            cur.executemany("INSERT INTO symbols VALUES(?,?,?,?)", [(p, *x) for x in syms])
            cur.executemany("INSERT INTO refs VALUES(?,?,?,?,NULL)", [(p, *x) for x in refs])
            cur.executemany("INSERT INTO calls VALUES(?,?,?,?)", [(p, *x) for x in calls])
            st["processed"] += 1
        gone = set(known) - set(files)
        for p in gone:
            self._drop(cur, p)
        st["removed"] = len(gone)
        if st["processed"] or gone:
            self._resolve(cur)
        cur.execute("INSERT OR REPLACE INTO meta VALUES('last_index', ?)", (json.dumps({"time": time.time()}),))
        self.c.commit()
        st["seconds"] = round(time.perf_counter() - t0, 3)
        return st

    @staticmethod
    def _drop(cur, p):
        for t in ("files", "symbols", "refs", "calls"):
            cur.execute(f"DELETE FROM {t} WHERE path=?", (p,))

    def _resolve(self, cur):
        """Map every raw reference to a file of this repository (NULL when it points outside, e.g. stdlib)."""
        paths = [r[0] for r in cur.execute("SELECT path FROM files")]
        pset = set(paths)
        by_base = {}
        for p in paths:
            by_base.setdefault(posixpath.basename(p), []).append(p)
        modules = {}
        for name, p in cur.execute("SELECT name, path FROM symbols WHERE kind IN ('module','interface','package')"):
            modules.setdefault(name, p)
        py_dirs = sorted({posixpath.dirname(p) for p in paths if p.endswith(".py")})

        def nearest(cands, src):
            d = posixpath.dirname(src)
            return min(cands, key=lambda c: (posixpath.dirname(c) != d, len(posixpath.commonprefix([c, src])) * -1, c))

        def res_py(raw, src):
            lvl = len(raw) - len(raw.lstrip("."))
            mod = raw.lstrip(".").replace(".", "/")
            if lvl:
                base = posixpath.dirname(src)
                for _ in range(lvl - 1):
                    base = posixpath.dirname(base)
                roots = [base]
            else:
                roots = [posixpath.dirname(src)] + [""] + py_dirs
            for r in roots:
                for c in (posixpath.join(r, mod + ".py"), posixpath.join(r, mod, "__init__.py")):
                    c = posixpath.normpath(c)
                    if c in pset:
                        return c
            return None

        def res_rel(raw, src, exts=("",)):
            for e in exts:
                c = posixpath.normpath(posixpath.join(posixpath.dirname(src), raw + e))
                if c in pset:
                    return c
            return None

        upd = []
        for rowid, src, kind, raw in cur.execute("SELECT rowid, path, kind, raw FROM refs").fetchall():
            t = None
            if kind == "import" and src.endswith(".py"):
                t = res_py(raw, src)
            elif kind == "import":
                if raw.startswith("."):
                    t = res_rel(raw, src, ("", ".js", ".ts", ".tsx", ".jsx", "/index.js", "/index.ts"))
            elif kind == "include":
                t = res_rel(raw, src) or (nearest(by_base[posixpath.basename(raw)], src)
                                          if posixpath.basename(raw) in by_base else None)
            elif kind == "instance":
                t = modules.get(raw)
                if t == src and raw not in {n for (n,) in cur.execute(
                        "SELECT name FROM symbols WHERE path=? AND kind='module'", (src,))}:
                    t = None
            elif kind == "link":
                t = res_rel(raw, src)
            upd.append((t, rowid))
        cur.executemany("UPDATE refs SET target=? WHERE rowid=?", upd)
        # instance candidates that are not modules of this repo are noise from the regex: drop them
        cur.execute("DELETE FROM refs WHERE kind='instance' AND target IS NULL")

    # -- queries
    def q(self, sql, *a):
        return self.c.execute(sql, a).fetchall()

    def deps(self, path):
        return sorted({r[0] for r in self.q("SELECT target FROM refs WHERE path=? AND target IS NOT NULL AND target<>?", path, path)})

    def rdeps(self, path):
        return sorted({r[0] for r in self.q("SELECT path FROM refs WHERE target=? AND path<>?", path, path)})

    def defs(self, name):
        return self.q("SELECT path, kind, line FROM symbols WHERE name=? OR name LIKE ? ORDER BY path, line", name, "%." + name)

    def callers(self, name):
        return self.q("SELECT path, caller, line FROM calls WHERE callee=? ORDER BY path, line", name)

    def callees(self, name):
        return sorted({r[0] for r in self.q("SELECT callee FROM calls WHERE caller=?", name)})

    def search(self, text):
        like = f"%{text}%"
        return {"files": [r[0] for r in self.q("SELECT path FROM files WHERE path LIKE ? ORDER BY path", like)],
                "symbols": self.q("SELECT name, kind, path, line FROM symbols WHERE name LIKE ? ORDER BY name LIMIT 200", like)}

    def stats(self):
        return {"files": self.q("SELECT COUNT(*) FROM files")[0][0],
                "parsed": self.q("SELECT COUNT(*) FROM files WHERE parsed=1")[0][0],
                "by_lang": dict(self.q("SELECT lang, COUNT(*) FROM files GROUP BY lang ORDER BY 2 DESC")),
                "by_kind": dict(self.q("SELECT kind, COUNT(*) FROM files GROUP BY kind ORDER BY 2 DESC")),
                "symbols": self.q("SELECT COUNT(*) FROM symbols")[0][0],
                "file_edges": self.q("SELECT COUNT(DISTINCT path || '>' || target) FROM refs WHERE target IS NOT NULL")[0][0],
                "external_refs": self.q("SELECT COUNT(*) FROM refs WHERE target IS NULL")[0][0],
                "calls": self.q("SELECT COUNT(*) FROM calls")[0][0],
                "facts": dict(self.q("SELECT status, COUNT(*) FROM facts GROUP BY status"))}

    # -- facts (knowledge with an explicit status)
    def add_fact(self, key, text, status, source=""):
        if status not in ("verified", "assumption"):
            raise ValueError("status must be 'verified' or 'assumption'")
        if status == "verified" and not source:
            raise ValueError("a verified fact needs its source (test, file:line, result file)")
        self.c.execute("INSERT INTO facts(key, text, status, source, created) VALUES(?,?,?,?,?)",
                       (key, text, status, source, time.time()))
        self.c.commit()

    def facts(self, key=None):
        if key:
            return self.q("SELECT key, text, status, source FROM facts WHERE key=? ORDER BY id", key)
        return self.q("SELECT key, text, status, source FROM facts ORDER BY id")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["index", "query", "fact"])
    ap.add_argument("repo")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--db")
    ap.add_argument("--source", default="")
    a = ap.parse_args(argv)
    m = Memory(a.repo, a.db)
    try:
        if a.cmd == "index":
            out = m.index()
        elif a.cmd == "query":
            what, arg = (a.args + [None, None])[:2]
            fn = {"deps": m.deps, "rdeps": m.rdeps, "defs": m.defs, "callers": m.callers, "callees": m.callees,
                  "search": m.search}.get(what)
            out = m.stats() if what == "stats" else fn(arg) if fn and arg else sys.exit("query deps|rdeps|defs|callers|callees|search ARG | stats")
        else:
            if a.args[:1] == ["add"] and len(a.args) >= 4:
                m.add_fact(a.args[2], " ".join(a.args[3:]), a.args[1], a.source)
                out = {"added": a.args[2]}
            else:
                out = m.facts(a.args[1] if len(a.args) > 1 else None)
        print(json.dumps(out, indent=1, default=str))
    finally:
        m.close()


if __name__ == "__main__":
    main()
