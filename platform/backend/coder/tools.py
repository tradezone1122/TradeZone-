"""The coding agent's tools. Every path is resolved inside the project root; edits require the
file to have been read first and to be unchanged since; command output and file reads are capped."""
from __future__ import annotations

import difflib
import fnmatch
import html
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlparse

import requests

from .projects import IGNORED_DIRS, PathError, relpath, resolve

MAX_TOOL_OUTPUT = 30_000
MAX_READ_BYTES = 4 << 20
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|SESSION)", re.I)

READ, WRITE, EXEC, NET, META = "read", "write", "exec", "net", "meta"
MCP, MCPT = "mcp", "mcp_trusted"   # tools from MCP servers (untrusted / trusted in config)


class ToolFailure(Exception):
    """A tool ran but could not do what was asked; the message goes back to the model."""


@dataclass
class ToolResult:
    ok: bool
    output: str
    extra: dict = field(default_factory=dict)


def clip(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n\n… [{len(text) - limit} characters omitted] …\n\n{text[-tail:]}"


def _is_binary(sample: bytes) -> bool:
    return b"\x00" in sample[:8192]


def _diff(path: str, before: str, after: str, limit: int = 400) -> str:
    lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                      f"a/{path}", f"b/{path}", n=3, lineterm=""))
    if len(lines) > limit:
        lines = lines[:limit] + [f"… ({len(lines) - limit} more diff lines)"]
    return "\n".join(lines)


def check_syntax(p: Path, text: str) -> dict | None:
    """Fast, side-effect-free syntax check for common file types. None when there is no checker."""
    suffix = p.suffix.lower()
    try:
        if suffix in (".py", ".pyw"):
            compile(text, str(p.name), "exec", dont_inherit=True)
        elif suffix == ".json":
            json.loads(text)
        elif suffix == ".toml":
            import tomllib
            tomllib.loads(text)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError:
                return None
            list(yaml.safe_load_all(text))
        elif suffix in (".js", ".mjs", ".cjs"):
            node = shutil.which("node")
            if not node:
                return None
            r = subprocess.run([node, "--check", str(p)], capture_output=True, text=True, timeout=15)
            if r.returncode != 0:
                lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
                return {"ok": False, "msg": "\n".join(lines[:6])[:800]}
        else:
            return None
    except SyntaxError as e:
        return {"ok": False, "msg": f"SyntaxError line {e.lineno}: {e.msg}"}
    except ValueError as e:  # json / toml decode errors
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"}
    except Exception as e:  # yaml and anything unexpected
        return {"ok": False, "msg": f"{type(e).__name__}: {str(e)[:500]}"}
    return {"ok": True, "msg": "syntax OK"}


def _public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript|svg|head)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>", "\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
    return re.sub(r"\n\s*\n+", "\n\n", raw).strip()


class Toolbox:
    def __init__(self, root: Path, cfg: dict | None = None, on_todos: Callable[[list], None] | None = None,
                 secret_env_names: list[str] | None = None, memory_pid: str | None = None, bg_key: str | None = None):
        self.root = root.resolve()
        self.cfg = cfg or {}
        self.on_todos = on_todos or (lambda todos: None)
        self.secret_env_names = set(secret_env_names or [])
        self.read_state: dict[str, int] = {}
        self.todos: list[dict] = []
        self._tools = {
            "list_files": (READ, self.list_files, "List files and folders in the project (dependency and cache folders are skipped). Start here to learn the project layout.",
                           {"path": {"type": "string", "description": "Folder relative to the project root (default \".\")"},
                            "depth": {"type": "integer", "description": "How many folder levels to show (1-6, default 2)"}}, []),
            "read_file": (READ, self.read_file, "Read a text file with line numbers. Read a file before editing it. For large files read a window with offset/limit.",
                          {"path": {"type": "string"},
                           "offset": {"type": "integer", "description": "1-based first line (default 1)"},
                           "limit": {"type": "integer", "description": "Number of lines (default 2000)"}}, ["path"]),
            "glob": (READ, self.glob, "Find files by glob pattern, e.g. \"**/*.py\" or \"src/**/test_*.ts\". Newest first.",
                     {"pattern": {"type": "string"}, "path": {"type": "string", "description": "Folder to search in (default \".\")"}}, ["pattern"]),
            "grep": (READ, self.grep, "Search file contents with a regular expression. Returns path:line: text. Use it to find definitions, usages and strings.",
                     {"pattern": {"type": "string", "description": "Regular expression"},
                      "path": {"type": "string", "description": "File or folder (default \".\")"},
                      "glob": {"type": "string", "description": "Only files matching this glob, e.g. \"*.py\""},
                      "ignore_case": {"type": "boolean"},
                      "context": {"type": "integer", "description": "Lines of context around each match (0-5)"},
                      "max_results": {"type": "integer", "description": "Default 200"}}, ["pattern"]),
            "edit_file": (WRITE, self.edit_file, "Replace an exact piece of text in a file. old_string must match exactly once (including indentation) unless replace_all is true. The file must have been read first.",
                          {"path": {"type": "string"}, "old_string": {"type": "string"},
                           "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}, ["path", "old_string", "new_string"]),
            "write_file": (WRITE, self.write_file, "Create a new file, or overwrite a file you have already read. Prefer edit_file for changes to existing files.",
                           {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
            "run_command": (EXEC, self.run_command, "Run a shell command (bash) in the project root: tests, builds, linters, git status/diff, package managers. Non-interactive only; output is capped.",
                            {"command": {"type": "string"},
                             "timeout": {"type": "integer", "description": "Seconds (default 120)"}}, ["command"]),
            "web_fetch": (NET, self.web_fetch, "Download a public web page (http/https) and return its text. Use for documentation lookups.",
                          {"url": {"type": "string"}, "max_chars": {"type": "integer", "description": "Default 20000"}}, ["url"]),
            "todo_write": (META, self.todo_write, "Create or update your task plan. Send the WHOLE list every time. Use for any task with 3+ steps; keep exactly one item in_progress and mark items completed as soon as they are done.",
                           {"todos": {"type": "array", "items": {"type": "object", "properties": {
                               "content": {"type": "string"},
                               "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}},
                               "required": ["content", "status"]}}}, ["todos"]),
        }
        self._tools["multi_edit"] = (WRITE, self.multi_edit,
            "Apply several exact replacements to ONE file in a single step, all or nothing (if any edit fails, nothing changes). "
            "Edits apply in order, each to the result of the previous one. Prefer it to several edit_file calls on the same file.",
            {"path": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object", "properties": {
                "old_string": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}},
                "required": ["old_string", "new_string"]}}}, ["path", "edits"])
        self.bg_key = bg_key
        if bg_key:
            self._tools["bg_start"] = (EXEC, self.bg_start,
                "Start a long-running command in the background (dev server, watcher, slow build) and return its id at once. "
                "Read its output later with bg_output; stop it with bg_stop. At most 4 at a time.",
                {"command": {"type": "string"}}, ["command"])
            self._tools["bg_output"] = (READ, self.bg_output, "Show the latest output of a background command and whether it is still running.",
                {"id": {"type": "string"}, "tail": {"type": "integer", "description": "Lines from the end (default 80)"}}, ["id"])
            self._tools["bg_stop"] = (META, self.bg_stop, "Stop a background command.", {"id": {"type": "string"}}, ["id"])
        self.memory_pid = memory_pid
        if memory_pid:
            self._tools["memory_save"] = (META, self.memory_save,
                "Save one durable, non-obvious lesson about THIS project for future sessions: a command that builds/tests it, a convention, "
                "an architecture decision, a user preference, or a pitfall you hit. One fact per call, self-contained. Never save secrets, "
                "task progress, or things obvious from reading the code. Near-duplicates update the existing memory.",
                {"text": {"type": "string"}, "kind": {"type": "string", "enum": ["fact", "decision", "preference", "command", "gotcha"]}},
                ["text", "kind"])
            self._tools["memory_search"] = (READ, self.memory_search,
                "Search the project's long-term memory from earlier sessions (relevant memories are already shown in your instructions; "
                "use this for anything else).",
                {"query": {"type": "string"}}, ["query"])

    # ── registry ──────────────────────────────────────────────────────────────
    def names(self) -> list[str]:
        return list(self._tools)

    def kind(self, name: str) -> str | None:
        t = self._tools.get(name)
        return t[0] if t else None

    def specs(self) -> list[dict]:
        out = []
        for name, spec in self._tools.items():
            _, _, desc, props, req = spec[:5]
            params = spec[5] if len(spec) > 5 and spec[5] else {"type": "object", "properties": props, "required": req}
            out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": params}})
        return out

    def register(self, name: str, kind: str, fn, description: str, schema: dict) -> None:
        """Add an external tool (MCP, search). `fn(**arguments)` returns a ToolResult or raises ToolFailure."""
        schema = schema if isinstance(schema, dict) and schema.get("type") == "object" else {"type": "object", "properties": {}}
        self._tools[name] = (kind, fn, description[:1500], schema.get("properties", {}), schema.get("required", []), schema)

    def run(self, name: str, args: dict) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"Unknown tool {name!r}. Available: {', '.join(self._tools)}")
        if not isinstance(args, dict):
            return ToolResult(False, "Arguments must be a JSON object.")
        try:
            res = tool[1](**args)
        except TypeError as e:
            return ToolResult(False, f"Bad arguments for {name}: {e}")
        except (ToolFailure, PathError) as e:
            return ToolResult(False, str(e))
        except Exception as e:  # never let a tool crash the agent loop
            return ToolResult(False, f"{type(e).__name__}: {e}")
        res.output = clip(res.output)
        return res

    # ── helpers ───────────────────────────────────────────────────────────────
    def _p(self, rel: str | None, default: str = ".") -> Path:
        return resolve(self.root, rel if rel not in (None, "") else default)

    def _rel(self, p: Path) -> str:
        return relpath(self.root, p)

    def _require_fresh_read(self, p: Path) -> None:
        key = self._rel(p)
        if key not in self.read_state:
            raise ToolFailure(f"Read {key} with read_file before changing it.")
        if p.stat().st_mtime_ns != self.read_state[key]:
            raise ToolFailure(f"{key} changed since you read it. Read it again before editing.")

    # ── read tools ────────────────────────────────────────────────────────────
    def list_files(self, path: str = ".", depth: int = 2) -> ToolResult:
        base = self._p(path)
        if not base.is_dir():
            raise ToolFailure(f"Not a folder: {path}")
        depth = max(1, min(int(depth or 2), 6))
        lines: list[str] = []
        limit = 600

        def walk(d: Path, level: int) -> None:
            try:
                entries = sorted(d.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
            except OSError:
                return
            for e in entries:
                if len(lines) >= limit:
                    return
                if e.is_dir() and e.name in IGNORED_DIRS:
                    lines.append("  " * level + e.name + "/ (skipped)")
                    continue
                if e.is_dir() and not e.is_symlink():
                    lines.append("  " * level + e.name + "/")
                    if level + 1 < depth:
                        walk(e, level + 1)
                else:
                    try:
                        size = e.lstat().st_size
                    except OSError:
                        size = 0
                    lines.append("  " * level + f"{e.name} ({size} B)")

        walk(base, 0)
        if len(lines) >= limit:
            lines.append(f"… stopped at {limit} entries; list a subfolder for more")
        return ToolResult(True, "\n".join(lines) or "(empty folder)", {"path": self._rel(base)})

    def read_file(self, path: str, offset: int = 1, limit: int = 2000) -> ToolResult:
        p = self._p(path)
        if not p.exists():
            raise ToolFailure(f"File not found: {path}")
        if p.is_dir():
            raise ToolFailure(f"{path} is a folder; use list_files.")
        if p.stat().st_size > MAX_READ_BYTES:
            raise ToolFailure(f"{path} is larger than {MAX_READ_BYTES >> 20} MB; use grep to find the part you need.")
        data = p.read_bytes()
        if _is_binary(data):
            raise ToolFailure(f"{path} is a binary file.")
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        offset = max(1, int(offset or 1))
        limit = max(1, min(int(limit or 2000), 5000))
        chunk = lines[offset - 1: offset - 1 + limit]
        body = "\n".join(f"{i:>6}\t{(ln[:2000] + ' …[line truncated]') if len(ln) > 2000 else ln}"
                         for i, ln in enumerate(chunk, offset))
        rest = len(lines) - (offset - 1 + len(chunk))
        if rest > 0:
            body += f"\n… {rest} more lines (read with offset={offset + len(chunk)})"
        if not lines:
            body = "(empty file)"
        self.read_state[self._rel(p)] = p.stat().st_mtime_ns
        return ToolResult(True, body, {"path": self._rel(p), "lines": len(lines)})

    def glob(self, pattern: str, path: str = ".") -> ToolResult:
        base = self._p(path)
        if not base.is_dir():
            raise ToolFailure(f"Not a folder: {path}")
        hits = []
        for p in base.glob(pattern):
            rel_parts = p.relative_to(base).parts
            if any(part in IGNORED_DIRS for part in rel_parts) or not p.is_file():
                continue
            try:
                hits.append((p.stat().st_mtime, self._rel(p)))
            except OSError:
                continue
            if len(hits) > 5000:
                break
        hits.sort(reverse=True)
        names = [h[1] for h in hits[:300]]
        more = f"\n… {len(hits) - 300} more" if len(hits) > 300 else ""
        return ToolResult(True, ("\n".join(names) + more) if names else "(no matches)", {"count": len(hits)})

    def grep(self, pattern: str, path: str = ".", glob: str | None = None, ignore_case: bool = False,
             context: int = 0, max_results: int = 200) -> ToolResult:
        base = self._p(path)
        try:
            rx = re.compile(pattern, re.I if ignore_case else 0)
        except re.error as e:
            raise ToolFailure(f"Invalid regular expression: {e}")
        context = max(0, min(int(context or 0), 5))
        max_results = max(1, min(int(max_results or 200), 1000))
        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "--line-number", "--no-heading", "--color", "never", "--hidden", "--max-columns", "400",
                   "--max-columns-preview", "--max-count", str(max_results)]
            for d in IGNORED_DIRS:
                cmd += ["-g", f"!{d}"]
            if ignore_case:
                cmd.append("-i")
            if context:
                cmd += ["-C", str(context)]
            if glob:
                cmd += ["-g", glob]
            cmd += ["-e", pattern, "--", str(base)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=self.root)
            if proc.returncode not in (0, 1):
                raise ToolFailure(proc.stderr.strip()[:500] or "search failed")
            root_s = str(self.root) + os.sep
            lines = [ln[len(root_s):] if ln.startswith(root_s) else ln for ln in proc.stdout.splitlines()]
        else:
            lines = []
            files = [base] if base.is_file() else [p for p in base.rglob("*") if p.is_file()
                                                     and not any(x in IGNORED_DIRS for x in p.relative_to(base).parts)]
            for f in files:
                if glob and not fnmatch.fnmatch(f.name, glob):
                    continue
                try:
                    raw = f.read_bytes()
                except OSError:
                    continue
                if _is_binary(raw) or len(raw) > MAX_READ_BYTES:
                    continue
                for i, ln in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                    if rx.search(ln):
                        lines.append(f"{self._rel(f)}:{i}:{ln[:400]}")
        matches = len(lines)
        if matches > max_results * (1 + 2 * context):
            lines = lines[: max_results * (1 + 2 * context)] + ["… more matches omitted; narrow the search"]
        return ToolResult(True, "\n".join(lines) if lines else "(no matches)", {"count": matches})

    # ── write tools ───────────────────────────────────────────────────────────
    def edit_file(self, path: str, old_string: str, new_string: str, replace_all: bool = False) -> ToolResult:
        p = self._p(path)
        if not p.is_file():
            raise ToolFailure(f"File not found: {path}. Use write_file to create it.")
        self._require_fresh_read(p)
        if old_string == new_string:
            raise ToolFailure("old_string and new_string are identical.")
        if old_string == "":
            raise ToolFailure("old_string is empty; use write_file for new files.")
        before = p.read_text("utf-8", errors="replace")
        n = before.count(old_string)
        if n == 0:
            hint = ""
            if before.count(old_string.strip()) > 0:
                hint = " (it matches if leading/trailing whitespace is removed — check indentation)"
            raise ToolFailure(f"old_string was not found in {path}{hint}. Read the file again and copy the text exactly.")
        if n > 1 and not replace_all:
            raise ToolFailure(f"old_string appears {n} times in {path}. Add surrounding lines to make it unique, or set replace_all.")
        after = before.replace(old_string, new_string) if replace_all else before.replace(old_string, new_string, 1)
        p.write_text(after, "utf-8")
        rel = self._rel(p)
        self.read_state[rel] = p.stat().st_mtime_ns
        diff = _diff(rel, before, after)
        added = sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        out = f"Edited {rel}: {n if replace_all else 1} replacement(s), +{added} −{removed} lines."
        extra = {"path": rel, "diff": diff, "added": added, "removed": removed}
        return ToolResult(True, out + self._check_note(p, after, extra), extra)

    def multi_edit(self, path: str, edits: list) -> ToolResult:
        p = self._p(path)
        if not p.is_file():
            raise ToolFailure(f"File not found: {path}")
        self._require_fresh_read(p)
        if not isinstance(edits, list) or not edits:
            raise ToolFailure("edits must be a non-empty list")
        before = text = p.read_text("utf-8", errors="replace")
        for i, e in enumerate(edits[:100], 1):
            if not isinstance(e, dict):
                raise ToolFailure(f"edit {i} must be an object")
            old, new = str(e.get("old_string", "")), str(e.get("new_string", ""))
            if not old or old == new:
                raise ToolFailure(f"edit {i}: old_string must be non-empty and differ from new_string; nothing was changed")
            n = text.count(old)
            if n == 0:
                raise ToolFailure(f"edit {i}: old_string not found (after applying edits 1..{i - 1}); nothing was changed")
            if n > 1 and not e.get("replace_all"):
                raise ToolFailure(f"edit {i}: old_string appears {n} times; make it unique or set replace_all; nothing was changed")
            text = text.replace(old, new) if e.get("replace_all") else text.replace(old, new, 1)
        p.write_text(text, "utf-8")
        rel = self._rel(p)
        self.read_state[rel] = p.stat().st_mtime_ns
        diff = _diff(rel, before, text)
        added = sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        extra = {"path": rel, "diff": diff, "added": added, "removed": removed}
        return ToolResult(True, f"Applied {len(edits)} edits to {rel}: +{added} −{removed} lines." + self._check_note(p, text, extra), extra)

    def bg_start(self, command: str) -> ToolResult:
        if not isinstance(command, str) or not command.strip():
            raise ToolFailure("command is empty")
        return BACKGROUND.start(self.bg_key, command, self.root, self._env(), self.cfg)

    def bg_output(self, id: str, tail: int = 80) -> ToolResult:
        return BACKGROUND.output(self.bg_key, str(id), int(tail or 80))

    def bg_stop(self, id: str) -> ToolResult:
        return BACKGROUND.stop(self.bg_key, str(id))

    def write_file(self, path: str, content: str) -> ToolResult:
        p = self._p(path)
        if p.is_dir():
            raise ToolFailure(f"{path} is a folder.")
        existed = p.exists()
        before = ""
        if existed:
            self._require_fresh_read(p)
            before = p.read_text("utf-8", errors="replace")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, "utf-8")
        rel = self._rel(p)
        self.read_state[rel] = p.stat().st_mtime_ns
        diff = _diff(rel, before, content)
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        out = f"{'Overwrote' if existed else 'Created'} {rel} ({lines} lines)."
        extra = {"path": rel, "diff": diff, "created": not existed, "lines": lines}
        return ToolResult(True, out + self._check_note(p, content, extra), extra)

    @staticmethod
    def _check_note(p: Path, text: str, extra: dict) -> str:
        chk = check_syntax(p, text)
        if chk is None:
            return ""
        extra["check"] = chk
        if chk["ok"]:
            return "\nSyntax check: OK."
        return f"\nSyntax check FAILED — the file is now broken, fix it next:\n{chk['msg']}"

    # ── exec / net ────────────────────────────────────────────────────────────
    def _env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k) and k not in self.secret_env_names}
        env["PWD"] = str(self.root)
        env.setdefault("CI", "1")
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["PAGER"] = "cat"
        return env

    def run_command(self, command: str, timeout: int = 120) -> ToolResult:
        from . import execsafe
        if not isinstance(command, str) or not command.strip():
            raise ToolFailure("command is empty")
        cap = int(self.cfg.get("command_timeout", 600))
        timeout = max(1, min(int(timeout or 120), cap))
        docker = (self.cfg.get("sandbox") or "local") == "docker"
        name = f"uagent-{os.getpid()}-{os.urandom(4).hex()}"
        if docker:
            if not shutil.which("docker"):
                raise ToolFailure("The docker sandbox is selected but the docker CLI is not installed; commands will not run outside it.")
            argv, kw = execsafe.docker_argv(command, self.root, self.cfg, name), {"start_new_session": True}
        else:
            argv, kw = ["bash", "-c", command], {"preexec_fn": execsafe.limits_preexec(self.cfg, timeout)}
        try:
            proc = subprocess.Popen(argv, cwd=self.root, env=self._env(), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
        except OSError as e:
            raise ToolFailure(f"could not start the command: {e}")
        try:
            out, _ = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            if docker:
                subprocess.run(["docker", "kill", name], capture_output=True, timeout=30)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            out, _ = proc.communicate()
            timed_out = True
        text = out.decode("utf-8", errors="replace")
        code = proc.returncode
        if docker and code == 125 and ("docker daemon" in text.lower() or "docker api" in text.lower() or "unable to find image" in text.lower()):
            raise ToolFailure("The docker sandbox is unavailable: " + text.strip()[:300])
        note = ""
        if code in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ):
            note = f" (stopped: a file grew past the {self.cfg.get('max_file_mb', 1024)} MB limit)"
        elif code in (-signal.SIGXCPU, 128 + signal.SIGXCPU, -signal.SIGKILL) and not timed_out:
            note = " (stopped by the CPU-time limit)" if code != -signal.SIGKILL else " (killed)"
        head = f"exit code: {code}" + (f" (killed after {timeout}s timeout)" if timed_out else note)
        return ToolResult(code == 0 and not timed_out, f"{head}\n{text}" if text else head,
                          {"exit_code": code, "timed_out": timed_out, "sandbox": "docker" if docker else "local"})

    def web_fetch(self, url: str, max_chars: int = 20000) -> ToolResult:
        max_chars = max(500, min(int(max_chars or 20000), 100_000))
        for _ in range(4):
            u = urlparse(url)
            if u.scheme not in ("http", "https") or not u.hostname:
                raise ToolFailure("Only public http(s) URLs can be fetched.")
            if not _public_host(u.hostname):
                raise ToolFailure(f"{u.hostname} is not a public address; private and local networks are blocked.")
            try:
                r = requests.get(url, timeout=20, allow_redirects=False, stream=True,
                                 headers={"User-Agent": "UnifiedAgent/1.0", "Accept": "text/html,text/plain,application/json,*/*"})
            except requests.RequestException as e:
                raise ToolFailure(f"fetch failed: {e}")
            if r.is_redirect and r.headers.get("location"):
                url = urljoin(url, r.headers["location"])
                r.close()
                continue
            raw = r.raw.read(2 << 20, decode_content=True)
            r.close()
            ctype = r.headers.get("content-type", "")
            text = raw.decode(r.encoding or "utf-8", errors="replace")
            if "html" in ctype or text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
                text = _html_to_text(text)
            body = clip(text, max_chars)
            return ToolResult(r.ok, f"HTTP {r.status_code} {url}\n\n{body}", {"status": r.status_code, "url": url})
        raise ToolFailure("too many redirects")

    # ── meta ──────────────────────────────────────────────────────────────────
    def todo_write(self, todos: list) -> ToolResult:
        if not isinstance(todos, list):
            raise ToolFailure("todos must be a list")
        clean = []
        for t in todos[:50]:
            if not isinstance(t, dict) or not str(t.get("content", "")).strip():
                raise ToolFailure("each todo needs content and status")
            st = t.get("status", "pending")
            if st not in ("pending", "in_progress", "completed"):
                raise ToolFailure(f"invalid status {st!r}")
            clean.append({"content": str(t["content"]).strip()[:300], "status": st})
        self.todos = clean
        self.on_todos(clean)
        done = sum(t["status"] == "completed" for t in clean)
        cur = next((t["content"] for t in clean if t["status"] == "in_progress"), None)
        note = "" if sum(t["status"] == "in_progress" for t in clean) <= 1 else " Note: keep only one item in_progress."
        return ToolResult(True, f"Plan updated: {done}/{len(clean)} done." + (f" Now: {cur}." if cur else "") + note,
                          {"todos": clean})


def _memory_methods():
    from . import memory as mem

    def memory_save(self, text: str, kind: str = "fact") -> ToolResult:
        if SECRET_VALUE.search(str(text)):
            raise ToolFailure("That looks like it contains a secret (key/token/password); memories must not store secrets.")
        try:
            item, created = mem.add(self.memory_pid, text, kind, source="agent")
        except ValueError as e:
            raise ToolFailure(str(e))
        return ToolResult(True, f"{'Saved' if created else 'Updated existing'} memory [{item['kind']}]: {item['text']}",
                          {"memory": item, "created": created})

    def memory_search(self, query: str) -> ToolResult:
        hits = mem.search(self.memory_pid, str(query), k=10)
        if not hits:
            return ToolResult(True, "(no matching memories)", {"count": 0})
        return ToolResult(True, "\n".join(f"- [{it['kind']}] {it['text']}" for _, it in hits), {"count": len(hits)})

    return memory_save, memory_search


SECRET_VALUE = re.compile(r"(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|"
                          r"(api[_-]?key|token|password|secret)\s*[:=]\s*\S{8,})", re.I)
Toolbox.memory_save, Toolbox.memory_search = _memory_methods()


class _Background:
    """Long-running commands started by the agent, grouped by session; output goes to a capped log file."""
    MAX = 4

    def __init__(self):
        import threading
        self.lock = threading.Lock()
        self.procs: dict[str, dict] = {}

    def start(self, key: str, command: str, root: Path, env: dict, cfg: dict) -> ToolResult:
        import tempfile
        import time
        from . import execsafe
        with self.lock:
            mine = [p for p in self.procs.values() if p["key"] == key and p["proc"].poll() is None]
            if len(mine) >= self.MAX:
                raise ToolFailure(f"already {self.MAX} background commands running; stop one with bg_stop first")
        bid = "bg" + os.urandom(3).hex()
        log = Path(tempfile.gettempdir()) / f"unified-{bid}.log"
        fh = open(log, "wb")
        life = int(cfg.get("bg_max_seconds", 3600))
        if (cfg.get("sandbox") or "local") == "docker":
            if not shutil.which("docker"):
                raise ToolFailure("The docker sandbox is selected but docker is not installed.")
            argv, kw = execsafe.docker_argv(command, root, cfg, f"uagent-{bid}"), {"start_new_session": True}
        else:
            argv, kw = ["bash", "-c", command], {"preexec_fn": execsafe.limits_preexec(cfg, life)}
        proc = subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, **kw)
        with self.lock:
            self.procs[bid] = {"key": key, "proc": proc, "log": log, "fh": fh, "command": command, "started": time.time(),
                               "docker": (cfg.get("sandbox") or "local") == "docker"}
        time.sleep(0.5)
        first = self._tail(log, 20)
        state = "running" if proc.poll() is None else f"exited with code {proc.returncode}"
        return ToolResult(True, f"started {bid} ({state})" + (f"\n{first}" if first else ""), {"id": bid, "running": proc.poll() is None})

    @staticmethod
    def _tail(path: Path, lines: int) -> str:
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 200_000))
                data = f.read().decode("utf-8", "replace")
        except OSError:
            return ""
        return "\n".join(data.splitlines()[-max(1, min(lines, 2000)):])

    def _get(self, key: str, bid: str) -> dict:
        with self.lock:
            p = self.procs.get(bid)
        if not p or p["key"] != key:
            raise ToolFailure(f"no background command {bid!r} in this session")
        return p

    def output(self, key: str, bid: str, tail: int) -> ToolResult:
        p = self._get(key, bid)
        code = p["proc"].poll()
        state = "running" if code is None else f"exited with code {code}"
        return ToolResult(True, f"{bid} [{state}] $ {p['command']}\n{self._tail(p['log'], tail)}", {"running": code is None})

    def stop(self, key: str, bid: str) -> ToolResult:
        p = self._get(key, bid)
        self._kill(bid, p)
        return ToolResult(True, f"stopped {bid}")

    def _kill(self, bid: str, p: dict) -> None:
        if p["proc"].poll() is None:
            if p.get("docker"):
                subprocess.run(["docker", "kill", f"uagent-{bid}"], capture_output=True, timeout=30)
            try:
                os.killpg(p["proc"].pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                p["proc"].kill()
            p["proc"].wait(timeout=10)
        p["fh"].close()

    def stop_all(self, key: str) -> int:
        with self.lock:
            mine = [(b, p) for b, p in self.procs.items() if p["key"] == key]
        for b, p in mine:
            self._kill(b, p)
            with self.lock:
                self.procs.pop(b, None)
            Path(p["log"]).unlink(missing_ok=True)
        return len(mine)


BACKGROUND = _Background()


def describe(name: str, args: dict) -> str:
    """Short human summary of a tool call, used in permission prompts and logs."""
    a = args if isinstance(args, dict) else {}
    if name in ("run_command", "bg_start"):
        return str(a.get("command", ""))[:500]
    if name in ("edit_file", "write_file", "read_file", "multi_edit"):
        return str(a.get("path", ""))
    if name == "web_fetch":
        return str(a.get("url", ""))
    return json.dumps(a, ensure_ascii=False)[:300]
