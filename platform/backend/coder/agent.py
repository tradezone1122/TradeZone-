"""The coding agent: a tool-using loop over any OpenAI-compatible model, with live events,
per-call permission prompts, retries, cancellation and automatic context compaction.

One AgentSession = one conversation in one project. A session has at most one active Run;
the Run executes in a background thread and broadcasts events to any number of listeners
(SSE connections), so a browser can disconnect and reattach without stopping the work.
"""
from __future__ import annotations

import difflib
import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import settings
from ..router import RouteError
from . import prompt as prompt_mod
from . import execsafe
from . import memory as memory_mod
from . import projects
from .projects import PathError, relpath, resolve
from .tools import EXEC, META, NET, READ, WRITE, Toolbox, clip, describe

MODES = {
    "ask":   {READ, META},                # ask before edits, commands and web access
    "edits": {READ, META, WRITE},         # edits run, commands and web ask
    "auto":  {READ, META, WRITE, EXEC, NET},
}
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
PERMISSION_TIMEOUT = 30 * 60
SNAPSHOT_FILE_LIMIT = 5 << 20
SNAPSHOT_TOTAL_LIMIT = 50 << 20
VERIFY_RX = re.compile(r"\b(test|tests|pytest|unittest|jest|vitest|mocha|karma|playwright|cypress|tsc|typecheck|type-check|"
                       r"lint|eslint|ruff|mypy|pyright|flake8|pylint|black --check|build|compile|py_compile|"
                       r"go\s+(test|build|vet)|cargo\s+(test|build|check|clippy)|make|gradle|mvn|dotnet|"
                       r"npm|pnpm|yarn|bun|node|python3?|deno|php|ruby|rspec|java|swift|phpunit)\b", re.I)

VERIFY_NUDGE = ("[Automatic check] You changed {files} but have not run anything since then to verify the change. "
                "Before finishing, run the relevant checks with run_command{hint}, read the result, and fix any failure. "
                "If verification is truly impossible here, say exactly what is unverified and why.")
PLAN_NUDGE = ("[Automatic check] Your plan still has unfinished items:\n{items}\n"
              "Finish them, or call todo_write to mark what is done and drop what no longer applies, then give your final answer.")
REVIEW_NUDGE = ("[Automatic code review of your changes]\n{findings}\n\n"
                "Fix every finding that is a real problem and verify again. If a finding is wrong, say why in one line. Then finish.")
EXPLORE_TOOLS = {"list_files", "read_file", "glob", "grep", "memory_search"}
MAX_PARALLEL = 4
TASK_SPEC = {"type": "function", "function": {
    "name": "task",
    "description": ("Delegate a self-contained sub-task to a sub-agent that works on its own and returns a written report. "
                    "type 'explore': read-only and fast — call task several times in ONE turn to investigate different questions in parallel. "
                    "type 'worker': can edit files and run commands for one well-scoped part of a change (workers run one at a time). "
                    "The sub-agent sees none of this conversation, so the prompt must be complete and specific."),
    "parameters": {"type": "object", "properties": {
        "description": {"type": "string", "description": "3-6 word label shown to the user"},
        "prompt": {"type": "string", "description": "Full instructions: goal, relevant paths, constraints, what to report"},
        "type": {"type": "string", "enum": ["explore", "worker"]}},
        "required": ["description", "prompt", "type"]}}}

REVIEW_SYSTEM = ("You are a meticulous senior code reviewer. You review a diff an AI agent produced for a user's task. "
                 "Report only real defects you are confident about: bugs, broken logic, crashes, unhandled edge cases that matter, "
                 "security holes, parts of the task that were explicitly requested but not done, or changes that break existing behavior. "
                 "Never report style, naming, formatting, missing comments or optional improvements.")


class AgentError(Exception):
    pass


def sessions_dir() -> Path:
    d = settings.STORAGE / "agent_sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> float:
    return time.time()


def _new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


# ── session store ────────────────────────────────────────────────────────────

class AgentSession:
    def __init__(self, sid: str, project_id: str, title: str = "", messages=None, log=None,
                 todos=None, created: float | None = None, updated: float | None = None,
                 always: list | None = None, read_state: dict | None = None):
        self.id = sid
        self.project_id = project_id
        self.title = title
        self.messages: list[dict] = messages or []
        self.log: list[dict] = log or []
        self.todos: list[dict] = todos or []
        self.created = created or _now()
        self.updated = updated or self.created
        self.always: set[str] = set(always or [])
        self.read_state: dict[str, int] = read_state or {}
        self.lock = threading.RLock()
        self.run: Run | None = None

    def to_json(self) -> dict:
        with self.lock:
            return {"id": self.id, "project_id": self.project_id, "title": self.title,
                    "messages": self.messages, "log": self.log, "todos": self.todos,
                    "created": self.created, "updated": self.updated,
                    "always": sorted(self.always), "read_state": self.read_state}

    def public(self) -> dict:
        with self.lock:
            return {"id": self.id, "project_id": self.project_id, "title": self.title,
                    "log": json.loads(json.dumps(self.log)), "todos": list(self.todos),
                    "created": self.created, "updated": self.updated,
                    "running": bool(self.run and self.run.alive())}

    def save(self) -> None:
        data = self.to_json()
        path = sessions_dir() / f"{self.id}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        os.replace(tmp, path)


_sessions: dict[str, AgentSession] = {}
_store_lock = threading.Lock()


def create_session(project_id: str) -> AgentSession:
    projects.get(project_id)
    s = AgentSession(_new_id("s_"), project_id)
    with _store_lock:
        _sessions[s.id] = s
    s.save()
    return s


def get_session(sid: str) -> AgentSession:
    if not sid.replace("_", "").isalnum():
        raise KeyError(sid)
    with _store_lock:
        if sid in _sessions:
            return _sessions[sid]
        path = sessions_dir() / f"{sid}.json"
        if not path.is_file():
            raise KeyError(sid)
        d = json.loads(path.read_text("utf-8"))
        s = AgentSession(d["id"], d["project_id"], d.get("title", ""), d.get("messages"), d.get("log"),
                         d.get("todos"), d.get("created"), d.get("updated"), d.get("always"), d.get("read_state"))
        for item in s.log:  # a server restart interrupted these
            if item.get("kind") == "tool" and item.get("status") in ("running", "waiting"):
                item["status"] = "error"
                item["output"] = (item.get("output") or "") + "\n(interrupted)"
        _sessions[sid] = s
        return s


def list_sessions(project_id: str | None = None) -> list[dict]:
    out = []
    for p in sessions_dir().glob("s_*.json"):
        try:
            d = json.loads(p.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if project_id and d.get("project_id") != project_id:
            continue
        out.append({"id": d["id"], "project_id": d["project_id"], "title": d.get("title", ""),
                    "updated": d.get("updated", 0)})
    return sorted(out, key=lambda r: -r["updated"])


def delete_session(sid: str) -> bool:
    try:
        s = get_session(sid)
    except KeyError:
        return False
    if s.run and s.run.alive():
        s.run.cancel()
    with _store_lock:
        _sessions.pop(sid, None)
    (sessions_dir() / f"{sid}.json").unlink(missing_ok=True)
    shutil.rmtree(sessions_dir() / f"{sid}.cp", ignore_errors=True)
    return True


# ── log reducer (the browser applies the same events to its copy) ──────────────

def apply_event(log: list[dict], ev: dict) -> list[dict]:
    t = ev.get("type")
    if t == "user":
        log.append({"kind": "user", "id": ev["id"], "text": ev["text"]})
    elif t == "assistant_start":
        log.append({"kind": "assistant", "id": ev["id"], "text": "", "reasoning": ""})
    elif t in ("text", "reasoning"):
        for item in reversed(log):
            if item.get("id") == ev["id"]:
                key = "text" if t == "text" else "reasoning"
                item[key] = item.get(key, "") + ev["delta"]
                break
    elif t == "tool":
        for item in reversed(log):
            if item.get("id") == ev["id"]:
                item.update({k: ev[k] for k in ("status", "args", "name", "danger") if k in ev})
                break
        else:
            log.append({"kind": "tool", "id": ev["id"], "name": ev["name"], "args": ev.get("args", {}),
                        "status": ev.get("status", "running"), "output": "", "extra": {}, "parent": ev.get("parent")})
    elif t == "tool_result":
        for item in reversed(log):
            if item.get("id") == ev["id"]:
                item.update({"status": ev["status"], "output": ev.get("output", ""), "extra": ev.get("extra", {})})
                break
    elif t in ("notice", "error", "check"):
        log.append({"kind": t, "id": ev.get("id") or _new_id("n_"), "text": ev["text"]})
    elif t == "review":
        log.append({"kind": "review", "id": ev["id"], "text": ev["text"], "ok": ev["ok"]})
    elif t == "changes":
        log.append({"kind": "changes", "id": ev["id"], "run_id": ev["run_id"], "files": ev["files"],
                    "undoable": ev.get("undoable", True), "reverted": False})
    elif t == "memory":
        log.append({"kind": "memory", "id": ev["id"], "items": ev["items"]})
    elif t == "reverted":
        for item in log:
            if item.get("kind") == "changes" and item.get("run_id") == ev["run_id"]:
                item["reverted"] = True
    return log


# ── run ──────────────────────────────────────────────────────────────────────

class Run:
    def __init__(self, session: AgentSession, state, message: str, mode: str = "ask",
                 model: str | None = None, effort: str | None = None,
                 verify: bool | None = None, review: bool | None = None, auto_memory: bool | None = None):
        self.s = session
        self.state = state
        self.cfg = state.cfg.get("agent", {})
        self.message = message
        self.mode = mode if mode in MODES else "ask"
        self.model = model or None
        self.effort = effort or None
        self._cancel = threading.Event()
        self._listeners: list[queue.Queue] = []
        self._lk = threading.Lock()
        self._pending: dict[str, dict] = {}
        self._thread = threading.Thread(target=self._main, daemon=True, name=f"agent-{session.id}")
        self.status = "running"
        rec = projects.get(session.project_id)
        self.root = Path(rec["root"])
        self.project_name = rec["name"]
        secret_names = [u.get("api_key_env") for u in state.cfg.get("upstreams", []) if u.get("api_key_env")]
        self.tools = Toolbox(self.root, self.cfg, on_todos=self._on_todos, secret_env_names=secret_names,
                             memory_pid=session.project_id)
        self.tools.read_state = dict(session.read_state)
        self.run_id = _new_id("r_")
        self.verify = self.cfg.get("verify", True) if verify is None else bool(verify)
        self.review = self.cfg.get("review", True) if review is None else bool(review)
        self.auto_memory = self.cfg.get("auto_memory", True) if auto_memory is None else bool(auto_memory)
        self.snap: dict[str, bytes | None] = {}
        self.snap_bytes = 0
        self.snap_complete = True
        self.step = 0
        self.last_change = -1
        self.last_verify = -1
        self.reviewed_at = -1
        self.verify_nudged_at = -1
        self.plan_nudged = False
        self.nudges = 0

    # lifecycle
    def start(self) -> None:
        self._thread.start()

    def alive(self) -> bool:
        return self._thread.is_alive()

    def cancel(self) -> None:
        self._cancel.set()
        with self._lk:
            for p in self._pending.values():
                p["decision"] = "deny"
                p["event"].set()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lk:
            self._listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lk:
            if q in self._listeners:
                self._listeners.remove(q)

    def decide(self, call_id: str, decision: str) -> bool:
        with self._lk:
            p = self._pending.get(call_id)
            if not p:
                return False
            p["decision"] = decision if decision in ("allow", "always", "deny") else "deny"
            p["event"].set()
            return True

    # events
    def emit(self, ev: dict) -> None:
        with self.s.lock:
            apply_event(self.s.log, ev)
            self.s.updated = _now()
        with self._lk:
            for q in self._listeners:
                q.put(ev)

    def _on_todos(self, todos: list) -> None:
        with self.s.lock:
            self.s.todos = todos
        self.emit({"type": "todos", "todos": todos})

    # main loop
    def _main(self) -> None:
        try:
            self._loop()
            self.status = "cancelled" if self._cancel.is_set() else "done"
        except AgentError as e:
            self.status = "error"
            self.emit({"type": "error", "text": str(e)})
        except Exception as e:
            self.status = "error"
            self.emit({"type": "error", "text": f"خطأ داخلي في الوكيل: {type(e).__name__}: {e}"})
        finally:
            try:
                self._emit_changes()
            except Exception as e:
                self.emit({"type": "notice", "text": f"تعذّر حساب ملخص التغييرات: {e}"})
            with self.s.lock:
                self.s.read_state = dict(self.tools.read_state)
            try:
                self.s.save()
            except OSError:
                pass
            self.emit({"type": "end", "status": self.status})

    def _loop(self) -> None:
        s = self.s
        with s.lock:
            if not s.title:
                s.title = " ".join(self.message.split())[:60]
            s.messages.append({"role": "user", "content": self.message})
        self.emit({"type": "user", "id": _new_id("u_"), "text": self.message})
        system = prompt_mod.build(self.root, self.project_name, extra=self._sandbox_note(),
                                  memory=memory_mod.for_prompt(s.project_id, self.message))
        self._turn_start = len(s.messages) - 1
        max_turns = int(self.cfg.get("max_turns", 60))
        for _ in range(max_turns):
            if self._cancel.is_set():
                return
            self._maybe_compact(system)
            payload = {"messages": [{"role": "system", "content": system}, *s.messages],
                       "tools": [*self.tools.specs(), TASK_SPEC], "tool_choice": "auto", "stream": True}
            if self.model:
                payload["model"] = self.model
            if self.effort:
                payload["reasoning_effort"] = self.effort
            aid = _new_id("a_")
            text, reasoning, calls = self._stream(payload, aid)
            msg: dict = {"role": "assistant", "content": text or ""}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = calls
            with s.lock:
                s.messages.append(msg)
            if self._cancel.is_set():
                return
            if not calls:
                nudge = self._finish_check()
                if not nudge:
                    self._extract_memories()
                    return
                with s.lock:
                    s.messages.append({"role": "user", "content": nudge})
                continue
            results = self._run_calls(calls)
            with s.lock:
                for call in calls:
                    if call["id"] in results:
                        s.messages.append({"role": "tool", "tool_call_id": call["id"],
                                           "name": call["function"]["name"], "content": results[call["id"]]})
            if self._cancel.is_set():
                self._close_unanswered(calls)
                return
            s.save()
        self.emit({"type": "notice", "text": f"توقف الوكيل بعد {max_turns} خطوة (الحد الأقصى). اكتب «كمّل» ليستمر."})

    def _run_calls(self, calls: list) -> dict[str, str]:
        """Run one turn's tool calls. Read-only explore sub-agents run in parallel; everything else in order."""
        def task_type(c):
            if c["function"]["name"] != "task":
                return None
            try:
                return json.loads(c["function"].get("arguments") or "{}").get("type")
            except ValueError:
                return None
        parallel = [c for c in calls if task_type(c) == "explore"]
        results: dict[str, str] = {}
        pool = None
        futures = {}
        if len(parallel) > 1:
            pool = ThreadPoolExecutor(max_workers=min(MAX_PARALLEL, len(parallel)), thread_name_prefix="explore")
            futures = {c["id"]: pool.submit(self._handle, c) for c in parallel}
        try:
            for call in calls:
                if call["id"] in futures:
                    continue
                if self._cancel.is_set():
                    break
                results[call["id"]] = self._handle(call)
            for cid, f in futures.items():
                results[cid] = f.result()
        finally:
            if pool:
                pool.shutdown(wait=True)
        return results

    def _sandbox_note(self) -> str:
        where = execsafe.describe_backend(self.cfg)
        net = ""
        if (self.cfg.get("sandbox") or "local") == "docker" and (self.cfg.get("docker", {}) or {}).get("network", "none") == "none":
            net = " There is no network inside it: package installs and downloads will fail, so work with what is installed."
        return (f"<command_sandbox>\nrun_command executes in: {where}.{net} Commands that delete data outside the task, escalate "
                "privileges or publish anything always require the user's explicit approval.\n</command_sandbox>")

    def _close_unanswered(self, calls: list) -> None:
        """Every tool call needs a tool reply or the next request is rejected by the API."""
        with self.s.lock:
            answered = {m.get("tool_call_id") for m in self.s.messages if m.get("role") == "tool"}
            for c in calls:
                if c["id"] not in answered:
                    self.s.messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                                            "content": "Cancelled by the user before this ran."})

    # model call
    def _stream(self, payload: dict, aid: str, quiet: bool = False) -> tuple[str, str, list]:
        router = self.state.router
        attempt, started = 0, False
        while True:
            try:
                status, it = router.stream(payload)
            except RouteError as e:
                if "unreachable" in str(e) and attempt < 4 and not self._cancel.is_set():
                    attempt += 1
                    self.emit({"type": "notice", "text": f"تعذّر الاتصال بالنموذج، إعادة المحاولة ({attempt}/4)…"})
                    self._sleep(2 ** attempt)
                    continue
                raise AgentError(f"تعذّر الاتصال بالنموذج: {e}") from e
            if status == 200:
                break
            body = b"".join(it)[:4000].decode("utf-8", "replace")
            try:
                d = json.loads(body)
                msg = (d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else d.get("error")
                msg = msg or d.get("message") or body
            except ValueError:
                msg = body
            if status in RETRYABLE and attempt < 4 and not self._cancel.is_set():
                attempt += 1
                self.emit({"type": "notice", "text": f"النموذج مشغول ({status})، إعادة المحاولة ({attempt}/4)…"})
                self._sleep(2 ** attempt)
                continue
            raise AgentError(f"رفض النموذج الطلب ({status}): {str(msg)[:500]}")

        text, reasoning = [], []
        acc: dict[int, dict] = {}
        buf = b""
        for raw in it:
            if self._cancel.is_set():
                break
            buf += raw
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("error"):
                    err = chunk["error"]
                    raise AgentError(f"خطأ من النموذج: {err.get('message') if isinstance(err, dict) else err}")
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    rc = d.get("reasoning_content") or d.get("reasoning") or ""
                    if rc and quiet:
                        reasoning.append(rc)
                    elif rc:
                        if not started:
                            self.emit({"type": "assistant_start", "id": aid})
                            started = True
                        reasoning.append(rc)
                        self.emit({"type": "reasoning", "id": aid, "delta": rc})
                    if d.get("content") and quiet:
                        text.append(d["content"])
                    elif d.get("content"):
                        if not started:
                            self.emit({"type": "assistant_start", "id": aid})
                            started = True
                        text.append(d["content"])
                        self.emit({"type": "text", "id": aid, "delta": d["content"]})
                    for tc in d.get("tool_calls") or []:
                        idx = tc.get("index", len(acc))
                        slot = acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
        calls = []
        for idx in sorted(acc):
            c = acc[idx]
            if not c["function"]["name"]:
                continue
            c["id"] = c["id"] or _new_id("call_")
            calls.append(c)
        return "".join(text), "".join(reasoning), calls

    def _sleep(self, seconds: float) -> None:
        self._cancel.wait(seconds)

    # tools + permissions
    def _always_key(self, name: str, args: dict) -> str:
        if name == "run_command":
            first = str(args.get("command", "")).strip().split()
            return f"run_command:{first[0] if first else ''}"
        return name

    def _handle(self, call: dict, parent: str | None = None, toolbox: Toolbox | None = None,
                allowed: set | None = None) -> str:
        tb = toolbox or self.tools
        eid = _new_id("t_")
        name = call["function"]["name"]
        raw = call["function"].get("arguments") or "{}"
        base = {"parent": parent} if parent else {}
        try:
            args = json.loads(raw) if raw.strip() else {}
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            self.emit({"type": "tool", "id": eid, "name": name, "args": {"_raw": raw[:2000]}, "status": "running", **base})
            msg = f"Arguments were not valid JSON ({e}). Send the call again with valid JSON."
            self.emit({"type": "tool_result", "id": eid, "status": "error", "output": msg})
            return msg
        self.emit({"type": "tool", "id": eid, "name": name, "args": args, "status": "running", **base})
        if name == "task" and parent is None:
            return self._run_task(eid, args)
        kind = tb.kind(name)
        if kind is None or (allowed is not None and name not in allowed):
            names = sorted(allowed) if allowed is not None else [*tb.names(), "task"]
            res_text = f"Tool {name!r} is not available here. Available tools: {', '.join(names)}"
            self.emit({"type": "tool_result", "id": eid, "status": "error", "output": res_text})
            return res_text
        danger = execsafe.danger_reason(str(args.get("command", ""))) if name == "run_command" else None
        if danger or (kind not in MODES[self.mode] and self._always_key(name, args) not in self.s.always):
            decision = self._ask(eid, name, args, danger)
            if decision == "deny":
                note = ("The user did not allow this action. Do not retry it; continue another way or ask the user."
                        if not self._cancel.is_set() else "Cancelled by the user.")
                self.emit({"type": "tool_result", "id": eid, "status": "denied", "output": ""})
                return note
            if decision == "always" and not danger:
                self.s.always.add(self._always_key(name, args))
            self.emit({"type": "tool", "id": eid, "status": "running"})
        if kind == WRITE:
            self._snapshot(args.get("path"))
        res = tb.run(name, args)
        with self._lk:
            self.step += 1
            if kind == WRITE and res.ok:
                self.last_change = self.step
            elif name == "run_command" and "exit_code" in res.extra and VERIFY_RX.search(str(args.get("command", ""))):
                self.last_verify = self.step
        if kind == WRITE and res.ok and tb is not self.tools:
            rel = res.extra.get("path")
            if rel and rel in tb.read_state:
                self.tools.read_state[rel] = tb.read_state[rel]
        self.emit({"type": "tool_result", "id": eid, "status": "ok" if res.ok else "error",
                   "output": clip(res.output, 6000), "extra": res.extra})
        return res.output if res.ok else f"ERROR: {res.output}"

    def _run_task(self, eid: str, args: dict) -> str:
        kind = args.get("type") if args.get("type") in ("explore", "worker") else "explore"
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            self.emit({"type": "tool_result", "id": eid, "status": "error", "output": "prompt is required"})
            return "ERROR: task needs a prompt."
        secret_names = [u.get("api_key_env") for u in self.state.cfg.get("upstreams", []) if u.get("api_key_env")]
        tb = Toolbox(self.root, self.cfg, secret_env_names=secret_names, memory_pid=self.s.project_id)
        if kind == "worker":
            tb.read_state = dict(self.tools.read_state)
            allowed = set(tb.names()) - {"todo_write"}
        else:
            allowed = set(EXPLORE_TOOLS)
        system = prompt_mod.build(self.root, self.project_name, instructions=prompt_mod.SUB_INSTRUCTIONS[kind],
                                  memory=memory_mod.for_prompt(self.s.project_id, prompt))
        specs = [t for t in tb.specs() if t["function"]["name"] in allowed]
        msgs: list[dict] = [{"role": "user", "content": prompt}]
        steps, last_text = 0, ""
        max_turns = int(self.cfg.get("sub_max_turns", 30))
        try:
            for _ in range(max_turns):
                if self._cancel.is_set():
                    break
                payload = {"messages": [{"role": "system", "content": system}, *msgs],
                           "tools": specs, "tool_choice": "auto", "stream": True}
                if self.model:
                    payload["model"] = self.model
                text, reasoning, calls = self._stream(payload, "", quiet=True)
                last_text = text or last_text
                msg: dict = {"role": "assistant", "content": text or ""}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if calls:
                    msg["tool_calls"] = calls
                msgs.append(msg)
                if not calls:
                    report = text.strip() or "(the sub-agent finished without a report)"
                    self.emit({"type": "tool_result", "id": eid, "status": "ok", "output": clip(report, 8000),
                               "extra": {"type": kind, "steps": steps}})
                    return f"Report from {kind} sub-agent ({steps} tool calls):\n{clip(report, 20000)}"
                for call in calls:
                    out = self._handle(call, parent=eid, toolbox=tb, allowed=allowed)
                    steps += 1
                    msgs.append({"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"], "content": out})
                    if self._cancel.is_set():
                        break
        except AgentError as e:
            self.emit({"type": "tool_result", "id": eid, "status": "error", "output": str(e), "extra": {"type": kind, "steps": steps}})
            return f"ERROR: the sub-agent failed: {e}"
        if self._cancel.is_set():
            self.emit({"type": "tool_result", "id": eid, "status": "denied", "output": "أُلغي", "extra": {"type": kind, "steps": steps}})
            return "Cancelled by the user."
        note = f"The sub-agent stopped after {max_turns} turns without finishing. Its last notes:\n{last_text}"
        self.emit({"type": "tool_result", "id": eid, "status": "error", "output": clip(note, 8000), "extra": {"type": kind, "steps": steps}})
        return note

    def _ask(self, cid: str, name: str, args: dict, danger: str | None = None) -> str:
        ev = threading.Event()
        with self._lk:
            self._pending[cid] = {"event": ev, "decision": "deny"}
        self.emit({"type": "tool", "id": cid, "status": "waiting"})
        self.emit({"type": "tool", "id": cid, "danger": danger} if danger else {"type": "tool", "id": cid})
        self.emit({"type": "permission", "id": cid, "name": name, "summary": describe(name, args), "danger": danger})
        ev.wait(PERMISSION_TIMEOUT)
        with self._lk:
            p = self._pending.pop(cid, {"decision": "deny"})
        return p["decision"] if ev.is_set() else "deny"

    def pending(self) -> list[str]:
        with self._lk:
            return list(self._pending)

    # checkpoints, verification gates and self-review
    def _snapshot(self, path) -> None:
        try:
            p = resolve(self.root, str(path or ""))
        except PathError:
            return
        rel = relpath(self.root, p)
        if rel in self.snap:
            return
        if p.is_file():
            size = p.stat().st_size
            if size > SNAPSHOT_FILE_LIMIT or self.snap_bytes + size > SNAPSHOT_TOTAL_LIMIT:
                self.snap_complete = False
                return
            self.snap[rel] = p.read_bytes()
            self.snap_bytes += size
        elif not p.exists():
            self.snap[rel] = None

    def _current(self, rel: str) -> bytes | None:
        p = self.root / rel
        return p.read_bytes() if p.is_file() else None

    def _changed_files(self) -> list[dict]:
        out = []
        for rel, before in self.snap.items():
            after = self._current(rel)
            if before == after:
                continue
            status = "created" if before is None else "deleted" if after is None else "modified"
            a = (before or b"").decode("utf-8", "replace").splitlines()
            b = (after or b"").decode("utf-8", "replace").splitlines()
            added = removed = 0
            for ln in difflib.unified_diff(a, b, lineterm="", n=0):
                if ln.startswith("+") and not ln.startswith("+++"):
                    added += 1
                elif ln.startswith("-") and not ln.startswith("---"):
                    removed += 1
            out.append({"path": rel, "status": status, "added": added, "removed": removed})
        return sorted(out, key=lambda f: f["path"])

    def _diff_text(self, limit: int = 60_000) -> str:
        parts = []
        for rel, before in sorted(self.snap.items()):
            after = self._current(rel)
            if before == after:
                continue
            a = (before or b"").decode("utf-8", "replace").splitlines()
            b = (after or b"").decode("utf-8", "replace").splitlines()
            parts.append("\n".join(difflib.unified_diff(a, b, f"a/{rel}", f"b/{rel}", lineterm="", n=3)))
        return clip("\n\n".join(parts), limit)

    def _finish_check(self) -> str | None:
        if self._cancel.is_set() or self.nudges >= 4:
            return None
        changed = [f["path"] for f in self._changed_files()] if self.last_change >= 0 else []
        if self.verify and changed and self.last_verify < self.last_change and self.verify_nudged_at != self.last_change:
            self.verify_nudged_at = self.last_change
            self.nudges += 1
            from .prompt import detect_checks
            checks = detect_checks(self.root)
            hint = f" (this project defines: {', '.join(checks)})" if checks else ""
            files = ", ".join(changed[:8]) + (" …" if len(changed) > 8 else "")
            self.emit({"type": "check", "gate": "verify", "text": "الوكيل عدّل ملفات ولسه ماتأكدش إنها شغالة — رجّعته يتحقق قبل ما يخلّص."})
            return VERIFY_NUDGE.format(files=files, hint=hint)
        open_items = [t for t in self.tools.todos if t["status"] != "completed"]
        if open_items and not self.plan_nudged:
            self.plan_nudged = True
            self.nudges += 1
            self.emit({"type": "check", "gate": "plan", "text": "فيه بنود في الخطة لسه ماخلصتش — رجّعته يكمّلها أو يحدّث الخطة."})
            return PLAN_NUDGE.format(items="\n".join(f"- [{t['status']}] {t['content']}" for t in open_items))
        if self.review and changed and self.reviewed_at < self.last_change:
            self.reviewed_at = self.last_change
            findings = self._review()
            if findings:
                self.nudges += 1
                return REVIEW_NUDGE.format(findings=findings)
        return None

    def _review(self) -> str | None:
        diff = self._diff_text()
        if not diff.strip():
            return None
        self.emit({"type": "check", "gate": "review", "text": "مراجعة ذاتية: مراجع مستقل بيقرا كل التعديلات ويدور على أخطاء…"})
        req = {"messages": [{"role": "system", "content": REVIEW_SYSTEM},
                            {"role": "user", "content": f"Task given to the agent:\n{clip(self.message, 4000)}\n\nDiff:\n{diff}\n\n"
                                                        "If there are no real defects reply exactly NO_ISSUES. Otherwise reply with a short "
                                                        "numbered list; each item: file:line — the problem — why it matters."}],
               "stream": False, "max_tokens": 2000, "temperature": 0.2}
        if self.model:
            req["model"] = self.model
        try:
            status, data = self.state.router.complete(req)
            text = (data["choices"][0]["message"]["content"] or "").strip() if status == 200 else ""
        except Exception:
            text = ""
        if not text:
            self.emit({"type": "notice", "text": "تعذّرت المراجعة الذاتية (لم يرد النموذج)."})
            return None
        ok = "NO_ISSUES" in text.upper()[:40] or text.strip().upper().rstrip(".") == "NO_ISSUES"
        self.emit({"type": "review", "id": _new_id("v_"), "ok": ok,
                   "text": "المراجعة لم تجد مشاكل حقيقية." if ok else text[:6000]})
        return None if ok else text[:6000]

    def _emit_changes(self) -> None:
        if not self.snap:
            return
        files = self._changed_files()
        if not files:
            return
        undoable = self.snap_complete
        if undoable:
            d = sessions_dir() / f"{self.s.id}.cp" / self.run_id
            d.mkdir(parents=True, exist_ok=True)
            manifest = {}
            for i, (rel, before) in enumerate(self.snap.items()):
                entry = {"existed": before is not None}
                if before is not None:
                    (d / f"{i}.bin").write_bytes(before)
                    entry["blob"] = f"{i}.bin"
                manifest[rel] = entry
            (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), "utf-8")
        self.emit({"type": "changes", "id": _new_id("c_"), "run_id": self.run_id, "files": files, "undoable": undoable})

    # long-term memory
    def _extract_memories(self) -> None:
        if not self.auto_memory or self.step < 3 or self._cancel.is_set():
            return
        with self.s.lock:
            run_msgs = self.s.messages[getattr(self, "_turn_start", 0):]
        transcript = clip("\n\n".join(self._render(m) for m in run_msgs), 40_000)
        existing = memory_mod.load(self.s.project_id)
        known = "\n".join(f"- {i['text']}" for i in existing[-60:]) or "(none)"
        req = {"messages": [
            {"role": "system", "content": "You maintain the long-term memory of a software project for an AI engineer who will work on it again later."},
            {"role": "user", "content":
                "From this work session, extract at most 4 durable, non-obvious lessons worth remembering for FUTURE sessions on this "
                "project: commands that build/test/run it, conventions, architecture decisions, user preferences, pitfalls. Skip anything "
                "already in memory, anything obvious from the code, temporary task progress, and secrets.\n\n"
                f"Already in memory:\n{known}\n\nSession:\n{transcript}\n\n"
                'Reply with ONLY a JSON array like [{"text": "...", "kind": "command"}] using kinds fact, decision, preference, command, '
                "gotcha — or [] if nothing is worth saving."}],
               "stream": False, "max_tokens": 800, "temperature": 0.2}
        if self.model:
            req["model"] = self.model
        try:
            status, data = self.state.router.complete(req)
            raw = data["choices"][0]["message"]["content"] if status == 200 else ""
        except Exception:
            return
        m = re.search(r"\[[\s\S]*\]", raw or "")
        if not m:
            return
        try:
            items = json.loads(m.group(0))
        except ValueError:
            return
        saved = []
        from .tools import SECRET_VALUE
        for it in items[:4] if isinstance(items, list) else []:
            if not isinstance(it, dict) or SECRET_VALUE.search(str(it.get("text", ""))):
                continue
            try:
                item, created = memory_mod.add(self.s.project_id, it.get("text", ""), it.get("kind", "fact"), source="auto")
            except ValueError:
                continue
            if created:
                saved.append({"text": item["text"], "kind": item["kind"]})
        if saved:
            self.emit({"type": "memory", "id": _new_id("m_"), "items": saved})

    # context management
    def _estimate(self, messages: list[dict]) -> int:
        return int(len(json.dumps(messages, ensure_ascii=False)) / 3.2)

    def _maybe_compact(self, system: str) -> None:
        budget = int(self.cfg.get("context_tokens", 120_000))
        s = self.s
        with s.lock:
            msgs = list(s.messages)
        if self._estimate(msgs) + len(system) // 3 < budget * 0.75:
            return
        # keep a recent tail that starts at a user message (never split a tool call from its results)
        keep_from = None
        for i in range(len(msgs) - 1, 0, -1):
            if msgs[i].get("role") == "user" and self._estimate(msgs[i:]) < budget * 0.35:
                keep_from = i
            elif keep_from is not None and self._estimate(msgs[i:]) >= budget * 0.35:
                break
        if keep_from is None:
            self._trim_tool_outputs(msgs, budget)
            return
        head, tail = msgs[:keep_from], msgs[keep_from:]
        transcript = clip("\n\n".join(self._render(m) for m in head), 300_000)
        req = {"messages": [
            {"role": "system", "content": "You compress an engineering session so another engineer can continue it with no other context."},
            {"role": "user", "content": "Summarize this agent session. Keep: the user's goals and constraints, decisions made, "
                                        "files created or changed (paths) and why, commands run and their outcomes, errors still open, "
                                        "and the exact next steps. Be dense and factual; no filler.\n\n" + transcript}],
               "stream": False, "max_tokens": 3000}
        if self.model:
            req["model"] = self.model
        try:
            status, data = self.state.router.complete(req)
            summary = data["choices"][0]["message"]["content"] if status == 200 else ""
        except Exception:
            summary = ""
        if not summary:
            self._trim_tool_outputs(msgs, budget)
            return
        new = [{"role": "user", "content": f"[Summary of the earlier part of this session]\n{summary}"},
               {"role": "assistant", "content": "Understood. I have the context and will continue from here."}, *tail]
        with s.lock:
            s.messages = new
        self.emit({"type": "notice", "text": "تم تلخيص الجزء الأقدم من المحادثة تلقائيًا للحفاظ على الذاكرة."})

    def _trim_tool_outputs(self, msgs: list[dict], budget: int) -> None:
        changed = False
        for m in msgs[:-6]:
            if m.get("role") == "tool" and len(m.get("content", "")) > 1500:
                m["content"] = clip(m["content"], 1500)
                changed = True
            if self._estimate(msgs) < budget * 0.7:
                break
        if changed:
            with self.s.lock:
                self.s.messages = msgs

    @staticmethod
    def _render(m: dict) -> str:
        role = m.get("role")
        if role == "tool":
            return f"[tool result {m.get('name', '')}]\n{clip(str(m.get('content', '')), 3000)}"
        out = f"[{role}]\n{m.get('content') or ''}"
        for c in m.get("tool_calls") or []:
            out += f"\n→ call {c['function']['name']}({clip(c['function'].get('arguments', ''), 1500)})"
        return out


def undo_run(session: AgentSession, run_id: str) -> list[str]:
    """Put every file a run changed back to how it was before that run."""
    if not re.fullmatch(r"r_[0-9a-f]{12}", run_id or ""):
        raise KeyError(run_id)
    if session.run and session.run.alive():
        raise AgentError("أوقف الوكيل الأول قبل التراجع")
    d = sessions_dir() / f"{session.id}.cp" / run_id
    mf = d / "manifest.json"
    if not mf.is_file():
        raise KeyError(run_id)
    root = Path(projects.get(session.project_id)["root"])
    restored = []
    for rel, entry in json.loads(mf.read_text("utf-8")).items():
        p = resolve(root, rel)
        if entry["existed"]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes((d / entry["blob"]).read_bytes())
        elif p.is_file():
            p.unlink()
        restored.append(rel)
    with session.lock:
        apply_event(session.log, {"type": "reverted", "run_id": run_id})
        session.read_state = {}
        session.updated = _now()
    shutil.rmtree(d, ignore_errors=True)
    session.save()
    return restored


def start_run(session: AgentSession, state, message: str, **opts) -> Run:
    with session.lock:
        if session.run and session.run.alive():
            raise AgentError("الوكيل يعمل بالفعل في هذه الجلسة")
        run = Run(session, state, message, **opts)
        session.run = run
    return run
