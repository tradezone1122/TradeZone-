"""The coding agent: a tool-using loop over any OpenAI-compatible model, with live events,
per-call permission prompts, retries, cancellation and automatic context compaction.

One AgentSession = one conversation in one project. A session has at most one active Run;
the Run executes in a background thread and broadcasts events to any number of listeners
(SSE connections), so a browser can disconnect and reattach without stopping the work.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path

from .. import settings
from ..router import RouteError
from . import prompt as prompt_mod
from . import projects
from .tools import EXEC, META, NET, READ, WRITE, Toolbox, clip, describe

MODES = {
    "ask":   {READ, META},                # ask before edits, commands and web access
    "edits": {READ, META, WRITE},         # edits run, commands and web ask
    "auto":  {READ, META, WRITE, EXEC, NET},
}
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
PERMISSION_TIMEOUT = 30 * 60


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
                item.update({k: ev[k] for k in ("status", "args", "name") if k in ev})
                break
        else:
            log.append({"kind": "tool", "id": ev["id"], "name": ev["name"], "args": ev.get("args", {}),
                        "status": ev.get("status", "running"), "output": "", "extra": {}})
    elif t == "tool_result":
        for item in reversed(log):
            if item.get("id") == ev["id"]:
                item.update({"status": ev["status"], "output": ev.get("output", ""), "extra": ev.get("extra", {})})
                break
    elif t in ("notice", "error"):
        log.append({"kind": t, "id": ev.get("id") or _new_id("n_"), "text": ev["text"]})
    return log


# ── run ──────────────────────────────────────────────────────────────────────

class Run:
    def __init__(self, session: AgentSession, state, message: str, mode: str = "ask",
                 model: str | None = None, effort: str | None = None):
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
        self.tools = Toolbox(self.root, self.cfg, on_todos=self._on_todos, secret_env_names=secret_names)
        self.tools.read_state = dict(session.read_state)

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
        system = prompt_mod.build(self.root, self.project_name)
        max_turns = int(self.cfg.get("max_turns", 60))
        for _ in range(max_turns):
            if self._cancel.is_set():
                return
            self._maybe_compact(system)
            payload = {"messages": [{"role": "system", "content": system}, *s.messages],
                       "tools": self.tools.specs(), "tool_choice": "auto", "stream": True}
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
                return
            for call in calls:
                result = self._handle(call)
                with s.lock:
                    s.messages.append({"role": "tool", "tool_call_id": call["id"],
                                       "name": call["function"]["name"], "content": result})
                if self._cancel.is_set():
                    self._close_unanswered(calls)
                    return
            s.save()
        self.emit({"type": "notice", "text": f"توقف الوكيل بعد {max_turns} خطوة (الحد الأقصى). اكتب «كمّل» ليستمر."})

    def _close_unanswered(self, calls: list) -> None:
        """Every tool call needs a tool reply or the next request is rejected by the API."""
        with self.s.lock:
            answered = {m.get("tool_call_id") for m in self.s.messages if m.get("role") == "tool"}
            for c in calls:
                if c["id"] not in answered:
                    self.s.messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                                            "content": "Cancelled by the user before this ran."})

    # model call
    def _stream(self, payload: dict, aid: str) -> tuple[str, str, list]:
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
                    if rc:
                        if not started:
                            self.emit({"type": "assistant_start", "id": aid})
                            started = True
                        reasoning.append(rc)
                        self.emit({"type": "reasoning", "id": aid, "delta": rc})
                    if d.get("content"):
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

    def _handle(self, call: dict) -> str:
        cid = call["id"]
        name = call["function"]["name"]
        raw = call["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw) if raw.strip() else {}
        except ValueError as e:
            self.emit({"type": "tool", "id": cid, "name": name, "args": {"_raw": raw[:2000]}, "status": "running"})
            msg = f"Arguments were not valid JSON ({e}). Send the call again with valid JSON."
            self.emit({"type": "tool_result", "id": cid, "status": "error", "output": msg})
            return msg
        kind = self.tools.kind(name)
        self.emit({"type": "tool", "id": cid, "name": name, "args": args, "status": "running"})
        if kind is None:
            res_text = f"Unknown tool {name!r}. Available tools: {', '.join(self.tools.names())}"
            self.emit({"type": "tool_result", "id": cid, "status": "error", "output": res_text})
            return res_text
        if kind not in MODES[self.mode] and self._always_key(name, args) not in self.s.always:
            decision = self._ask(cid, name, args)
            if decision == "deny":
                note = ("The user did not allow this action. Do not retry it; continue another way or ask the user."
                        if not self._cancel.is_set() else "Cancelled by the user.")
                self.emit({"type": "tool_result", "id": cid, "status": "denied", "output": ""})
                return note
            if decision == "always":
                self.s.always.add(self._always_key(name, args))
            self.emit({"type": "tool", "id": cid, "status": "running"})
        res = self.tools.run(name, args)
        self.emit({"type": "tool_result", "id": cid, "status": "ok" if res.ok else "error",
                   "output": clip(res.output, 6000), "extra": res.extra})
        return res.output if res.ok else f"ERROR: {res.output}"

    def _ask(self, cid: str, name: str, args: dict) -> str:
        ev = threading.Event()
        with self._lk:
            self._pending[cid] = {"event": ev, "decision": "deny"}
        self.emit({"type": "tool", "id": cid, "status": "waiting"})
        self.emit({"type": "permission", "id": cid, "name": name, "summary": describe(name, args)})
        ev.wait(PERMISSION_TIMEOUT)
        with self._lk:
            p = self._pending.pop(cid, {"decision": "deny"})
        return p["decision"] if ev.is_set() else "deny"

    def pending(self) -> list[str]:
        with self._lk:
            return list(self._pending)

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


def start_run(session: AgentSession, state, message: str, **opts) -> Run:
    with session.lock:
        if session.run and session.run.alive():
            raise AgentError("الوكيل يعمل بالفعل في هذه الجلسة")
        run = Run(session, state, message, **opts)
        session.run = run
    return run
