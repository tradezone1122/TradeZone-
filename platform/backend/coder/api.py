"""HTTP API for the coding agent (/api/coder/*).

The agent can edit files and run commands, so every route is guarded:
- off unless `agent.enabled` is true in config or UP_AGENT=1;
- only answers requests whose Host is a local name (blocks DNS-rebinding pages);
- rejects cross-site requests: a mismatched Origin, and any state-changing request without the
  custom `X-Unified-Agent: 1` header (which a foreign page cannot send without a CORS preflight
  that this server never approves).
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
from urllib.parse import urlparse

from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from . import agent, projects
from . import memory as memory_mod
from . import extensions as ext
from . import mcp as mcp_mod
from . import search as search_mod
from .projects import PathError

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _cfg(state) -> dict:
    return state.cfg.get("agent", {}) or {}


def enabled(state) -> bool:
    return bool(_cfg(state).get("enabled")) or os.environ.get("UP_AGENT") == "1"


def _err(msg: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": {"message": msg}}, status_code=status)


def _host_ok(request: Request, state) -> bool:
    host = request.headers.get("host", "")
    name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
    allowed = LOCAL_HOSTS | {h.lower() for h in _cfg(state).get("allowed_hosts", [])}
    return name.lower() in allowed


def guard(request: Request, state, need_enabled: bool = True) -> JSONResponse | None:
    if not _host_ok(request, state):
        return _err("host not allowed for the agent API", 403)
    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc.lower() != request.headers.get("host", "").lower():
        return _err("cross-origin request refused", 403)
    if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-unified-agent") != "1":
        return _err("missing X-Unified-Agent header", 403)
    if need_enabled and not enabled(state):
        return _err("the coding agent is disabled: set \"agent\": {\"enabled\": true} in config/platform.json or run with UP_AGENT=1", 403)
    return None


async def _json(request: Request) -> dict:
    try:
        b = await request.json()
    except ValueError:
        raise PathError("invalid JSON body")
    if not isinstance(b, dict):
        raise PathError("JSON object expected")
    return b


def _sse(ev: dict) -> bytes:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()


def _user(request: Request) -> dict | None:
    """The signed-in user when accounts are on; None in single-user mode."""
    return getattr(request.state, "user", None)


def _owns(user: dict | None, rec: dict) -> bool:
    return user is None or user.get("role") == "admin" or rec.get("owner") == user.get("name")


def _project(request: Request, pid: str) -> dict:
    rec = projects.get(pid)
    if not _owns(_user(request), rec):
        raise KeyError(pid)  # reported as 404: do not reveal other users' projects
    return rec


def _session(request: Request, sid: str):
    s = agent.get_session(sid)
    _project(request, s.project_id)
    return s


def routes(get_state):
    def wrap(fn, need_enabled=True):
        async def handler(request: Request):
            state = get_state()
            if (bad := guard(request, state, need_enabled)):
                return bad
            user = _user(request)
            if need_enabled and user and user.get("role") != "admin" and not _cfg(state).get("allow_members"):
                return _err("the coding agent is limited to admins (set agent.allow_members to open it to members)", 403)
            try:
                return await fn(request, state)
            except KeyError:
                return _err("not found", 404)
            except PathError as e:
                return _err(str(e), 400)
            except agent.AgentError as e:
                return _err(str(e), 409)
        return handler

    async def status(request, state):
        c = _cfg(state)
        user = _user(request)
        usable = enabled(state) and (user is None or user.get("role") == "admin" or bool(c.get("allow_members")))
        return JSONResponse({"enabled": usable, "modes": list(agent.MODES), "sandbox": c.get("sandbox", "local"),
                             "can_link_folders": bool(c.get("allowed_roots")) and (user is None or user.get("role") == "admin"),
                             "max_upload_mb": int(c.get("max_upload_mb", 200))})

    async def project_list(request, state):
        user = _user(request)
        return JSONResponse({"projects": [p for p in projects.list_projects() if _owns(user, p)]})

    async def project_create(request, state):
        b = await _json(request)
        user = _user(request)
        if b.get("path") and user and user.get("role") != "admin":
            return _err("only admins can link folders from the server's disk", 403)
        rec = projects.create(b.get("name", ""), b.get("path") or None, _cfg(state).get("allowed_roots", []),
                              owner=user.get("name") if user else None)
        return JSONResponse(rec, status_code=201)

    async def project_delete(request, state):
        rec = _project(request, request.path_params["pid"])
        return JSONResponse({"deleted": projects.delete(rec["id"])})

    async def project_upload(request, state):
        rec = _project(request, request.path_params["pid"])
        limit = int(_cfg(state).get("max_upload_mb", 200)) << 20
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > limit:
                return _err("upload too large", 413)
        from pathlib import Path
        n = await asyncio.to_thread(projects.extract_zip, Path(rec["root"]), bytes(body), limit * 4)
        return JSONResponse({"files": n})

    async def project_download(request, state):
        from pathlib import Path
        rec = _project(request, request.path_params["pid"])
        data = await asyncio.to_thread(projects.zip_dir, Path(rec["root"]))
        safe = "".join(ch for ch in rec["name"] if ch.isalnum() or ch in "-_ ").strip() or "project"
        return Response(data, media_type="application/zip",
                        headers={"Content-Disposition": f"attachment; filename=\"{safe.encode('ascii', 'ignore').decode() or 'project'}.zip\"; filename*=UTF-8''{rec['id']}.zip"})

    async def project_tree(request, state):
        from pathlib import Path
        rec = _project(request, request.path_params["pid"])
        return JSONResponse({"root": rec["name"], "entries": projects.tree(Path(rec["root"]))})

    async def project_file(request, state):
        from pathlib import Path
        rec = _project(request, request.path_params["pid"])
        p = projects.resolve(Path(rec["root"]), request.query_params.get("path", ""))
        if not p.is_file():
            return _err("not a file", 404)
        data = p.read_bytes()[: 2 << 20]
        if b"\x00" in data[:8192]:
            return JSONResponse({"path": request.query_params["path"], "binary": True, "size": p.stat().st_size})
        return JSONResponse({"path": request.query_params["path"], "binary": False,
                             "content": data.decode("utf-8", "replace"), "size": p.stat().st_size})

    async def memory_list(request, state):
        rec = _project(request, request.path_params["pid"])
        return JSONResponse({"memories": memory_mod.load(rec["id"])})

    async def memory_add(request, state):
        rec = _project(request, request.path_params["pid"])
        b = await _json(request)
        try:
            item, created = memory_mod.add(rec["id"], b.get("text", ""), b.get("kind", "fact"), source="user")
        except ValueError as e:
            return _err(str(e))
        return JSONResponse({"memory": item, "created": created}, status_code=201 if created else 200)

    async def memory_edit(request, state):
        rec = _project(request, request.path_params["pid"])
        b = await _json(request)
        try:
            return JSONResponse({"memory": memory_mod.update(rec["id"], request.path_params["mid"], b.get("text"), b.get("kind"))})
        except ValueError as e:
            return _err(str(e))

    async def memory_delete(request, state):
        rec = _project(request, request.path_params["pid"])
        return JSONResponse({"deleted": memory_mod.delete(rec["id"], request.path_params["mid"])})

    async def project_extensions(request, state):
        from pathlib import Path as _P
        rec = _project(request, request.path_params["pid"])
        root = _P(rec["root"])
        hooks, skipped = ext.load_hooks(root, _cfg(state), bool(rec.get("trusted_hooks")))
        servers = _cfg(state).get("mcp_servers") or {}
        mcp = []
        if servers:
            for srv in await asyncio.to_thread(mcp_mod.MANAGER.ensure, servers):
                mcp.append({"name": srv.name, "tools": len(srv.tools), "trust": srv.trust, "error": srv.error})
        return JSONResponse({
            "commands": [{"name": n, "description": c["description"], "builtin": c["builtin"]} for n, c in ext.commands(root).items()],
            "agents": [{"name": n, "description": a["description"], "tools": a["tools"]} for n, a in ext.custom_agents(root).items()],
            "hooks": {"project_file": ext.project_hooks_file(root).is_file(), "trusted": bool(rec.get("trusted_hooks")),
                      "active": {e: len(v) for e, v in hooks.items()}},
            "mcp": mcp, "search": bool(search_mod.make_search(_cfg(state)))})

    async def project_update(request, state):
        rec = _project(request, request.path_params["pid"])
        user = _user(request)
        b = await _json(request)
        if "trusted_hooks" in b:
            if user and user.get("role") != "admin":
                return _err("only admins can allow a project's hooks to run commands", 403)
            rec = projects.set_flag(rec["id"], "trusted_hooks", bool(b["trusted_hooks"]))
        return JSONResponse(rec)

    async def session_list(request, state):
        user = _user(request)
        mine = {p["id"] for p in projects.list_projects() if _owns(user, p)}
        return JSONResponse({"sessions": [x for x in agent.list_sessions(request.query_params.get("project"))
                                          if x["project_id"] in mine]})

    async def session_create(request, state):
        b = await _json(request)
        _project(request, str(b.get("project_id", "")))
        s = agent.create_session(str(b.get("project_id", "")))
        return JSONResponse(s.public(), status_code=201)

    async def session_get(request, state):
        s = _session(request, request.path_params["sid"])
        d = s.public()
        d["pending"] = s.run.pending() if s.run and s.run.alive() else []
        return JSONResponse(d)

    async def session_delete(request, state):
        s = _session(request, request.path_params["sid"])
        return JSONResponse({"deleted": agent.delete_session(s.id)})

    async def _stream(run: agent.Run, q: queue.Queue):
        try:
            while True:
                try:
                    ev = await asyncio.to_thread(q.get, True, 15)
                except queue.Empty:
                    if not run.alive():
                        yield _sse({"type": "end", "status": run.status})
                        return
                    yield b": keep-alive\n\n"
                    continue
                yield _sse(ev)
                if ev.get("type") == "end":
                    return
        finally:
            run.unsubscribe(q)

    async def session_run(request, state):
        s = _session(request, request.path_params["sid"])
        b = await _json(request)
        message = str(b.get("message", "")).strip()
        if not message or len(message) > 200_000:
            return _err("message must be 1-200000 characters")
        from pathlib import Path as _P
        rec = _project(request, s.project_id)
        expanded, cmd = ext.expand_command(_P(rec["root"]), message)
        attempts = max(1, min(int(b.get("attempts") or 1), 4))
        if attempts > 1 and str(b.get("mode")) != "auto":
            return _err("المحاولات المتعددة بتحتاج الوضع «تلقائي بالكامل» لأن المحاولات بتشتغل بالتوازي من غير ما تستناك", 400)
        run = agent.start_run(s, state, expanded, display=message if cmd else None, attempts=attempts,
                              mode=str(b.get("mode", "ask")),
                              model=b.get("model") or None, effort=b.get("effort") or None,
                              verify=b.get("verify"), review=b.get("review"), auto_memory=b.get("memory"))
        q = run.subscribe()
        run.start()
        return StreamingResponse(_stream(run, q), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def session_events(request, state):
        s = _session(request, request.path_params["sid"])
        if not (s.run and s.run.alive()):
            return _err("no active run", 404)
        q = s.run.subscribe()
        return StreamingResponse(_stream(s.run, q), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def session_permission(request, state):
        s = _session(request, request.path_params["sid"])
        b = await _json(request)
        ok = bool(s.run and s.run.decide(str(b.get("id", "")), str(b.get("decision", "deny"))))
        return JSONResponse({"ok": ok}, status_code=200 if ok else 404)

    async def session_undo(request, state):
        s = _session(request, request.path_params["sid"])
        b = await _json(request)
        restored = await asyncio.to_thread(agent.undo_run, s, str(b.get("run_id", "")))
        return JSONResponse({"restored": restored})

    async def session_cancel(request, state):
        s = _session(request, request.path_params["sid"])
        if s.run and s.run.alive():
            s.run.cancel()
            return JSONResponse({"cancelled": True})
        return JSONResponse({"cancelled": False})

    P = "/api/coder"
    return [
        Route(f"{P}/status", wrap(status, need_enabled=False)),
        Route(f"{P}/projects", wrap(project_list)),
        Route(f"{P}/projects", wrap(project_create), methods=["POST"]),
        Route(f"{P}/projects/{{pid}}", wrap(project_delete), methods=["DELETE"]),
        Route(f"{P}/projects/{{pid}}/upload", wrap(project_upload), methods=["POST"]),
        Route(f"{P}/projects/{{pid}}/download", wrap(project_download)),
        Route(f"{P}/projects/{{pid}}/tree", wrap(project_tree)),
        Route(f"{P}/projects/{{pid}}/file", wrap(project_file)),
        Route(f"{P}/projects/{{pid}}/extensions", wrap(project_extensions)),
        Route(f"{P}/projects/{{pid}}", wrap(project_update), methods=["PATCH"]),
        Route(f"{P}/projects/{{pid}}/memory", wrap(memory_list)),
        Route(f"{P}/projects/{{pid}}/memory", wrap(memory_add), methods=["POST"]),
        Route(f"{P}/projects/{{pid}}/memory/{{mid}}", wrap(memory_edit), methods=["PATCH"]),
        Route(f"{P}/projects/{{pid}}/memory/{{mid}}", wrap(memory_delete), methods=["DELETE"]),
        Route(f"{P}/sessions", wrap(session_list)),
        Route(f"{P}/sessions", wrap(session_create), methods=["POST"]),
        Route(f"{P}/sessions/{{sid}}", wrap(session_get)),
        Route(f"{P}/sessions/{{sid}}", wrap(session_delete), methods=["DELETE"]),
        Route(f"{P}/sessions/{{sid}}/run", wrap(session_run), methods=["POST"]),
        Route(f"{P}/sessions/{{sid}}/events", wrap(session_events)),
        Route(f"{P}/sessions/{{sid}}/permission", wrap(session_permission), methods=["POST"]),
        Route(f"{P}/sessions/{{sid}}/cancel", wrap(session_cancel), methods=["POST"]),
        Route(f"{P}/sessions/{{sid}}/undo", wrap(session_undo), methods=["POST"]),
    ]
