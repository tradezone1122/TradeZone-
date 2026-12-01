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


def routes(get_state):
    def wrap(fn, need_enabled=True):
        async def handler(request: Request):
            state = get_state()
            if (bad := guard(request, state, need_enabled)):
                return bad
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
        return JSONResponse({"enabled": enabled(state), "modes": list(agent.MODES),
                             "can_link_folders": bool(c.get("allowed_roots")),
                             "max_upload_mb": int(c.get("max_upload_mb", 200))})

    async def project_list(request, state):
        return JSONResponse({"projects": projects.list_projects()})

    async def project_create(request, state):
        b = await _json(request)
        rec = projects.create(b.get("name", ""), b.get("path") or None, _cfg(state).get("allowed_roots", []))
        return JSONResponse(rec, status_code=201)

    async def project_delete(request, state):
        return JSONResponse({"deleted": projects.delete(request.path_params["pid"])})

    async def project_upload(request, state):
        rec = projects.get(request.path_params["pid"])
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
        rec = projects.get(request.path_params["pid"])
        data = await asyncio.to_thread(projects.zip_dir, Path(rec["root"]))
        safe = "".join(ch for ch in rec["name"] if ch.isalnum() or ch in "-_ ").strip() or "project"
        return Response(data, media_type="application/zip",
                        headers={"Content-Disposition": f"attachment; filename=\"{safe.encode('ascii', 'ignore').decode() or 'project'}.zip\"; filename*=UTF-8''{rec['id']}.zip"})

    async def project_tree(request, state):
        from pathlib import Path
        rec = projects.get(request.path_params["pid"])
        return JSONResponse({"root": rec["name"], "entries": projects.tree(Path(rec["root"]))})

    async def project_file(request, state):
        from pathlib import Path
        rec = projects.get(request.path_params["pid"])
        p = projects.resolve(Path(rec["root"]), request.query_params.get("path", ""))
        if not p.is_file():
            return _err("not a file", 404)
        data = p.read_bytes()[: 2 << 20]
        if b"\x00" in data[:8192]:
            return JSONResponse({"path": request.query_params["path"], "binary": True, "size": p.stat().st_size})
        return JSONResponse({"path": request.query_params["path"], "binary": False,
                             "content": data.decode("utf-8", "replace"), "size": p.stat().st_size})

    async def memory_list(request, state):
        rec = projects.get(request.path_params["pid"])
        return JSONResponse({"memories": memory_mod.load(rec["id"])})

    async def memory_add(request, state):
        rec = projects.get(request.path_params["pid"])
        b = await _json(request)
        try:
            item, created = memory_mod.add(rec["id"], b.get("text", ""), b.get("kind", "fact"), source="user")
        except ValueError as e:
            return _err(str(e))
        return JSONResponse({"memory": item, "created": created}, status_code=201 if created else 200)

    async def memory_edit(request, state):
        rec = projects.get(request.path_params["pid"])
        b = await _json(request)
        try:
            return JSONResponse({"memory": memory_mod.update(rec["id"], request.path_params["mid"], b.get("text"), b.get("kind"))})
        except ValueError as e:
            return _err(str(e))

    async def memory_delete(request, state):
        rec = projects.get(request.path_params["pid"])
        return JSONResponse({"deleted": memory_mod.delete(rec["id"], request.path_params["mid"])})

    async def session_list(request, state):
        return JSONResponse({"sessions": agent.list_sessions(request.query_params.get("project"))})

    async def session_create(request, state):
        b = await _json(request)
        s = agent.create_session(str(b.get("project_id", "")))
        return JSONResponse(s.public(), status_code=201)

    async def session_get(request, state):
        s = agent.get_session(request.path_params["sid"])
        d = s.public()
        d["pending"] = s.run.pending() if s.run and s.run.alive() else []
        return JSONResponse(d)

    async def session_delete(request, state):
        return JSONResponse({"deleted": agent.delete_session(request.path_params["sid"])})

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
        s = agent.get_session(request.path_params["sid"])
        b = await _json(request)
        message = str(b.get("message", "")).strip()
        if not message or len(message) > 200_000:
            return _err("message must be 1-200000 characters")
        run = agent.start_run(s, state, message, mode=str(b.get("mode", "ask")),
                              model=b.get("model") or None, effort=b.get("effort") or None,
                              verify=b.get("verify"), review=b.get("review"), auto_memory=b.get("memory"))
        q = run.subscribe()
        run.start()
        return StreamingResponse(_stream(run, q), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def session_events(request, state):
        s = agent.get_session(request.path_params["sid"])
        if not (s.run and s.run.alive()):
            return _err("no active run", 404)
        q = s.run.subscribe()
        return StreamingResponse(_stream(s.run, q), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def session_permission(request, state):
        s = agent.get_session(request.path_params["sid"])
        b = await _json(request)
        ok = bool(s.run and s.run.decide(str(b.get("id", "")), str(b.get("decision", "deny"))))
        return JSONResponse({"ok": ok}, status_code=200 if ok else 404)

    async def session_undo(request, state):
        s = agent.get_session(request.path_params["sid"])
        b = await _json(request)
        restored = await asyncio.to_thread(agent.undo_run, s, str(b.get("run_id", "")))
        return JSONResponse({"restored": restored})

    async def session_cancel(request, state):
        s = agent.get_session(request.path_params["sid"])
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
