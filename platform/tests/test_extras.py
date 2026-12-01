"""Agent extras: multi_edit, plan mode, background commands, hooks, custom agents and slash commands, MCP servers
(a FAKE stdio server written here), web search (a FAKE SearXNG), and parallel best-of-N attempts."""
import json, os, sys, textwrap, threading, time
from pathlib import Path

import pytest, requests
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from conftest import serve
from test_coder import H, coder, model, new_project, run_stream  # noqa: F401  (fixtures)


# ── tools ────────────────────────────────────────────────────────────────────

def test_multi_edit_is_all_or_nothing(tmp_path):
    from backend.coder.tools import Toolbox
    (tmp_path / "a.py").write_text("x = 1\ny = 2\nz = 3\n")
    tb = Toolbox(tmp_path)
    tb.run("read_file", {"path": "a.py"})
    r = tb.run("multi_edit", {"path": "a.py", "edits": [{"old_string": "x = 1", "new_string": "x = 10"},
                                                        {"old_string": "nope", "new_string": "q"}]})
    assert not r.ok and "edit 2" in r.output and (tmp_path / "a.py").read_text() == "x = 1\ny = 2\nz = 3\n"
    r = tb.run("multi_edit", {"path": "a.py", "edits": [{"old_string": "x = 1", "new_string": "x = 10"},
                                                        {"old_string": "x = 10\ny", "new_string": "x = 11\ny"},
                                                        {"old_string": "z = 3", "new_string": "z = 30"}]})
    assert r.ok and (tmp_path / "a.py").read_text() == "x = 11\ny = 2\nz = 30\n" and "Syntax check: OK" in r.output


def test_background_commands(tmp_path):
    from backend.coder.tools import Toolbox, BACKGROUND
    tb = Toolbox(tmp_path, bg_key="sess1")
    r = tb.run("bg_start", {"command": "for i in 1 2 3; do echo tick $i; sleep 0.1; done; sleep 30"})
    bid = r.extra["id"]
    assert r.ok and r.extra["running"]
    time.sleep(0.6)
    out = tb.run("bg_output", {"id": bid})
    assert "tick 3" in out.output and "[running]" in out.output
    assert not Toolbox(tmp_path, bg_key="other").run("bg_output", {"id": bid}).ok  # other sessions cannot see it
    assert tb.run("bg_stop", {"id": bid}).ok
    assert "exited" in tb.run("bg_output", {"id": bid}).output
    tb.run("bg_start", {"command": "sleep 30"})
    assert BACKGROUND.stop_all("sess1") == 2


# ── modes, hooks, custom agents, commands ────────────────────────────────────

def test_plan_mode_explores_but_never_changes(coder):
    url, _, model, _ = coder
    _, root, sid = new_project(url, {"a.py": "x = 1\n"})
    model.script += [{"calls": [("read_file", {"path": "a.py"}),
                                ("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}),
                                ("run_command", {"command": "touch made.txt"})]},
                     {"text": "## الخطة\n1. غيّر x في a.py\n\nموافق؟"}]
    evs = run_stream(url, sid, "خطط لتغيير x", mode="plan")
    assert not [e for e in evs if e["type"] == "permission"]  # refused without asking
    assert [e["status"] for e in evs if e["type"] == "tool_result"] == ["ok", "denied", "denied"]
    assert (root / "a.py").read_text() == "x = 1\n" and not (root / "made.txt").exists()
    assert "PLAN MODE" in model.requests[0]["messages"][0]["content"]
    assert not [e for e in evs if e["type"] in ("check", "changes")] and evs[-1]["status"] == "done"


def test_hooks_block_report_and_send_back(coder):
    url, _, model, _ = coder
    p, root, sid = new_project(url, {"a.py": "x = 1\n", ".unified/hooks.json": json.dumps({
        "pre_tool": [{"match": "run_command", "command": "grep -q forbidden && { echo 'no forbidden commands' >&2; exit 2; } || exit 0"}],
        "post_tool": [{"match": "edit_file|write_file", "command": "echo formatted $UNIFIED_FILE"}],
        "stop": [{"command": "if [ -f .stop_ok ]; then exit 0; fi; touch .stop_ok; echo 'lint failed: add a docstring' >&2; exit 2"}]})})
    script = [{"calls": [("read_file", {"path": "a.py"}), ("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}),
                         ("run_command", {"command": "echo forbidden"}), ("run_command", {"command": "python3 -c 'import a'"})]},
              {"text": "done"}]
    model.script += json.loads(json.dumps(script))
    evs = run_stream(url, sid, "go", mode="auto")
    assert any("متوقفة" in e.get("text", "") for e in evs if e["type"] == "notice")  # untrusted project: hooks skipped
    assert not any(e["type"] == "tool_result" and e["status"] == "denied" for e in evs)
    r = requests.patch(f"{url}/api/coder/projects/{p['id']}", json={"trusted_hooks": True}, headers=H)
    assert r.json()["trusted_hooks"] is True
    (root / "a.py").write_text("x = 1\n")
    model.script += json.loads(json.dumps(script)) + [{"text": "added docstring, done"}]
    evs = run_stream(url, sid, "go again", mode="auto")
    results = [e for e in evs if e["type"] == "tool_result"]
    assert any(e["status"] == "denied" and "no forbidden commands" in e["output"] for e in results)
    assert any("formatted a.py" in e["output"] for e in results)
    assert any(e["type"] == "check" and e.get("gate") == "hook" for e in evs)
    last_user = [m["content"] for m in model.requests[-1]["messages"] if m["role"] == "user"][-1]
    assert "lint failed: add a docstring" in last_user
    ext = requests.get(f"{url}/api/coder/projects/{p['id']}/extensions").json()
    assert ext["hooks"] == {"project_file": True, "trusted": True, "active": {"pre_tool": 1, "post_tool": 1, "stop": 1}}


def test_custom_agents_and_slash_commands(coder):
    url, _, model, _ = coder
    p, root, sid = new_project(url, {
        "app.py": "API_KEY = 'x'\n",
        ".unified/agents/security.md": "---\ndescription: finds security problems\ntools: read_file, grep, run_command\n---\nYou audit code for security issues. MARK-SEC",
        ".unified/commands/audit.md": "---\ndescription: full security audit\n---\nAudit $ARGUMENTS for hard-coded secrets and report them."})
    ext = requests.get(f"{url}/api/coder/projects/{p['id']}/extensions").json()
    assert {c["name"] for c in ext["commands"]} >= {"audit", "review", "test", "init", "explain"}
    assert ext["agents"] == [{"name": "security", "description": "finds security problems", "tools": ["read_file", "grep", "run_command"]}]
    model.script += [{"calls": [("task", {"description": "audit", "type": "security", "prompt": "check app.py"})]},
                     {"text": "found a hard-coded key in app.py:1"}]
    model.sub["check app.py"] = [{"calls": [("grep", {"pattern": "API_KEY"}), ("edit_file", {"path": "app.py", "old_string": "x", "new_string": "y"})]},
                                 {"text": "app.py:1 hard-coded API_KEY"}]
    evs = run_stream(url, sid, "/audit app.py", mode="auto")
    assert evs[0] == {"type": "user", "id": evs[0]["id"], "text": "/audit app.py"}  # the user sees what they typed
    assert "Audit app.py for hard-coded secrets" in model.requests[0]["messages"][-1]["content"]  # the model gets the expansion
    task_enum = next(t for t in model.requests[0]["tools"] if t["function"]["name"] == "task")["function"]["parameters"]["properties"]["type"]["enum"]
    assert task_enum == ["explore", "worker", "security"]
    sub = next(r for r in model.requests if "MARK-SEC" in r["messages"][0]["content"])
    assert {t["function"]["name"] for t in sub["tools"]} == {"read_file", "grep", "run_command"}
    assert any("not available here" in e.get("output", "") for e in evs if e["type"] == "tool_result")  # edit not in its tools
    assert (root / "app.py").read_text() == "API_KEY = 'x'\n"


# ── MCP ──────────────────────────────────────────────────────────────────────

FAKE_MCP = textwrap.dedent('''
    import json, sys
    def send(m): sys.stdout.write(json.dumps(m) + "\\n"); sys.stdout.flush()
    print("fake mcp server starting (a log line on stdout)", flush=True)
    for line in sys.stdin:
        m = json.loads(line)
        if "id" not in m or "method" not in m:
            continue  # notifications and replies to our own requests get no reply
        meth, mid = m["method"], m["id"]
        if meth == "initialize":
            send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "hi"}})
            send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"})
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake"}}})
        elif meth == "tools/list":
            if not m["params"].get("cursor"):
                send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "echo", "description": "echo text",
                      "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}], "nextCursor": "p2"}})
            else:
                send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "fail", "description": "always fails", "inputSchema": {"type": "object"}}]}})
        elif meth == "tools/call":
            a = m["params"]
            if a["name"] == "fail":
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "it broke"}], "isError": True}})
            else:
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "echo: " + a["arguments"]["text"]}]}})
        elif isinstance(m.get("id"), str):
            pass
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "nope"}})
''')


@pytest.fixture()
def fake_mcp(tmp_path):
    f = tmp_path / "fake_mcp.py"
    f.write_text(FAKE_MCP)
    return {"command": [sys.executable, str(f)]}


def test_mcp_client_handles_a_real_protocol_exchange(fake_mcp):
    from backend.coder.mcp import McpServer
    s = McpServer("fake", fake_mcp)
    s.connect()
    try:
        assert [t["name"] for t in s.tools] == ["echo", "fail"]  # both pages
        assert s.call("echo", {"text": "سلام"}) == (True, "echo: سلام")
        assert s.call("fail", {}) == (False, "it broke")
    finally:
        s.close()


def test_agent_uses_mcp_tools_with_permission(coder, fake_mcp):
    url, A, model, _ = coder
    from backend.coder.mcp import MANAGER
    A.S.cfg["agent"]["mcp_servers"] = {"fake": fake_mcp}
    try:
        _, _, sid = new_project(url)
        model.script += [{"calls": [("mcp__fake__echo", {"text": "hello"})]}, {"text": "ok"}]
        asked = []

        def on_event(ev):
            if ev["type"] == "permission":
                asked.append(ev["name"])
                requests.post(f"{url}/api/coder/sessions/{sid}/permission", json={"id": ev["id"], "decision": "allow"}, headers=H)
        evs = run_stream(url, sid, "use the echo tool", mode="ask", on_event=on_event)
        assert asked == ["mcp__fake__echo"]
        assert [e["output"] for e in evs if e["type"] == "tool_result"] == ["echo: hello"]
        assert "mcp__fake__echo" in {t["function"]["name"] for t in model.requests[0]["tools"]}
        A.S.cfg["agent"]["mcp_servers"] = {"fake": {**fake_mcp, "trust": True}}
        model.script += [{"calls": [("mcp__fake__echo", {"text": "again"})]}, {"text": "ok"}]
        asked.clear()
        run_stream(url, sid, "again", mode="ask", on_event=on_event)
        assert asked == []  # trusted servers run without prompting
    finally:
        A.S.cfg["agent"].pop("mcp_servers", None)
        MANAGER.close_all()


def test_web_search_via_searxng(tmp_path):
    async def search(r):
        return JSONResponse({"results": [{"title": "Python 3.13 released", "url": "https://python.org/x", "content": "news " + r.query_params["q"]}]})
    srv, base = serve(Starlette(routes=[Route("/search", search)]))
    try:
        from backend.coder.search import make_search
        assert make_search({}) is None and make_search({"search": {"provider": "brave", "api_key_env": "NOPE_KEY"}}) is None
        res = make_search({"search": {"provider": "searxng", "url": base}})("latest python")
        assert res.ok and "Python 3.13 released" in res.output and "https://python.org/x" in res.output and "news latest python" in res.output
    finally:
        srv.should_exit = True


# ── parallel attempts ────────────────────────────────────────────────────────

def test_parallel_attempts_keep_the_one_that_passes(tmp_path):
    """Three attempts get different answers (the fake model tells them apart by their copy's path):
    a1 writes a wrong fix, a2 the right one, a3 changes nothing. Only a2's change reaches the project."""
    reqs = []

    async def chat(r):
        b = await r.json()
        reqs.append(b)
        msgs = b["messages"]
        tools = [m for m in msgs if m["role"] == "tool"]
        if not b.get("stream"):
            return JSONResponse({"choices": [{"message": {"content": "1"}}]})
        if not tools:
            calls = [("run_command", {"command": "pwd"})]
            text = ""
        elif len(tools) == 1:
            which = tools[0]["content"].strip().splitlines()[-1].rsplit("/", 1)[-1]
            fixes = {"a1": "return a * b", "a2": "return a + b"}
            calls = [] if which not in fixes else [
                ("read_file", {"path": "calc.py"}),
                ("edit_file", {"path": "calc.py", "old_string": "return a - b", "new_string": fixes[which]})]
            text = "" if calls else f"attempt {which}: nothing to change"
        else:
            calls, text = [], "attempt finished"

        def gen():
            if text:
                yield f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\n".encode()
            for i, (n, a) in enumerate(calls):
                yield f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [{'index': i, 'id': f'c{len(tools)}{i}', 'type': 'function', 'function': {'name': n, 'arguments': json.dumps(a)}}]}}]})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    async def models(r):
        return JSONResponse({"data": [{"id": "m"}]})
    up, up_url = serve(Starlette(routes=[Route("/v1/models", models), Route("/v1/chat/completions", chat, methods=["POST"])]))
    import importlib
    os.environ["UP_STORAGE"] = str(tmp_path / "st")
    try:
        from backend import settings
        importlib.reload(settings)
        from backend.coder import agent, projects
        from backend.router import Router

        class St:
            pass
        st = St()
        st.cfg = settings.load()
        st.cfg["upstreams"] = [{"name": "m", "base_url": up_url + "/v1", "models": ["*"]}]
        st.cfg["agent"].update({"verify": False, "review": False, "auto_memory": False})
        st.router = Router(st.cfg)
        rec = projects.create("calc")
        root = Path(rec["root"])
        (root / "calc.py").write_text("def add(a, b):\n    return a - b\n")
        (root / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
        (root / "node_modules").mkdir()
        (root / "node_modules" / "big.js").write_text("x")
        sess = agent.create_session(rec["id"])
        run = agent.start_run(sess, st, "fix add", attempts=3, mode="auto")
        q = run.subscribe()
        run.start()
        run._thread.join(timeout=120)
        evs = []
        while not q.empty():
            evs.append(q.get())
        assert evs[-1] == {"type": "end", "status": "done"}
        card = [e for e in evs if e["type"] == "attempts"][-1]["items"]
        by = {c["i"]: c for c in card}
        assert by[2].get("winner") and by[2]["checks"] == "1/1" and by[1]["checks"] == "0/1" and by[3]["changed"] == 0
        assert (root / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"
        final = [e for e in evs if e["type"] == "text"][-1]["delta"]
        assert "اخترت المحاولة 2 من 3" in final and "1/1" in final
        ch = [e for e in evs if e["type"] == "changes"][0]
        assert ch["files"] == [{"path": "calc.py", "status": "modified", "added": 1, "removed": 1}]
        assert (root / "node_modules" / "big.js").read_text() == "x" and not (root / "node_modules").is_symlink()
        agent.undo_run(sess, ch["run_id"])
        assert (root / "calc.py").read_text() == "def add(a, b):\n    return a - b\n"
        assert not list(Path("/tmp").glob("unified-attempts-*"))  # temporary copies are cleaned up
    finally:
        up.should_exit = True
        os.environ.pop("UP_STORAGE", None)
