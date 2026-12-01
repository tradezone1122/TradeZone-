"""Coding agent: tools, projects, API guards and the full agent loop against a scripted model.

TEST FIXTURE ONLY: `ScriptedModel` is a fake OpenAI-compatible server that replays a script of
streamed replies (text, reasoning and tool calls split across chunks)."""
import io, json, os, threading, time, zipfile
from pathlib import Path

import pytest, requests
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from conftest import serve

H = {"X-Unified-Agent": "1"}


class ScriptedModel:
    def __init__(self):
        self.script, self.requests, self.lock = [], [], threading.Lock()

    def app(self):
        async def models(r):
            return JSONResponse({"data": [{"id": "scripted", "object": "model"}]})

        async def chat(r):
            body = await r.json()
            with self.lock:
                self.requests.append(body)
                step = self.script.pop(0) if self.script else {"text": "done"}
            if step.get("status"):
                return JSONResponse({"error": {"message": step["message"]}}, status_code=step["status"])
            if not body.get("stream"):
                return JSONResponse({"choices": [{"message": {"role": "assistant", "content": step.get("text", "")}}]})

            def gen():
                if step.get("reasoning"):
                    for part in (step["reasoning"][:5], step["reasoning"][5:]):
                        yield f"data: {json.dumps({'choices': [{'delta': {'reasoning_content': part}}]})}\n\n".encode()
                if step.get("text"):
                    t = step["text"]
                    for part in (t[: len(t) // 2], t[len(t) // 2:]):
                        yield f"data: {json.dumps({'choices': [{'delta': {'content': part}}]})}\n\n".encode()
                for i, (name, args) in enumerate(step.get("calls", [])):
                    a = json.dumps(args) if not isinstance(args, str) else args
                    first = {"index": i, "id": f"call_{len(self.requests)}_{i}", "type": "function",
                             "function": {"name": name, "arguments": a[: len(a) // 2]}}
                    yield f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [first]}}]})}\n\n".encode()
                    rest = {"index": i, "function": {"arguments": a[len(a) // 2:]}}
                    yield f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [rest]}}]})}\n\n".encode()
                    if step.get("slow"):
                        time.sleep(step["slow"])
                yield b"data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")

        return Starlette(routes=[Route("/v1/models", models), Route("/v1/chat/completions", chat, methods=["POST"])])


@pytest.fixture(scope="module")
def model():
    m = ScriptedModel()
    srv, url = serve(m.app())
    m.url = url
    yield m
    srv.should_exit = True


@pytest.fixture()
def coder(tmp_path, monkeypatch, model):
    monkeypatch.setenv("UP_STORAGE", str(tmp_path / "storage"))
    import importlib
    from backend import settings, store
    importlib.reload(settings)
    store.reset_for_tests()
    store.STORAGE = settings.STORAGE
    from backend import app as A
    A.settings = settings
    from backend.coder import agent
    agent._sessions.clear()
    cfg = settings.load()
    cfg["upstreams"] = [{"name": "m", "base_url": model.url + "/v1", "models": ["*"]}]
    cfg["default_model"] = "scripted"
    cfg["agent"].update({"enabled": True, "allowed_roots": [str(tmp_path / "linkable")]})
    from backend.rag import Rag
    A.init(cfg, Rag(tmp_path / "rag"))
    srv, url = serve(A.build())
    model.script.clear()
    model.requests.clear()
    yield url, A, model, tmp_path
    srv.should_exit = True


def events(resp):
    out = []
    for line in resp.iter_lines():
        if line.startswith(b"data: "):
            out.append(json.loads(line[6:]))
    return out


def run_stream(url, sid, message, mode="ask", on_event=None):
    r = requests.post(f"{url}/api/coder/sessions/{sid}/run", json={"message": message, "mode": mode},
                      headers=H, stream=True, timeout=30)
    assert r.status_code == 200, r.text
    evs = []
    for line in r.iter_lines():
        if not line.startswith(b"data: "):
            continue
        ev = json.loads(line[6:])
        evs.append(ev)
        if on_event:
            on_event(ev)
        if ev["type"] == "end":
            break
    return evs


def new_project(url, files=None):
    p = requests.post(f"{url}/api/coder/projects", json={"name": "demo"}, headers=H).json()
    root = Path(p["root"])
    for name, text in (files or {}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    s = requests.post(f"{url}/api/coder/sessions", json={"project_id": p["id"]}, headers=H).json()
    return p, root, s["id"]


# ── tools ────────────────────────────────────────────────────────────────────

def test_tools_stay_inside_project_and_edit_safely(tmp_path):
    from backend.coder.tools import Toolbox
    root = tmp_path / "proj"; root.mkdir()
    (root / "a.py").write_text("x = 1\ny = 2\nx = 1\n")
    outside = tmp_path / "secret.txt"; outside.write_text("top secret")
    (root / "link").symlink_to(outside)
    tb = Toolbox(root)
    for bad in ("../secret.txt", str(outside), "link", "sub/../../secret.txt"):
        r = tb.run("read_file", {"path": bad})
        assert not r.ok and "outside the project" in r.output, bad
    r = tb.run("edit_file", {"path": "a.py", "old_string": "y = 2", "new_string": "y = 3"})
    assert not r.ok and "read_file" in r.output
    assert tb.run("read_file", {"path": "a.py"}).ok
    r = tb.run("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 9"})
    assert not r.ok and "2 times" in r.output
    r = tb.run("edit_file", {"path": "a.py", "old_string": "y = 2", "new_string": "y = 3"})
    assert r.ok and "+1" in r.output and r.extra["diff"].count("+y = 3") == 1
    assert (root / "a.py").read_text() == "x = 1\ny = 3\nx = 1\n"
    time.sleep(0.01); (root / "a.py").write_text("changed outside\n")
    r = tb.run("edit_file", {"path": "a.py", "old_string": "changed", "new_string": "c"})
    assert not r.ok and "changed since you read it" in r.output
    r = tb.run("write_file", {"path": "a.py", "content": "new"})
    assert not r.ok
    r = tb.run("write_file", {"path": "pkg/new.py", "content": "print('hi')\n"})
    assert r.ok and r.extra["created"] and (root / "pkg/new.py").exists()
    r = tb.run("edit_file", {"path": "pkg/new.py", "old_string": "hi", "new_string": "hey"})
    assert r.ok, r.output  # writing counts as knowing the file


def test_search_tools_and_listing(tmp_path):
    from backend.coder.tools import Toolbox
    root = tmp_path / "p"; (root / "src").mkdir(parents=True); (root / "node_modules/x").mkdir(parents=True)
    (root / "src/main.py").write_text("def handler():\n    return 42\n")
    (root / "node_modules/x/i.js").write_text("def handler")
    tb = Toolbox(root)
    g = tb.run("grep", {"pattern": r"def handler"})
    assert g.ok and "src/main.py:1:" in g.output and "node_modules" not in g.output
    assert tb.run("glob", {"pattern": "**/*.py"}).output.strip() == "src/main.py"
    ls = tb.run("list_files", {})
    assert "src/" in ls.output and "main.py" in ls.output and "node_modules/ (skipped)" in ls.output
    assert not tb.run("grep", {"pattern": "("}).ok


def test_run_command_hides_secrets_and_times_out(tmp_path, monkeypatch):
    from backend.coder.tools import Toolbox
    monkeypatch.setenv("KIMI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("CUSTOM_UPSTREAM", "also-hidden")
    monkeypatch.setenv("HARMLESS_VAR", "visible")
    tb = Toolbox(tmp_path, {"command_timeout": 2}, secret_env_names=["CUSTOM_UPSTREAM"])
    r = tb.run("run_command", {"command": "env; pwd; exit 3"})
    assert not r.ok and r.output.startswith("exit code: 3")
    assert "sk-should-not-leak" not in r.output and "also-hidden" not in r.output and "visible" in r.output
    assert str(tmp_path) in r.output
    t0 = time.time()
    r = tb.run("run_command", {"command": "sleep 30", "timeout": 30})
    assert r.extra["timed_out"] and time.time() - t0 < 10


def test_web_fetch_blocks_local_networks_and_todos_validate(tmp_path):
    from backend.coder.tools import Toolbox
    tb = Toolbox(tmp_path)
    for url in ("http://127.0.0.1:1/", "http://localhost/", "file:///etc/passwd", "http://10.0.0.1/"):
        r = tb.run("web_fetch", {"url": url})
        assert not r.ok, url
    got = []
    tb.on_todos = got.append
    r = tb.run("todo_write", {"todos": [{"content": "a", "status": "completed"}, {"content": "b", "status": "in_progress"}]})
    assert r.ok and "1/2" in r.output and got[-1][1]["status"] == "in_progress"
    assert not tb.run("todo_write", {"todos": [{"content": "a", "status": "nope"}]}).ok


def test_zip_upload_blocks_escapes_and_bombs(tmp_path):
    from backend.coder import projects
    root = tmp_path / "r"; root.mkdir()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("app/main.py", "print(1)")
        z.writestr("app/node_modules/big.js", "x")
    assert projects.extract_zip(root, buf.getvalue(), 1 << 20) == 1
    assert (root / "main.py").read_text() == "print(1)"
    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(projects.PathError):
        projects.extract_zip(root, evil.getvalue(), 1 << 20)
    assert not (tmp_path / "escape.txt").exists()
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("zeros.bin", b"\0" * (3 << 20))
    with pytest.raises(projects.PathError):
        projects.extract_zip(root, bomb.getvalue(), 1 << 20)


# ── API guards ───────────────────────────────────────────────────────────────

def test_api_guards(coder):
    url, A, _, tmp = coder
    assert requests.post(f"{url}/api/coder/projects", json={"name": "x"}).status_code == 403
    assert requests.post(f"{url}/api/coder/projects", json={"name": "x"},
                         headers={**H, "Origin": "https://evil.example"}).status_code == 403
    assert requests.get(f"{url}/api/coder/projects", headers={"Host": "evil.example"}).status_code == 403
    assert requests.post(f"{url}/api/coder/projects", json={"name": "x"}, headers=H).status_code == 201
    r = requests.post(f"{url}/api/coder/projects", json={"name": "x", "path": "/etc"}, headers=H)
    assert r.status_code == 400 and "allowed_roots" in r.json()["error"]["message"]
    (tmp / "linkable" / "repo").mkdir(parents=True)
    r = requests.post(f"{url}/api/coder/projects", json={"name": "x", "path": str(tmp / "linkable" / "repo")}, headers=H)
    assert r.status_code == 201 and r.json()["managed"] is False
    A.S.cfg["agent"]["enabled"] = False
    os.environ.pop("UP_AGENT", None)
    assert requests.get(f"{url}/api/coder/projects").status_code == 403
    assert requests.get(f"{url}/api/coder/status").json()["enabled"] is False


# ── agent loop ───────────────────────────────────────────────────────────────

def test_agent_explores_edits_asks_and_verifies(coder):
    url, _, model, _ = coder
    p, root, sid = new_project(url, {"calc.py": "def add(a, b):\n    return a - b\n"})
    model.script += [
        {"reasoning": "need to look first", "text": "أشوف الملفات.",
         "calls": [("list_files", {}), ("read_file", {"path": "calc.py"})]},
        {"calls": [("todo_write", {"todos": [{"content": "fix add", "status": "in_progress"},
                                             {"content": "verify", "status": "pending"}]}),
                   ("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})]},
        {"calls": [("run_command", {"command": "python3 -c 'import calc; print(calc.add(2, 3))'"})]},
        {"text": "صلحت الدالة وتأكدت إنها بترجع 5."},
    ]

    def on_event(ev):
        if ev["type"] == "permission":
            assert ev["name"] == "run_command" and "calc.add" in ev["summary"]
            r = requests.post(f"{url}/api/coder/sessions/{sid}/permission", json={"id": ev["id"], "decision": "allow"}, headers=H)
            assert r.json()["ok"]

    evs = run_stream(url, sid, "صلّح دالة add", mode="edits", on_event=on_event)
    assert evs[-1] == {"type": "end", "status": "done"}
    assert (root / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"
    results = {e["id"]: e for e in evs if e["type"] == "tool_result"}
    cmd = [e for e in evs if e["type"] == "tool" and e.get("name") == "run_command"][0]
    assert results[cmd["id"]]["status"] == "ok" and "exit code: 0\n5" in results[cmd["id"]]["output"]
    edit = [e for e in evs if e["type"] == "tool" and e.get("name") == "edit_file"][0]
    assert "+    return a + b" in results[edit["id"]]["extra"]["diff"]
    assert any(e["type"] == "todos" for e in evs) and any(e["type"] == "reasoning" for e in evs)
    # the model saw every tool result, with matching ids, and the system prompt describes the project
    last = model.requests[-1]["messages"]
    assert last[0]["role"] == "system" and "calc.py" in last[0]["content"]
    tool_msgs = [m for m in last if m["role"] == "tool"]
    call_ids = [c["id"] for m in last if m.get("tool_calls") for c in m["tool_calls"]]
    assert [m["tool_call_id"] for m in tool_msgs] == call_ids and len(call_ids) == 5
    assert model.requests[0]["tools"] and model.requests[0]["tool_choice"] == "auto"
    # persisted, reloadable log
    s = requests.get(f"{url}/api/coder/sessions/{sid}").json()
    kinds = [i["kind"] for i in s["log"]]
    assert kinds[0] == "user" and kinds.count("tool") == 5 and s["log"][-1]["text"].startswith("صلحت")
    assert s["todos"][0]["content"] == "fix add" and not s["running"]
    from backend.coder import agent
    agent._sessions.clear()  # simulate a restart: read back from disk
    assert requests.get(f"{url}/api/coder/sessions/{sid}").json()["log"] == s["log"]


def test_denied_permission_is_reported_to_model(coder):
    url, _, model, _ = coder
    _, root, sid = new_project(url, {"a.txt": "hello\n"})
    model.script += [{"calls": [("run_command", {"command": "rm a.txt"})]}, {"text": "تمام، مش هحذف."}]
    evs = run_stream(url, sid, "احذف الملف", on_event=lambda ev: ev["type"] == "permission" and requests.post(
        f"{url}/api/coder/sessions/{sid}/permission", json={"id": ev["id"], "decision": "deny"}, headers=H))
    assert (root / "a.txt").exists()
    assert [e for e in evs if e["type"] == "tool_result"][0]["status"] == "denied"
    tool_reply = [m for m in model.requests[-1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "did not allow" in tool_reply


def test_always_allow_remembers_command(coder):
    url, _, model, _ = coder
    _, _, sid = new_project(url)
    model.script += [{"calls": [("run_command", {"command": "echo one"})]},
                     {"calls": [("run_command", {"command": "echo two"})]}, {"text": "ok"}]
    asked = []

    def on_event(ev):
        if ev["type"] == "permission":
            asked.append(ev["summary"])
            requests.post(f"{url}/api/coder/sessions/{sid}/permission", json={"id": ev["id"], "decision": "always"}, headers=H)
    run_stream(url, sid, "go", on_event=on_event)
    assert asked == ["echo one"]


def test_cancel_while_waiting_keeps_history_valid(coder):
    url, _, model, _ = coder
    _, _, sid = new_project(url)
    model.script += [{"calls": [("run_command", {"command": "echo a"}), ("run_command", {"command": "echo b"})]}]
    evs = run_stream(url, sid, "go", on_event=lambda ev: ev["type"] == "permission" and requests.post(
        f"{url}/api/coder/sessions/{sid}/cancel", headers=H))
    assert evs[-1]["status"] == "cancelled"
    model.script += [{"text": "back"}]
    evs = run_stream(url, sid, "continue")
    assert evs[-1]["status"] == "done"
    msgs = model.requests[-1]["messages"]
    calls = [c["id"] for m in msgs if m.get("tool_calls") for c in m["tool_calls"]]
    replies = [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert sorted(calls) == sorted(replies) and len(calls) == 2


def test_model_errors_and_bad_tool_args(coder):
    url, _, model, _ = coder
    _, _, sid = new_project(url)
    model.script += [{"status": 401, "message": "Invalid Authentication"}]
    evs = run_stream(url, sid, "hi")
    err = [e for e in evs if e["type"] == "error"][0]["text"]
    assert "401" in err and "Invalid Authentication" in err and evs[-1]["status"] == "error"
    model.script += [{"calls": [("read_file", "{not json")]}, {"calls": [("no_such_tool", {})]}, {"text": "ok"}]
    evs = run_stream(url, sid, "again")
    statuses = [e["status"] for e in evs if e["type"] == "tool_result"]
    assert statuses == ["error", "error"] and evs[-1]["status"] == "done"
    replies = [m["content"] for m in model.requests[-1]["messages"] if m["role"] == "tool"]
    assert "not valid JSON" in replies[0] and "Unknown tool" in replies[1]


def test_context_is_compacted_when_large(coder):
    url, A, model, _ = coder
    A.S.cfg["agent"]["context_tokens"] = 3000
    _, root, sid = new_project(url, {"big.txt": "line of text that is fairly long\n" * 400})
    model.script += [{"calls": [("read_file", {"path": "big.txt"})]}, {"text": "read it"}]
    run_stream(url, sid, "read big.txt", mode="auto")
    model.script += [{"text": "SUMMARY: user wanted big.txt read; done."}, {"text": "continuing"}]
    evs = run_stream(url, sid, "next step")
    assert any(e["type"] == "notice" and "تلخيص" in e["text"] for e in evs)
    sent = model.requests[-1]["messages"]
    assert any("SUMMARY: user wanted" in str(m.get("content")) for m in sent)
    assert not any(m["role"] == "tool" for m in sent)


def test_one_run_at_a_time_and_project_download(coder):
    url, _, model, _ = coder
    p, root, sid = new_project(url, {"src/a.py": "a = 1\n"})
    model.script += [{"calls": [("run_command", {"command": "echo x"})]}]
    r = requests.post(f"{url}/api/coder/sessions/{sid}/run", json={"message": "x"}, headers=H, stream=True)
    for line in r.iter_lines():
        if b'"permission"' in line:
            break
    r2 = requests.post(f"{url}/api/coder/sessions/{sid}/run", json={"message": "y"}, headers=H)
    assert r2.status_code == 409
    assert requests.get(f"{url}/api/coder/sessions/{sid}").json()["pending"]
    requests.post(f"{url}/api/coder/sessions/{sid}/cancel", headers=H)
    r.close()
    z = zipfile.ZipFile(io.BytesIO(requests.get(f"{url}/api/coder/projects/{p['id']}/download").content))
    assert z.read("src/a.py") == b"a = 1\n"
    tree = requests.get(f"{url}/api/coder/projects/{p['id']}/tree").json()["entries"]
    assert {"path": "src/a.py", "type": "file", "size": 6} in tree
    f = requests.get(f"{url}/api/coder/projects/{p['id']}/file", params={"path": "../../etc/passwd"})
    assert f.status_code == 400
