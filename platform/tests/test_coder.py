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
        self.sub: dict[str, list] = {}  # sub-agent scripts, keyed by a marker in the sub-agent's prompt

    def app(self):
        async def models(r):
            return JSONResponse({"data": [{"id": "scripted", "object": "model"}]})

        async def chat(r):
            body = await r.json()
            msgs = body.get("messages", [])
            is_sub = bool(msgs) and msgs[0].get("role") == "system" and "sub-agent working for a lead engineer" in msgs[0]["content"]
            with self.lock:
                self.requests.append(body)
                if is_sub:
                    key = next((k for k in self.sub if k in msgs[1]["content"]), None)
                    step = self.sub[key].pop(0) if key and self.sub[key] else {"text": "report"}
                else:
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
    cfg["agent"].update({"enabled": True, "review": False, "auto_memory": False, "allowed_roots": [str(tmp_path / "linkable")]})
    from backend.rag import Rag
    A.init(cfg, Rag(tmp_path / "rag"))
    srv, url = serve(A.build())
    model.script.clear()
    model.requests.clear()
    model.sub.clear()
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
        {"calls": [("run_command", {"command": "python3 -c 'import calc; print(calc.add(2, 3))'"}),
                   ("todo_write", {"todos": [{"content": "fix add", "status": "completed"},
                                             {"content": "verify", "status": "completed"}]})]},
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
    assert [m["tool_call_id"] for m in tool_msgs] == call_ids and len(call_ids) == 6
    assert model.requests[0]["tools"] and model.requests[0]["tool_choice"] == "auto"
    # persisted, reloadable log
    s = requests.get(f"{url}/api/coder/sessions/{sid}").json()
    kinds = [i["kind"] for i in s["log"]]
    final = [i for i in s["log"] if i["kind"] == "assistant"][-1]
    assert kinds[0] == "user" and kinds.count("tool") == 6 and final["text"].startswith("صلحت")
    assert "check" not in kinds  # verified and plan completed: no automatic nudges were needed
    assert s["log"][-1]["kind"] == "changes" and s["log"][-1]["files"] == [
        {"path": "calc.py", "status": "modified", "added": 1, "removed": 1}]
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
    assert "not valid JSON" in replies[0] and "not available" in replies[1]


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


# ── phase 2: verification, self-review, undo ─────────────────────────────────

def test_syntax_check_after_edit(tmp_path):
    from backend.coder.tools import Toolbox
    tb = Toolbox(tmp_path)
    r = tb.run("write_file", {"path": "a.py", "content": "def f(:\n    pass\n"})
    assert r.ok and "Syntax check FAILED" in r.output and "line 1" in r.output and r.extra["check"]["ok"] is False
    r = tb.run("write_file", {"path": "b.json", "content": '{"a": 1}'})
    assert "Syntax check: OK" in r.output
    r = tb.run("write_file", {"path": "c.json", "content": '{"a": }'})
    assert "FAILED" in r.output
    assert "check" not in tb.run("write_file", {"path": "notes.txt", "content": "x"}).extra


def test_detects_project_checks(tmp_path):
    from backend.coder.prompt import detect_checks, build
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "echo \"Error: no test specified\" && exit 1",
                                                                    "lint": "eslint .", "build": "tsc"}}))
    (tmp_path / "tests").mkdir(); (tmp_path / "tests" / "test_x.py").write_text("")
    (tmp_path / "Makefile").write_text("all:\n\ttrue\ntest:\n\tpytest\n")
    assert detect_checks(tmp_path) == ["npm run lint", "npm run build", "python3 -m pytest -q", "make test"]
    assert "- npm run lint" in build(tmp_path, "p")


def test_unverified_changes_and_open_plan_are_sent_back(coder):
    url, _, model, _ = coder
    _, root, sid = new_project(url, {"a.py": "x = 1\n"})
    model.script += [
        {"calls": [("read_file", {"path": "a.py"}), ("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}),
                   ("todo_write", {"todos": [{"content": "edit", "status": "completed"}, {"content": "test", "status": "pending"}]})]},
        {"text": "خلصت"},                                   # tries to finish without verifying
        {"calls": [("run_command", {"command": "python3 -c 'import a; print(a.x)'"})]},
        {"text": "خلصت وتأكدت"},                            # still has an open plan item
        {"calls": [("todo_write", {"todos": [{"content": "edit", "status": "completed"}, {"content": "test", "status": "completed"}]})]},
        {"text": "تمام"},
    ]
    evs = run_stream(url, sid, "change x", mode="auto")
    checks = [e["text"] for e in evs if e["type"] == "check"]
    assert len(checks) == 2 and "يتحقق" in checks[0] and "الخطة" in checks[1]
    users = [m["content"] for m in model.requests[2]["messages"] if m["role"] == "user"]
    assert "[Automatic check]" in users[-1] and "a.py" in users[-1]
    users = [m["content"] for m in model.requests[4]["messages"] if m["role"] == "user"]
    assert "unfinished items" in users[-1] and "[pending] test" in users[-1]
    assert evs[-1]["status"] == "done" and len(model.requests) == 6


def test_self_review_findings_go_back_to_agent(coder):
    url, A, model, _ = coder
    A.S.cfg["agent"]["review"] = True
    _, root, sid = new_project(url, {"m.py": "def div(a, b):\n    return a / b\n"})
    model.script += [
        {"calls": [("read_file", {"path": "m.py"}),
                   ("edit_file", {"path": "m.py", "old_string": "return a / b", "new_string": "return a // b"}),
                   ("run_command", {"command": "python3 -m py_compile m.py"})]},
        {"text": "done"},
        {"text": "1. m.py:2 — integer division changes results for floats — breaks div(1, 2)."},  # reviewer (non-stream)
        {"calls": [("read_file", {"path": "m.py"}),
                   ("edit_file", {"path": "m.py", "old_string": "return a // b", "new_string": "return a / b if b else 0"}),
                   ("run_command", {"command": "python3 -c 'import m; print(m.div(1, 2))'"})]},
        {"text": "fixed after review"},
        {"text": "NO_ISSUES"},  # second review of the new change
    ]
    evs = run_stream(url, sid, "make div safe", mode="auto")
    reviews = [e for e in evs if e["type"] == "review"]
    assert [r["ok"] for r in reviews] == [False, True] and "m.py:2" in reviews[0]["text"]
    assert model.requests[2]["stream"] is False and "Diff:" in model.requests[2]["messages"][1]["content"]
    assert "-    return a / b" in model.requests[2]["messages"][1]["content"]
    nudge = [m["content"] for m in model.requests[3]["messages"] if m["role"] == "user"][-1]
    assert nudge.startswith("[Automatic code review") and "m.py:2" in nudge
    assert (root / "m.py").read_text() == "def div(a, b):\n    return a / b if b else 0\n"
    assert evs[-1]["status"] == "done"


def test_undo_restores_every_changed_file(coder):
    url, _, model, _ = coder
    _, root, sid = new_project(url, {"keep.txt": "original\n", "gone.txt": "bye\n"})
    model.script += [
        {"calls": [("read_file", {"path": "keep.txt"}), ("edit_file", {"path": "keep.txt", "old_string": "original", "new_string": "changed"}),
                   ("write_file", {"path": "new/dir/file.py", "content": "print(1)\n"}),
                   ("run_command", {"command": "rm gone.txt && python3 new/dir/file.py"})]},
        {"text": "done"},
    ]
    evs = run_stream(url, sid, "change things", mode="auto")
    ch = [e for e in evs if e["type"] == "changes"][0]
    assert {f["path"]: f["status"] for f in ch["files"]} == {"keep.txt": "modified", "new/dir/file.py": "created"}
    assert ch["undoable"]
    assert requests.post(f"{url}/api/coder/sessions/{sid}/undo", json={"run_id": "r_bad"}, headers=H).status_code == 404
    r = requests.post(f"{url}/api/coder/sessions/{sid}/undo", json={"run_id": ch["run_id"]}, headers=H)
    assert r.status_code == 200 and sorted(r.json()["restored"]) == ["keep.txt", "new/dir/file.py"]
    assert (root / "keep.txt").read_text() == "original\n" and not (root / "new/dir/file.py").exists()
    log = requests.get(f"{url}/api/coder/sessions/{sid}").json()["log"]
    assert [i for i in log if i["kind"] == "changes"][0]["reverted"] is True
    assert requests.post(f"{url}/api/coder/sessions/{sid}/undo", json={"run_id": ch["run_id"]}, headers=H).status_code == 404


# ── phase 3: sub-agents ──────────────────────────────────────────────────────

def test_parallel_explore_subagents_report_back(coder):
    url, _, model, _ = coder
    _, root, sid = new_project(url, {"api/routes.py": "def login(): ...\n", "db/models.py": "class User: ...\n"})
    model.script += [
        {"calls": [("task", {"description": "find auth", "type": "explore", "prompt": "MARK-A where is login implemented?"}),
                   ("task", {"description": "find models", "type": "explore", "prompt": "MARK-B what models exist?"})]},
        {"text": "login في api/routes.py والموديل User في db/models.py."},
    ]
    model.sub["MARK-A"] = [{"calls": [("grep", {"pattern": "def login"})], "slow": 0.8},
                           {"calls": [("edit_file", {"path": "api/routes.py", "old_string": "...", "new_string": "pass"})]},
                           {"text": "login is at api/routes.py:1"}]
    model.sub["MARK-B"] = [{"calls": [("read_file", {"path": "db/models.py"})], "slow": 0.8},
                           {"text": "One model: User (db/models.py:1)"}]
    t0 = time.time()
    evs = run_stream(url, sid, "وين الـ login والموديلات؟", mode="auto")
    assert time.time() - t0 < 2.4  # the two 0.8s sub-agent turns overlapped
    tasks = [e for e in evs if e["type"] == "tool" and e.get("name") == "task"]
    assert len(tasks) == 2 and not any(e.get("parent") for e in tasks)
    children = [e for e in evs if e["type"] == "tool" and e.get("parent")]
    assert {c["parent"] for c in children} == {t["id"] for t in tasks}
    blocked = [e for e in evs if e["type"] == "tool_result" and "not available here" in e.get("output", "")]
    assert len(blocked) == 1 and (root / "api/routes.py").read_text() == "def login(): ...\n"  # explore cannot edit
    main = model.requests[-1]["messages"]
    replies = [m["content"] for m in main if m["role"] == "tool"]
    assert any("login is at api/routes.py:1" in r for r in replies) and any("One model: User" in r for r in replies)
    sub_req = next(r for r in model.requests if "MARK-A" in str(r["messages"][1:2]))
    assert {t["function"]["name"] for t in sub_req["tools"]} == {"list_files", "read_file", "glob", "grep", "memory_search"}
    assert "MARK-A" not in str([m for m in main if m["role"] == "user"])  # sub-agent work stays out of the lead's context
    log = requests.get(f"{url}/api/coder/sessions/{sid}").json()["log"]
    assert sum(1 for i in log if i["kind"] == "tool" and i.get("parent")) == len(children)


def test_worker_subagent_edits_with_permission_and_is_tracked(coder):
    url, _, model, _ = coder
    _, root, sid = new_project(url, {"app.py": "VERSION = 1\n"})
    model.script += [
        {"calls": [("task", {"description": "bump version", "type": "worker", "prompt": "MARK-W set VERSION to 2 in app.py"})]},
        {"calls": [("run_command", {"command": "python3 -c 'import app; print(app.VERSION)'"})]},
        {"text": "VERSION is now 2."},
    ]
    model.sub["MARK-W"] = [{"calls": [("read_file", {"path": "app.py"})]},
                           {"calls": [("edit_file", {"path": "app.py", "old_string": "VERSION = 1", "new_string": "VERSION = 2"})]},
                           {"text": "Changed app.py: VERSION = 2."}]
    perms = []

    def on_event(ev):
        if ev["type"] == "permission":
            perms.append(ev["name"])
            requests.post(f"{url}/api/coder/sessions/{sid}/permission", json={"id": ev["id"], "decision": "allow"}, headers=H)
    evs = run_stream(url, sid, "bump the version", mode="ask", on_event=on_event)
    assert perms == ["edit_file", "run_command"]
    edit = [e for e in evs if e["type"] == "tool" and e.get("name") == "edit_file"][0]
    assert edit.get("parent")
    assert (root / "app.py").read_text() == "VERSION = 2\n"
    ch = [e for e in evs if e["type"] == "changes"][0]
    assert ch["files"] == [{"path": "app.py", "status": "modified", "added": 1, "removed": 1}]
    assert not [e for e in evs if e["type"] == "check"]  # the lead verified after the worker's edit
    assert evs[-1]["status"] == "done"


# ── phase 4: long-term project memory ────────────────────────────────────────

def test_memory_store_search_dedup_and_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("UP_STORAGE", str(tmp_path))
    import importlib
    from backend import settings
    importlib.reload(settings)
    from backend.coder import memory as mem
    from backend.coder.tools import Toolbox
    pid = "abcdef123456"
    mem.add(pid, "Run the tests with: python3 -m pytest -q tests/", "command")
    mem.add(pid, "The API uses Starlette, not FastAPI", "fact")
    mem.add(pid, "المستخدم بيفضّل الردود بالعربي المصري", "preference")
    item, created = mem.add(pid, "Run the tests with python3 -m pytest -q tests", "command")
    assert not created and len(mem.load(pid)) == 3  # near-duplicate merged
    assert mem.search(pid, "how do I run tests?")[0][1]["kind"] == "command"
    assert mem.search(pid, "ردود العربي")[0][1]["kind"] == "preference"  # Arabic tokens, alef/taa-marbuta normalized
    with pytest.raises(ValueError):
        mem.add(pid, "x")
    tb = Toolbox(tmp_path, memory_pid=pid)
    r = tb.run("memory_save", {"text": "deploy token: ghp_abcdefghijklmnopqrstuvwxyz1234", "kind": "fact"})
    assert not r.ok and "secret" in r.output
    r = tb.run("memory_save", {"text": "Migrations live in db/migrations and run with make migrate", "kind": "command"})
    assert r.ok and r.extra["created"]
    assert "db/migrations" in tb.run("memory_search", {"query": "migrations"}).output
    for i in range(80):
        mem.add(pid, f"filler note number {i} about component{i} widget{i}", "fact")
    text = mem.for_prompt(pid, "how do I run the tests", budget_chars=600)
    assert "pytest" in text and len(text) <= 700
    assert mem.delete(pid, item["id"]) and not mem.delete(pid, item["id"])


def test_memory_reaches_the_agent_and_is_learned_automatically(coder):
    url, A, model, _ = coder
    A.S.cfg["agent"]["auto_memory"] = True
    p, root, sid = new_project(url, {"Makefile": "test:\n\tpython3 -c 'print(1)'\n", "app.py": "x = 1\n"})
    r = requests.post(f"{url}/api/coder/projects/{p['id']}/memory", json={"text": "Always answer in Egyptian Arabic", "kind": "preference"}, headers=H)
    assert r.status_code == 201
    model.script += [
        {"calls": [("read_file", {"path": "app.py"}), ("edit_file", {"path": "app.py", "old_string": "x = 1", "new_string": "x = 2"}),
                   ("run_command", {"command": "make test"})]},
        {"text": "تمام"},
        {"text": '[{"text": "Tests run with `make test`", "kind": "command"}, {"text": "api key = sk-abcdefghijklmnopqrstuv", "kind": "fact"}]'},
    ]
    evs = run_stream(url, sid, "change x", mode="auto")
    assert "Always answer in Egyptian Arabic" in model.requests[0]["messages"][0]["content"]
    extraction = model.requests[-1]
    assert extraction["stream"] is False and "make test" in extraction["messages"][1]["content"]
    mem_ev = [e for e in evs if e["type"] == "memory"][0]
    assert mem_ev["items"] == [{"text": "Tests run with `make test`", "kind": "command"}]  # the secret was refused
    listed = requests.get(f"{url}/api/coder/projects/{p['id']}/memory").json()["memories"]
    assert {m["text"] for m in listed} == {"Always answer in Egyptian Arabic", "Tests run with `make test`"}
    mid = next(m["id"] for m in listed if m["kind"] == "command")
    r = requests.patch(f"{url}/api/coder/projects/{p['id']}/memory/{mid}", json={"text": "Run tests: make test"}, headers=H)
    assert r.json()["memory"]["text"] == "Run tests: make test"
    assert requests.delete(f"{url}/api/coder/projects/{p['id']}/memory/{mid}", headers=H).json()["deleted"]
    # a short chat with no real work does not trigger extraction
    n = len(model.requests)
    model.script += [{"text": "hi"}]
    run_stream(url, sid, "hello", mode="auto")
    assert len(model.requests) == n + 1
