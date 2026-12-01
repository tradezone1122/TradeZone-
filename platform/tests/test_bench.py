"""Benchmark: every task is fair (hidden checks fail before, pass with the reference solution), and the runner
scores an agent run by the hidden checks only."""
import json
from pathlib import Path

import pytest

from conftest import serve
from test_coder import ScriptedModel

from bench import bench


def test_every_task_is_valid():
    rows = bench.validate(bench.load_tasks())
    assert len(rows) >= 12
    bad = [r for r in rows if not r["valid"]]
    assert not bad, bad


def test_task_files_are_complete():
    for t in bench.load_tasks():
        for key in ("id", "title", "category", "prompt", "check_command"):
            assert t.get(key), (t["dir"], key)
        assert (t["dir"] / "repo").is_dir() and (t["dir"] / "check").is_dir() and (t["dir"] / "solution").is_dir()
        assert not (t["dir"] / "repo" / "_bench_check").exists()


@pytest.fixture()
def scripted(tmp_path, monkeypatch):
    m = ScriptedModel()
    srv, url = serve(m.app())
    monkeypatch.setenv("UP_CONFIG", str(tmp_path / "none.json"))
    state = bench._setup_platform(tmp_path / "storage", {
        "upstreams": [{"name": "m", "base_url": url + "/v1", "models": ["*"]}],
        "default_model": "scripted", "agent": {"review": False}})
    yield m, state, tmp_path
    srv.should_exit = True


def test_runner_passes_a_real_fix_and_fails_a_non_fix(scripted):
    model, state, tmp = scripted
    task = next(t for t in bench.load_tasks("fix_pagination"))
    fixed = (task["dir"] / "solution" / "paging.py").read_text()
    model.script += [
        {"calls": [("read_file", {"path": "paging.py"})]},
        {"calls": [("write_file", {"path": "paging.py", "content": fixed}),
                   ("run_command", {"command": "python3 -c 'from paging import paginate; print(paginate(list(range(10)), 4, 3))'"})]},
        {"text": "Fixed paginate."},
    ]
    r = bench.run_task(task, state, keep=tmp / "kept")
    assert r.passed and r.status == "passed" and r.tool_calls == 3 and r.files_changed == ["paging.py"]
    assert r.final_answer == "Fixed paginate." and (tmp / "kept" / "fix_pagination-1" / "paging.py").read_text() == fixed
    # the hidden tests were never visible to the agent
    sent = json.dumps([q["messages"] for q in model.requests])
    assert "test_hidden_paging" not in sent and "_bench_check" not in sent

    model.script += [{"text": "I think it is fine already."}]
    r = bench.run_task(task, state, attempt=2)
    assert not r.passed and r.status == "failed" and "failed" in r.check_output


def test_report_is_written(scripted):
    _, _, tmp = scripted
    res = [bench.Result("a", "bugfix", True, "passed", 1.0, tool_calls=3),
           bench.Result("b", "feature", False, "failed", 2.0, check_output="AssertionError: x")]
    md = bench.summarize(res, {"model": "kimi/k3", "verify": True, "review": True, "date": "now"})
    assert "## Score: 1/2 = 50%" in md and "| bugfix | 1/1 |" in md and "AssertionError: x" in md
