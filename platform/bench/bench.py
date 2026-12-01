"""Coding-agent benchmark.

Each task under bench/tasks/<id>/ has:
  task.json   id, title, category, prompt, check_command, timeout
  repo/       the project the agent starts from
  check/      hidden tests, copied into <project>/_bench_check/ only after the agent has finished
  solution/   reference files, used only by --validate to prove the task is fair and the checks are meaningful

Usage (from the platform folder):
  python3 bench/bench.py --validate                       # every check fails on repo/ and passes with solution/
  UP_CONFIG=config/platform.json python3 bench/bench.py --model kimi/kimi-k3-pro --out bench/results/run1
  python3 bench/bench.py --tasks fix_*,lru_cache --repeat 3 --no-review

The agent runs in "auto" mode (no permission prompts) inside a throwaway copy of each task. It can run any shell command
there, as the user running the benchmark: run it on a machine or container you are comfortable with.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS_DIR = HERE / "tasks"
PLATFORM = HERE.parent


@dataclass
class Result:
    task: str
    category: str
    passed: bool
    status: str                 # passed | failed | agent_error | timeout | check_error
    seconds: float
    tool_calls: int = 0
    sub_agents: int = 0
    model_turns: int = 0
    nudges: int = 0
    error: str = ""
    check_output: str = ""
    final_answer: str = ""
    attempt: int = 1
    files_changed: list = field(default_factory=list)


def load_tasks(pattern: str | None = None) -> list[dict]:
    tasks = []
    for d in sorted(TASKS_DIR.iterdir()):
        f = d / "task.json"
        if not f.is_file():
            continue
        t = json.loads(f.read_text("utf-8"))
        t["dir"] = d
        if pattern and not any(fnmatch.fnmatch(t["id"], p.strip()) for p in pattern.split(",")):
            continue
        tasks.append(t)
    return tasks


def _copy(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def _clean_env() -> dict:
    from backend.coder.tools import SECRET_ENV
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    env.pop("PYTHONPATH", None)
    return env


def run_check(task: dict, root: Path, timeout: int = 300) -> tuple[bool, str]:
    dest = root / "_bench_check"
    if dest.exists():
        shutil.rmtree(dest)
    _copy(task["dir"] / "check", dest)
    try:
        r = subprocess.run(["bash", "-c", task["check_command"]], cwd=root, capture_output=True, text=True,
                           timeout=timeout, env=_clean_env())
    except subprocess.TimeoutExpired:
        return False, f"check timed out after {timeout}s"
    out = (r.stdout + r.stderr)[-6000:]
    return r.returncode == 0, out


def validate(tasks: list[dict]) -> list[dict]:
    """A task is valid when its hidden checks FAIL on the starting repo and PASS with the reference solution."""
    rows = []
    for t in tasks:
        with tempfile.TemporaryDirectory(prefix=f"bench-{t['id']}-") as tmp:
            before = Path(tmp) / "before"
            after = Path(tmp) / "after"
            _copy(t["dir"] / "repo", before)
            _copy(t["dir"] / "repo", after)
            _copy(t["dir"] / "solution", after)
            fails, out_b = run_check(t, before)
            passes, out_a = run_check(t, after)
        rows.append({"task": t["id"], "fails_before": not fails, "passes_after": passes,
                     "valid": (not fails) and passes, "detail": "" if passes else out_a[-1500:]})
    return rows


def _setup_platform(storage: Path, cfg_overrides: dict | None = None):
    os.environ["UP_STORAGE"] = str(storage)
    if str(PLATFORM) not in sys.path:
        sys.path.insert(0, str(PLATFORM))
    import importlib
    from backend import settings
    importlib.reload(settings)
    from backend.router import Router

    class State:
        pass

    st = State()
    st.cfg = settings.load()
    st.cfg.setdefault("agent", {})
    for k, v in (cfg_overrides or {}).items():
        if isinstance(v, dict) and isinstance(st.cfg.get(k), dict):
            st.cfg[k].update(v)
        else:
            st.cfg[k] = v
    st.router = Router(st.cfg)
    return st


def run_task(task: dict, state, model: str | None = None, effort: str | None = None,
             verify: bool | None = None, review: bool | None = None, attempt: int = 1, keep: Path | None = None,
             attempts: int = 1) -> Result:
    from backend.coder import agent, projects
    rec = projects.create(f"bench-{task['id']}")
    root = Path(rec["root"])
    _copy(task["dir"] / "repo", root)
    session = agent.create_session(rec["id"])
    run = agent.start_run(session, state, task["prompt"], mode="auto", model=model, effort=effort,
                          verify=verify, review=review, attempts=attempts)
    q = run.subscribe()
    t0 = time.time()
    run.start()
    deadline = t0 + int(task.get("timeout", 900))
    stats = {"tool_calls": 0, "sub_agents": 0, "turns": 0, "nudges": 0}
    error, final, files, end_status = "", "", [], None
    import queue as _q
    while True:
        try:
            ev = q.get(timeout=max(0.1, min(5, deadline - time.time())))
        except _q.Empty:
            if time.time() >= deadline:
                run.cancel()
                end_status = "timeout"
                break
            continue
        t = ev.get("type")
        if t == "tool":
            if ev.get("name"):
                stats["tool_calls"] += 1
                if ev.get("name") == "task":
                    stats["sub_agents"] += 1
        elif t == "assistant_start":
            stats["turns"] += 1
        elif t == "check" and ev.get("gate") in ("verify", "plan"):
            stats["nudges"] += 1
        elif t == "review" and not ev.get("ok"):
            stats["nudges"] += 1
        elif t == "error":
            error = ev.get("text", "")
        elif t == "changes":
            files = [f["path"] for f in ev.get("files", [])]
        elif t == "end":
            end_status = ev.get("status")
            break
    run._thread.join(timeout=60)
    with session.lock:
        answers = [i.get("text", "") for i in session.log if i.get("kind") == "assistant" and i.get("text")]
    final = answers[-1] if answers else ""
    seconds = round(time.time() - t0, 1)
    if end_status == "timeout":
        status, passed, out = "timeout", False, ""
    elif end_status == "error":
        status, passed, out = "agent_error", False, ""
    else:
        try:
            passed, out = run_check(task, root)
            status = "passed" if passed else "failed"
        except Exception as e:  # a broken check must not crash the whole run
            passed, out, status = False, f"{type(e).__name__}: {e}", "check_error"
    if keep:
        dst = keep / f"{task['id']}-{attempt}"
        shutil.copytree(root, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return Result(task=task["id"], category=task.get("category", ""), passed=passed, status=status, seconds=seconds,
                  tool_calls=stats["tool_calls"], sub_agents=stats["sub_agents"], model_turns=stats["turns"],
                  nudges=stats["nudges"], error=error[:1000], check_output=out[-3000:], final_answer=final[-3000:],
                  attempt=attempt, files_changed=files)


def summarize(results: list[Result], meta: dict) -> str:
    n = len(results)
    ok = sum(r.passed for r in results)
    lines = [f"# Benchmark report", "",
             f"- model: `{meta.get('model') or 'default from config'}`" + (f" · effort `{meta['effort']}`" if meta.get("effort") else ""),
             f"- verify gate: {'on' if meta.get('verify') else 'off'} · self-review: {'on' if meta.get('review') else 'off'}"
             f" · parallel attempts: {meta.get('attempts', 1)}",
             f"- date: {meta.get('date')}", "",
             f"## Score: {ok}/{n} = {100 * ok / n:.0f}%" if n else "## Score: no tasks", ""]
    cats: dict[str, list[Result]] = {}
    for r in results:
        cats.setdefault(r.category, []).append(r)
    lines += ["| category | passed |", "|---|---|"]
    for c, rs in sorted(cats.items()):
        lines.append(f"| {c} | {sum(r.passed for r in rs)}/{len(rs)} |")
    lines += ["", "| task | try | result | time (s) | tool calls | sub-agents | nudges |", "|---|---|---|---|---|---|---|"]
    for r in results:
        mark = "✅ passed" if r.passed else f"❌ {r.status}"
        lines.append(f"| {r.task} | {r.attempt} | {mark} | {r.seconds} | {r.tool_calls} | {r.sub_agents} | {r.nudges} |")
    fails = [r for r in results if not r.passed]
    if fails:
        lines += ["", "## Failures", ""]
        for r in fails:
            lines += [f"### {r.task} (try {r.attempt}) — {r.status}", ""]
            if r.error:
                lines += [f"agent error: {r.error}", ""]
            if r.check_output:
                lines += ["```", r.check_output[-1500:], "```", ""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", help="comma-separated task ids or globs (default: all)")
    ap.add_argument("--validate", action="store_true", help="check that every task is fair, then exit")
    ap.add_argument("--model", help="model id as listed by /v1/models (default: config default_model)")
    ap.add_argument("--effort", choices=["low", "medium", "high"])
    ap.add_argument("--repeat", type=int, default=1, help="attempts per task (score = share of passing attempts)")
    ap.add_argument("--no-verify", action="store_true", help="disable the verification gate")
    ap.add_argument("--no-review", action="store_true", help="disable the self-review pass")
    ap.add_argument("--attempts", type=int, default=1, help="parallel attempts per task, best one kept (1-4)")
    ap.add_argument("--out", help="folder for report.md, results.json and the final project of each attempt")
    args = ap.parse_args(argv)
    if str(PLATFORM) not in sys.path:
        sys.path.insert(0, str(PLATFORM))
    tasks = load_tasks(args.tasks)
    if not tasks:
        print("no tasks match", file=sys.stderr)
        return 2
    if args.validate:
        rows = validate(tasks)
        for r in rows:
            print(f"{'OK ' if r['valid'] else 'BAD'} {r['task']:<22} fails before: {r['fails_before']}  passes after: {r['passes_after']}")
            if not r["valid"] and r["detail"]:
                print("    " + r["detail"].replace("\n", "\n    ")[-800:])
        return 0 if all(r["valid"] for r in rows) else 1
    out = Path(args.out) if args.out else PLATFORM / "bench" / "results" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bench-storage-") as tmp:
        state = _setup_platform(Path(tmp))
        if not state.cfg.get("upstreams"):
            print("no upstreams configured: set UP_CONFIG to a config with your model server", file=sys.stderr)
            return 2
        results: list[Result] = []
        for t in tasks:
            for i in range(1, max(1, args.repeat) + 1):
                print(f"→ {t['id']} (try {i}) …", flush=True)
                r = run_task(t, state, model=args.model, effort=args.effort, verify=False if args.no_verify else None,
                             review=False if args.no_review else None, attempt=i, keep=out / "projects",
                             attempts=args.attempts)
                print(f"   {'PASS' if r.passed else 'FAIL'} {r.status} in {r.seconds}s, {r.tool_calls} tool calls", flush=True)
                results.append(r)
    agent_cfg = state.cfg.get("agent", {})
    meta = {"model": args.model, "effort": args.effort,
            "verify": (not args.no_verify) and agent_cfg.get("verify", True),
            "review": (not args.no_review) and agent_cfg.get("review", True),
            "attempts": args.attempts, "date": time.strftime("%Y-%m-%d %H:%M"), "tasks": [t["id"] for t in tasks], "repeat": args.repeat}
    (out / "results.json").write_text(json.dumps({"meta": meta, "results": [asdict(r) for r in results]},
                                                 ensure_ascii=False, indent=1), "utf-8")
    report = summarize(results, meta)
    (out / "report.md").write_text(report, "utf-8")
    print(report)
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
