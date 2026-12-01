"""Project extensions, read from <project>/.unified/:

  agents/<name>.md     custom sub-agent types for the task tool (front matter: description, tools)
  commands/<name>.md   slash commands: "/name some args" expands the file, $ARGUMENTS replaced by the args
  hooks.json           {"pre_tool": [...], "post_tool": [...], "stop": [...]}, each {"match": "regex", "command": "..."}

Hooks run shell commands automatically, so hooks from a project's files only run after the user trusts that project;
hooks in the server config (agent.hooks) are always trusted. A hook receives the event as JSON on stdin and in
UNIFIED_* environment variables. Exit code 2 blocks: a pre_tool hook stops the tool call, a stop hook sends the agent
back to work with the hook's stderr as the reason. Other non-zero codes are reported but do not block.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from . import execsafe

EXT_DIR = ".unified"
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
EVENTS = ("pre_tool", "post_tool", "stop")

BUILTIN_COMMANDS = {
    "review": ("مراجعة الكود", "Review the code in this project for real defects: bugs, broken logic, security problems, missing error "
               "handling that matters. If it is a git repository, focus on uncommitted changes (git diff) first. Report findings as "
               "path:line — problem — why it matters, most severe first. Do not change any file. $ARGUMENTS"),
    "test": ("شغّل الاختبارات وصلّح", "Run this project's tests and checks, fix every failure you can find the cause of, and run them "
             "again until they pass. Report what failed, what you changed and the final result. $ARGUMENTS"),
    "init": ("اكتب AGENTS.md", "Study this project and write AGENTS.md at its root: what it is, and the exact commands to install, build, "
             "run and test it (verify each one actually works before writing it), code conventions, and important pitfalls. Keep it "
             "short and factual. Also save the most important commands with memory_save. $ARGUMENTS"),
    "explain": ("اشرح المشروع", "Explain how this project is built: entry points, main modules and how data flows between them, with "
                "path:line references. $ARGUMENTS"),
}


def _front_matter(text: str) -> tuple[dict, str]:
    meta: dict = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].splitlines():
                k, sep, v = line.partition(":")
                if sep and k.strip():
                    meta[k.strip().lower()] = v.strip()
            text = text[end + 4:]
    return meta, text.strip()


def _md_files(root: Path, sub: str) -> list[Path]:
    d = root / EXT_DIR / sub
    if not d.is_dir() or d.is_symlink():
        return []
    return sorted(p for p in d.glob("*.md") if p.is_file() and not p.is_symlink() and NAME.match(p.stem))


def custom_agents(root: Path) -> dict[str, dict]:
    out = {}
    for p in _md_files(root, "agents"):
        if p.stem in ("explore", "worker"):
            continue
        meta, body = _front_matter(p.read_text("utf-8", errors="replace")[:20_000])
        if not body:
            continue
        tools = [t.strip() for t in meta.get("tools", "").split(",") if t.strip()] or None
        out[p.stem] = {"description": meta.get("description", "")[:300] or f"custom agent {p.stem}",
                       "tools": tools, "prompt": body}
    return out


def commands(root: Path) -> dict[str, dict]:
    out = {name: {"description": d, "template": t, "builtin": True} for name, (d, t) in BUILTIN_COMMANDS.items()}
    for p in _md_files(root, "commands"):
        meta, body = _front_matter(p.read_text("utf-8", errors="replace")[:20_000])
        if body:
            out[p.stem] = {"description": meta.get("description", "")[:200] or p.stem, "template": body, "builtin": False}
    return out


def expand_command(root: Path, message: str) -> tuple[str, str | None]:
    m = re.match(r"^/([a-z0-9][a-z0-9_-]{0,40})(?:\s+([\s\S]*))?$", message.strip())
    if not m:
        return message, None
    cmds = commands(root)
    name, args = m.group(1), (m.group(2) or "").strip()
    if name not in cmds:
        return message, None
    tpl = cmds[name]["template"]
    text = tpl.replace("$ARGUMENTS", args) if "$ARGUMENTS" in tpl else (tpl + ("\n\n" + args if args else ""))
    return text.strip(), name


def project_hooks_file(root: Path) -> Path:
    return root / EXT_DIR / "hooks.json"


def load_hooks(root: Path, cfg: dict, trusted: bool) -> tuple[dict[str, list[dict]], bool]:
    """Return (hooks by event, whether project hooks exist but were skipped because the project is not trusted)."""
    out: dict[str, list[dict]] = {e: [] for e in EVENTS}

    def add(src: dict, origin: str):
        for ev in EVENTS:
            for h in (src.get(ev) or [])[:20]:
                if isinstance(h, dict) and isinstance(h.get("command"), str) and h["command"].strip():
                    out[ev].append({"match": str(h.get("match", ".*")), "command": h["command"],
                                    "timeout": int(h.get("timeout", 60)), "origin": origin})
    add(cfg.get("hooks") or {}, "server")
    skipped = False
    f = project_hooks_file(root)
    if f.is_file() and not f.is_symlink():
        if trusted:
            try:
                add(json.loads(f.read_text("utf-8")), "project")
            except ValueError:
                pass
        else:
            skipped = True
    return out, skipped


def run_hooks(hooks: dict, event: str, payload: dict, root: Path, env: dict, cfg: dict) -> list[dict]:
    results = []
    tool = payload.get("tool", "")
    for h in hooks.get(event, []):
        if event != "stop":
            try:
                if not re.fullmatch(h["match"], tool):
                    continue
            except re.error:
                continue
        henv = dict(env)
        henv.update({"UNIFIED_EVENT": event, "UNIFIED_TOOL": tool, "UNIFIED_PROJECT": str(root),
                     "UNIFIED_FILE": str(payload.get("args", {}).get("path", "")) if isinstance(payload.get("args"), dict) else ""})
        timeout = max(1, min(h["timeout"], 600))
        try:
            r = subprocess.run(["bash", "-c", h["command"]], cwd=root, env=henv, input=json.dumps(payload, ensure_ascii=False),
                               capture_output=True, text=True, timeout=timeout,
                               preexec_fn=execsafe.limits_preexec(cfg, timeout))
            results.append({"command": h["command"], "code": r.returncode, "stdout": r.stdout[-4000:], "stderr": r.stderr[-4000:],
                            "origin": h["origin"]})
        except subprocess.TimeoutExpired:
            results.append({"command": h["command"], "code": -1, "stdout": "", "stderr": f"hook timed out after {timeout}s",
                            "origin": h["origin"]})
    return results
