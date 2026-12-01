"""Projects the coding agent works in, and path resolution that never leaves a project root.

A project is either *managed* (a fresh folder under storage/projects/<id>/files, filled by the
user or by uploading a zip) or *linked* (an existing folder under one of `agent.allowed_roots`).
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import threading
import time
import uuid
import zipfile
from pathlib import Path

from .. import settings

IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
                ".pytest_cache", ".ruff_cache", ".next", ".nuxt", "dist", "build", ".idea",
                ".gradle", "target", ".tox", ".cache"}

_lock = threading.Lock()


class PathError(Exception):
    pass


def projects_dir() -> Path:
    d = settings.STORAGE / "projects"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index_file() -> Path:
    return projects_dir() / "index.json"


def _load() -> dict:
    try:
        return json.loads(_index_file().read_text("utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _save(data: dict) -> None:
    tmp = _index_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, _index_file())


def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve(root: Path, rel: str) -> Path:
    """Resolve `rel` (relative, or absolute inside root) and refuse anything outside `root`."""
    if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
        raise PathError("a non-empty path is required")
    root = root.resolve()
    p = Path(rel.strip())
    target = (p if p.is_absolute() else root / p).resolve()
    if not inside(target, root):
        raise PathError(f"path is outside the project: {rel}")
    return target


def relpath(root: Path, p: Path) -> str:
    r = p.resolve().relative_to(root.resolve()).as_posix()
    return r or "."


def list_projects() -> list[dict]:
    with _lock:
        items = list(_load().values())
    for it in items:
        it["exists"] = Path(it["root"]).is_dir()
    return sorted(items, key=lambda r: -r["created"])


def get(pid: str) -> dict:
    with _lock:
        rec = _load().get(pid)
    if not rec:
        raise KeyError(pid)
    if not Path(rec["root"]).is_dir():
        raise PathError(f"project folder no longer exists: {rec['root']}")
    return rec


def create(name: str, path: str | None = None, allowed_roots: list[str] | None = None, owner: str | None = None) -> dict:
    name = re.sub(r"\s+", " ", str(name or "")).strip()[:80] or "مشروع"
    pid = uuid.uuid4().hex[:12]
    if path:
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise PathError(f"not a directory: {path}")
        roots = [Path(r).expanduser().resolve() for r in (allowed_roots or [])]
        if not any(inside(root, r) for r in roots):
            raise PathError("linking a folder needs it to be under agent.allowed_roots in config/platform.json")
        managed = False
    else:
        root = projects_dir() / pid / "files"
        root.mkdir(parents=True)
        managed = True
    rec = {"id": pid, "name": name, "root": str(root), "managed": managed, "created": time.time(), "owner": owner}
    with _lock:
        data = _load()
        data[pid] = rec
        _save(data)
    return rec


def set_flag(pid: str, key: str, value) -> dict:
    if key not in ("trusted_hooks",):
        raise PathError(f"unknown project setting {key!r}")
    with _lock:
        data = _load()
        if pid not in data:
            raise KeyError(pid)
        data[pid][key] = value
        _save(data)
        return data[pid]


def delete(pid: str) -> bool:
    with _lock:
        data = _load()
        rec = data.pop(pid, None)
        if rec is None:
            return False
        _save(data)
    if rec.get("managed"):
        shutil.rmtree(projects_dir() / pid, ignore_errors=True)
    (settings.STORAGE / "agent_memory" / f"{pid}.json").unlink(missing_ok=True)
    return True


def tree(root: Path, max_entries: int = 2000) -> list[dict]:
    """Files and folders (relative paths), skipping dependency/cache folders."""
    root = root.resolve()
    out: list[dict] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not os.path.islink(os.path.join(dirpath, d)))
        base = Path(dirpath)
        for d in dirnames:
            out.append({"path": relpath(root, base / d), "type": "dir"})
        for f in sorted(filenames):
            fp = base / f
            try:
                size = fp.lstat().st_size
            except OSError:
                continue
            out.append({"path": relpath(root, fp), "type": "file", "size": size})
        if len(out) >= max_entries:
            return out[:max_entries]
    return out


def extract_zip(root: Path, data: bytes, max_bytes: int) -> int:
    """Unpack a zip into root. Blocks path escapes, symlinks and archives that inflate past max_bytes."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise PathError(f"not a valid zip file: {e}") from e
    infos = [i for i in zf.infolist() if not i.is_dir()]
    for i in infos:
        name = i.filename.replace("\\", "/")
        if name.startswith("/") or ".." in name.split("/") or ":" in name.split("/", 1)[0]:
            raise PathError(f"archive entry escapes the project: {i.filename}")
    tops = {i.filename.split("/", 1)[0] for i in infos}
    prefix = ""
    if len(tops) == 1 and all("/" in i.filename for i in infos):
        prefix = next(iter(tops)) + "/"
    total = count = 0
    for info in infos:
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            continue
        name = info.filename[len(prefix):]
        parts = Path(name).parts
        if not name or any(p in IGNORED_DIRS for p in parts[:-1]):
            continue
        target = resolve(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as dst:
            while chunk := src.read(1 << 16):
                total += len(chunk)
                if total > max_bytes:
                    raise PathError(f"archive expands past the {max_bytes // (1 << 20)} MB limit")
                dst.write(chunk)
        count += 1
    return count


def zip_dir(root: Path, max_bytes: int = 500 << 20) -> bytes:
    root = root.resolve()
    buf = io.BytesIO()
    total = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS and not os.path.islink(os.path.join(dirpath, d))]
            for f in filenames:
                fp = Path(dirpath) / f
                if fp.is_symlink() or not fp.is_file():
                    continue
                total += fp.stat().st_size
                if total > max_bytes:
                    raise PathError("project is too large to download as one zip")
                zf.write(fp, relpath(root, fp))
    return buf.getvalue()
