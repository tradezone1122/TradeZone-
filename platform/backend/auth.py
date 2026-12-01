"""User accounts and login sessions. Off unless `auth.enabled` is true (or UP_AUTH=1).

- passwords: scrypt (N=2^14, r=8, p=1) with a random salt, compared in constant time
- sessions: random 256-bit tokens in an HttpOnly, SameSite=Strict cookie; only their SHA-256 is stored
- brute force: after 5 failed logins in 15 minutes from one IP or for one username, logins are refused for a while
- roles: admin (everything, including the coding agent) and member (chat; the agent only if agent.allow_members)

Manage users from the platform folder:
  python3 -m backend.auth add-user NAME [--role admin|member]
  python3 -m backend.auth passwd NAME
  python3 -m backend.auth remove-user NAME
  python3 -m backend.auth list-users
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time

from . import settings

ROLES = ("admin", "member")
COOKIE = "up_session"
USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MAX_FAILS, FAIL_WINDOW = 5, 15 * 60
_lock = threading.Lock()
_fails: dict[str, list[float]] = {}
_DUMMY = "scrypt$16384$8$1$" + "00" * 16 + "$" + "00" * 32


class AuthError(ValueError):
    pass


class RateLimited(Exception):
    pass


def enabled(cfg: dict) -> bool:
    return bool((cfg.get("auth") or {}).get("enabled")) or os.environ.get("UP_AUTH") == "1"


def _dir():
    d = settings.STORAGE / "auth"
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def _read(name: str) -> dict:
    try:
        return json.loads((_dir() / name).read_text("utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _write(name: str, data: dict) -> None:
    p = _dir() / name
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


# ── passwords ────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = os.urandom(16)
    h = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${salt.hex()}${h.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, digest = stored.split("$")
        if algo != "scrypt":
            return False
        h = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                           dklen=len(digest) // 2)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(h.hex(), digest)


# ── users ────────────────────────────────────────────────────────────────────

def _check_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < 8:
        raise AuthError("password must be at least 8 characters")
    if len(password) > 256:
        raise AuthError("password is too long")


def add_user(name: str, password: str, role: str = "member") -> dict:
    if not USERNAME.fullmatch(name or ""):
        raise AuthError("username: 3-32 letters, digits, dot, dash or underscore")
    if role not in ROLES:
        raise AuthError(f"role must be one of {ROLES}")
    _check_password(password)
    with _lock:
        users = _read("users.json")
        if name.lower() in {u.lower() for u in users}:
            raise AuthError("user already exists")
        users[name] = {"hash": hash_password(password), "role": role, "created": time.time()}
        _write("users.json", users)
    return {"name": name, "role": role}


def set_password(name: str, password: str) -> None:
    _check_password(password)
    with _lock:
        users = _read("users.json")
        if name not in users:
            raise AuthError("no such user")
        users[name]["hash"] = hash_password(password)
        _write("users.json", users)
        sessions = _read("sessions.json")
        _write("sessions.json", {k: v for k, v in sessions.items() if v.get("user") != name})


def remove_user(name: str) -> bool:
    with _lock:
        users = _read("users.json")
        if users.pop(name, None) is None:
            return False
        _write("users.json", users)
        sessions = _read("sessions.json")
        _write("sessions.json", {k: v for k, v in sessions.items() if v.get("user") != name})
    return True


def list_users() -> list[dict]:
    return [{"name": n, "role": u["role"], "created": u.get("created")} for n, u in sorted(_read("users.json").items())]


def has_users() -> bool:
    return bool(_read("users.json"))


def _find(name: str) -> tuple[str, dict] | tuple[None, None]:
    users = _read("users.json")
    for n, u in users.items():
        if n.lower() == (name or "").lower():
            return n, u
    return None, None


# ── login / sessions ─────────────────────────────────────────────────────────

def _limited(key: str, now: float) -> bool:
    recent = [t for t in _fails.get(key, []) if now - t < FAIL_WINDOW]
    _fails[key] = recent
    return len(recent) >= MAX_FAILS


def login(name: str, password: str, ip: str, ttl_hours: float = 24 * 14) -> tuple[str, dict] | None:
    """Return (token, user) on success, None on bad credentials. Raises RateLimited after repeated failures."""
    now = time.time()
    keys = [f"ip:{ip}", f"user:{(name or '').lower()}"]
    with _lock:
        if any(_limited(k, now) for k in keys):
            raise RateLimited()
    real, user = _find(name)
    ok = verify_password(str(password or ""), user["hash"] if user else _DUMMY) and user is not None
    with _lock:
        if not ok:
            for k in keys:
                _fails.setdefault(k, []).append(now)
            return None
        for k in keys:
            _fails.pop(k, None)
        token = secrets.token_urlsafe(32)
        sessions = {k: v for k, v in _read("sessions.json").items() if v.get("expires", 0) > now}
        sessions[hashlib.sha256(token.encode()).hexdigest()] = {"user": real, "created": now, "expires": now + ttl_hours * 3600}
        _write("sessions.json", sessions)
    return token, {"name": real, "role": user["role"]}


def session_user(token: str | None) -> dict | None:
    if not token:
        return None
    key = hashlib.sha256(token.encode()).hexdigest()
    s = _read("sessions.json").get(key)
    if not s or s.get("expires", 0) <= time.time():
        return None
    _, user = _find(s["user"])
    if not user:
        return None
    return {"name": s["user"], "role": user["role"]}


def logout(token: str | None) -> None:
    if not token:
        return
    key = hashlib.sha256(token.encode()).hexdigest()
    with _lock:
        sessions = _read("sessions.json")
        if sessions.pop(key, None) is not None:
            _write("sessions.json", sessions)


def _cli(argv=None) -> int:
    import argparse
    import getpass
    ap = argparse.ArgumentParser(prog="python3 -m backend.auth", description="Manage platform users")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add-user"); a.add_argument("name"); a.add_argument("--role", choices=ROLES, default="member")
    p = sub.add_parser("passwd"); p.add_argument("name")
    r = sub.add_parser("remove-user"); r.add_argument("name")
    sub.add_parser("list-users")
    args = ap.parse_args(argv)

    def ask() -> str:
        pw = os.environ.get("UP_NEW_PASSWORD") or getpass.getpass("password: ")
        if not os.environ.get("UP_NEW_PASSWORD") and pw != getpass.getpass("again: "):
            raise AuthError("passwords do not match")
        return pw
    try:
        if args.cmd == "add-user":
            print(add_user(args.name, ask(), args.role))
        elif args.cmd == "passwd":
            set_password(args.name, ask())
            print("password changed; existing sessions signed out")
        elif args.cmd == "remove-user":
            print("removed" if remove_user(args.name) else "no such user")
        else:
            for u in list_users():
                print(f"{u['name']}\t{u['role']}")
    except AuthError as e:
        print(f"error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
