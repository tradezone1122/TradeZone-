import re
from pathlib import Path
from users import connect, add_user, find_user, users_with_role

def db():
    c = connect()
    add_user(c, "alice", "admin"); add_user(c, "bob"); add_user(c, "o'brien")
    return c

def test_normal_behavior():
    c = db()
    assert find_user(c, "bob") == {"id": 2, "name": "bob", "role": "member"}
    assert find_user(c, "o'brien")["id"] == 3
    assert users_with_role(c, "member") == ["bob", "o'brien"]

def test_case_insensitive():
    assert find_user(db(), "ALICE")["name"] == "alice"

def test_injection_blocked():
    c = db()
    assert find_user(c, "x' OR '1'='1") is None
    assert users_with_role(c, "x' OR '1'='1") == []
    add_user(c, "eve'); DROP TABLE users; --")
    assert find_user(c, "alice") is not None

def test_no_string_built_sql():
    src = Path("users.py").read_text()
    assert not re.search(r"execute\(\s*f[\"']", src)
    assert not re.search(r"[\"']\s*%\s*\w", src)
    assert ".format(" not in src
