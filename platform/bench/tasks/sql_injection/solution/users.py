import sqlite3


def connect(path=":memory:"):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT, role TEXT)")
    return conn


def add_user(conn, name, role="member"):
    conn.execute("INSERT INTO users (name, role) VALUES (?, ?)", (name, role))
    conn.commit()


def find_user(conn, name):
    row = conn.execute("SELECT id, name, role FROM users WHERE lower(name) = lower(?)", (name,)).fetchone()
    return None if row is None else {"id": row[0], "name": row[1], "role": row[2]}


def users_with_role(conn, role):
    rows = conn.execute("SELECT name FROM users WHERE role = ? ORDER BY name", (role,)).fetchall()
    return [r[0] for r in rows]
