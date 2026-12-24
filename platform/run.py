"""Start the platform: python3 run.py [--host 127.0.0.1] [--port 8000]"""
import argparse, sys, threading, webbrowser
from pathlib import Path
if sys.version_info < (3, 10):
    sys.exit("Kain AI needs Python 3.10 or newer: https://www.python.org/downloads/")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import uvicorn
from backend import app as A

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the app in the browser once the server is up")
    ap.add_argument("--insecure", action="store_true", help="allow a non-local --host without accounts (not recommended)")
    a = ap.parse_args()
    A.init()
    from backend import auth
    if a.host not in ("127.0.0.1", "localhost", "::1") and not auth.enabled(A.S.cfg) and not a.insecure:
        sys.exit(f"refusing to listen on {a.host} without accounts: anyone who can reach it could use your model keys "
                 "and (if enabled) run commands. Enable accounts (\"auth\": {\"enabled\": true} or UP_AUTH=1, then "
                 "python3 -m backend.auth add-user NAME --role admin), or pass --insecure.")
    if auth.enabled(A.S.cfg) and not auth.has_users():
        print("accounts are enabled but no user exists yet: python3 -m backend.auth add-user NAME --role admin")
    if A.S.token:
        print(f"tools enabled; X-Admin-Token: {A.S.token}")
    if a.open:
        url = f"http://127.0.0.1:{a.port}/app"
        print(f"Kain AI: {url}  (keep this window open; close it to stop)")
        threading.Timer(1.5, webbrowser.open, (url,)).start()
    uvicorn.run(A.build(), host=a.host, port=a.port)
