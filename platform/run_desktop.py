"""Kain AI as a desktop app: starts the server in the background and opens it in its own window.

Windows: the installer's shortcuts run this with pythonw.exe (no console window). The window is Microsoft Edge
(or Chrome) in app mode with its own profile; closing it stops the server. Without such a browser the app opens
in the default browser and keeps running until you sign out.

Data (chats, API keys, projects) lives outside the program folder so updates and reinstalls keep it:
%LOCALAPPDATA%\\Kain AI on Windows, ~/Library/Application Support/Kain AI on macOS, ~/.local/share/kain-ai elsewhere.
"""
from __future__ import annotations
import json, os, shutil, socket, subprocess, sys, threading, time, urllib.request, webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = os.name == "nt"


def data_dir() -> Path:
    if IS_WIN:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Kain AI"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Kain AI"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "kain-ai"
    base.mkdir(parents=True, exist_ok=True)
    return base


DATA = data_dir()
LOG = DATA / "kain.log"


def _quiet_stdio() -> None:
    """pythonw has no console: send output to a log file so uvicorn's logging has somewhere to write."""
    if sys.stdout is None or sys.stderr is None or not sys.stdout.isatty():
        try:
            if LOG.exists() and LOG.stat().st_size > 2_000_000:
                LOG.replace(LOG.with_suffix(".old.log"))
        except OSError:
            pass
        f = open(LOG, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f


def _ours(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
            return json.loads(r.read().decode() or "{}").get("app") == "kain-ai"
    except Exception:
        return False


def _free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def pick_port() -> tuple[int, bool]:
    """(port, already_running). Reuse a Kain AI that is already up, else take the first free port."""
    ports = range(8000, 8020)
    for p in ports:
        if _ours(p):
            return p, True
    for p in ports:
        if _free(p):
            return p, False
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1], False


def find_browser() -> str | None:
    """A Chromium browser that supports --app windows: Edge first on Windows (always installed), then Chrome."""
    if os.environ.get("KAIN_BROWSER"):
        return os.environ["KAIN_BROWSER"]
    cands: list[Path | str | None] = []
    if IS_WIN:
        for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
            if base:
                cands += [Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                          Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"]
    elif sys.platform == "darwin":
        cands += [Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                  Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                  Path("/Applications/Chromium.app/Contents/MacOS/Chromium")]
    else:
        cands += [shutil.which(n) for n in ("microsoft-edge", "google-chrome", "chromium", "chromium-browser")]
    for c in cands:
        if c and Path(c).is_file():
            return str(c)
    return None


def _window_open(profile: Path) -> bool:
    """True while a browser still holds our profile (it may hand the window to an already running instance)."""
    if IS_WIN:
        lock = profile / "lockfile"
        if not lock.exists():
            return False
        try:
            lock.unlink()            # Edge/Chrome keep it open and locked while the profile is in use
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    return os.path.lexists(profile / "SingletonLock")


def open_window(url: str) -> subprocess.Popen | None:
    browser = find_browser()
    if not browser:
        webbrowser.open(url)
        return None
    profile = DATA / "window"
    args = [browser, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
            "--window-size=1280,860", "--disable-features=Translate"]
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    _quiet_stdio()
    os.environ.setdefault("UP_STORAGE", str(DATA / "storage"))
    os.environ.setdefault("UP_AGENT", "1")
    port, running = pick_port()
    url = f"http://127.0.0.1:{port}/app"
    if running:                                   # second launch: just show another window
        p = open_window(url)
        return 0

    sys.path.insert(0, str(ROOT))
    import uvicorn
    from backend import app as A
    A.init()
    server = uvicorn.Server(uvicorn.Config(A.build(), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(200):
        if server.started:
            break
        if not t.is_alive():
            print("Kain AI: the server did not start; see the lines above.")
            return 1
        time.sleep(0.05)
    print(f"Kain AI running at {url}")

    proc = open_window(url)
    if proc is None:                              # default browser: keep serving
        t.join()
        return 0
    proc.wait()
    profile = DATA / "window"
    while _window_open(profile):                  # the window was handed to a browser that was already running
        time.sleep(2)
    server.should_exit = True
    t.join(timeout=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
