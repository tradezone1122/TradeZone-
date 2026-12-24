"""Build a portable Windows package of Kain AI: unzip and double-click, no Python install, no internet.

    python3 scripts/build_windows_portable.py --python-zip python-3.12.8-embed-amd64.zip --out dist

Inputs: the official "Windows embeddable package (64-bit)" from python.org (any 3.10+). The libraries in
requirements-app.txt are fetched from PyPI as win_amd64 wheels for that Python version and unpacked next to it.
Output: dist/KainAI-Windows/ and dist/KainAI-Windows.zip
"""
from __future__ import annotations
import argparse, re, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"storage", ".venv", "__pycache__", ".pytest_cache", "tests", "bench", "scripts", "dist", ".git"}
SKIP_FILES = {"Start Kain AI.bat", "Start Kain AI.command", "start-kain-ai.sh"}

LAUNCHER = r"""@echo off
rem Kain AI - double-click to start. Keep this window open while you use it; close it to stop.
chcp 65001 >nul
cd /d "%~dp0"
set UP_AGENT=1
set PYTHONUTF8=1
"%~dp0python\python.exe" "%~dp0app\run.py" --open %*
if errorlevel 1 pause
"""

README = """Kain AI - Windows

1. Double-click "Kain AI.bat".
2. Your browser opens Kain AI by itself (http://127.0.0.1:8000/app).
3. From the menu open "النماذج والـ API" and connect the model you want with its API key.

Keep the black window open while you use Kain AI; closing it stops the program.
Nothing needs to be installed and it works offline (the models you connect still need internet).
Kain AI only listens on this computer (127.0.0.1). Your chats and keys are saved in app\\storage.
If Windows SmartScreen warns about the .bat file: More info -> Run anyway.
For the coding agent to run bash commands, install Git for Windows (git-scm.com); without it the agent uses cmd.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-zip", required=True, type=Path, help="python-3.X.Y-embed-amd64.zip from python.org")
    ap.add_argument("--out", default=ROOT / "dist", type=Path)
    a = ap.parse_args()

    m = re.search(r"python-(3)\.(\d+)\.\d+-embed-amd64\.zip$", a.python_zip.name)
    if not m or int(m.group(2)) < 10:
        sys.exit("expected the 64-bit Windows embeddable package of Python 3.10+, e.g. python-3.12.8-embed-amd64.zip")
    pyver = f"{m.group(1)}.{m.group(2)}"
    tag = f"python{m.group(1)}{m.group(2)}"

    dest = a.out / "KainAI-Windows"
    if dest.exists():
        shutil.rmtree(dest)
    py, app, site = dest / "python", dest / "app", dest / "python" / "Lib" / "site-packages"
    site.mkdir(parents=True)

    with zipfile.ZipFile(a.python_zip) as z:
        z.extractall(py)
    pth = py / f"{tag}._pth"
    if not pth.exists():
        sys.exit(f"{pth.name} not found in the embeddable package")
    # sys.path for the embedded interpreter: stdlib zip, its folder, the unpacked libraries, then the app.
    pth.write_text(f"{tag}.zip\n.\nLib\\site-packages\n..\\app\nimport site\n", encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--disable-pip-version-check",
                        "--only-binary=:all:", "--platform", "win_amd64", "--python-version", pyver,
                        "--implementation", "cp", "-d", td, "-r", str(ROOT / "requirements-app.txt")], check=True)
        wheels = sorted(Path(td).glob("*.whl"))
        for w in wheels:
            with zipfile.ZipFile(w) as z:
                z.extractall(site)
        print(f"libraries: {', '.join(w.name.split('-')[0] for w in wheels)}")

    def ignore(d, names):
        return [n for n in names if n in SKIP_DIRS or n in SKIP_FILES or n.endswith(".pyc")]
    shutil.copytree(ROOT, app, ignore=ignore)

    (dest / "Kain AI.bat").write_bytes(LAUNCHER.replace("\n", "\r\n").encode("utf-8"))
    (dest / "README.txt").write_bytes(README.replace("\n", "\r\n").encode("utf-8"))

    archive = shutil.make_archive(str(a.out / "KainAI-Windows"), "zip", a.out, "KainAI-Windows")
    print(f"built {dest}\n      {archive}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
