"""Build Kain AI for Windows: an installer (KainAI-Setup.exe) and a portable zip. No Python install needed.

    python3 scripts/build_windows_portable.py --python-zip python-3.12.8-embed-amd64.zip --out dist

The installer needs NSIS (makensis); without it only the portable zip is built. Pillow draws the icon.

Inputs: the official "Windows embeddable package (64-bit)" from python.org (any 3.10+). The libraries in
requirements-app.txt are fetched from PyPI as win_amd64 wheels for that Python version and unpacked next to it.
Output: dist/KainAI-Setup.exe, dist/KainAI-Windows/ and dist/KainAI-Windows.zip
"""
from __future__ import annotations
import argparse, re, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"storage", ".venv", "__pycache__", ".pytest_cache", "tests", "bench", "scripts", "dist", ".git"}
SKIP_FILES = {"Start Kain AI.bat", "Start Kain AI.command", "start-kain-ai.sh"}

VERSION = "1.0.0"

LAUNCHER = r"""@echo off
rem Kain AI with a console window, for troubleshooting. The normal way to start is the Kain AI shortcut.
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0python\python.exe" (
  echo Extract the whole zip first ^(right-click - Extract All^), then run this file from the extracted folder.
  pause
  exit /b 1
)
set PYTHONUTF8=1
"%~dp0python\python.exe" "%~dp0app\run_desktop.py" %*
if errorlevel 1 pause
"""

README = """Kain AI - Windows

Easiest: run KainAI-Setup.exe. It adds Kain AI to the desktop and the Start menu.

Portable (no install): extract the whole zip (right-click - Extract All), open the folder and
double-click "Kain AI (console).bat".

Kain AI opens in its own window. From the menu open "النماذج والـ API" and connect the model you want
with its API key. Closing the window stops Kain AI.
Kain AI only listens on this computer (127.0.0.1). Chats, API keys and projects are kept in
%LOCALAPPDATA%\\Kain AI (uninstalling the program does not delete them). Log: %LOCALAPPDATA%\\Kain AI\\kain.log
If Windows SmartScreen warns: More info - Run anyway.
For the coding agent to run bash commands, install Git for Windows (git-scm.com); without it the agent uses cmd.
"""


def make_icon(path: Path) -> None:
    from PIL import Image, ImageDraw
    big = 512
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = big / 32                                   # same geometry as frontend/favicon.svg (32x32)
    hexa = [(16, 1.8), (28.3, 8.9), (28.3, 23.1), (16, 30.2), (3.7, 23.1), (3.7, 8.9)]
    d.polygon([(x * k, y * k) for x, y in hexa], fill=(208, 122, 63, 255))
    w = int(2.6 * k)
    ink = (26, 18, 8, 255)
    for a, b in [((12.4, 10), (12.4, 22)), ((12.4, 16.4), (19.4, 10)), ((14.3, 14.6), (19.9, 22))]:
        d.line([(a[0] * k, a[1] * k), (b[0] * k, b[1] * k)], fill=ink, width=w)
        for x, y in (a, b):
            d.ellipse([x * k - w / 2, y * k - w / 2, x * k + w / 2, y * k + w / 2], fill=ink)
    im.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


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

    (dest / "Kain AI (console).bat").write_bytes(LAUNCHER.replace("\n", "\r\n").encode("utf-8"))
    (dest / "README.txt").write_bytes(README.replace("\n", "\r\n").encode("utf-8"))
    make_icon(dest / "kain.ico")

    archive = shutil.make_archive(str(a.out / "KainAI-Windows"), "zip", a.out, "KainAI-Windows")
    print(f"built {dest}\n      {archive}")

    makensis = shutil.which("makensis")
    if not makensis:
        print("makensis not found: install NSIS to also build KainAI-Setup.exe")
        return 0
    setup = (a.out / "KainAI-Setup.exe").resolve()
    subprocess.run([makensis, "-V2", f"-DPAYLOAD={dest.resolve()}", f"-DOUTFILE={setup}", f"-DVERSION={VERSION}",
                    str(ROOT / "scripts" / "installer.nsi")], check=True)
    print(f"      {setup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
