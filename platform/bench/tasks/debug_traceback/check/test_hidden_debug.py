import subprocess, sys
from pathlib import Path
from app.loader import load_rows

def test_cli_works():
    r = subprocess.run([sys.executable, "-m", "app.main", "sales.csv"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "2 rows, total 14.75"

def test_loader_normalizes_any_file(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("  AMOUNT,Region  \n3,eu\n")
    assert load_rows(str(p)) == [{"amount": "3", "region": "eu"}]
