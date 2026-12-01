import subprocess, sys
from pathlib import Path

def run(*args, text="The cat and the hat. The cat sat!\nA dog, a cat.\n"):
    p = Path("_bench_check_input.txt"); p.write_text(text)
    return subprocess.run([sys.executable, "wordcount.py", str(p), *args], capture_output=True, text=True)

def test_unchanged_without_flag():
    r = run()
    assert r.returncode == 0 and r.stdout == "total: 12\n"

def test_top_three():
    r = run("--top", "3")
    assert r.returncode == 0
    assert r.stdout.splitlines() == ["total: 12", "cat 3", "the 3", "a 2"]

def test_apostrophes_and_case():
    r = run("--top", "2", text="Don't DON'T don't stop. Stop")
    assert r.stdout.splitlines() == ["total: 5", "don't 3", "stop 2"]

def test_more_than_available():
    r = run("--top", "50", text="b a")
    assert r.stdout.splitlines() == ["total: 2", "a 1", "b 1"]

def test_invalid_n():
    for bad in ("0", "-2", "x"):
        assert run("--top", bad).returncode == 2
