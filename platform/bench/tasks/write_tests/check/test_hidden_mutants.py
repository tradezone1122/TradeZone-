import hashlib, os, shutil, subprocess, sys
from pathlib import Path

ORIGINAL = Path("_bench_check/original_slug.py").read_text()
MUTANTS = {
    "keeps_accents": ORIGINAL.replace('.encode("ascii", "ignore").decode("ascii")', ''),
    "no_lower": ORIGINAL.replace(".lower()", ""),
    "no_collapse": ORIGINAL.replace("[^a-z0-9]+", "[^a-z0-9]"),
    "leading_dash": ORIGINAL.replace('.strip("-")', '.rstrip("-")'),
    "no_truncate": ORIGINAL.replace("slug[:max_length]", "slug"),
    "trailing_after_cut": ORIGINAL.replace('slug[:max_length].rstrip("-")', "slug[:max_length]"),
    "no_fallback": ORIGINAL.replace('slug or "n-a"', "slug"),
}

def run_tests(tmp_path, source):
    work = tmp_path / "w"
    shutil.copytree(".", work, ignore=shutil.ignore_patterns("_bench_check", "__pycache__", ".pytest_cache"))
    (work / "slug.py").write_text(source)
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_slug.py"],
                          cwd=work, capture_output=True, text=True)

def test_slug_unchanged():
    assert Path("slug.py").read_text() == ORIGINAL

def test_tests_pass_on_original(tmp_path):
    assert Path("tests/test_slug.py").exists()
    r = run_tests(tmp_path, ORIGINAL)
    assert r.returncode == 0, r.stdout[-2000:]

def test_tests_catch_mutants(tmp_path):
    survived = [name for name, src in MUTANTS.items() if src != ORIGINAL and run_tests(tmp_path / name, src).returncode == 0]
    assert all(src != ORIGINAL for src in MUTANTS.values())
    assert not survived, f"tests did not detect: {survived}"
