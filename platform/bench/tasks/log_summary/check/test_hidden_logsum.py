from logsum import summarize

LOG = """2024-05-01T10:00:00 INFO started
2024-05-01T10:00:01 error disk full
2024-05-01T10:00:02 ERROR disk full
garbage line
2024-05-01T10:00:03 WARN slow
2024-05-01 10:00:04 ERROR bad timestamp
2024-05-01T10:00:05 ERROR net down

2024-05-01T10:00:06 ERROR auth failed
2024-05-01T10:00:07 ERROR auth failed
2024-05-01T10:00:08 ERROR zzz
2024-05-01T10:00:09 Error   padded msg
2024-05-01T10:00:10 INFO
"""

def test_summary(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("\n".join(line.strip("\n").lstrip() for line in LOG.splitlines()) + "\n")
    r = summarize(str(p))
    assert r["counts"] == {"INFO": 1, "ERROR": 7, "WARN": 1}
    assert r["top_errors"] == [("auth failed", 2), ("disk full", 2), ("net down", 1)]

def test_empty(tmp_path):
    p = tmp_path / "e.log"; p.write_text("")
    assert summarize(str(p)) == {"counts": {}, "top_errors": []}
