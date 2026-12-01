import re
from collections import Counter

LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}) (\S+) (.+)$")


def summarize(path):
    counts, errors = Counter(), Counter()
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            m = LINE.match(raw.rstrip("\n"))
            if not m or not m.group(3).strip():
                continue
            level, msg = m.group(2).upper(), m.group(3).strip()
            counts[level] += 1
            if level == "ERROR":
                errors[msg] += 1
    top = sorted(errors.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    return {"counts": dict(counts), "top_errors": top}
