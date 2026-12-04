#!/usr/bin/env python3
"""Static check of the FPGA flow templates (H1.5). It does NOT run any vendor tool and proves nothing about timing:
it checks that every RTL source in sources.f exists, that the templates reference sources.f, and lists the
placeholders a board choice must fill. Prints one JSON line."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RTL = os.path.join(os.path.dirname(HERE), "rtl")


def main():
    lists = sorted(f for f in os.listdir(HERE) if f.startswith("sources") and f.endswith(".f"))
    srcs = [ln.strip() for f in lists for ln in open(os.path.join(HERE, f)) if ln.strip()]
    missing = [s for s in srcs if not os.path.exists(os.path.join(RTL, s))]
    tpl = []
    for d, _, fs in os.walk(HERE):
        tpl += [os.path.join(d, f) for f in fs if f.endswith(".template")]
    ph = sorted({p for t in tpl for p in re.findall(r"@@([A-Z0-9_]+)@@", open(t).read())})
    uses_sources = all(re.search(r"sources(_\w+)?\.f", open(t).read()) for t in tpl if t.endswith(".tcl.template"))
    res = dict(label="STATIC CHECK of templates (no vendor tool run, no timing)", source_lists=lists, sources=len(srcs),
               missing=missing,
               templates=len(tpl), tcl_templates_use_sources_f=uses_sources, placeholders=ph,
               status="TEMPLATES ONLY - BLOCKED on board + vendor tools (B1, B2)")
    print(json.dumps(res))
    return 0 if not missing and uses_sources and tpl else 1


if __name__ == "__main__":
    sys.exit(main())
