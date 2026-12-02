#!/usr/bin/env python3
"""Measured tables for docs/10A..10D, from results/phase10/ (raw files)."""
import glob
import json
import os
import statistics as S

R = "results/phase10"
out = {}


def bench_table(files):
    rows = ["| الملف | الإعداد | prefill رمز/ث (الجولات) | الوسيط | decode رمز/ث (الجولات) | الوسيط | ذروة RSS | قراءة/رمز | مطابقة الرموز الجشعة |",
            "|---|---|---|---|---|---|---|---|---|"]
    for f in files:
        d = json.load(open(f))
        for c in ("engine", "void"):
            xs = [x for x in d["runs"] if x.get("config") == c and "prefill_tok_s" in x]
            if not xs:
                continue
            same = "مرجع" if c == "engine" else f"{sum(x['greedy_identical_to_engine'] for x in xs)}/{len(xs)}"
            rows.append(f"| {d['vzm']} ({d['mode']}{', slots ' + str(d['slots']) if 'olmoe' in d['vzm'] and d['mode'] == 'stream' else ''}) | "
                        f"{'vz_llm' if c == 'engine' else 'VOID'} | {' / '.join(f'{x['prefill_tok_s']:.1f}' for x in xs)} | "
                        f"**{S.median(x['prefill_tok_s'] for x in xs):.1f}** | {' / '.join(f'{x['decode_tok_s']:.2f}' for x in xs)} | "
                        f"**{S.median(x['decode_tok_s'] for x in xs):.2f}** | {S.median(x['peak_rss_mb'] for x in xs):.0f} MB | "
                        f"{S.median(x['storage_bytes_per_token'] for x in xs) / 1e6:.1f} MB | {same} |")
    return "\n".join(rows)


out["10A"] = bench_table(sorted(f for f in glob.glob(f"{R}/10A/bench_*.json") if not f.endswith("raw.json")))
out["10B"] = bench_table(sorted(f for f in glob.glob(f"{R}/10B/bench_*.json") if not f.endswith("raw.json")))
out["10D_model"] = bench_table(sorted(f for f in glob.glob(f"{R}/10D/bench_after_*.json") if not f.endswith("raw.json")))
b, a = json.load(open(f"{R}/10D/ops_before.json")), json.load(open(f"{R}/10D/ops_after.json"))
rows = ["| التعليمة | T | قبل µs | بعد µs | التسريع | التصنيف بعد |", "|---|---|---|---|---|---|"]
for x, y in zip(b["ops"], a["ops"]):
    if any(k in x["op"] for k in ("NORM", "ROPE", "MAP", "ROUTE")):
        rows.append(f"| {x['op']} | {x['T']} | {x['us']:.1f} | {y['us']:.1f} | {x['us'] / y['us']:.2f}× | {y['classification']} |")
out["10D_ops"] = "\n".join(rows)
c = json.load(open(f"{R}/10C/sim_volume_bench.json"))
rows = ["| الخطة | prefill رمز/ث | decode رمز/ث | قراءة/رمز | ذاكرة المحرك | زمن كشف الانقطاع | زمن الاستئناف (إعادة 96 رمزاً) |", "|---|---|---|---|---|---|---|"]
for r in c["runs"]:
    rows.append(f"| {'كل الطبقات تُبث' if r['plan_dense_resident'] == 0 else 'كل الطبقات مقيمة'} | {r['prefill_tok_s']:.1f} | {r['decode_tok_s']:.2f} | "
                f"{r['bytes_read_per_token'] / 1e6:.1f} MB | {r['engine_mem_mb']:.0f} MB | "
                f"{r.get('error_detect_s', 0) * 1e3:.0f} ms | {r.get('resume_s', 0) * 1e3:.0f} ms |" if 'resume_s' in r else
                f"| {'كل الطبقات مقيمة'} | {r['prefill_tok_s']:.1f} | {r['decode_tok_s']:.2f} | {r['bytes_read_per_token'] / 1e6:.1f} MB (بعد التحميل الأول) | {r['engine_mem_mb']:.0f} MB | — | — |")
out["10C"] = "\n".join(rows)
out["10C_meta"] = dict(index_seconds=c["index_seconds"], index_bytes=c["index_bytes_internal"], storage_error=c.get("storage_error", ""))
json.dump(out, open(f"{R}/tables.json", "w"), ensure_ascii=False, indent=1)
for k, v in out.items():
    print("===", k); print(v)
