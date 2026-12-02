#!/usr/bin/env python3
"""Measured tables for docs/09_1-void-lang-compute-report.md, built from results/phase9/ (raw files)."""
import json
import statistics as S

R = "results/phase9"
out = {}

m1 = json.load(open(f"{R}/m1/runtime_overhead.json"))["median"]
out["m1"] = (f"| برنامج 384 تعليمة VQMV (مصفوفات خبراء رمز decode واحد) | زمن التشغيل {m1['run_ms']:.1f} ms | داخل النوى "
             f"{m1['kernel_ms']:.1f} ms | **كلفة المفسّر {m1['overhead_us_per_inst']:.2f} µs لكل تعليمة** | نفس النوى من Python/ctypes "
             f"{m1['direct_ctypes_ms']:.1f} ms |")

c = json.load(open(f"{R}/m2_m4/compile_report.json"))
rows = ["| البرنامج | أسطر VOID LANG | زمن الترجمة | قيم IR | تعليمات VZX | سجلات (بعد إعادة الاستخدام) | حجم .vzx | دمج silu_mul | دمج LM head | مناطق @bank |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for k, v in c.items():
    r = v["report"]
    rows.append(f"| {k} | {v['source_lines']} | {v['compile_seconds'] * 1e3:.0f} ms | {r['codegen']['values']} | {v['instructions']} | "
                f"{v['registers']} | {v['vzx_bytes']} B | {r['fuse']['silu_mul']} | {r['fuse']['matmul_out']} | {r['placement']['ndp_regions']} |")
out["compile"] = "\n".join(rows)
h = c["olmoe"]["opcode_histogram"]
out["olmoe_ops"] = "، ".join(f"{k} {v}" for k, v in sorted(h.items(), key=lambda x: -x[1]))

for tag, f in (("m5", "moe_layer_bench_after_serial_fix.json"),):
    d = json.load(open(f"{R}/m5/{f}"))
    rows = ["| الخلفية | T | ms لكل طبقة MoE (وسيط) | خبراء/طبقة | أوزان خبراء تُلمس/طبقة | عبر الواجهة/طبقة |", "|---|---|---|---|---|---|"]
    for x in d["runs"]:
        rows.append(f"| {x['config']} | {x['T']} | {x['ms_per_layer_median']:.2f} | {x['experts_per_layer']:.1f} | "
                    f"{x['expert_weight_MB_touched_per_layer']:.1f} MB | {x['interface_KB_per_layer']:.1f} KB |")
    out[tag] = "\n".join(rows)

mm = json.load(open(f"{R}/m7/model.json"))
runs = [x for x in mm["runs"] if "error" not in x]
names = {"engine_phase8": "محرك vz_llm (سلوك 8)", "engine_81": "محرك vz_llm + توازي الخبراء (8.1)",
         "void_serial": "VOID LANG → ISA، CPU تسلسلي", "void_par": "VOID LANG → ISA، CPU توازي الخبراء",
         "void_ndp": "VOID LANG → ISA، خلفية NDP (محاكاة)"}
rows = ["| الإعداد | prefill رمز/ث (3 جولات) | TTFT وسيط (128 رمزاً) | decode رمز/ث (3 جولات) | وسيط decode | perplexity | مطابقة للمحرك (رموز جشعة / ppl) | ذروة RSS |",
        "|---|---|---|---|---|---|---|---|"]
for cfg, nm in names.items():
    xs = [x for x in runs if x["config"] == cfg]
    if not xs:
        continue
    rows.append(f"| {nm} | {' / '.join(f'{x['prefill_tok_s']:.1f}' for x in xs)} | {S.median(x['ttft_s'] for x in xs) * 1e3:.0f} ms | "
                f"{' / '.join(f'{x['decode_tok_s']:.2f}' for x in xs)} | **{S.median(x['decode_tok_s'] for x in xs):.2f}** | {xs[0]['ppl']:.4f} | "
                f"{sum(x['greedy_identical_to_engine'] for x in xs)}/{len(xs)} / {sum(x['ppl_identical_to_engine'] for x in xs)}/{len(xs)} | "
                f"{S.median(x['peak_rss_mb'] for x in xs):.0f} MB |")
out["model"] = "\n".join(rows)
bo = [x for x in runs if x["config"] == "void_par" and x.get("decode_ms_by_op")]
if bo:
    keys = sorted({k for x in bo for k in x["decode_ms_by_op"]})
    agg = {k: S.median(x["decode_ms_by_op"].get(k, 0) for x in bo) for k in keys}
    tot = sum(agg.values())
    rows = ["| التعليمة | ms لكل رمز decode | النسبة |", "|---|---|---|"]
    for k, v in sorted(agg.items(), key=lambda kv: -kv[1]):
        rows.append(f"| {k} | {v:.2f} | {100 * v / tot:.1f}% |")
    out["decode_breakdown"] = "\n".join(rows)
ex = next(x for x in runs if x["config"] == "void_par")
out["rt_mem"] = f"سجلات {ex['runtime_register_mb']:.1f} MB + KV {ex['runtime_kv_mb']:.0f} MB (256 موضعاً)"

ops = json.load(open(f"{R}/m7/ops.json"))
rows = ["| التعليمة | T | السياق | الزمن µs | بايتات يجب نقلها | MAC | حد الذاكرة µs | حد الحساب µs | الكفاءة | التصنيف | < 1 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for o in ops["ops"]:
    rows.append(f"| {o['op']} | {o['T']} | {o['pos'] + 1 if 'ATT' in o['op'] else '—'} | {o['us']:.1f} | {o['bytes'] / 1e6:.2f} MB | {o['macs'] / 1e6:.1f} M | "
                f"{o['roofline_mem_us']:.1f} | {o['roofline_compute_us']:.1f} | {o['efficiency']:.2f} | {o['classification']} | {'نعم' if o['sub_millisecond'] else 'لا'} |")
out["ops"] = "\n".join(rows)
out["limits"] = ops["limits"]
json.dump(out, open(f"{R}/tables.json", "w"), ensure_ascii=False, indent=1)
for k, v in out.items():
    print(f"=== {k}\n{v}\n")
