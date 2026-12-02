#!/usr/bin/env python3
"""Builds the measured tables of docs/08-adaptive-memory-computing.md from results/phase8/ (raw JSON)."""
import glob
import json
import os
import statistics as S

R = "results/phase8"
SEGN = {"olmoe_en_wiki_eval.npy": "إنجليزي", "olmoe_code_eval.npy": "كود", "olmoe_ar_wiki_eval.npy": "عربي",
        "olmoe_chat_eval.npy": "محادثة"}
out = {}


def load(p):
    return json.load(open(p))


# ---------------- step 1: static vs adaptive
rows = ["| الحد | السياسة | المقطع | رمز/ث (تكرار 1 / 2) | بايت/رمز | إصابة الخبراء | زمن التخطيط | logits مطابقة |", "|---|---|---|---|---|---|---|---|"]
for b in (768, 1024):
    for pol in ("static", "adaptive"):
        runs = [load(f) for f in sorted(glob.glob(f"{R}/step1/{pol}_{b}MB_rep*.json"))]
        for si in range(4):
            seg = runs[0]["runs"][si]
            toks = " / ".join(f"{r['runs'][si]['tok_s']:.2f}" for r in runs)
            ident = sum(r["runs"][si]["logits_identical_steps"] for r in runs)
            tot = sum(r["runs"][si]["steps"] for r in runs)
            rows.append(f"| {b} MB | {pol} | {SEGN[seg['segment']]} | {toks} | {seg['disk_bytes_per_token'] / 1e6:.0f} MB | "
                        f"{100 * seg['expert_hit_rate']:.1f}% | {sum(r['runs'][si]['planning_s'] for r in runs) / len(runs):.2f} ث | {ident}/{tot} |")
out["step1"] = "\n".join(rows)
rows = ["| السيناريو | السياسة | الحدث | هل طُبّق الحد؟ | الاستخدام بعد الحدث | رمز/ث بعد الحدث (عربي / محادثة) | logits مطابقة (كل المقاطع) |", "|---|---|---|---|---|---|---|"]
for scen, name in (("pressure_2048to1024", "ضغط: 2048 → 1024 MB"), ("relief_768to2048", "انفراج: 768 → 2048 MB")):
    for pol in ("static", "adaptive"):
        d = load(f"{R}/step1/{scen}_{pol}.json")
        ev = d["runs"][2]["pressure_event"]
        rows.append(f"| {name} | {pol} | قبل المقطع 3 | {'نعم' if ev['limit_applied'] else 'لا — ' + ev['error'][:40]} | "
                    f"{d['runs'][2]['cgroup_usage_mb']:.0f} MB (الحد {d['runs'][2]['cgroup_limit_mb']:.0f}) | "
                    f"{d['runs'][2]['tok_s']:.2f} / {d['runs'][3]['tok_s']:.2f} | "
                    f"{sum(r['logits_identical_steps'] for r in d['runs'])}/{sum(r['steps'] for r in d['runs'])} |")
out["step1_scen"] = "\n".join(rows)

# ---------------- step 2: context x budget
rows = ["| الحد | السياق | سياسة 7B (KV مخطط لـ 128) | محرك الميزانية (KV f32) | محرك الميزانية (KV q8) |", "|---|---|---|---|---|"]


def outcome(p):
    if not os.path.exists(p):
        return "—"
    d = load(p)
    log = p.replace(".json", ".log")
    if d["outcome"] == "running" or (os.path.exists(log) and "exit=137" in open(log).read()):
        return "**قُتل (OOM، exit 137)**"
    if d["outcome"] == "ok":
        return f"ok — decode {d['decode_tok_s']:.2f} رمز/ث، ذروة {d['cgroup_max_mb']:.0f} MB، خانات {d.get('expert_slots_end')}"
    return f"{d['outcome']}: {d.get('reason', '')[:70]}"


for b in (512, 1024, 2048, 4096):
    for c in (128, 512, 1024, 2048, 4096):
        p7, pe = f"{R}/step2/ctx_phase7b_{b}MB_{c}.json", f"{R}/step2/ctx_budget_engine_{b}MB_{c}.json"
        pq = f"{R}/step6/ctx_q8_{b}MB_{c}.json"
        if not any(os.path.exists(x) for x in (p7, pe, pq)):
            continue
        rows.append(f"| {b} MB | {c} | {outcome(p7)} | {outcome(pe)} | {outcome(pq)} |")
out["step2"] = "\n".join(rows)

# ---------------- step 3
rows = ["| الحد | المقطع | معايرة WikiText فقط: بايت/رمز (رمز/ث) | معايرة مختلطة | معايرة مطابقة للمجال (oracle) |", "|---|---|---|---|---|"]
for b in (768, 1024):
    w, mx = load(f"{R}/step3/paired_static_wiki_{b}MB.json"), load(f"{R}/step3/paired_static_mixed_{b}MB.json")
    for si, dom in enumerate(("en_wiki", "code", "ar_wiki", "chat")):
        mt = [load(f) for f in sorted(glob.glob(f"{R}/step3/static_matched_{dom}_{b}MB_rep*.json"))]
        rows.append(f"| {b} MB | {SEGN[w['runs'][si]['segment']]} | {w['runs'][si]['disk_bytes_per_token'] / 1e6:.0f} MB ({w['runs'][si]['tok_s']:.2f}) | "
                    f"{mx['runs'][si]['disk_bytes_per_token'] / 1e6:.0f} MB ({mx['runs'][si]['tok_s']:.2f}) | "
                    f"{mt[0]['runs'][0]['disk_bytes_per_token'] / 1e6:.0f} MB ({S.mean(x['runs'][0]['tok_s'] for x in mt):.2f}) |")
out["step3"] = "\n".join(rows)
tv = load(f"{R}/step3/domain_distance.json")
out["step3_tv"] = "، ".join(f"{k.replace('|', '↔')}: {v:.2f}" for k, v in sorted(tv.items(), key=lambda kv: kv[1]))

# ---------------- step 4
d = load(f"{R}/step4/storage_virtual_vm.json")
T = d["tests"]
rows = ["| الاختبار | النتيجة |", "|---|---|",
        f"| قراءة تسلسلية 4 MiB، QD1 | {T['1_sequential_4MiB_qd1']['GBps']:.2f} GB/s |",
        f"| عشوائي 4 KiB، QD1 | {T['2_random_4KiB_qd1']['iops']:.0f} IOPS، p50/p99 {T['2_random_4KiB_qd1']['lat_ms']['50']:.3f}/{T['2_random_4KiB_qd1']['lat_ms']['99']:.3f} ms |"]
for r in T["3_small_blocks"]:
    if r["qd"] in (1, 32):
        rows.append(f"| عشوائي {r['block'] // 1024} KiB، QD{r['qd']} | {r['GBps']:.2f} GB/s، {r['iops']:.0f} IOPS، p99 {r['lat_ms']['99']:.2f} ms |")
for r in T["4_large_blocks"]:
    rows.append(f"| عشوائي {r['block'] >> 20} MiB، QD{r['qd']} | {r['GBps']:.2f} GB/s، p99 {r['lat_ms']['99']:.1f} ms |")
for r in T["6_void_zero_sizes"]:
    nm = "كتلة خبير (3.54 MB)" if r["block"] < 5 << 20 else "طبقة كثيفة (10 MB)"
    rows.append(f"| {nm}، QD{r['qd']} | {r['GBps']:.2f} GB/s، p50/p99 {r['lat_ms']['50']:.1f}/{r['lat_ms']['99']:.1f} ms |")
pc = T["7_page_cache"]
rows.append(f"| 1 MiB عشوائي QD4: O_DIRECT / مخزّن بارد / مخزّن دافئ | {pc['direct']['GBps']:.2f} / {pc['buffered_cold']['GBps']:.2f} / {pc['buffered_warm']['GBps']:.2f} GB/s |")
sd = T["8_sustained"]
rows.append(f"| مستمر 60 ث (الربع الأول → الأخير) | {sd['first_quarter_GBps']:.2f} → {sd['last_quarter_GBps']:.2f} GB/s؛ قراءات حرارة: {'لا يوجد' if not any(sd['temperatures']) else 'متوفرة'} |")
out["step4"] = "\n".join(rows)

# ---------------- step 5
h = load(f"{R}/step5/head_modes.json")
rows = ["| الوضع | رمز/ث | صفوف محسوبة/رمز | بايت رأس اللغة من القرص/رمز | ذاكرة الهياكل العامة | الصحة |", "|---|---|---|---|---|---|",
        f"| 0 مقيم (مرجع) | {h['reference']['tok_s']:.2f} | 50304 | 0 | {h['reference']['global_mem_after_mb']:.0f} MB | مرجع |"]
for r in h["runs"]:
    if r["mode"] == 1:
        rows.append(f"| 1 مبثوث | {r['tok_s']:.2f} | {r['head_rows_per_token']:.0f} | {r['head_bytes_per_token'] / 1e6:.0f} MB | {r['global_mem_after_mb']:.0f} MB | logits مطابقة {r['bit_identical_steps']}/288 |")
    else:
        rows.append(f"| 2 top-{r['topk']} دقيق، {r['hot']} صفاً ساخناً | {r['tok_s']:.2f} | {r['head_rows_per_token']:.0f} ({100 * r['rows_fraction']:.0f}%) | "
                    f"{r['head_bytes_per_token'] / 1e6:.0f} MB | {r['global_mem_after_mb']:.0f} MB | top-K مطابق {r['topk_indices_identical']}/{r['steps']}، القيم {r['topk_values_identical']}/{r['steps']}؛ "
                    f"الوضع التقريبي (الساخنة فقط): argmax صحيح {100 * r['approx_hot_only_argmax_correct']:.1f}% |")
out["step5"] = "\n".join(rows)
lr = load(f"{R}/step5/lowrank_study.json")
out["step5_lr"] = "، ".join(f"رتبة {x['rank']} / K={x['topk']}: {100 * x['rows_needed_mean']:.0f}%" for x in lr["results"])

# ---------------- step 6
k = load(f"{R}/step6/kv_quality_speed.json")
rows = ["| السياق | KV f32 | KV q8 | ppl f32 | ppl q8 (الفرق) | prefill رمز/ث (f32) | decode f32 / q8 | خطأ logits النسبي q8 | top-1 | توليد مطابق |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in k["runs"]:
    f, q, c = r["f32"], r["q8"], r["q8_vs_f32"]
    rows.append(f"| {r['context']} | {f['kv_bytes'] / 2**20:.0f} MB | {q['kv_bytes'] / 2**20:.0f} MB | {f['ppl']:.3f} | {q['ppl']:.3f} ({c['ppl_delta_pct']:+.2f}%) | "
                f"{f['prefill_tok_s']:.1f} | {f['decode_tok_s']:.2f} / {q['decode_tok_s']:.2f} | {c['rel']:.2e} | {c['top1_agree']:.3f} | {c['greedy_identical']}/16 |")
out["step6"] = "\n".join(rows)

# ---------------- step 8
rows = ["| المحرك | حد RAM | التكميم | prefill رمز/ث | decode رمز/ث | perplexity | ذروة RSS | ذروة cgroup | قراءة من القرص (العملية كلها) |", "|---|---|---|---|---|---|---|---|---|"]
for f in sorted(glob.glob(f"{R}/step8/*.json")):
    d = load(f)
    if d.get("outcome", "").startswith("killed"):
        rows.append(f"| {d['engine']} | {d['budget_mb']} MB | {d['quantisation'][:38]} | — | — | — | — | — | **قُتل (OOM) — {d['configuration'][:60]}** |")
        continue
    rows.append(f"| {d['engine']} | {d['budget_mb'] or 'بلا حد'} | {d['quantisation'][:38]} | {d['prefill_tok_s']:.1f} | {d['decode_tok_s']:.2f} | {d['ppl']:.3f} | "
                f"{d['peak_rss_mb']:.0f} MB | {d.get('cgroup_max_mb', 0):.0f} MB | {d['storage_read_bytes'] / 1e9:.2f} GB |")
out["step8"] = "\n".join(rows)

json.dump(out, open(f"{R}/tables.json", "w"), ensure_ascii=False, indent=1)
for kk, v in out.items():
    print(f"=== {kk}\n{v}\n")
