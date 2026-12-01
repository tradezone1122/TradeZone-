#!/usr/bin/env python3
"""Builds the tables of docs/07-memory-residency.md from the raw JSON files in results/phase7b/."""
import glob, json, re, statistics as S
B = [512, 768, 1024, 1536, 2048, 4096, 6144]


def runs(pol, b):
    out = [json.load(open(f"results/phase7b/budget_{pol}_{b}MB.json"))]
    out += [json.load(open(f)) for f in sorted(glob.glob(f"results/phase7b/repeats/budget_{pol}_{b}MB_rep*.json"))]
    return out


def med(xs):
    return S.median(xs)


lines = []
lines.append("| حد RAM | السياسة | decode رمز/ث (وسيط [أدنى–أعلى]، 3 تشغيلات) | بايت من القرص/رمز | منها طبقات كثيفة | إصابة الخبراء | إصابة الكثيفة | انتظار I/O | perplexity | مخرجات مطابقة (logits / 32 رمزاً) | أقصى cgroup |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
summ = {}
for b in B:
    for pol, name in (("baseline", "قبل (سياسة المرحلة 7)"), ("planner", "**بعد (المخطِّط)**")):
        rs = runs(pol, b)
        d = [r["decode"] for r in rs]
        tok = [x["tok_s"] for x in d]
        summ[(pol, b)] = med(tok)
        ok = all(r["prompt_logits_bit_identical"] for r in rs) and all(x["greedy_identical"] == 32 for x in d)
        lines.append(f"| {b} MB | {name} | {med(tok):.2f} [{min(tok):.2f}–{max(tok):.2f}] | {med([x['disk_bytes_per_token'] for x in d]) / 1e6:.0f} MB | "
                     f"{med([x['dense_bytes_per_token'] for x in d]) / 1e6:.0f} MB | {100 * d[0]['expert_hit_rate']:.1f}% | {100 * d[0]['dense_hit_rate']:.0f}% | "
                     f"{100 * med([x['io_wait_share'] for x in d]):.0f}% | {rs[0]['perplexity']['ppl']:.4f} | {'نعم' if ok else 'لا'} ({len(rs)}/{len(rs)}) | "
                     f"{max(r['cgroup_max_usage_mb'] if 'cgroup_max_usage_mb' in r else r['cgroup_max_usage_mb_decode'] for r in rs):.0f} MB |")
print("\n".join(lines))
print()
print("| حد RAM | تسريع (وسيط بعد ÷ وسيط قبل) | تخفيض البايتات/رمز |")
print("|---|---|---|")
for b in B:
    rb, rp = runs("baseline", b)[0]["decode"], runs("planner", b)[0]["decode"]
    print(f"| {b} MB | **{summ[('planner', b)] / summ[('baseline', b)]:.2f}×** | {100 * (1 - rp['disk_bytes_per_token'] / rb['disk_bytes_per_token']):.0f}% |")
print()
print("| حد RAM | قرار المخطِّط: طبقات كثيفة مقيمة | خانات خبراء (مجموع؛ لكل طبقة) | التضمين | الذاكرة: عامة / حلقة / كثيفة / خبراء / KV (MB) | وقت القرص المتوقع/رمز | المقاس من cgroup |")
print("|---|---|---|---|---|---|---|")
for b in B:
    r = runs("planner", b)[0]
    p, mem = r["plan"], r["memory"]
    print(f"| {b} MB | {sum(p['dense_resident'])}/16 | {sum(p['expert_slots'])}: {','.join(map(str, p['expert_slots']))} | {'RAM' if p['embd_resident'] else 'قرص'} | "
          f"{mem['global_mb']:.0f} / {mem['ring_mb']:.0f} / {mem['dense_cache_mb']:.0f} / {mem['expert_cache_mb']:.0f} / {mem['kv_cache_mb']:.0f} | "
          f"{p['predicted_disk_s_per_token'] * 1e3:.0f} ms | {r['cgroup_max_usage_mb']:.0f} MB |")
print()
print("إعادة قراءة الطبقات الكثيفة لكل طبقة خلال 32 رمزاً (بعد التحميل):")
for b in B:
    for pol in ("baseline", "planner"):
        r = runs(pol, b)[0]
        rr = r["decode"]["dense_rereads_per_layer"]
        print(f"- {b} MB {pol}: {sorted(set(int(x) for x in rr))}")
# prefetch
D = {}
for f in glob.glob("results/phase7b/prefetch/*.json"):
    m = re.search(r"pf(\d)_look(\d)_n(\d+)_(\d+)MB_rep(\d)", f)
    D[tuple(map(int, m.groups()))] = json.load(open(f))["decode"]
print()
print("| حد RAM | الإعداد | decode رمز/ث (وسيط) | تسريع مزدوج لكل تكرار (مقابل بدون) | دقة التنبؤ (recall) | إصابة الجلب المسبق | بايت مهدر/رمز | قراءة متزامنة / انتظار الجلب (ث، 32 رمزاً) | بايت/رمز |")
print("|---|---|---|---|---|---|---|---|---|")
names = {(0, 1, 8): "بدون", (1, 1, 8): "pre-gating، الطبقة التالية، 8", (1, 1, 12): "pre-gating، التالية، 12",
         (1, 2, 8): "pre-gating، بعد طبقتين، 8", (2, 1, 8): "جدول الانتقال، التالية، 8"}
for b in (512, 768, 1024, 2048):
    for cfg, nm in names.items():
        reps = [D[cfg + (b, r)] for r in (1, 2, 3) if cfg + (b, r) in D]
        if not reps:
            continue
        sp = [D[cfg + (b, r)]["tok_s"] / D[(0, 1, 8, b, r)]["tok_s"] for r in (1, 2, 3) if cfg + (b, r) in D and (0, 1, 8, b, r) in D]
        x = reps
        print(f"| {b} MB | {nm} | {med([y['tok_s'] for y in x]):.2f} | {', '.join(f'{v:.2f}' for v in sp) if cfg[0] else '—'} | "
              f"{med([y['prediction_recall'] for y in x]):.3f} | {med([y['prefetch_hit_rate'] for y in x]):.3f} | {med([y['prefetch_wasted_bytes_per_token'] for y in x]) / 1e6:.0f} MB | "
              f"{med([y['sync_expert_load_s'] for y in x]):.2f} / {med([y['prefetch_wait_s'] for y in x]):.2f} | {med([y['disk_bytes_per_token'] for y in x]) / 1e6:.0f} MB |")
# sweep verify
print()
print("| حد ذاكرة الهدف | المطالبة | k | رموز/مسح | قبول المسودة | زمن المسح ÷ خطوة واحدة | بايت/مسح (خطوة واحدة) | رمز/ث SV | رمز/ث عادي | التسريع | مطابق للجشع |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for b in (1024, 2048, 4096):
    d = json.load(open(f"results/phase7b/sweep_verify_{b}MB.json"))
    for run in d["runs"]:
        for k, r in run["ks"].items():
            print(f"| {b} MB | {run['prompt'].replace('olmoe_', '').replace('.npy', '')} | {k} | {r['tokens_per_sweep']:.2f} | {r['draft_acceptance_rate']:.2f} | "
                  f"{r['sweep_time_vs_single_step']:.2f} | {r['bytes_per_sweep'] / 1e6:.0f} ({run['plain_bytes_per_step'] / 1e6:.0f}) MB | {r['tok_s']:.2f} | "
                  f"{run['plain_tok_s']:.2f} | {r['speedup_vs_plain']:.2f}× | {'نعم' if r['lossless_identical_to_greedy'] else 'لا'} |")
