#!/usr/bin/env python3
"""Builds the measured tables of docs/08_1-hardware-compute-prototype.md from results/phase8_1/ (raw files)."""
import glob
import json
import os
import statistics as S

R = "results/phase8_1"
out = {}


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip().startswith("{")]


# ---------------------------------------------------------------- kernels: compute vs data movement
K = jl(f"{R}/step5/kernel_bench.jsonl")
bw = [x["GBps"] for x in K if x["mode"] == "membw"]
out["membw"] = f"{S.mean(bw):.1f} GB/s (قراءة فقط، 4 خيوط، مساحة 2 GiB، تكراران: {', '.join(f'{b:.1f}' for b in bw)})"
rows = ["| الصيغة | T (رموز تتشارك قراءة الوزن) | µs/رمز — الوزن في الكاش (حساب) | µs/رمز — الوزن من DRAM | G MAC/s (DRAM) | GB/s أوزان (DRAM) | نسبة زمن الحركة* |", "|---|---|---|---|---|---|---|"]
first = {}
for x in K:
    if x["mode"] == "membw" or x["M"] != 1024 or x["threads"] != 4:
        continue
    first.setdefault((x["dtype"], x["T"], x["mode"]), x)
for dt in ("q4g64", "q8g64", "f32"):
    for T in (1, 4, 16, 64):
        h, c = first.get((dt, T, "hot")), first.get((dt, T, "cold"))
        if not h or not c:
            continue
        mv = max(0.0, 1 - h["us_per_token"] / c["us_per_token"])
        rows.append(f"| {dt} | {T} | {h['us_per_token']:.1f} | {c['us_per_token']:.1f} | {c['GMACs']:.1f} | {c['weight_GBps']:.1f} | {100 * mv:.0f}% |")
out["kernels"] = "\n".join(rows)
rows = ["| الصفوف M في استدعاء واحد (K=2048، Q4، T=1) | ما يقابله | µs/استدعاء (DRAM) | µs لكل 1024 صفاً | G MAC/s | GB/s |", "|---|---|---|---|---|---|"]
names = {1024: "مصفوفة واحدة (gate)", 2048: "gate+up مدمجتان", 4096: "خبيران", 16384: "gate+up لـ 8 خبراء"}
seen = set()
for x in K:
    if x["mode"] == "cold" and x["dtype"] == "q4g64" and x["T"] == 1 and x["threads"] == 4 and x["M"] in names and x["M"] not in seen and x.get("pool_bytes", 0) > 1e9:
        if x["M"] == 1024 and (1024 in seen):
            continue
        seen.add(x["M"])
        rows.append(f"| {x['M']} | {names[x['M']]} | {x['us_per_call']:.0f} | {x['us_per_call'] * 1024 / x['M']:.0f} | {x['GMACs']:.1f} | {x['weight_GBps']:.1f} |")
out["fusion"] = "\n".join(rows)
rows = ["| الخيوط | Q4 1024×2048 من الكاش µs | من DRAM µs | 16384×2048 من DRAM µs | GB/s (16384) |", "|---|---|---|---|---|"]
thr = [x for x in K if x["mode"] != "membw" and x["dtype"] == "q4g64" and x["T"] == 1]
tail = thr[-9:]                                     # the thread-scaling block (3 per thread count)
for i in range(0, 9, 3):
    a, b, c = tail[i:i + 3]
    rows.append(f"| {a['threads']} | {a['us_per_call']:.0f} | {b['us_per_call']:.0f} | {c['us_per_call']:.0f} | {c['weight_GBps']:.1f} |")
out["threads"] = "\n".join(rows)

# ---------------------------------------------------------------- BLAS baseline
B = jl(f"{R}/step6/blas_baseline.jsonl")
rows = ["| T | NumPy/OpenBLAS f32 من الكاش µs/رمز | من DRAM µs/رمز | G MAC/s (DRAM) | VOID f32 من DRAM | VOID Q4 من DRAM |", "|---|---|---|---|---|---|"]
for T in (1, 4, 16, 64):
    h = next((x for x in B if x["T"] == T and x["mode"] == "hot"), None)
    c = next((x for x in B if x["T"] == T and x["mode"] == "cold"), None)
    vf, vq = first.get(("f32", T, "cold")), first.get(("q4g64", T, "cold"))
    if h and c:
        rows.append(f"| {T} | {h['us_per_token']:.1f} | {c['us_per_token']:.1f} | {c['GMACs']:.1f} | {vf['us_per_token']:.1f} | {vq['us_per_token']:.1f} |")
out["blas"] = "\n".join(rows)

# ---------------------------------------------------------------- engine level
def agg(pat):
    fs = sorted(glob.glob(f"{R}/step6/{pat}"))
    ds = [json.load(open(f)) for f in fs]
    return ds


rows = ["| المحرك / الإعداد | حد RAM | prefill رمز/ث (التكرارات) | decode رمز/ث (التكرارات) | الوسيط decode | perplexity | ذروة RSS | توليد مطابق لـ VOID المرجعي |", "|---|---|---|---|---|---|---|---|"]
ref = agg("void_ram_phase8_rep*.json")
refg = ref[0]["greedy"] if ref else None
for name, pat, lim in (("VOID ZERO (سلوك المرحلة 8)", "void_ram_phase8_rep*.json", "بلا حد"),
                       ("VOID ZERO + توازي الخبراء (8.1)", "void_ram_expertpar_rep*.json", "بلا حد"),
                       ("llama.cpp (q4_0)", "llamacpp_nolimit_rep*.json", "بلا حد"),
                       ("VOID ZERO بث (سلوك 8)", "void_stream2048_phase8_rep*.json", "2048 MB"),
                       ("VOID ZERO بث + توازي الخبراء", "void_stream2048_expertpar_rep*.json", "2048 MB")):
    ds = agg(pat)
    if not ds:
        continue
    same = sum(d["greedy"] == refg for d in ds)
    rows.append(f"| {name} | {lim} | {' / '.join(f'{d['prefill_tok_s']:.1f}' for d in ds)} | {' / '.join(f'{d['decode_tok_s']:.2f}' for d in ds)} | "
                f"**{S.median(d['decode_tok_s'] for d in ds):.2f}** | {ds[0]['ppl']:.3f} | {S.mean(d['peak_rss_mb'] for d in ds):.0f} MB | {same}/{len(ds)} |")
out["engines"] = "\n".join(rows)

# ---------------------------------------------------------------- NDP prototype
def ndp_table(fname):
    N = json.load(open(fname))
    rows = ["| الإعداد | decode رمز/ث | ذروة RSS للمضيف | قراءة المضيف من التخزين/رمز | بايتات الواجهة/رمز (متوسط مع prefill) | ذاكرة الجهاز | حساب الجهاز / انتظار المضيف لكل طبقة | logits مطابقة |", "|---|---|---|---|---|---|---|---|"]
    for r in N["runs"]:
        if "error" in r:
            rows.append(f"| {r['config']} | فشل | | | | | | |")
            continue
        if "device" in r:
            q = r["device"]["requests"]
            itf = f"{(r['interface_bytes_to_device_per_token'] + r['interface_bytes_from_device_per_token']) / 1e3:.0f} KB"
            dev = f"{r['device']['device_rss_mb']:.0f} MB في {int(r['device']['units'])} بنك"
            tm = f"{r['device_compute_s'] / q * 1e3:.2f} / {r['host_wait_s'] / q * 1e3:.2f} ms"
        else:
            itf = dev = tm = "—"
        rows.append(f"| {r['config']} | {r['decode_tok_s']:.2f} | {r['host']['VmHWM']:.0f} MB | {r['host_storage_bytes_per_token'] / 1e6:.1f} MB | {itf} | {dev} | {tm} | {r['logits_identical_steps']}/{r['steps_total']} |")
    return "\n".join(rows)


out["ndp_spin"] = ndp_table(f"{R}/step6/ndp_bench.json")
out["ndp_passive"] = ndp_table(f"{R}/step6/ndp_bench_omp_passive.json")

# ---------------------------------------------------------------- compute study
C = json.load(open(f"{R}/step5/compute_study.json"))
pt = C["4_per_token"]
rows = ["| المكوّن (رمز واحد) | عمليات ضرب-جمع | بايتات أوزان | MAC/بايت |", "|---|---|---|---|"]
for k, v in pt["components"].items():
    if "weight_bytes" in v:
        rows.append(f"| {k} | {v['MACs'] / 1e6:.0f} M | {v['weight_bytes'] / 1e6:.0f} MB | {v['MACs'] / v['weight_bytes']:.2f} |")
rows.append(f"| **المجموع** | **{pt['total_MACs'] / 1e6:.0f} M** | **{pt['total_weight_bytes'] / 1e6:.0f} MB** | **{pt['MAC_per_weight_byte']:.2f}** |")
sc = pt["components"]["attention_scores_per_context_position"]
rows.append(f"| الانتباه (لكل موضع في السياق) | {sc['MACs'] / 1e3:.0f} K | KV {sc['kv_bytes_f32'] / 1e3:.0f} KB (f32) | — |")
out["per_token"] = "\n".join(rows)
rows = ["| T (رموز prefill متتالية) | خبراء فريدون/طبقة (متوسط المجالات) | ميغابايت أوزان خبراء لكل رمز | عامل إعادة الاستخدام | تغيّر MACs |", "|---|---|---|---|---|"]
by = {}
for x in C["1_weight_reuse_prefill"]:
    by.setdefault(x["T"], []).append(x)
for T, xs in sorted(by.items()):
    rows.append(f"| {T} | {S.mean(x['unique_experts_per_layer'] for x in xs):.1f} | {S.mean(x['weight_MB_per_token'] for x in xs):.1f} | "
                f"{S.mean(x['reuse_factor'] for x in xs):.2f}× | لا شيء |")
out["reuse"] = "\n".join(rows)
rows = ["| الطبقة | أصفار تامة في h | نسبة |h| < 1% من الأقصى | خطأ y عند تصفير < 1% | < 10% | خطأ y عند إبقاء أكبر 50% / 25% / 10% أعمدة | نفس الشيء بكتل 64 عموداً |", "|---|---|---|---|---|---|---|"]
for l, v in C["2_3_activation_sparsity"].items():
    e = v["rel_err_zero_below"]
    k = v["rel_err_keep_top_columns"]
    b = v["rel_err_keep_top_64col_blocks"]
    rows.append(f"| {l} | {100 * v['exact_zero_frac']:.3f}% | {100 * v['frac_below']['0.01']:.1f}% | {100 * e['0.01']['mean']:.2f}% | {100 * e['0.1']['mean']:.2f}% | "
                f"{100 * k['keep0.5']['mean']:.1f}% / {100 * k['keep0.25']['mean']:.1f}% / {100 * k['keep0.1']['mean']:.1f}% | "
                f"{100 * b['keep0.5']['mean']:.1f}% / {100 * b['keep0.25']['mean']:.1f}% / {100 * b['keep0.1']['mean']:.1f}% |")
out["sparsity"] = "\n".join(rows)
out["sparsity_validation"] = C["2_validation_numpy_vs_engine_mlp_out_rel_err"]

# ---------------------------------------------------------------- virtual-disk suite runs
rows = ["| التشغيل | السياسة | decode رمز/ث | قراءة/رمز | ذروة cgroup | المخرجات | ملاحظة |", "|---|---|---|---|---|---|---|"]
for d in sorted(glob.glob(f"{R}/hardware_virtual/*/")):
    tag = os.path.basename(d.rstrip("/"))
    for pol in ("phase7_policy", "phase7b_planner", "phase8_adaptive"):
        f = f"{d}{pol}_1024MB.json"
        if not os.path.exists(f):
            continue
        x = json.load(open(f))
        ex = open(f.replace(".json", ".log")).read().strip().splitlines()[-1]
        if pol == "phase8_adaptive":
            rs = x["runs"]
            tok = S.mean(r["tok_s"] for r in rs)
            byt = S.mean(r["disk_bytes_per_token"] for r in rs)
            cg = max(r["cgroup_max_mb"] for r in rs)
            ok = f"{sum(r['logits_identical_steps'] for r in rs)}/{sum(r['steps'] for r in rs)} logits"
        else:
            dd = x["decode"]
            tok, byt, cg = dd["tok_s"], dd["disk_bytes_per_token"], x.get("cgroup_max_usage_mb_decode", 0)
            ok = f"{dd['greedy_identical']}/32 رمز"
        note = "قُتل OOM بعد decode (مرحلة perplexity)" if ex == "exit=-9" else ex
        rows.append(f"| {tag[:40]} | {pol} | {tok:.2f} | {byt / 1e6:.0f} MB | {cg:.0f} MB | {ok} | {note} |")
out["virtual_suite"] = "\n".join(rows)
st = glob.glob(f"{R}/hardware_virtual/*/storage.json")
if st:
    t = json.load(open(st[0]))["tests"]
    out["virtual_storage"] = (f"تسلسلي 4 MiB: {t['1_sequential_4MiB_qd1']['GBps']:.2f} GB/s؛ عشوائي 4 KiB QD1: {t['2_random_4KiB_qd1']['iops']:.0f} IOPS "
                              f"(p99 {t['2_random_4KiB_qd1']['lat_ms']['99']:.2f} ms)؛ كتلة خبير QD8: {t['6_void_zero_sizes'][1]['GBps']:.2f} GB/s")

json.dump(out, open(f"{R}/tables.json", "w"), ensure_ascii=False, indent=1)
for k, v in out.items():
    print(f"=== {k}\n{v}\n")
