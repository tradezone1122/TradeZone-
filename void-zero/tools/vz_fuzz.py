#!/usr/bin/env python3
"""VOID ZERO — fuzzing of the binary loaders (phase 17 security audit).

    python3 tools/vz_fuzz.py --target vzx --cases 400 --out results/phase17/fuzz_vzx.json
    python3 tools/vz_fuzz.py --target vzm --cases 300 --out results/phase17/fuzz_vzm.json

vzx: a valid compiled program (tiny synthetic Qwen2 model, lang/qwen2.void) is mutated (random byte flips,
     targeted header/register/weight/instruction field corruption, truncation); each mutant is loaded by the runtime
     and, if accepted, executed for one step. Outcome per case: rejected (error), ran, or CRASH (signal) / HANG.
vzm: a valid tiny VZM file is mutated the same way (header fields, tensor table entries, truncation) and opened by
     the engine (RAM and stream mode) and run for one step.
Every case runs in a child process so that a crash is observed, not suffered. A CRASH or HANG is a defect.
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHILD = r'''
import sys, os
sys.path.insert(0, sys.argv[1]); import vz_lib
kind, vzm, path = sys.argv[2], sys.argv[3], sys.argv[4]
try:
    if kind == "vzx":
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=16)
        rt = vz_lib.Runtime(path, m, max_t=8, max_seq=16)
        rt.run([1, 2, 3], pos=0)
        rt.close(); m.close()
    else:
        for mode in (vz_lib.MODE_RAM, vz_lib.MODE_STREAM):
            m = vz_lib.Model(path, mode=mode, max_seq=16)
            m.forward([1, 2, 3], 0)
            m.close()
    print("RAN")
except Exception as e:
    print("REJECTED", type(e).__name__, str(e)[:160])
'''


def tiny_model(tmp):
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    sys.path.insert(0, HERE)
    import vz_import as I
    from test_vz import write_tiny_qwen2
    d = os.path.join(tmp, "tiny")
    os.makedirs(d, exist_ok=True)
    write_tiny_qwen2(d)
    vzm = os.path.join(d, "tiny-q4.vzm")
    I.build(d, vzm, "q4", verify=False)
    return vzm


def mutate(data, rng, layout):
    b = bytearray(data)
    k = rng.random()
    if k < 0.15:                                             # truncation
        return bytes(b[:rng.randrange(0, len(b))])
    if k < 0.55 and layout:                                  # targeted: overwrite one structured field
        lo, hi = rng.choice(layout)
        off = rng.randrange(lo, max(lo + 1, hi - 3))
        val = rng.choice([0, 1, 0xFF, 0xFFFF, 0x7FFFFFFF, 0xFFFFFFFF, rng.randrange(0, 1 << 32), 0x80000000])
        b[off:off + 4] = struct.pack("<I", val)[:max(0, min(4, len(b) - off))]
        return bytes(b)
    for _ in range(rng.randrange(1, 9)):                     # random bit/byte flips
        i = rng.randrange(len(b))
        b[i] = rng.randrange(256) if rng.random() < 0.5 else b[i] ^ (1 << rng.randrange(8))
    return bytes(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["vzx", "vzm"], required=True)
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="vzfuzz_")
    vzm = tiny_model(tmp)
    if a.target == "vzx":
        sys.path.insert(0, HERE)
        from voidc.voidc import compile_source
        src_path = os.path.join(tmp, "p.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "qwen2.void")).read(), src_path, model_override=vzm)
        from voidc import vzx
        hdr = vzx.HDR.size
        r = vzx.read(src_path)
        nstr = len(open(src_path, "rb").read()) - hdr - vzx.REG.size * len(r["regs"]) - vzx.WGT.size * len(r["weights"]) - vzx.INS.size * len(r["insts"])
        regs0 = hdr + nstr
        w0 = regs0 + vzx.REG.size * len(r["regs"])
        i0 = w0 + vzx.WGT.size * len(r["weights"])
        layout = [(0, hdr), (regs0, w0), (w0, i0), (i0, i0 + vzx.INS.size * len(r["insts"]))]
        base = open(src_path, "rb").read()
    else:
        base = open(vzm, "rb").read()
        import vz_import as I
        _, ents = I.read_vzm(vzm)
        layout = [(0, 256), (4096, 4096 + 192 * len(ents))]
    rng = random.Random(a.seed)
    res = dict(target=a.target, cases=a.cases, seed=a.seed, outcomes={}, defects=[])
    for c in range(a.cases):
        mpath = os.path.join(tmp, f"m{c}.{a.target}")
        open(mpath, "wb").write(mutate(base, rng, layout))
        try:
            p = subprocess.run([sys.executable, "-c", CHILD, HERE, a.target, vzm, mpath], capture_output=True, text=True, timeout=60)
            out = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
            if p.returncode < 0 or (p.returncode != 0 and not out):
                kind = f"CRASH(signal {-p.returncode})" if p.returncode < 0 else f"CRASH(exit {p.returncode})"
            else:
                kind = out.split()[0] if out else "UNKNOWN"
        except subprocess.TimeoutExpired:
            kind, p = "HANG", None
        res["outcomes"][kind] = res["outcomes"].get(kind, 0) + 1
        if kind.startswith(("CRASH", "HANG", "UNKNOWN")):
            keep = os.path.join(ROOT, "results", "phase17", "fuzz_cases")
            os.makedirs(keep, exist_ok=True)
            kp = os.path.join(keep, f"{a.target}_{a.seed}_{c}.bin")
            open(kp, "wb").write(open(mpath, "rb").read())
            res["defects"].append(dict(case=c, kind=kind, file=os.path.relpath(kp, ROOT),
                                       stderr=(p.stderr[-400:] if p else "")))
        os.remove(mpath)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "defects"}), "defects:", len(res["defects"]))


if __name__ == "__main__":
    main()
