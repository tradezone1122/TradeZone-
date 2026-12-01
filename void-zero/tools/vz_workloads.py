#!/usr/bin/env python3
"""VOID ZERO — multi-workload token sets (phase 8). Uses the MODEL'S OWN tokenizer.

    python3 tools/vz_workloads.py --hf <model_dir> --name olmoe --out-dir <data> --manifest results/phase8/workloads.json

Domains (each split into a CALIBRATION part and a disjoint EVALUATION part, from different documents):
  en_wiki : WikiText-2 raw test (calib tokens [100000,100512) as in phase 7B; eval tokens [0,1024))
  ar_wiki : Arabic Wikipedia (wikimedia/wikipedia 20231101.ar shard 4, CC-BY-SA): calib = articles 0..,
            eval = articles 1000..
  code    : Python source of the CPython standard library installed on this machine (PSF licence):
            calib = json/*.py + textwrap.py, eval = argparse.py
  chat    : OpenAssistant oasst1 validation (Apache-2.0), English conversation trees rendered as
            "User: ...\\nAssistant: ..." ; calib = first trees, eval = later trees
  long    : WikiText-2 tokens [20000, 24096) (4096 contiguous tokens for long-context runs)
"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

RAW = "/home/user/models/data/raw"


def wiki_en():
    import pyarrow.parquet as pq
    return "\n\n".join(pq.read_table("/home/user/models/data/wikitext2-test.parquet").column("text").to_pylist())


def ar_articles():
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(RAW, "ar_wiki_00004.parquet"), columns=["text"]).column("text").to_pylist()
    return t


def chats():
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(RAW, "oasst1_validation.parquet")).to_pylist()
    by = {r["message_id"]: r for r in t}
    out = []
    for r in t:                                  # walk first-reply chains from English root prompts
        if r["parent_id"] is None and r["lang"] == "en":
            conv, cur = [], r
            while cur is not None:
                conv.append(("User" if cur["role"] == "prompter" else "Assistant") + ": " + cur["text"])
                kids = [x for x in t if x["parent_id"] == cur["message_id"]]
                cur = kids[0] if kids else None
            out.append("\n".join(conv))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    tok = vz_lib.load_tokenizer(a.hf)
    enc = lambda s: tok.encode(s).ids
    man = {"tokenizer": os.path.join(a.hf, "tokenizer.json"), "domains": {}}
    en = enc(wiki_en())
    sets = {"en_wiki": (en[100000:100512], en[:1024]), "long": (None, en[20000:24096])}
    arts = ar_articles()
    sets["ar_wiki"] = (enc("\n\n".join(arts[:40]))[:512], enc("\n\n".join(arts[1000:1080]))[:1024])
    lib = os.path.dirname(os.__file__)
    calib_code = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(lib, "json", "*.py"))) + [os.path.join(lib, "textwrap.py")])
    sets["code"] = (enc(calib_code)[:512], enc(open(os.path.join(lib, "argparse.py")).read())[:1024])
    cs = chats()
    sets["chat"] = (enc("\n\n".join(cs[:20]))[:512], enc("\n\n".join(cs[60:120]))[:1024])
    for d, (c, e) in sets.items():
        info = {}
        for part, ids in (("calib", c), ("eval", e)):
            if ids is None:
                continue
            if len(ids) < (512 if part == "calib" else 1024):
                raise SystemExit(f"{d}/{part}: only {len(ids)} tokens")
            f = os.path.join(a.out_dir, f"{a.name}_{d}_{part}.npy")
            np.save(f, np.array(ids, dtype=np.int32))
            info[part] = dict(file=f, tokens=len(ids), preview=tok.decode(ids[:40]))
        man["domains"][d] = info
        print(d, {k: v["tokens"] for k, v in info.items()}, repr(info["eval"]["preview"][:70]))
    os.makedirs(os.path.dirname(a.manifest), exist_ok=True)
    json.dump(man, open(a.manifest, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
