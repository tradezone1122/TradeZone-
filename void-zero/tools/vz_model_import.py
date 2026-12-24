#!/usr/bin/env python3
"""VOID MODEL IMPORT MANAGER + COMPATIBILITY ENGINE.

Accepts a model directory (or a .zip / .tar archive, extracted safely) and inspects it WITHOUT executing anything
inside it: config.json, safetensors headers (bounds-checked, data never loaded), shard index, tokenizer data files,
custom-code files (reported, never imported), pickle weights (refused: loading a pickle can execute code).

The architectures VOID can run are taken from the existing converter (`vz_import.ADAPTERS`), so the import manager and
the converter can never disagree.  For a supported architecture the adapter's own tensor plan is checked against the
headers (every tensor present, every shape right).  Required operators are derived from the config and compared with
the operators the VOID engine implements; anything not implemented is listed, never approximated.

Compatibility states:
  SUPPORTED                  architecture + every operator implemented, tokenizer present, f32 preparation fits RAM
  SUPPORTED_WITH_ADAPTATION  as SUPPORTED, but only fits with a listed adaptation (Q8 / Q4 weights or stream mode)
  PARTIALLY_SUPPORTED        runs only through another VOID path or lacks a non-weight piece (e.g. no tokenizer)
  UNSUPPORTED                unknown architecture, unsupported operator, quantised or pickle-only weights
  INVALID_MODEL_DIRECTORY    not a model directory, corrupt / inconsistent files
A report never says READY: READY is a runtime state reached only after preparation AND numerical validation
(tools/vz_orchestrator.py).

    python3 tools/vz_model_import.py <model_dir | archive> [--budget-gb N] [--out report.json]
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import struct
import sys
import tarfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_import  # noqa: E402  (adapters + format constants; nothing is converted here)

STATES = ("SUPPORTED", "SUPPORTED_WITH_ADAPTATION", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "INVALID_MODEL_DIRECTORY")
ST_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
                  "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
SOURCE_DTYPES = {"F32", "F16", "BF16"}          # what vz_import.SafeTensors.get can read
MAX_HEADER = 100 << 20                          # a safetensors JSON header larger than this is refused
MAX_CONFIG = 4 << 20
# Operators the VOID engine implements (src/vz_llm.c, src/vz_kernels.c, src/vz_qgemm.c), named the way they are
# derived from a config below.  Kept explicit so an unsupported operator is reported by name.
ENGINE_OPS = {
    "embedding", "rmsnorm", "layernorm_no_affine", "rope", "gqa_attention", "causal_mask", "qkv_bias", "qk_norm",
    "clip_qkv", "swiglu_mlp", "silu", "moe_softmax_topk", "moe_norm_topk", "lm_head", "tied_lm_head",
}
# Model families that run through a different VOID path than vz_llm (named, not hidden).
OTHER_PATHS = {"kimi_k2": "tools/vz_kimi_real.py (CPU executor, streamed weights)",
               "kimi_k3": "tools/vz_kimi_real.py (CPU executor, streamed weights)",
               "kimi_linear": "tools/vz_kimi_real.py (CPU executor, streamed weights)"}


# ------------------------------------------------------------------ safe archive extraction

class UnsafeArchive(ValueError):
    pass


def _safe_member(name, dest):
    if not name or name.startswith(("/", "\\")) or ":" in name.split("/")[0] or "\0" in name:
        raise UnsafeArchive(f"absolute or invalid member path: {name!r}")
    target = os.path.realpath(os.path.join(dest, name))
    if not (target == os.path.realpath(dest) or target.startswith(os.path.realpath(dest) + os.sep)):
        raise UnsafeArchive(f"member escapes the extraction directory: {name!r}")
    return target


def safe_extract(archive, dest, max_bytes=2 << 40, max_files=100000):
    """Extract a zip / tar archive. Refused: absolute paths, '..', links, devices, more than max_files members or
    max_bytes of declared content (archive bombs). Every member is checked BEFORE anything is written."""
    os.makedirs(dest, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            infos = z.infolist()
            if len(infos) > max_files:
                raise UnsafeArchive("too many members")
            total = 0
            for i in infos:
                _safe_member(i.filename, dest)
                if stat.S_ISLNK(i.external_attr >> 16):
                    raise UnsafeArchive(f"link member refused: {i.filename!r}")
                total += i.file_size
                if total > max_bytes:
                    raise UnsafeArchive("declared size exceeds the limit")
            for i in infos:
                t = _safe_member(i.filename, dest)
                if i.is_dir():
                    os.makedirs(t, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(t), exist_ok=True)
                with z.open(i) as src, open(t, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
        return dest
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            members = t.getmembers()
            if len(members) > max_files:
                raise UnsafeArchive("too many members")
            total = 0
            for m in members:
                _safe_member(m.name, dest)
                if not (m.isfile() or m.isdir()):
                    raise UnsafeArchive(f"link / device member refused: {m.name!r}")
                total += m.size
                if total > max_bytes:
                    raise UnsafeArchive("declared size exceeds the limit")
            for m in members:
                tgt = _safe_member(m.name, dest)
                if m.isdir():
                    os.makedirs(tgt, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(tgt), exist_ok=True)
                with t.extractfile(m) as src, open(tgt, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
        return dest
    raise UnsafeArchive("not a zip or tar archive")


# ------------------------------------------------------------------ file readers (data only)

def read_st_header(path):
    """safetensors header, bounds-checked against the file size. Returns {name: (dtype, shape, nbytes)}."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("file shorter than the 8-byte header length")
        n = struct.unpack("<Q", raw)[0]
        if n == 0 or n > MAX_HEADER or 8 + n > size:
            raise ValueError(f"header length {n} invalid for a {size}-byte file")
        hdr = json.loads(f.read(n))
    if not isinstance(hdr, dict):
        raise ValueError("header is not a JSON object")
    hdr.pop("__metadata__", None)
    data = size - 8 - n
    out = {}
    for name, h in hdr.items():
        dt, shape, (a, b) = h["dtype"], list(h["shape"]), h["data_offsets"]
        if dt not in ST_DTYPE_BYTES:
            raise ValueError(f"{name}: unknown dtype {dt}")
        numel = 1
        for s in shape:
            if not isinstance(s, int) or s < 0:
                raise ValueError(f"{name}: bad shape {shape}")
            numel *= s
        if not (0 <= a <= b <= data) or b - a != numel * ST_DTYPE_BYTES[dt]:
            raise ValueError(f"{name}: data offsets {a}..{b} do not match shape / file")
        out[name] = (dt, tuple(shape), b - a)
    return out


def _json(path, limit=MAX_CONFIG):
    if os.path.getsize(path) > limit:
        raise ValueError(f"{os.path.basename(path)} larger than {limit} bytes")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def required_ops(cfg):
    """Operators a model needs, derived from its config only (nothing guessed from the name)."""
    mt = cfg.get("model_type", "")
    ops = {"embedding", "rope", "gqa_attention", "causal_mask", "lm_head"}
    ops.add("layernorm_no_affine" if mt == "olmo" else "rmsnorm")
    act = cfg.get("hidden_act") or cfg.get("hidden_activation") or cfg.get("activation_function")
    ops.add("swiglu_mlp" if act == "silu" else f"activation:{act}")
    if act == "silu":
        ops.add("silu")
    if cfg.get("tie_word_embeddings"):
        ops.add("tied_lm_head")
    if mt == "qwen2" or cfg.get("attention_bias"):
        ops.add("qkv_bias")
    if mt == "olmoe" or cfg.get("qk_norm"):
        ops.add("qk_norm")
    if cfg.get("clip_qkv"):
        ops.add("clip_qkv")
    if cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts"):
        ops.add("moe_softmax_topk" if mt in ("olmoe", "qwen2_moe", "mixtral") else f"moe_routing:{mt}")
        if cfg.get("norm_topk_prob"):
            ops.add("moe_norm_topk")
    rs = cfg.get("rope_scaling")
    if rs:
        ops.add(f"rope_scaling:{rs.get('rope_type') or rs.get('type')}")
    if cfg.get("use_sliding_window") or (cfg.get("sliding_window") and mt not in ("qwen2",)):
        ops.add("sliding_window_attention")
    if cfg.get("attn_logit_softcapping") or cfg.get("final_logit_softcapping"):
        ops.add("logit_softcapping")
    return sorted(ops)


def estimate_bytes(plan, wtype, cfg, max_seq):
    """VZM size for a weight type, following the converter's own layout (vz_import.build): header page, tensor table +
    metadata area rounded to 4096, then the tensors in plan order with every alignment region on a 4096 boundary."""
    pad = vz_import.padn
    G = vz_import.GROUP
    n = len(plan)
    cur = 4096 + n * vz_import.ENTRY + (2048 + n * 400 + 16384)       # same metadata allowance as the converter
    cur += (-cur) % 4096
    prev = None
    for _, _, shape, is_mat, *rest in plan:
        key = rest[-1] if rest else None
        if key != prev:
            cur += (-cur) % 4096
            prev = key
        numel = 1
        for s in shape:
            numel *= s
        if not is_mat or wtype == "f32":
            cur += pad(4 * numel)
        else:
            M, K = shape
            codes = M * K if wtype == "q8" else M * K // 2
            cur += pad(codes) + 2 * pad(M * (K // G) * 2)
    total = cur + (-cur) % 4096
    L = cfg.get("num_hidden_layers", 0)
    nkv = cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 0))
    hd = cfg.get("head_dim") or (cfg.get("hidden_size", 0) // max(1, cfg.get("num_attention_heads", 1)))
    kv = 2 * L * nkv * hd * 4 * max_seq                # F32 KV cache for max_seq positions
    return total, kv


def ram_budget():
    """Bytes the platform may use: min(MemAvailable, cgroup memory.max - current), from the kernel (no guess)."""
    avail = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            if v != "max" and int(v) < (1 << 60):
                cur = 0
                for q in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
                    if os.path.exists(q):
                        cur = int(open(q).read())
                        break
                avail = min(avail or 1 << 62, int(v) - cur)
        except (OSError, ValueError):
            pass
    return avail or 0


# ------------------------------------------------------------------ inspection

def inspect(path, budget_bytes=None, max_seq=2048, work_dir=None):
    rep = {"source": os.path.abspath(path), "status": None, "reasons": [], "warnings": [], "files": {},
           "architecture": None, "model_type": None, "format": None, "quantization": None,
           "required_ops": [], "supported_ops": [], "unsupported_ops": [], "missing_files": [],
           "adaptations": [], "tensors": 0, "parameters": 0, "source_dtypes": {}, "estimates": {},
           "execution_path": None, "tokenizer": None}

    def done(state, reason=None):
        if reason:
            rep["reasons"].append(reason)
        rep["status"] = state
        return rep

    if os.path.isfile(path):                              # archive: extract safely, then inspect the result
        dest = work_dir or (path + ".extracted")
        try:
            safe_extract(path, dest)
        except (UnsafeArchive, OSError, zipfile.BadZipFile, tarfile.TarError) as e:
            return done("INVALID_MODEL_DIRECTORY", f"archive refused: {e}")
        rep["extracted_to"] = dest
        subs = [os.path.join(dest, x) for x in os.listdir(dest)]
        path = subs[0] if len(subs) == 1 and os.path.isdir(subs[0]) else dest
    if not os.path.isdir(path):
        return done("INVALID_MODEL_DIRECTORY", "path is not a directory")
    root = os.path.realpath(path)

    # -- file inventory (links are never followed outside the directory)
    inv = {"config": [], "weights_safetensors": [], "weights_pickle": [], "weights_gguf": [], "index": [],
           "tokenizer": [], "custom_code": [], "other": []}
    for d, dirs, fs in os.walk(path, followlinks=False):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for f in fs:
            fp = os.path.join(d, f)
            rel = os.path.relpath(fp, path)
            if os.path.islink(fp):
                tgt = os.path.realpath(fp)
                if not tgt.startswith(root + os.sep):
                    rep["warnings"].append(f"symlink {rel} points outside the model directory: ignored")
                    continue
            low = f.lower()
            if low == "config.json":
                inv["config"].append(rel)
            elif low.endswith(".safetensors"):
                inv["weights_safetensors"].append(rel)
            elif low.endswith((".bin", ".pt", ".pth", ".pkl", ".ckpt")) and "tokenizer" not in low:
                inv["weights_pickle"].append(rel)
            elif low.endswith(".gguf"):
                inv["weights_gguf"].append(rel)
            elif low.endswith(".index.json"):
                inv["index"].append(rel)
            elif low in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer.model", "tiktoken.model",
                         "tokenizer_config.json", "special_tokens_map.json") or low.endswith(".tiktoken"):
                inv["tokenizer"].append(rel)
            elif low.endswith(".py"):
                inv["custom_code"].append(rel)
            else:
                inv["other"].append(rel)
    rep["files"] = {k: sorted(v) for k, v in inv.items() if v}
    if inv["custom_code"]:
        rep["warnings"].append(f"{len(inv['custom_code'])} Python file(s) in the model directory: never executed")

    if "config.json" not in [os.path.basename(c) for c in inv["config"]] or not os.path.exists(os.path.join(path, "config.json")):
        rep["missing_files"].append("config.json")
        if inv["weights_gguf"]:
            rep["format"] = "gguf"
            return done("UNSUPPORTED", "GGUF checkpoint: the import manager reads Hugging Face safetensors only")
        return done("INVALID_MODEL_DIRECTORY", "no config.json at the top of the directory")
    try:
        cfg = _json(os.path.join(path, "config.json"))
    except (ValueError, OSError, UnicodeDecodeError) as e:
        return done("INVALID_MODEL_DIRECTORY", f"config.json unreadable: {e}")
    if not isinstance(cfg, dict):
        return done("INVALID_MODEL_DIRECTORY", "config.json is not an object")
    mt = cfg.get("model_type")
    rep["model_type"] = mt
    rep["architecture"] = (cfg.get("architectures") or [None])[0]
    rep["config"] = {k: cfg.get(k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                             "num_key_value_heads", "intermediate_size", "vocab_size",
                                             "max_position_embeddings", "hidden_act", "tie_word_embeddings",
                                             "num_experts", "num_experts_per_tok", "rope_theta", "rope_scaling",
                                             "torch_dtype")}
    if cfg.get("quantization_config"):
        q = cfg["quantization_config"]
        rep["quantization"] = q.get("quant_method") or q.get("format") or "unknown"

    # -- weights
    if not inv["weights_safetensors"]:
        if inv["weights_pickle"]:
            rep["format"] = "pytorch-pickle"
            return done("UNSUPPORTED", "only pickle weights (.bin / .pt): refused, loading a pickle can execute code")
        if inv["weights_gguf"]:
            rep["format"] = "gguf"
            return done("UNSUPPORTED", "GGUF checkpoint: not read by the import manager")
        rep["missing_files"].append("*.safetensors")
        return done("INVALID_MODEL_DIRECTORY", "no weight files")
    rep["format"] = "safetensors"
    tensors = {}
    try:
        idx_path = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            wm = _json(idx_path, 64 << 20)["weight_map"]
            shards = sorted(set(wm.values()))
            for s in shards:
                sp = os.path.join(path, s)
                if not os.path.realpath(sp).startswith(root + os.sep):
                    return done("INVALID_MODEL_DIRECTORY", f"index points outside the directory: {s}")
                if not os.path.exists(sp):
                    rep["missing_files"].append(s)
            if rep["missing_files"]:
                return done("INVALID_MODEL_DIRECTORY", f"missing weight shards: {rep['missing_files']}")
            heads = {s: read_st_header(os.path.join(path, s)) for s in shards}
            for n, s in wm.items():
                if n not in heads[s]:
                    return done("INVALID_MODEL_DIRECTORY", f"index maps {n} to {s}, which does not contain it")
                tensors[n] = heads[s][n]
        elif os.path.exists(os.path.join(path, "model.safetensors")):
            tensors = read_st_header(os.path.join(path, "model.safetensors"))
        else:
            rep["missing_files"].append("model.safetensors or model.safetensors.index.json")
            return done("INVALID_MODEL_DIRECTORY", "safetensors files without model.safetensors / index")
    except (ValueError, KeyError, OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return done("INVALID_MODEL_DIRECTORY", f"weight header unreadable: {e}")
    rep["tensors"] = len(tensors)
    dts = {}
    for dt, shape, nb in tensors.values():
        dts[dt] = dts.get(dt, 0) + 1
        n = 1
        for s in shape:
            n *= s
        rep["parameters"] += n
    rep["source_dtypes"] = dts
    if set(dts) - SOURCE_DTYPES:
        rep["quantization"] = rep["quantization"] or "integer / fp8 tensors: " + ",".join(sorted(set(dts) - SOURCE_DTYPES))

    # -- tokenizer (data files only; the `tokenizers` library parses JSON, it runs no model code)
    tk = {os.path.basename(t) for t in inv["tokenizer"]}
    if "tokenizer.json" in tk:
        try:
            from tokenizers import Tokenizer
            t = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
            rep["tokenizer"] = {"kind": "tokenizers-json", "vocab": t.get_vocab_size()}
            if cfg.get("vocab_size") and t.get_vocab_size() > cfg["vocab_size"]:
                rep["reasons"].append(f"tokenizer vocabulary {t.get_vocab_size()} > model vocab_size {cfg['vocab_size']}")
                return done("INVALID_MODEL_DIRECTORY")
        except Exception as e:                       # noqa: BLE001  (any parse failure is a finding)
            rep["tokenizer"] = {"kind": "tokenizers-json", "error": str(e)[:200]}
    elif tk & {"tokenizer.model", "tiktoken.model"} or any(t.endswith(".tiktoken") for t in tk):
        rep["tokenizer"] = {"kind": "sentencepiece/tiktoken", "note": "not loaded by the generic path"}
    else:
        rep["missing_files"].append("tokenizer.json")

    # -- architecture, operators, tensor plan
    req = required_ops(cfg)
    rep["required_ops"] = req
    rep["supported_ops"] = [o for o in req if o in ENGINE_OPS]
    rep["unsupported_ops"] = [o for o in req if o not in ENGINE_OPS]
    if mt in OTHER_PATHS:
        rep["execution_path"] = OTHER_PATHS[mt]
        return done("PARTIALLY_SUPPORTED", f"{mt}: runs through {OTHER_PATHS[mt]}, not through the orchestrated "
                                           "vz_llm engine")
    if mt not in vz_import.ADAPTERS:
        return done("UNSUPPORTED", f"model_type {mt!r} has no VOID adapter (supported: {sorted(vz_import.ADAPTERS)})")
    if rep["quantization"]:
        return done("UNSUPPORTED", f"pre-quantised source weights ({rep['quantization']}): the converter reads "
                                   "F32 / F16 / BF16 only")
    if rep["unsupported_ops"]:
        return done("UNSUPPORTED", f"operators not implemented by the engine: {rep['unsupported_ops']}")
    try:
        ad = vz_import.ADAPTERS[mt](cfg)
        plan = ad.plan()
    except (KeyError, TypeError, ZeroDivisionError) as e:
        return done("INVALID_MODEL_DIRECTORY", f"config incomplete for {mt}: {e!r}")
    missing = [hf for _, hf, *_ in plan if hf not in tensors]
    bad = [(hf, tensors[hf][1], tuple(shape)) for _, hf, shape, *_ in plan if hf in tensors and tensors[hf][1] != tuple(shape)]
    extra = [n for n in tensors if n not in {p[1] for p in plan} and not ad.ignorable(n)]
    if missing or bad:
        rep["tensor_problems"] = {"missing": missing[:20], "shape_mismatch": bad[:20]}
        return done("INVALID_MODEL_DIRECTORY", f"weights do not match the config: {len(missing)} missing, "
                                               f"{len(bad)} wrong shape")
    if extra:
        rep["tensor_problems"] = {"unexpected": extra[:20]}
        return done("UNSUPPORTED", f"{len(extra)} tensors the {mt} adapter does not map (e.g. {extra[0]})")
    if any(len(s) == 2 and s[1] % vz_import.GROUP for _, _, s, *_ in plan):
        return done("UNSUPPORTED", f"a matrix K dimension is not a multiple of {vz_import.GROUP}")
    rep["execution_path"] = "tools/vz_import.py -> VZM v1 -> src/vz_llm.c (CPU)"

    # -- resources
    budget = ram_budget() if budget_bytes is None else budget_bytes
    est = {"ram_budget_bytes": budget, "max_seq": max_seq}
    for w in ("f32", "q8", "q4"):
        size, kv = estimate_bytes(plan, w, cfg, max_seq)
        est[w] = {"vzm_bytes": size, "kv_bytes": kv, "ram_mode_bytes": size + kv}
    rep["estimates"] = est
    if rep["tokenizer"] is None or "error" in (rep["tokenizer"] or {}):
        return done("PARTIALLY_SUPPORTED", "weights can run, but no usable tokenizer.json (token ids only)")
    if est["f32"]["ram_mode_bytes"] <= budget:
        return done("SUPPORTED")
    for w in ("q8", "q4"):
        if est[w]["ram_mode_bytes"] <= budget:
            rep["adaptations"].append(f"{w} weights (quality gate in preparation) — f32 needs "
                                      f"{est['f32']['ram_mode_bytes'] / 2**30:.1f} GiB > budget {budget / 2**30:.1f} GiB")
            return done("SUPPORTED_WITH_ADAPTATION")
    rep["adaptations"].append("stream mode: layers read from storage per token (SSD-bound, not RAM speed)")
    return done("SUPPORTED_WITH_ADAPTATION")


def dir_fingerprint(path):
    """Content identity of a model directory: SHA-256 over (name, size, mtime) of every file + config bytes."""
    h = hashlib.sha256()
    for d, dirs, fs in os.walk(path, followlinks=False):
        dirs.sort()
        for f in sorted(fs):
            fp = os.path.join(d, f)
            st = os.lstat(fp)
            h.update(f"{os.path.relpath(fp, path)}\0{st.st_size}\0{int(st.st_mtime)}\n".encode())
    cp = os.path.join(path, "config.json")
    if os.path.exists(cp):
        h.update(open(cp, "rb").read())
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path")
    ap.add_argument("--budget-gb", type=float)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = inspect(a.path, None if a.budget_gb is None else int(a.budget_gb * 2**30), a.max_seq)
    s = json.dumps(rep, indent=1, default=str)
    if a.out:
        open(a.out, "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
