"""VOID ZERO — Python binding (ctypes) for build/libvoidzero.so.

Python only does orchestration and tokenisation; every model computation runs inside the C library.
Tokeniser: the Hugging Face `tokenizers` package (Rust) reading the model's own tokenizer.json.
This is an external dependency used ONLY for text <-> token-id conversion (documented in docs/06).
"""
import ctypes as C
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(_HERE, "..", "build", "libvoidzero.so")
MODE_RAM, MODE_STREAM = 0, 1
STAT_NAMES_PF = ["prefetch_issued", "prefetch_bytes", "prefetch_hits", "prefetch_wasted_bytes", "prefetch_wait_s",
                 "pred_hits", "pred_true", "pred_n"]
STAT_NAMES = ["bytes_read", "io_wait_s", "forward_s", "matmul_s", "attn_s", "n_forward", "n_tokens",
              "layer_loads", "resident_weight_bytes", "kv_cache_bytes", "expert_touched_bytes", "expert_hits",
              "expert_misses", "expert_bytes_read", "expert_load_s",
              "dense_hits", "dense_misses", "dense_bytes_read", "embedding_bytes_read",
              "mem_global_bytes", "mem_ring_bytes", "mem_dense_bytes", "mem_expert_bytes"] + STAT_NAMES_PF


class Header(C.Structure):
    _pack_ = 1
    _fields_ = [("magic", C.c_uint32), ("version", C.c_uint32), ("data_offset", C.c_uint64),
                ("table_end", C.c_uint64), ("json_len", C.c_uint32)] + \
               [(n, C.c_uint32) for n in ("arch", "wtype", "n_tensors", "n_layers", "d_model", "n_heads", "n_kv",
                                         "head_dim", "d_ff", "vocab", "max_pos", "tie")] + \
               [("rope_theta", C.c_double), ("rms_eps", C.c_double)] + \
               [(n, C.c_uint32) for n in ("qkv_bias", "bos", "eos", "group",
                                         "n_experts", "top_k", "norm_topk", "qk_norm", "exp_ff",
                                         "norm_type")] + [("clip_qkv", C.c_float)]


DUMP_FN = C.CFUNCTYPE(None, C.c_char_p, C.c_int, C.POINTER(C.c_float), C.c_int64, C.c_void_p)

_lib = None


def lib():
    global _lib
    if _lib is None:
        L = C.CDLL(LIB_PATH)
        L.vz_llm_open.restype = C.c_void_p
        L.vz_llm_open.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_int]
        L.vz_llm_open_ex.restype = C.c_void_p
        L.vz_llm_open_ex.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        L.vz_llm_close.argtypes = [C.c_void_p]
        L.vz_llm_header.restype = C.POINTER(Header)
        L.vz_llm_header.argtypes = [C.c_void_p]
        L.vz_llm_forward.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.c_int, C.c_int, C.POINTER(C.c_float), C.c_int]
        L.vz_llm_set_expert_cache.argtypes = [C.c_void_p, C.c_int]
        if hasattr(L, "vz_llm_set_prefetch"):
            L.vz_llm_set_prefetch.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_float)]
        L.vz_llm_set_plan.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int]
        L.vz_llm_preload.argtypes = [C.c_void_p]
        L.vz_llm_verify_resident.argtypes = [C.c_void_p]
        L.vz_llm_layer_stats.argtypes = [C.c_void_p] + [C.POINTER(C.c_double)] * 4
        L.vz_llm_layer_bytes.restype = C.c_uint64
        L.vz_llm_layer_bytes.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_uint64)]
        L.vz_llm_set_dump.argtypes = [C.c_void_p, DUMP_FN, C.c_void_p]
        L.vz_sample.argtypes = [C.POINTER(C.c_float), C.c_int, C.c_float, C.c_float, C.POINTER(C.c_uint64)]
        L.vz_llm_stats.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
        L.vz_llm_reset_stats.argtypes = [C.c_void_p]
        L.vz_llm_verify.argtypes = [C.c_void_p]
        L.vzm_checksum.restype = C.c_uint64
        L.vzm_checksum.argtypes = [C.c_char_p, C.c_size_t]
        L.vz_matmul_blob.argtypes = [C.c_int, C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_float), C.c_int, C.POINTER(C.c_float)]
        L.vz_rmsnorm.argtypes = [C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_int, C.c_double, C.POINTER(C.c_float)]
        L.vz_rope.argtypes = [C.POINTER(C.c_float), C.c_int, C.c_int, C.c_int, C.c_double]
        _lib = L
    return _lib


def fptr(a):
    return a.ctypes.data_as(C.POINTER(C.c_float))


class Model:
    def __init__(self, path, mode=MODE_RAM, max_seq=2048, io_threads=4, ring=3, lazy=False):
        self.L = lib()
        self.h = None
        self.ptr = self.L.vz_llm_open_ex(path.encode(), mode, max_seq, io_threads, ring, int(lazy))
        if not self.ptr:
            raise RuntimeError(f"cannot open {path}")
        self.h = self.L.vz_llm_header(self.ptr).contents
        self.vocab = self.h.vocab
        self.max_seq = max_seq
        self._dump_cb = None

    def close(self):
        if self.ptr:
            self.L.vz_llm_close(self.ptr)
            self.ptr = None

    __del__ = close

    def forward(self, tokens, pos, all_logits=False):
        t = np.ascontiguousarray(tokens, dtype=np.int32)
        T = len(t)
        out = np.empty((T if all_logits else 1, self.vocab), dtype=np.float32)
        rc = self.L.vz_llm_forward(self.ptr, t.ctypes.data_as(C.POINTER(C.c_int32)), T, pos, fptr(out),
                                   1 if all_logits else 0)
        if rc:
            raise RuntimeError(f"vz_llm_forward failed ({rc})")
        return out if all_logits else out[0]

    def capture(self, store):
        """Record intermediate tensors into `store[(name, layer)] = np.ndarray` (None disables)."""
        if store is None:
            self._dump_cb = DUMP_FN(lambda *a: None)
            self.L.vz_llm_set_dump(self.ptr, self._dump_cb, None)
            self.L.vz_llm_set_dump(self.ptr, DUMP_FN(), None)
            return

        def cb(name, layer, data, n, user):
            store[(name.decode(), layer)] = np.ctypeslib.as_array(data, shape=(n,)).copy()
        self._dump_cb = DUMP_FN(cb)
        self.L.vz_llm_set_dump(self.ptr, self._dump_cb, None)

    def sample(self, logits, temperature=0.0, top_p=1.0, rng=None):
        rng = rng if rng is not None else C.c_uint64(0x9E3779B97F4A7C15)
        lg = np.ascontiguousarray(logits, dtype=np.float32)
        return self.L.vz_sample(fptr(lg), len(lg), temperature, top_p, C.byref(rng))

    def stats(self):
        a = (C.c_double * len(STAT_NAMES))()
        self.L.vz_llm_stats(self.ptr, a)
        return dict(zip(STAT_NAMES, list(a)))

    def set_plan(self, dense_resident, expert_slots=None, embd_resident=True):
        """Apply a residency plan (stream mode). dense_resident / expert_slots: one entry per layer."""
        L = self.h.n_layers
        d = (C.c_int * L)(*[int(bool(x)) for x in dense_resident])
        e = (C.c_int * L)(*[int(x) for x in expert_slots]) if expert_slots is not None else None
        rc = self.L.vz_llm_set_plan(self.ptr, d, e, int(bool(embd_resident)))
        if rc:
            raise RuntimeError(f"vz_llm_set_plan failed ({rc})")

    def set_prefetch(self, mode, lookahead=1, topn=8, threads=4, table=None):
        """mode 0 off, 1 pre-gating, 2 table ([L][E][E] float32)."""
        tp = None
        if table is not None:
            self._pf_table = np.ascontiguousarray(table, dtype=np.float32)
            tp = fptr(self._pf_table)
        rc = self.L.vz_llm_set_prefetch(self.ptr, mode, lookahead, topn, threads, tp)
        if rc:
            raise RuntimeError(f"vz_llm_set_prefetch failed ({rc})")

    def preload(self):
        return self.L.vz_llm_preload(self.ptr)

    def verify_resident(self):
        return self.L.vz_llm_verify_resident(self.ptr)

    def layer_stats(self):
        L = self.h.n_layers
        arrs = [(C.c_double * L)() for _ in range(4)]
        self.L.vz_llm_layer_stats(self.ptr, *arrs)
        return dict(zip(["dense_reads", "dense_bytes", "expert_reads", "expert_bytes"], [list(a) for a in arrs]))

    def layer_bytes(self):
        eb = C.c_uint64()
        dense = [int(self.L.vz_llm_layer_bytes(self.ptr, l, C.byref(eb))) for l in range(self.h.n_layers)]
        return dense, int(eb.value)

    def set_expert_cache(self, slots):
        self.L.vz_llm_set_expert_cache(self.ptr, slots)

    def reset_stats(self):
        self.L.vz_llm_reset_stats(self.ptr)

    def verify(self):
        return self.L.vz_llm_verify(self.ptr)


def load_tokenizer(model_dir):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))


def generate(model, tok, prompt, max_new=32, temperature=0.0, top_p=1.0, seed=1, stop_ids=()):
    """Prefill the prompt in one forward, then decode token by token. Returns (text, ids, timings)."""
    import time
    ids = tok.encode(prompt).ids
    rng = C.c_uint64(seed * 0x9E3779B97F4A7C15 % (1 << 64) or 1)
    t0 = time.perf_counter()
    logits = model.forward(ids, 0)
    t_first = time.perf_counter() - t0
    out, pos = [], len(ids)
    t_dec = time.perf_counter()
    for _ in range(max_new):
        nxt = model.sample(logits, temperature, top_p, rng)
        out.append(nxt)
        if nxt in stop_ids or pos + 1 >= model.max_seq:
            break
        logits = model.forward([nxt], pos)
        pos += 1
    t_dec = time.perf_counter() - t_dec
    return tok.decode(out), ids, out, dict(prompt_tokens=len(ids), new_tokens=len(out),
                                           ttft_s=t_first, decode_s=t_dec)


def rss_mb():
    with open("/proc/self/status") as f:
        d = dict(line.split(":", 1) for line in f)
    return int(d["VmRSS"].split()[0]) / 1024, int(d["VmHWM"].split()[0]) / 1024
