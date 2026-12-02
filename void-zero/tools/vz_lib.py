"""VOID ZERO — Python binding (ctypes) for build/libvoidzero.so.

Python only does orchestration and tokenisation; every model computation runs inside the C library.
Tokeniser: the Hugging Face `tokenizers` package (Rust) reading the model's own tokenizer.json.
This is an external dependency used ONLY for text <-> token-id conversion (documented in docs/06).
"""
import ctypes as C
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.environ.get("VZ_LIB_PATH") or os.path.join(_HERE, "..", "build", "libvoidzero.so")
MODE_RAM, MODE_STREAM = 0, 1
STAT_NAMES_PF = ["prefetch_issued", "prefetch_bytes", "prefetch_hits", "prefetch_wasted_bytes", "prefetch_wait_s",
                 "pred_hits", "pred_true", "pred_n"]
STAT_NAMES = ["bytes_read", "io_wait_s", "forward_s", "matmul_s", "attn_s", "n_forward", "n_tokens",
              "layer_loads", "resident_weight_bytes", "kv_cache_bytes", "expert_touched_bytes", "expert_hits",
              "expert_misses", "expert_bytes_read", "expert_load_s",
              "dense_hits", "dense_misses", "dense_bytes_read", "embedding_bytes_read",
              "mem_global_bytes", "mem_ring_bytes", "mem_dense_bytes", "mem_expert_bytes"] + STAT_NAMES_PF + \
             ["refusals", "recoveries", "io_retries"]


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
        if hasattr(L, "vz_llm_forward_batch"):
            L.vz_llm_forward_batch.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.POINTER(C.c_int), C.c_int,
                                               C.POINTER(C.c_float)]
        if hasattr(L, "vz_llm_set_prefetch"):
            L.vz_llm_set_prefetch.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_float)]
        L.vz_llm_set_plan.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int]
        L.vz_llm_preload.argtypes = [C.c_void_p]
        if hasattr(L, "vz_llm_set_mem_limit"):
            L.vz_llm_set_mem_limit.argtypes = [C.c_void_p, C.c_uint64]
            L.vz_llm_engine_mem.restype = C.c_uint64
            L.vz_llm_engine_mem.argtypes = [C.c_void_p]
            L.vz_llm_last_error.restype = C.c_char_p
            L.vz_llm_last_error.argtypes = [C.c_void_p]
            L.vz_llm_inject_fault.argtypes = [C.c_int, C.c_int]
            L.vz_llm_set_kv_reserve.argtypes = [C.c_void_p, C.c_int]
        if hasattr(L, "vz_llm_set_head_mode"):
            L.vz_llm_set_head_mode.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_int, C.c_int]
            L.vz_llm_head_stats.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
        if hasattr(L, "vz_llm_set_kv"):
            L.vz_llm_set_kv.argtypes = [C.c_void_p, C.c_int, C.c_int]
            L.vz_llm_kv_release.argtypes = [C.c_void_p, C.c_int]
        if hasattr(L, "vz_llm_kv_session_new"):
            for fn in ("vz_llm_kv_session_new", "vz_llm_kv_session_current"):
                getattr(L, fn).argtypes = [C.c_void_p]
            for fn in ("vz_llm_kv_session_switch", "vz_llm_kv_session_free", "vz_llm_kv_session_used"):
                getattr(L, fn).argtypes = [C.c_void_p, C.c_int]
        if hasattr(L, "vz_llm_monitor"):
            L.vz_llm_monitor.argtypes = [C.c_void_p, C.POINTER(C.c_double), C.POINTER(C.c_double)]
            L.vz_llm_monitor_reset.argtypes = [C.c_void_p]
            L.vz_llm_trace_enable.argtypes = [C.c_void_p, C.c_int]
            L.vz_llm_trace_read.argtypes = [C.c_void_p, C.POINTER(C.c_int16), C.c_int]
            L.vz_llm_resize_experts.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
        if hasattr(L, "vz_ndp_open"):
            L.vz_ndp_open.restype = C.c_void_p
            L.vz_ndp_open.argtypes = [C.c_char_p, C.c_char_p, C.c_int, C.c_int, C.c_int]
            L.vz_ndp_stats.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
            L.vz_ndp_inject_fault.argtypes = [C.c_void_p, C.c_int]
            L.vz_ndp_kill_device.argtypes = [C.c_void_p]
            L.vz_ndp_error.restype = C.c_char_p
            L.vz_ndp_error.argtypes = [C.c_void_p]
            L.vz_ndp_close.argtypes = [C.c_void_p]
            L.vz_llm_set_expert_offload.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
            L.vz_llm_offload_stats.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
            L.vz_llm_set_expert_parallel.argtypes = [C.c_void_p, C.c_int]
        if hasattr(L, "vz_rt_load"):
            L.vz_rt_load.restype = C.c_void_p
            L.vz_rt_load.argtypes = [C.c_char_p, C.c_void_p, C.c_int, C.c_int]
            L.vz_rt_error.restype = C.c_char_p
            L.vz_rt_error.argtypes = [C.c_void_p]
            L.vz_rt_close.argtypes = [C.c_void_p]
            L.vz_rt_set_backend.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int]
            L.vz_rt_set_input.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int]
            L.vz_rt_run.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.c_int, C.c_int, C.c_int, C.c_void_p]
            L.vz_rt_get.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int)]
            L.vz_rt_stats.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
            L.vz_rt_reset_stats.argtypes = [C.c_void_p]
            L.vz_rt_set_kv_mode.argtypes = [C.c_void_p, C.c_int]
            L.vz_rt_trace_enable.argtypes = [C.c_void_p, C.c_int]
            L.vz_rt_trace_read.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
            L.vz_rt_backend_info.argtypes = [C.c_int, C.c_char_p, C.c_int, C.POINTER(C.c_uint32), C.POINTER(C.c_int)]
        if hasattr(L, "vz_fdev_open"):                   # H1.6 FPGA device layer (real driver: none; MOCK model)
            L.vz_fdev_open.restype = C.c_void_p
            L.vz_fdev_open.argtypes = [C.c_char_p]
            L.vz_fdev_close.argtypes = [C.c_void_p]
            L.vz_fdev_last_error.restype = C.c_char_p
            L.vz_fdev_error.restype = C.c_char_p
            L.vz_fdev_error.argtypes = [C.c_void_p]
            L.vz_fdev_discover.argtypes = [C.c_char_p, C.c_int]
            L.vz_fdev_caps_get.argtypes = [C.c_void_p, C.c_void_p]
            L.vz_fdev_stats_get.argtypes = [C.c_void_p, C.c_void_p]
            L.vz_fdev_load.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_uint32, C.c_void_p, C.c_int]
            L.vz_fdev_submit.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32]
            L.vz_fdev_wait.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
            L.vz_fdev_readback.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p]
            L.vz_fdev_qmv.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
            L.vz_fpga_qmv_ref.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
            L.vz_rt_fpga_stats.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.c_int]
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
            raise RuntimeError(f"vz_llm_forward failed ({rc}): {self.last_error()}")
        return out if all_logits else out[0]

    def forward_batch(self, sessions, tokens):
        """S1: one decode token per KV session (distinct sessions), all matrix multiplies batched; returns logits
        [n, vocab]. Each session's KV advances by one position; the current session is unchanged."""
        t = np.ascontiguousarray(tokens, dtype=np.int32)
        s = np.ascontiguousarray(sessions, dtype=np.int32)
        if len(t) != len(s) or len(t) == 0:
            raise ValueError("forward_batch: sessions and tokens must have the same non-zero length")
        out = np.empty((len(t), self.vocab), dtype=np.float32)
        rc = self.L.vz_llm_forward_batch(self.ptr, t.ctypes.data_as(C.POINTER(C.c_int32)),
                                         s.ctypes.data_as(C.POINTER(C.c_int)), len(t), fptr(out))
        if rc:
            raise RuntimeError(f"vz_llm_forward_batch failed ({rc}): {self.last_error()}")
        return out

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
            raise RuntimeError(f"vz_llm_set_plan failed ({rc}): {self.last_error()}")

    def set_prefetch(self, mode, lookahead=1, topn=8, threads=4, table=None):
        """mode 0 off, 1 pre-gating, 2 table ([L][E][E] float32)."""
        tp = None
        if table is not None:
            self._pf_table = np.ascontiguousarray(table, dtype=np.float32)
            tp = fptr(self._pf_table)
        rc = self.L.vz_llm_set_prefetch(self.ptr, mode, lookahead, topn, threads, tp)
        if rc:
            raise RuntimeError(f"vz_llm_set_prefetch failed ({rc})")

    MON_FIELDS = ["expert_hits", "expert_misses", "expert_bytes", "expert_load_s", "dense_reads", "dense_bytes",
                  "dense_load_s", "expert_slots"]

    def monitor(self):
        """Runtime monitor: per-layer cache behaviour and global read latency / KV usage."""
        L = self.h.n_layers
        lay, glo = (C.c_double * (L * 8))(), (C.c_double * 8)()
        self.L.vz_llm_monitor(self.ptr, lay, glo)
        arr = np.array(list(lay)).reshape(L, 8)
        g = list(glo)
        return dict(layers={f: arr[:, i].copy() for i, f in enumerate(self.MON_FIELDS)},
                    read_latency_sum_s=g[0], reads=g[1], read_latency_max_s=g[2], kv_used=int(g[3]),
                    kv_bytes_per_pos=g[4], kv_alloc_pos=int(g[5]), dense_resident=int(g[6]), trace_tokens=int(g[7]))

    def monitor_reset(self):
        self.L.vz_llm_monitor_reset(self.ptr)

    def trace_enable(self, cap=256):
        self.L.vz_llm_trace_enable(self.ptr, cap)
        self._trace_cap = cap

    def trace_read(self):
        L, K = self.h.n_layers, self.h.top_k
        buf = np.zeros((self._trace_cap, L, K), dtype=np.int16)
        n = self.L.vz_llm_trace_read(self.ptr, buf.ctypes.data_as(C.POINTER(C.c_int16)), self._trace_cap)
        return np.sort(buf[:n], axis=2)

    def resize_experts(self, slots):
        arr = (C.c_int * self.h.n_layers)(*[int(x) for x in slots])
        rc = self.L.vz_llm_resize_experts(self.ptr, arr)
        if rc:
            raise RuntimeError(f"vz_llm_resize_experts failed ({rc}): {self.last_error()}")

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

    def last_error(self):
        if not hasattr(self.L, "vz_llm_last_error"):
            return ""
        v = self.L.vz_llm_last_error(self.ptr)
        return v.decode() if v else ""

    def set_mem_limit(self, nbytes):
        self.L.vz_llm_set_mem_limit(self.ptr, int(nbytes))

    def engine_mem(self):
        return int(self.L.vz_llm_engine_mem(self.ptr))

    def set_kv_reserve(self, positions):
        rc = self.L.vz_llm_set_kv_reserve(self.ptr, int(positions))
        if rc:
            raise RuntimeError(f"vz_llm_set_kv_reserve failed ({rc}): {self.last_error()}")

    def set_head_mode(self, mode, hot_ids=(), topk=1):
        """LM head: 0 resident, 1 streamed (exact), 2 exact top-K with hot rows + bounds."""
        ids = (C.c_int * max(1, len(hot_ids)))(*[int(x) for x in hot_ids])
        rc = self.L.vz_llm_set_head_mode(self.ptr, int(mode), ids, len(hot_ids), int(topk))
        if rc:
            raise RuntimeError(f"vz_llm_set_head_mode failed ({rc}): {self.last_error()}")

    def head_stats(self):
        a = (C.c_double * 3)()
        self.L.vz_llm_head_stats(self.ptr, a)
        return dict(calls=a[0], rows_computed=a[1], bytes_read=a[2])

    KV_F32, KV_Q8 = 0, 1

    def set_kv(self, kv_type=0, page=64):
        """KV cache storage: 0 = float32 (exact), 1 = int8 + per-head scale. Discards the current cache."""
        if self.L.vz_llm_set_kv(self.ptr, int(kv_type), int(page)):
            raise RuntimeError("vz_llm_set_kv failed")

    def kv_release(self, keep=0):
        return self.L.vz_llm_kv_release(self.ptr, int(keep))

    # ---- KV sessions: independent sequences on one loaded model (see vz_llm.h) ----
    def session_new(self):
        sid = self.L.vz_llm_kv_session_new(self.ptr)
        if sid < 0:
            raise RuntimeError(f"vz_llm_kv_session_new failed ({sid}): {self.last_error()}")
        return sid

    def session_switch(self, sid):
        if self.L.vz_llm_kv_session_switch(self.ptr, int(sid)):
            raise RuntimeError(f"no KV session {sid}")

    def session_current(self):
        return self.L.vz_llm_kv_session_current(self.ptr)

    def session_free(self, sid):
        if self.L.vz_llm_kv_session_free(self.ptr, int(sid)):
            raise RuntimeError(f"cannot free KV session {sid} (active, 0, or unknown)")

    def session_used(self, sid):
        return self.L.vz_llm_kv_session_used(self.ptr, int(sid))

    @staticmethod
    def inject_fault(kind, count):
        lib().vz_llm_inject_fault(kind, count)

    def set_offload(self, ndp):
        """route every MoE layer's expert computation to a near-data device (NDP object) or None (local)"""
        if ndp is None:
            self.L.vz_llm_set_expert_offload(self.ptr, None, None)
        else:
            fn = C.cast(self.L.vz_ndp_expert_fn, C.c_void_p)
            self.L.vz_llm_set_expert_offload(self.ptr, fn, ndp.ptr)
        self._ndp = ndp

    def set_expert_parallel(self, on):
        self.L.vz_llm_set_expert_parallel(self.ptr, int(on))

    def offload_stats(self):
        a = (C.c_double * 4)()
        self.L.vz_llm_offload_stats(self.ptr, a)
        return dict(calls=a[0], fallbacks=a[1], bytes_to_device=a[2], bytes_from_device=a[3])

    def set_expert_cache(self, slots):
        self.L.vz_llm_set_expert_cache(self.ptr, slots)

    def reset_stats(self):
        self.L.vz_llm_reset_stats(self.ptr)

    def verify(self):
        return self.L.vz_llm_verify(self.ptr)


class Runtime:
    """VOID ISA v0 runtime (phase 9): executes a .vzx program; weights are bound from `model` (RAM mode)."""
    OPS = ["END", "EMB", "NORM", "QMV", "MAP", "CLIP", "ROPE", "KVW", "ATT", "ROUTE", "DSP", "BIAS", "PF"]

    def __init__(self, vzx, model, max_t=256, max_seq=512):
        self.L, self.model = lib(), model
        self.ptr = self.L.vz_rt_load(vzx.encode(), C.c_void_p(model.ptr), int(max_t), int(max_seq))
        if not self.ptr:
            raise RuntimeError("vz_rt_load: " + self.L.vz_rt_error(None).decode())
        import importlib.util
        spec = importlib.util.spec_from_file_location("vzx", os.path.join(_HERE, "voidc", "vzx.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.prog = mod.read(vzx)

    def set_backend(self, backend="cpu", ndp=None, par=True, fdev=None):
        """fpga: needs fdev (FpgaDevice); without one it is refused (no FPGA on this machine)."""
        code = {"cpu": 0, "ndp": 1, "fpga": 2}[backend]
        dev = fdev if backend == "fpga" else ndp
        rc = self.L.vz_rt_set_backend(self.ptr, code, dev.ptr if dev else None, int(par))
        if rc:
            raise RuntimeError(f"vz_rt_set_backend failed ({rc}): " + self.L.vz_rt_error(self.ptr).decode())

    TRACE_DTYPE = np.dtype([(n, "<i4") for n in ("seq", "pc", "op", "layer", "expert", "rows", "in_cols", "out_cols",
                                                   "w_dtype", "w_M", "w_K", "ctx")] + [("w_bytes", "<i8"), ("o", "<i4", 6),
                                                   ("n_assign", "<i4"), ("flags", "<i4")])

    def trace_enable(self, capacity=200000):
        if self.L.vz_rt_trace_enable(self.ptr, int(capacity)):
            raise RuntimeError("trace allocation failed")

    def trace_read(self):
        n = self.L.vz_rt_trace_read(self.ptr, None, 0)
        out = np.zeros(n, dtype=self.TRACE_DTYPE)
        self.L.vz_rt_trace_read(self.ptr, out.ctypes.data, n)
        return np.sort(out, order="seq")

    def fpga_stats(self, timeout_ms=0):
        """(VQMV rows on the FPGA device, rows that fell back to the CPU after a device error, rows not offloadable);
        timeout_ms > 0 sets the device timeout"""
        out = (C.c_uint64 * 3)()
        self.L.vz_rt_fpga_stats(self.ptr, out, int(timeout_ms))
        return int(out[0]), int(out[1]), int(out[2])

    @staticmethod
    def backend_info(backend):
        name, caps, av = C.create_string_buffer(64), C.c_uint32(), C.c_int()
        if lib().vz_rt_backend_info(int(backend), name, 64, C.byref(caps), C.byref(av)):
            return None
        return dict(name=name.value.decode(), caps=[Runtime.OPS[i] for i in range(13) if caps.value >> i & 1], available=bool(av.value))

    def set_kv_mode(self, engine_kv):
        """False: runtime-owned contiguous F32 KV (reference). True: the engine's paged KV (F32 or INT8 per Model.set_kv)"""
        if self.L.vz_rt_set_kv_mode(self.ptr, int(bool(engine_kv))):
            raise RuntimeError("vz_rt_set_kv_mode: the program's attention layout does not match the model")

    def set_input(self, reg, arr):
        arr = np.ascontiguousarray(arr)
        if self.L.vz_rt_set_input(self.ptr, int(reg), arr.ctypes.data, int(arr.shape[0])):
            raise RuntimeError("vz_rt_set_input failed")

    def run(self, tokens=None, T=None, pos=0, out_all=False):
        tk = None
        if tokens is not None:
            tokens = np.ascontiguousarray(tokens, dtype=np.int32)
            T = len(tokens)
            tk = tokens.ctypes.data_as(C.POINTER(C.c_int32))
        r = self.prog["regs"][self.prog["out_reg"]]
        rows = {0: r["rows_fixed"], 1: T, 2: T * self.prog["topk"], 4: T if out_all else 1}.get(r["rows"], T)
        out = np.empty((rows, r["cols"]), dtype=np.float32 if r["dtype"] == 0 else np.int32)
        rc = self.L.vz_rt_run(self.ptr, tk, int(T), int(pos), int(out_all), out.ctypes.data)
        if rc:
            raise RuntimeError(f"vz_rt_run failed ({rc}): " + self.L.vz_rt_error(self.ptr).decode())
        return out

    def get(self, reg):
        rows, cols = C.c_int(), C.c_int()
        self.L.vz_rt_get(self.ptr, int(reg), None, C.byref(rows), C.byref(cols))
        r = self.prog["regs"][reg]
        out = np.empty((rows.value, cols.value), dtype=np.float32 if r["dtype"] == 0 else np.int32)
        self.L.vz_rt_get(self.ptr, int(reg), out.ctypes.data, None, None)
        return out

    def stats(self):
        a = (C.c_double * 32)()
        self.L.vz_rt_stats(self.ptr, a)
        return dict(runs=a[0], insts=a[1], op_seconds={self.OPS[i]: a[2 + i] for i in range(13) if a[2 + i]},
                    register_bytes=a[16], kv_bytes=a[17], ndp_bytes_to=a[18], ndp_bytes_from=a[19], run_s=a[20],
                    dispatched_experts=a[21], ndp_fallbacks=a[22], layers_cycled=a[23], layer_wait_s=a[24], prefetch_hints=a[25])

    def reset_stats(self):
        self.L.vz_rt_reset_stats(self.ptr)

    def close(self):
        if self.ptr:
            self.L.vz_rt_close(self.ptr)
            self.ptr = None


class NDP:
    """Near-data expert device (phase 8.1 prototype). EMULATED: a separate process on the same CPU owns the
    expert weights in U banks; only activations and results cross the interface. Not hardware."""
    STAT = ["requests", "failures", "host_wait_s", "device_compute_s", "bytes_to_device", "bytes_from_device",
            "bank_bytes", "device_rss_mb", "device_load_s", "units", "alive", "unit_bytes_min", "unit_bytes_max"]

    def __init__(self, vzm, units=8, max_t=256, timeout_ms=30000):
        self.L = lib()
        dev = os.path.join(os.path.dirname(LIB_PATH), "vz_ndp_device")
        self.ptr = self.L.vz_ndp_open(dev.encode(), vzm.encode(), int(units), int(max_t), int(timeout_ms))
        if not self.ptr:
            raise RuntimeError("vz_ndp_open failed")

    def stats(self):
        a = (C.c_double * 16)()
        self.L.vz_ndp_stats(self.ptr, a)
        return dict(zip(self.STAT, a[:len(self.STAT)]))

    def error(self):
        return self.L.vz_ndp_error(self.ptr).decode(errors="replace")

    def inject_fault(self, count):
        self.L.vz_ndp_inject_fault(self.ptr, int(count))

    def kill_device(self):
        return self.L.vz_ndp_kill_device(self.ptr)

    def close(self):
        if self.ptr:
            self.L.vz_ndp_close(self.ptr)
            self.ptr = None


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


class FdevCaps(C.Structure):
    _fields_ = [("lanes", C.c_uint32), ("bank_words", C.c_uint32), ("act_groups", C.c_uint32),
                ("out_words", C.c_uint32), ("epi", C.c_uint32), ("is_mock", C.c_uint32), ("name", C.c_char * 64)]


class FdevStats(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ("loads", "load_bytes", "submits", "readback_words", "device_cycles",
                                          "qmv_calls", "qmv_chunks", "timeouts", "tile_errors", "lost")]


class FpgaDevice:
    """H1.6 FPGA device (src/vz_fpga.h). spec "mock[:...]" opens the SOFTWARE MODEL of the tile (not hardware);
    any other spec is a real device path, which fails here (no board, no driver)."""

    def __init__(self, spec="mock"):
        self.L = lib()
        self.ptr = self.L.vz_fdev_open(spec.encode())
        if not self.ptr:
            raise RuntimeError("vz_fdev_open: " + self.L.vz_fdev_last_error().decode())

    @staticmethod
    def discover():
        buf = C.create_string_buffer(4096)
        n = lib().vz_fdev_discover(buf, 4096)
        return [x for x in buf.value.decode().split("\n") if x][:n]

    def caps(self):
        c = FdevCaps()
        self.L.vz_fdev_caps_get(self.ptr, C.byref(c))
        return {k: (getattr(c, k).decode() if k == "name" else int(getattr(c, k))) for k, _ in FdevCaps._fields_}

    def stats(self):
        st = FdevStats()
        self.L.vz_fdev_stats_get(self.ptr, C.byref(st))
        return {k: int(getattr(st, k)) for k, _ in FdevStats._fields_}

    def error(self):
        return self.L.vz_fdev_error(self.ptr).decode()

    def close(self):
        if self.ptr:
            self.L.vz_fdev_close(self.ptr)
            self.ptr = None
