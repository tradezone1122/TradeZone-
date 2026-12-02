"""VOID IR and the semantic analyzer that builds it.

VOID IR: a list of SSA values in program order (side effects keep their order), plus closed sub-regions for
`dispatch`. Every value has a static type  TT(dtype, rows, cols, place)  where rows is an int or a symbol:
  'T'   : the number of tokens of a run          'N' : rows routed to one expert inside a dispatch region
  'OUT' : T or 1, chosen when the program runs (all logits or last position)
Weights are compile-time objects checked against the VZM tensor table (name, dtype and shape must match).
The analyzer evaluates everything that is known at compile time (constants, model header fields, loop bounds,
`int` parameters), unrolls `for`, inlines `fn` calls, and type-checks every operation.
"""
from dataclasses import dataclass, field

from .lexer import CompileError

DTYPES_VZM = {0: "f32", 1: "q8g64", 2: "q4g64", 3: "mxfp4"}
HEADER_FIELDS = ("n_layers", "d_model", "n_heads", "n_kv", "head_dim", "d_ff", "vocab", "max_pos", "n_experts",
                 "top_k", "norm_topk", "qk_norm", "exp_ff", "norm_type", "clip_qkv", "rope_theta", "rms_eps", "tie")


@dataclass(frozen=True)
class TT:
    dtype: str
    rows: object
    cols: int
    place: str = "host"

    def __str__(self):
        return f"{self.dtype}[{self.rows},{self.cols}]@{self.place}"


@dataclass
class WeightRef:
    name: str
    dtype: str
    shape: tuple
    place: str = "host"


@dataclass
class ExpertSet:
    prefix: str                    # "blk.3.exp.%d."
    suffixes: list
    layer: int
    place: str
    types: dict                    # suffix -> (dtype, shape) (from expert 0)


@dataclass
class ExpertWeight:
    set: ExpertSet
    index: int
    dtype: str
    shape: tuple


@dataclass
class Value:
    id: int
    op: str
    args: list
    attrs: dict
    ty: object                     # TT or None (pure effects / tuples)
    line: int = 0
    effect: bool = False

    def __repr__(self):
        return f"%{self.id}"


@dataclass
class Region:
    param: Value
    nodes: list
    result: Value = None


@dataclass
class Function:
    name: str
    inputs: list                   # [(name, Value)]
    nodes: list
    output: Value = None
    exact: bool = True
    topk: int = 0
    regions: list = field(default_factory=list)


class Builder:
    def __init__(self, prog, model_path, header, entries):
        self.prog, self.model_path = prog, model_path
        self.h, self.ents = header, entries
        self.next_id = 0
        self.nodes = None
        self.consts = {}
        self.fns = {f.name: f for f in prog.fns}
        self.weights = {w[0]: w for w in prog.weights}
        self.experts = {e[0]: e for e in prog.experts}
        self.topk = 0
        self.stack = []

    # ------------------------------------------------------------------ helpers
    def err(self, msg, line=0):
        raise CompileError(msg, line)

    def emit(self, op, args, attrs, ty, line=0, effect=False):
        v = Value(self.next_id, op, list(args), dict(attrs), ty, line, effect)
        self.next_id += 1
        self.nodes.append(v)
        return v

    def dim(self, d, line):
        if isinstance(d, int):
            return d
        if d in ("T", "N", "OUT"):
            return d
        if d in self.consts and isinstance(self.consts[d], int):
            return self.consts[d]
        self.err(f"unknown dimension '{d}'", line)

    def weight_ref(self, decl, idx_vals, line):
        name, idx, ty, pattern, wline = decl
        if len(idx) != len(idx_vals):
            self.err(f"weight '{name}' needs {len(idx)} index(es)", line)
        tname = pattern.format(**dict(zip(idx, idx_vals)))
        e = self.ents.get(tname)
        if not e:
            self.err(f"tensor '{tname}' (weight {name}) is not in model {self.model_path}", line)
        dt = DTYPES_VZM[e["dtype"]]
        shape = tuple(e["shape"])
        if ty.dtype == "auto":
            if len(shape) == 2 and dt not in ("q4g64", "q8g64", "f32", "mxfp4"):
                self.err(f"weight '{name}': unsupported stored dtype {dt}", line)
        elif dt != ty.dtype:
            self.err(f"weight '{name}': declared dtype {ty.dtype}, the model stores {dt} for '{tname}'", line)
        want = tuple(self.dim(d, wline) for d in ty.dims)
        if want != shape:
            self.err(f"weight '{name}': declared shape {list(want)}, the model has {list(shape)} for '{tname}'", line)
        return WeightRef(tname, dt, shape, ty.place)

    def expert_set(self, decl, layer, line):
        name, var, suff, place, pattern, _ = decl
        prefix = pattern.format(**{var: layer})
        types = {}
        for s in suff:
            e = self.ents.get(prefix.replace("%d", "0") + s)
            if not e:
                self.err(f"expert tensor '{prefix.replace('%d', '0') + s}' not in the model", line)
            types[s] = (DTYPES_VZM[e["dtype"]], tuple(e["shape"]))
        n = self.h.n_experts
        if not n:
            self.err("expert sets need a MoE model", line)
        return ExpertSet(prefix, list(suff), layer, place, types)

    def tensor_type(self, ty, line):
        if ty.dtype not in ("f32", "i32"):
            self.err(f"values must be f32 or i32 (got {ty.dtype}); quantised types are for weights", line)
        if len(ty.dims) == 1:
            return TT(ty.dtype, self.dim(ty.dims[0], line), 1, ty.place)
        if len(ty.dims) != 2:
            self.err("v0 values are 1-D or 2-D [rows, cols]", line)
        return TT(ty.dtype, self.dim(ty.dims[0], line), self.dim(ty.dims[1], line), ty.place)

    # ------------------------------------------------------------------ compile-time evaluation
    def const_eval(self, n, env):
        v = self.eval(n, env)
        if not isinstance(v, (int, float)):
            self.err("expected a compile-time number", n.line)
        return v

    def eval(self, n, env):
        k = n.kind
        if k == "num":
            return n.a
        if k == "name":
            if n.a in env:
                return env[n.a]
            if n.a in self.consts:
                return self.consts[n.a]
            if n.a in self.weights and not self.weights[n.a][1]:      # a single (non-indexed) weight
                return self.weight_ref(self.weights[n.a], [], n.line)
            if n.a in self.weights or n.a in self.experts:
                return ("family", n.a)
            if n.a == "model":
                return ("model",)
            self.err(f"unknown name '{n.a}'", n.line)
        if k == "member":
            base = self.eval(n.a, env)
            if base == ("model",):
                if n.b not in HEADER_FIELDS:
                    self.err(f"model has no field '{n.b}'", n.line)
                v = getattr(self.h, n.b)
                return float(v) if isinstance(v, float) else int(v)
            self.err("member access is only defined on 'model'", n.line)
        if k == "neg":
            v = self.eval(n.a, env)
            if isinstance(v, (int, float)):
                return -v
            self.err("negation of tensors is not in VOID ISA v0", n.line)
        if k == "index":
            base = self.eval(n.a, env)
            i = self.const_eval(n.b, env)
            if isinstance(base, tuple) and base[0] == "family":
                if base[1] in self.weights:
                    if len(self.weights[base[1]][1]) > 1:
                        return ("partial", base[1], [int(i)])
                    return self.weight_ref(self.weights[base[1]], [int(i)], n.line)
                return self.expert_set(self.experts[base[1]], int(i), n.line)
            if isinstance(base, tuple) and base[0] == "partial":          # further index of a multi-index family
                idx = list(base[2]) + [int(i)]
                if len(idx) < len(self.weights[base[1]][1]):
                    return ("partial", base[1], idx)
                return self.weight_ref(self.weights[base[1]], idx, n.line)
            self.err("indexing is only defined on weight families", n.line)
        if k == "bin":
            a, b = self.eval(n.b, env), self.eval(n.c, env)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                r = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if isinstance(a, float) or isinstance(b, float) else a // b}[n.a]
                return r
            if isinstance(a, Value) and isinstance(b, Value):
                return self.binop(n.a, a, b, n.line)
            self.err(f"operator '{n.a}' needs two tensors or two numbers", n.line)
        if k == "call":
            return self.call(n, env)
        if k == "dispatch":
            return self.dispatch(n, env)
        self.err(f"cannot evaluate {k}", n.line)

    # ------------------------------------------------------------------ typing of operations
    def same(self, a, b, what, line):
        if a.ty.rows != b.ty.rows or a.ty.cols != b.ty.cols or a.ty.dtype != b.ty.dtype:
            self.err(f"{what}: shapes/dtypes differ ({a.ty} vs {b.ty})", line)

    def binop(self, op, a, b, line):
        if op not in "+*":
            self.err(f"tensor operator '{op}' is not in VOID ISA v0", line)
        self.same(a, b, f"'{op}'", line)
        if a.ty.dtype != "f32":
            self.err("arithmetic needs f32", line)
        return self.emit("add" if op == "+" else "mul", [a, b], {}, a.ty, line)

    def want_tensor(self, v, line, dtype="f32"):
        if not isinstance(v, Value) or v.ty is None:
            self.err("expected a tensor value", line)
        if dtype and v.ty.dtype != dtype:
            self.err(f"expected {dtype}, got {v.ty.dtype}", line)
        return v

    def want_weight(self, w, line):
        if not isinstance(w, (WeightRef, ExpertWeight)):
            self.err("expected a weight", line)
        return w

    def call(self, n, env):
        if n.a.kind != "name":
            self.err("only named functions can be called", n.line)
        f, line = n.a.a, n.line
        args = [self.eval(a, env) for a in n.b]
        if f in self.fns:
            return self.inline(self.fns[f], args, line)
        if f == "matmul":
            x, w = self.want_tensor(args[0], line), self.want_weight(args[1], line)
            if w.dtype not in ("q4g64", "q8g64", "f32", "mxfp4") or len(w.shape) != 2:
                self.err("matmul needs a 2-D weight", line)
            if x.ty.cols != w.shape[1]:
                self.err(f"matmul: x has {x.ty.cols} columns, weight expects {w.shape[1]}", line)
            return self.emit("matmul", [x], {"w": w}, TT("f32", x.ty.rows, w.shape[0], x.ty.place), line)
        if f == "embed":
            w, ids = self.want_weight(args[0], line), self.want_tensor(args[1], line, "i32")
            return self.emit("embed", [ids], {"w": w}, TT("f32", ids.ty.rows, w.shape[1]), line)
        if f in ("rmsnorm", "layernorm"):
            x = self.want_tensor(args[0], line)
            w = None
            if f == "rmsnorm":
                w = self.want_weight(args[1], line)
                if w.shape != (x.ty.cols,):
                    self.err(f"rmsnorm: weight shape {list(w.shape)} vs {x.ty.cols} columns", line)
            return self.emit("norm", [x], {"w": w, "kind": "rms" if f == "rmsnorm" else "layer_noaffine",
                                           "eps": float(self.h.rms_eps)}, x.ty, line)
        if f == "silu":
            x = self.want_tensor(args[0], line)
            return self.emit("silu", [x], {}, x.ty, line)
        if f == "clip":
            x = self.want_tensor(args[0], line)
            return self.emit("clip", [x], {"c": float(args[1])}, x.ty, line)
        if f == "rope":
            x = self.want_tensor(args[0], line)
            heads, dim = int(args[1]), int(args[2])
            if heads * dim != x.ty.cols:
                self.err(f"rope: {heads} heads x {dim} != {x.ty.cols} columns", line)
            return self.emit("rope", [x], {"heads": heads, "dim": dim, "theta": float(self.h.rope_theta)}, x.ty, line)
        if f == "bias":
            x, w = self.want_tensor(args[0], line), self.want_weight(args[1], line)
            if w.shape != (x.ty.cols,):
                self.err("bias: weight must be a vector of the column count", line)
            return self.emit("bias", [x], {"w": w}, x.ty, line)
        if f == "kv_append":
            l, k, v = int(args[0]), self.want_tensor(args[1], line), self.want_tensor(args[2], line)
            self.same(k, v, "kv_append", line)
            if k.ty.rows != "T":
                self.err("kv_append needs [T, kv_dim] tensors", line)
            return self.emit("kv_append", [k, v], {"layer": l}, None, line, effect=True)
        if f == "attention":
            q = self.want_tensor(args[0], line)
            l, heads, kvh, dim = (int(a) for a in args[1:5])
            if heads * dim != q.ty.cols or heads % kvh:
                self.err("attention: q columns must be heads*dim and heads a multiple of kv heads", line)
            return self.emit("attention", [q], {"layer": l, "heads": heads, "kv_heads": kvh, "dim": dim}, q.ty, line)
        if f == "route":
            lg = self.want_tensor(args[0], line)
            k, norm = int(args[1]), int(args[2]) if len(args) > 2 else int(self.h.norm_topk)
            if self.topk and self.topk != k:
                self.err("v0 programs use a single top-k for all routers", line)
            if lg.ty.cols > 256:
                self.err("route: at most 256 experts", line)
            self.topk = k
            r = self.emit("route", [lg], {"k": k, "norm": norm}, None, line)
            ids = self.emit("proj", [r], {"i": 0}, TT("i32", lg.ty.rows, k), line)
            w = self.emit("proj", [r], {"i": 1}, TT("f32", lg.ty.rows, k), line)
            return (ids, w)
        if f == "prefetch_hint":                         # VZX v1: hint for predictive expert prefetch
            l, x = int(args[0]), self.want_tensor(args[1], line)
            if x.ty.rows != "T":
                self.err("prefetch_hint needs the [T, d] residual stream", line)
            return self.emit("prefetch", [x], {"layer": l}, None, line, effect=True)
        if f == "output_rows":
            x = self.want_tensor(args[0], line)
            if x.ty.rows != "T":
                self.err("output_rows needs a [T, n] tensor", line)
            return self.emit("output_rows", [x], {}, TT("f32", "OUT", x.ty.cols), line)
        self.err(f"unknown function '{f}'", line)

    def dispatch(self, n, env):
        (name, idx), ids_n, w_n, x_n, (var, body) = n.a, n.b, n.c, n.d, n.e
        if name not in self.experts:
            self.err(f"'{name}' is not an expert set", n.line)
        es = self.expert_set(self.experts[name], int(self.const_eval(idx, env)), n.line)
        ids, w, x = (self.want_tensor(self.eval(e, env), n.line, dt) for e, dt in ((ids_n, "i32"), (w_n, "f32"), (x_n, "f32")))
        if ids.ty.rows != x.ty.rows or w.ty.rows != x.ty.rows or ids.ty.cols != w.ty.cols:
            self.err("dispatch: ids, weights and x must have the same rows", n.line)
        outer = self.nodes
        self.nodes = []
        param = self.emit("param", [], {}, TT("f32", "N", x.ty.cols, es.place), n.line)
        # the region is closed: only its parameter, compile-time values and the experts' weights are visible
        benv = {var: param}
        benv.update({k: v for k, v in env.items() if not isinstance(v, Value)})
        for i, s in enumerate(es.suffixes):
            dt, shape = es.types[s]
            benv[s] = ExpertWeight(es, i, dt, shape)
        result = self.run_block(body, benv, region=True)
        if not isinstance(result, Value) or result.ty.rows != "N":
            self.err("a dispatch region must return a [N, cols] tensor computed from its parameter", n.line)
        region = Region(param, self.nodes, result)
        self.nodes = outer
        return self.emit("dispatch", [x, ids, w], {"set": es, "region": region},
                         TT("f32", x.ty.rows, result.ty.cols), n.line)

    # ------------------------------------------------------------------ statements and inlining
    def inline(self, fn, args, line):
        if fn.entry:
            self.err(f"'{fn.name}' is an entry point and cannot be called", line)
        if len(args) != len(fn.params):
            self.err(f"'{fn.name}' takes {len(fn.params)} arguments", line)
        if "approx" in fn.attrs and self.stack and self.stack[-1]:
            self.err(f"'{fn.name}' is approx and cannot be called from an exact function", line)
        if len(self.stack) > 64:
            self.err("recursion is not allowed", line)
        env = {}
        for (pn, pt), a in zip(fn.params, args):
            if pt == "int":
                if not isinstance(a, (int, float)):
                    self.err(f"'{fn.name}': parameter {pn} must be a compile-time int", line)
                env[pn] = int(a)
            else:
                v = self.want_tensor(a, line, pt.dtype)
                want = self.tensor_type(pt, line)
                if (want.rows != v.ty.rows and want.rows not in ("T", "N")) or want.cols != v.ty.cols:
                    self.err(f"'{fn.name}': argument {pn} is {v.ty}, expected {want}", line)
                env[pn] = v
        self.stack.append("exact" in fn.attrs or (self.stack and self.stack[-1]))
        r = self.run_block(fn.body, env)
        self.stack.pop()
        if fn.ret is not None:
            want = self.tensor_type(fn.ret, line)
            if not isinstance(r, Value) or want.cols != r.ty.cols or (want.rows not in ("T", "N", "OUT") and want.rows != r.ty.rows):
                self.err(f"'{fn.name}' returns {getattr(r, 'ty', r)}, declared {want}", fn.line)
        return r

    def run_block(self, body, env, region=False):
        return run_block_with_env(self, body, dict(env))


def run_block_with_env(builder, body, env):
    """like Builder.run_block but returns the final environment (used for loop bodies)"""
    for st in body:
        k = st[0]
        if k == "let":
            v = builder.eval(st[2], env)
            if len(st[1]) == 2:
                env[st[1][0]], env[st[1][1]] = v
            else:
                env[st[1][0]] = v
        elif k == "assign":
            if st[1] not in env:
                builder.err(f"assignment to undeclared '{st[1]}'", st[3])
            env[st[1]] = builder.eval(st[2], env)
        elif k == "for":
            lo, hi = int(builder.const_eval(st[2], env)), int(builder.const_eval(st[3], env))
            for i in range(lo, hi):
                env[st[1]] = i
                run_block_with_env(builder, st[4], env)
            env.pop(st[1], None)
        elif k == "return":
            return builder.eval(st[1], env)
        else:
            builder.eval(st[1], env)
    return None


def build(prog, model_path, header, entries, entry_name=None):
    b = Builder(prog, model_path, header, {e["name"]: e for e in entries})
    for name, node in prog.consts:
        b.consts[name] = b.const_eval(node, {})
    entries_ = [f for f in prog.fns if f.entry and (entry_name is None or f.name == entry_name)]
    if len(entries_) != 1:
        raise CompileError("a program needs exactly one 'entry' function" + (f" named {entry_name}" if entry_name else ""))
    fn = entries_[0]
    b.nodes = []
    env, inputs = {}, []
    for pn, pt in fn.params:
        if pt == "int":
            raise CompileError(f"entry parameters must be tensors ({pn})", fn.line)
        tt = b.tensor_type(pt, fn.line)
        if tt.rows != "T":
            raise CompileError(f"entry parameter {pn} must have T rows", fn.line)
        v = b.emit("input", [], {"name": pn}, tt, fn.line)
        env[pn] = v
        inputs.append((pn, v))
    b.stack.append("exact" in fn.attrs)
    out = run_block_with_env(b, fn.body, env)
    if not isinstance(out, Value):
        raise CompileError(f"entry '{fn.name}' must return a tensor", fn.line)
    if fn.ret is not None:
        want = b.tensor_type(fn.ret, fn.line)
        if want.cols != out.ty.cols or want.rows != out.ty.rows:
            raise CompileError(f"entry '{fn.name}' returns {out.ty}, declared {want}", fn.line)
    return Function(fn.name, inputs, b.nodes, out, "exact" in fn.attrs, b.topk)


