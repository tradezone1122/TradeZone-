"""VOID IR -> VOID ISA v0 (.vzx) code generation with register allocation.

Registers are whole tensors. A value's register is freed after its last use and reused by a later value of the
same signature (dtype, rows kind, cols). In-place instructions (CLIP, ROPE, BIAS) reuse the source register when
the source dies there, otherwise the source is copied first. Elementwise MAP may write into a dying source.
Matrix instructions (QMV, NORM, ATT, EMB, ROUTE, DSP) never alias their sources.
Dispatch regions are emitted after the main program's END and referenced by (first instruction, length).
"""
from . import vzx
from .ir import ExpertWeight, WeightRef
from .lexer import CompileError
from .passes import liveness

ROWS = {"T": vzx.ROWS_T, "N": vzx.ROWS_N, "OUT": vzx.ROWS_OUT}
INPLACE = {"clip", "rope", "bias"}
ELEMENTWISE = {"add", "mul", "silu", "silu_mul"}


class Gen:
    def __init__(self, fn):
        self.fn = fn
        self.p = vzx.Program(topk=fn.topk or 1)
        self.sets = {}
        self.free = {}                     # signature -> [regs]
        self.reg_of = {}
        self.stats = {"values": 0, "registers": 0, "reused": 0, "copies": 0}

    def sig(self, ty):
        return (ty.dtype, ty.rows, ty.cols)

    def new_reg(self, v):
        s = self.sig(v.ty)
        if self.free.get(s):
            self.stats["reused"] += 1
            r = self.free[s].pop()
        else:
            rows = ROWS.get(v.ty.rows, vzx.ROWS_FIXED)
            r = self.p.reg(f"v{v.id}", v.ty.cols, rows=rows, dtype=vzx.F32 if v.ty.dtype == "f32" else vzx.I32,
                           rows_fixed=v.ty.rows if isinstance(v.ty.rows, int) else 0,
                           place=vzx.BANK if v.ty.place == "bank" else vzx.HOST)
            self.stats["registers"] += 1
        self.reg_of[v.id] = r
        self.stats["values"] += 1
        return r

    def release(self, v):
        r = self.reg_of.get(v.id)
        if r is not None:
            self.free.setdefault(self.sig(v.ty), []).append(r)

    def weight(self, w):
        if isinstance(w, WeightRef):
            return self.p.weight(w.name)
        if isinstance(w, ExpertWeight):
            key = (w.set.prefix, w.set.layer)
            if key not in self.sets:
                self.sets[key] = self.p.expert_set(w.set.prefix, w.set.suffixes, w.set.layer)
            return vzx.Program.expert_w(self.sets[key], w.index)
        raise CompileError("not a weight")

    def gen_list(self, nodes, result, insts):
        last = liveness(nodes, result)
        for i, n in enumerate(nodes):
            dying = [a for a in n.args if last.get(a.id) == i]
            op = n.op
            if op in ("input", "param"):
                self.new_reg(n)
                continue
            if op == "route":
                lg = self.reg_of[n.args[0].id]
                self.route_src = (n, lg)
                for a in dying:
                    pass                                      # logits are released after the projections
                continue
            if op == "proj":
                rnode, lg = self.route_src
                if n.attrs["i"] == 0:
                    self.route_ids = self.new_reg(n)
                    continue
                w = self.new_reg(n)
                insts.append(("ROUTE", (self.route_ids, w, lg), (rnode.attrs["k"], rnode.attrs["norm"])))
                if last.get(rnode.args[0].id, -1) <= i:
                    self.release(rnode.args[0])
                continue
            if op in INPLACE:
                src = n.args[0]
                if src in dying and self.sig(src.ty) == self.sig(n.ty):
                    r = self.reg_of[src.id]
                    self.reg_of[n.id] = r
                    self.stats["values"] += 1
                else:
                    r = self.new_reg(n)
                    insts.append(("MAP", (r, self.reg_of[src.id]), (vzx.MAP_FN["copy"],)))
                    self.stats["copies"] += 1
                if op == "clip":
                    insts.append(("CLIP", (r,), (float(n.attrs["c"]),)))
                elif op == "rope":
                    insts.append(("ROPE", (r,), (n.attrs["heads"], n.attrs["dim"], *vzx.Program.dbl(n.attrs["theta"]))))
                else:
                    insts.append(("BIAS", (r,), (self.weight(n.attrs["w"]),)))
                for a in dying:
                    if a is not src:
                        self.release(a)
                continue
            if op in ELEMENTWISE:
                for a in dying:                               # elementwise may write into a dying source
                    self.release(a)
                r = self.new_reg(n)
                fnc = {"add": "add", "mul": "mul", "silu": "silu", "silu_mul": "silu_mul"}[op]
                srcs = [self.reg_of[a.id] for a in n.args]
                insts.append(("MAP", (r, *srcs), (vzx.MAP_FN[fnc],)))
                continue
            if op == "prefetch":
                insts.append(("PF", (self.reg_of[n.args[0].id],), (n.attrs["layer"],)))
                for a in dying:
                    self.release(a)
                continue
            if op == "kv_append":
                insts.append(("KVW", (vzx.NONE, self.reg_of[n.args[0].id], self.reg_of[n.args[1].id]), (n.attrs["layer"],)))
                for a in dying:
                    self.release(a)
                continue
            r = self.new_reg(n)                               # non-aliasing instructions
            s = [self.reg_of[a.id] for a in n.args]
            if op == "embed":
                insts.append(("EMB", (r, s[0]), (self.weight(n.attrs["w"]),)))
            elif op == "norm":
                w = 0xFFFFFFFF if n.attrs["w"] is None else self.weight(n.attrs["w"])
                insts.append(("NORM", (r, s[0]), (w, vzx.NORM_KIND[n.attrs["kind"]], *vzx.Program.dbl(n.attrs["eps"]))))
            elif op == "matmul":
                insts.append(("QMV", (r, s[0]), (self.weight(n.attrs["w"]),)))
            elif op == "matmul_out":
                insts.append(("QMV", (r, s[0]), (self.weight(n.attrs["w"]),), vzx.FLAG_LAST))
            elif op == "attention":
                a = n.attrs
                insts.append(("ATT", (r, s[0]), (a["layer"], a["heads"], a["kv_heads"], a["dim"])))
            elif op == "dispatch":
                region = n.attrs["region"]
                sub = []
                self.gen_list(region.nodes, region.result, sub)
                self.regions.append((len(insts), sub))
                es = n.attrs["set"]
                key = (es.prefix, es.layer)
                if key not in self.sets:
                    self.sets[key] = self.p.expert_set(es.prefix, es.suffixes, es.layer)
                insts.append(["DSP", (r, s[0], s[1], s[2], self.reg_of[region.param.id], self.reg_of[region.result.id]),
                              [self.sets[key], 0, len(sub), 1 if n.attrs.get("ndp") else 0]])
            else:
                raise CompileError(f"no VOID ISA v0 instruction for '{op}'", n.line)
            for a in dying:
                self.release(a)

    def run(self):
        fn = self.fn
        self.regions = []
        main = []
        self.gen_list(fn.nodes, fn.output, main)
        # entry inputs / output
        inputs = {name: self.reg_of[v.id] for name, v in fn.inputs}
        tok = [r for name, v in fn.inputs if v.ty.dtype == "i32" for r in [self.reg_of[v.id]]]
        self.p.in_reg = tok[0] if tok else 0
        self.p.out_reg = self.reg_of[fn.output.id]
        # layout: main, END, then each region (its index patched into its DSP)
        for ins in main:
            self.p.ins(*ins[:3], flags=ins[3] if len(ins) > 3 else 0)
        self.p.ins("END")
        for pos, sub in self.regions:
            start = len(self.p.insts)
            for ins in sub:
                self.p.ins(*ins[:3], flags=ins[3] if len(ins) > 3 else 0)
            op, flags, o, im = self.p.insts[pos]
            im = list(im)
            im[1], im[2] = start, len(sub)
            self.p.insts[pos] = (op, flags, o, im)
        return self.p, inputs


def generate(fn):
    g = Gen(fn)
    prog, inputs = g.run()
    g.stats["instructions"] = len(prog.insts)
    g.stats["register_cols_total"] = sum(r[4] for r in prog.regs)
    return prog, inputs, g.stats
