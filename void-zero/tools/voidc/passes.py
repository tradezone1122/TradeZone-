"""VOID IR optimization and checking passes.

Each pass returns a small report dict (what it changed) so the compiler can print/record it.
  fuse         : mul(silu(a), b) -> silu_mul(a, b)        (one memory pass and one register less; same bits)
                 matmul(output_rows(x), W) -> matmul_out   (LM head on the last position only, unless all logits)
  dce          : removes values nobody uses (effects are kept)
  placement    : dispatch regions whose experts are @bank and whose body is the SwiGLU expert pattern are marked
                 `ndp` (they may run on the near-data backend); anything else stays on the host. A region placed
                 @bank that the bank backend cannot execute is a compile error (no silent change of semantics).
  exactness    : every op of an `exact` program must be exact on every backend it may run on
  liveness     : last use of every value (input to register allocation in codegen)
"""
from .ir import ExpertWeight
from .lexer import CompileError

EXACT_OPS = {"input", "param", "embed", "norm", "matmul", "matmul_out", "add", "mul", "silu", "silu_mul", "clip",
             "rope", "bias", "kv_append", "attention", "route", "proj", "dispatch", "output_rows", "prefetch"}


def uses(nodes, extra=()):
    u = {}
    for n in nodes:
        for a in n.args:
            u.setdefault(a.id, []).append(n)
    for v in extra:
        u.setdefault(v.id, []).append(None)
    return u


def _fuse_list(nodes, result):
    rep, changed = {}, {"silu_mul": 0, "matmul_out": 0}
    u = uses(nodes, [result] if result else [])
    out = []
    for n in nodes:
        n.args = [rep.get(a.id, a) for a in n.args]
        if n.op == "mul":
            a, b = n.args
            for s, o in ((a, b), (b, a)):
                if s.op == "silu" and len(u.get(s.id, [])) == 1:
                    n.op, n.args = "silu_mul", [s.args[0], o]
                    changed["silu_mul"] += 1
                    break
        if n.op == "matmul" and n.args[0].op == "output_rows" and len(u.get(n.args[0].id, [])) == 1:
            n.op, n.args = "matmul_out", [n.args[0].args[0]]
            changed["matmul_out"] += 1
        out.append(n)
    return out, changed


def fuse(fn):
    fn.nodes, rep = _fuse_list(fn.nodes, fn.output)
    for n in fn.nodes:
        if n.op == "dispatch":
            r = n.attrs["region"]
            r.nodes, rr = _fuse_list(r.nodes, r.result)
            for k in rep:
                rep[k] += rr[k]
    used = {a.id for n in fn.nodes for a in n.args} | {fn.output.id}
    for n in fn.nodes:
        if n.op == "output_rows" and n.id in used:
            raise CompileError("output_rows() must feed a matmul (LM head) in v0", n.line)
    return rep


def _dce_list(nodes, roots):
    live = {r.id for r in roots if r is not None}
    for n in nodes:
        if n.effect:
            live.add(n.id)
    for n in reversed(nodes):
        if n.id in live:
            for a in n.args:
                live.add(a.id)
    kept = [n for n in nodes if n.id in live]
    return kept, len(nodes) - len(kept)


def dce(fn):
    fn.nodes, removed = _dce_list(fn.nodes, [fn.output])
    for n in fn.nodes:
        if n.op == "dispatch":
            r = n.attrs["region"]
            r.nodes, rr = _dce_list(r.nodes, [r.result])
            removed += rr
    return {"removed": removed}


def _is_swiglu_expert(region, es):
    """param -> matmul(gate), matmul(up) -> silu_mul -> matmul(down) with the set's suffix order (0, 1, 2)"""
    ops = [n for n in region.nodes if n.op != "param"]
    if len(ops) != 4 or es.types is None:
        return False
    g, u, sm, dn = ops
    ok = (g.op == u.op == "matmul" and sm.op == "silu_mul" and dn.op == "matmul" and region.result is dn and
          g.args[0] is region.param and u.args[0] is region.param and sm.args == [g, u] and dn.args[0] is sm)
    if not ok:
        return False
    idx = [isinstance(x.attrs["w"], ExpertWeight) and x.attrs["w"].index for x in (g, u, dn)]
    return idx == [0, 1, 2] and dn.ty.cols == region.param.ty.cols


def placement(fn):
    rep = {"ndp_regions": 0, "host_regions": 0}
    for n in fn.nodes:
        if n.op != "dispatch":
            continue
        es, r = n.attrs["set"], n.attrs["region"]
        if any(x.op == "dispatch" for x in r.nodes):
            raise CompileError("nested dispatch is not supported in v0", n.line)
        can = _is_swiglu_expert(r, es)
        if es.place == "bank" and not can:
            raise CompileError("experts placed @bank must use the SwiGLU expert region (the only region the v0 bank "
                               "backend executes)", n.line)
        n.attrs["ndp"] = bool(can and es.place == "bank")
        rep["ndp_regions" if n.attrs["ndp"] else "host_regions"] += 1
    return rep


def exactness(fn):
    bad = [n for n in fn.nodes if n.op not in EXACT_OPS]
    for n in fn.nodes:
        if n.op == "dispatch":
            bad += [x for x in n.attrs["region"].nodes if x.op not in EXACT_OPS]
    if fn.exact and bad:
        raise CompileError(f"op '{bad[0].op}' is not exact", bad[0].line)
    return {"exact": fn.exact, "non_exact_ops": len(bad)}


def liveness(nodes, result):
    last = {}
    for i, n in enumerate(nodes):
        for a in n.args:
            last[a.id] = i
    if result is not None:
        last[result.id] = len(nodes)
    return last


def run_all(fn):
    report = {}
    report["fuse"] = fuse(fn)
    report["dce"] = dce(fn)
    report["placement"] = placement(fn)
    report["exactness"] = exactness(fn)
    return report


def dump(fn):
    """human-readable VOID IR"""
    def line(n):
        a = ", ".join(repr(x) for x in n.args)
        at = []
        for k, v in n.attrs.items():
            if k == "region":
                continue
            if k == "w" and v is not None:
                v = getattr(v, "name", None) or f"{v.set.prefix}{v.set.suffixes[v.index]}"
            if k == "set":
                v = f"{v.prefix}* layer {v.layer} @{v.place}"
            at.append(f"{k}={v}")
        return f"  %{n.id} = {n.op}({a}) {{{', '.join(at)}}} : {n.ty}"
    out = [f"fn {fn.name} ({'exact' if fn.exact else 'approx'})"]
    for n in fn.nodes:
        out.append(line(n))
        if n.op == "dispatch":
            r = n.attrs["region"]
            out.append(f"    region(%{r.param.id}) -> %{r.result.id} {{")
            out += ["    " + line(x) for x in r.nodes]
            out.append("    }")
    out.append(f"  return %{fn.output.id}")
    return "\n".join(out)
