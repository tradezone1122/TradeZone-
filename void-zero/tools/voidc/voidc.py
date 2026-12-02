#!/usr/bin/env python3
"""voidc — the VOID LANG compiler (phase 9).

    python3 tools/voidc/voidc.py program.void -o program.vzx [--entry NAME] [--emit-ir] [--emit-asm] [--report]

Pipeline: lex -> parse -> semantic analysis + VOID IR construction (type checks against the model named by
`model "...";`) -> passes (fuse, dce, placement, exactness) -> register allocation + VOID ISA v0 codegen.
Writes program.vzx and program.vzx.json (entry signature: input names -> registers, output register, report).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from voidc import codegen, ir, passes, vzx  # noqa: E402
from voidc.lexer import CompileError  # noqa: E402
from voidc.parser import parse  # noqa: E402


def model_info(path):
    """metadata only: the VZM header struct, the tensor table and the JSON block — never the weights"""
    import vz_import
    import vz_lib
    _, ents = vz_import.read_vzm(path)
    with open(path, "rb") as f:
        raw = vz_lib.Header.from_buffer_copy(f.read(vz_lib.C.sizeof(vz_lib.Header)))
    h = type("H", (), {k: getattr(raw, k) for k in ir.HEADER_FIELDS})()
    return h, ents


def compile_source(src, out=None, entry=None, model_override=None, base_dir="."):
    t0 = time.perf_counter()
    prog = parse(src)
    model = model_override or prog.model
    if not model:
        raise CompileError("the program needs a 'model \"path.vzm\";' declaration")
    if not os.path.isabs(model):
        model = os.path.join(base_dir, model)
    h, ents = model_info(model)
    t1 = time.perf_counter()
    fn = ir.build(prog, model, h, ents, entry)
    n_ir = len(fn.nodes) + sum(len(n.attrs["region"].nodes) for n in fn.nodes if n.op == "dispatch")
    report = {"ir_values_before": n_ir}
    report.update(passes.run_all(fn))
    ir_text = passes.dump(fn)
    p, inputs, stats = codegen.generate(fn)
    report["codegen"] = stats
    report["compile_seconds"] = time.perf_counter() - t0
    report["model_read_seconds"] = t1 - t0
    meta = dict(entry=fn.name, model=model, inputs=inputs, out_reg=p.out_reg, in_reg=p.in_reg, topk=p.topk,
                exact=fn.exact, report=report)
    if out:
        p.save(out)
        json.dump(meta, open(out + ".json", "w"), indent=1)
    return p, meta, ir_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--entry")
    ap.add_argument("--model", help="override the model path of the program")
    ap.add_argument("--emit-ir", action="store_true")
    ap.add_argument("--emit-asm", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    try:
        _, meta, ir_text = compile_source(open(a.source).read(), a.out, a.entry, a.model,
                                          os.path.dirname(os.path.abspath(a.source)))
    except CompileError as e:
        sys.exit(f"{a.source}:{e}")
    if a.emit_ir:
        print(ir_text)
    if a.emit_asm:
        print(vzx.disasm(a.out))
    if a.report:
        print(json.dumps(meta["report"], indent=1))


if __name__ == "__main__":
    main()
