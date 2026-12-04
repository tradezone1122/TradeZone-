#!/usr/bin/env python3
"""Q6 tensor-parallel scheduler: runs an UNMODIFIED single-engine VZX-H v2 program (e.g. produced by
tools/vz_vzx2h2.py from a VOID LANG program) on the multi-engine top rtl/vz_multi_engine2.sv.

Every QMVD is split by output rows over the engines (row blocks of LANES rows, each engine streams only its slice
of the weights from its own weight port); everything else runs on engine 0, which holds the authoritative data
memory. Per QMVD:
  1. engine 0 -> engines 1..: COPY the input vector x (K words) and, for an expert-indexed QMVD, the index word, to the
     same addresses (engine-to-engine over the mesh, no host copy);
  2. every engine gets its slice descriptor at the descriptor address (codes / meta bases advanced by r0 rows, M = n,
     y advanced by r0, reuse flag cleared: each engine quantises x itself) and a QMVD + END program;
  3. all engines start; the host waits for every DONE;
  4. engines 1.. -> engine 0: COPY their y slices to y + r0;
  5. engine 0's original descriptor is restored, so its memory equals the single-engine memory at every point.
Consecutive non-QMVD instructions run as one program on engine 0. VZX-H has no control flow, so this
segmentation is exact. Host scripts only (tools/vz_multi.py Host); HDL-SIM, no frequency claim.
"""
import numpy as np

import vz_a5 as A
import vz_multi as MU

QMVD = A.H2_OPS["QMVD"]
END = A.H2_OPS["END"]
NOIDX = 0xFFFFFFFF


class TPHost:
    def __init__(self, NE=3, X=2, Y=2, lanes=16):
        self.h = MU.Host(X, Y)
        self.NE, self.lanes = NE, lanes
        self.n = {MU.DONE: 0, MU.CDONE: 0, MU.RDATA: 0}
        self.rx = [0] * NE
        self.stats = dict(qmvd=0, segments=0, x_words_broadcast=0, y_words_gathered=0, write_flits=0)

    # -------------------------------------------------------------- host-side primitives with response accounting
    def write(self, e, addr, words):
        self.h.write(e, addr, words)
        self.stats["write_flits"] += len(words)

    def write_nonzero(self, e, mem, lo=0, hi=None):
        """load every nonzero word of mem[lo:hi] into engine e (the engine memory is zero after reset)"""
        hi = len(mem) if hi is None else hi
        nz = np.nonzero(mem[lo:hi])[0] + lo
        for a in nz:
            self.h.send(e, MU.WR, addr=int(a), d1=int(mem[a]))
        self.stats["write_flits"] += len(nz)
        return len(nz)

    def _run(self, progs):
        """progs: {engine: [instructions]} -> program, start all, wait for all DONE"""
        for e, p in progs.items():
            self.h.program(e, list(p) + [A.h2_ins("END")])
        for e in progs:
            self.h.start(e)
        self.n[MU.DONE] += len(progs)
        self.h.wait(MU.DONE, self.n[MU.DONE])

    def _copy(self, src, addr, n, dst, daddr):
        self.h.copy(src, addr, n, dst, daddr)
        self.n[MU.CDONE] += 1
        self.rx[dst] += n

    def _settle(self, engines):
        """all COPYs issued so far have completed and their data has arrived at the given engines"""
        self.h.wait(MU.CDONE, self.n[MU.CDONE])
        for e in engines:
            self.h.poll_rx(e, self.rx[e])

    def read(self, e, addr, n, tag):
        self.h.read(e, addr, n, tag=tag)
        self.n[MU.RDATA] += n

    def wait_reads(self):
        self.h.wait(MU.RDATA, self.n[MU.RDATA])

    # -------------------------------------------------------------- program execution
    def run_program(self, prog, mem):
        """prog: single-engine VZX-H v2 program; mem: the host's copy of the data memory before the program (only the
        QMVD descriptors are read from it; they are written by the host and never by the engine)."""
        seg = []
        for ins in prog:
            op = ins >> 120
            if op == END:
                break
            if op == QMVD:
                if seg:
                    self._run({0: seg})
                    self.stats["segments"] += 1
                    seg = []
                self._qmvd(ins, mem)
            else:
                seg.append(ins)
        if seg:
            self._run({0: seg})
            self.stats["segments"] += 1

    def slices(self, M):
        blocks = -(-M // self.lanes)
        per = -(-blocks // self.NE) * self.lanes
        return [(e, r0, min(per, M - r0)) for e, r0 in enumerate(range(0, M, per))]

    def _qmvd(self, ins, mem):
        da = (ins >> 80) & 0xFFFF
        P = [int(v) for v in mem[da:da + 11]]
        cb, mb, M, K, x, y, idx, cst, mst, flags, blk = P
        G = K // 64
        sl = self.slices(M)
        others = [e for e, _, _ in sl if e]
        for e in others:                                          # 1. broadcast x (and the expert index)
            self._copy(0, x, K, e, x)
            self.stats["x_words_broadcast"] += K
            if idx != NOIDX:
                self._copy(0, idx, 1, e, idx)
        for e, r0, n in sl:                                       # 2. slice descriptors
            self.write(e, da, [cb + r0 * G * 32, mb + r0 * G * 4, n, K, x, y + r0, idx, cst, mst, flags & ~1, blk])
        if others:
            self._settle(others)
        self._run({e: [ins] for e, _, _ in sl})                   # 3. every engine runs its slice
        for e, r0, n in sl[1:]:                                   # 4. gather
            self._copy(e, y + r0, n, 0, y + r0)
            self.stats["y_words_gathered"] += n
        if others:
            self._settle([0])
        self.write(0, da, P)                                      # 5. restore engine 0's descriptor
        self.stats["qmvd"] += 1
