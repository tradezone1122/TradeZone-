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

R2 options (each preserves bit-exactness; tests/test_multi_engine_e2e.py checks every combination it runs):
  multicast  x (and the expert index) go to all other engines with ONE COPYM (each word read once on engine 0)
  two        host writes use WR2 (two words per flit); data flits carry two words when the engines have DDW >= 64
  resident   programs stay in the instruction memories: a "QMVD da; END" stub per descriptor address and every
             distinct engine-0 segment are loaded once and started by START's pc field (re-loaded only if the
             instruction memory fills up)
  diff       descriptor words are written only where they differ from what the host last wrote to that engine
             (engine 0's slice descriptor differs from the original only in M and the flags for row block 0)
"""
import numpy as np

import vz_a5 as A
import vz_multi as MU

QMVD = A.H2_OPS["QMVD"]
END = A.H2_OPS["END"]
NOIDX = 0xFFFFFFFF


class TPHost:
    def __init__(self, NE=3, X=2, Y=2, lanes=16, multicast=False, two=False, resident=False, diff=False, IM=512):
        self.h = MU.Host(X, Y)
        self.NE, self.lanes = NE, lanes
        self.multicast, self.two, self.resident, self.diff, self.IM = multicast, two, resident, diff, IM
        self.n = {MU.DONE: 0, MU.CDONE: 0, MU.RDATA: 0}
        self.rx = [0] * NE
        self.stats = dict(qmvd=0, segments=0, x_words_broadcast=0, y_words_gathered=0, write_flits=0,
                          program_flits=0, start_flits=0, copy_requests=0, descriptor_words_written=0,
                          resident_hits=0, resident_loads=0, resident_flushes=0)
        self.known = [dict() for _ in range(NE)]                  # host's view of descriptor words per engine
        self.res = [dict() for _ in range(NE)]                    # resident program cache: tuple(prog) -> pc
        self.top = [0] * NE

    # -------------------------------------------------------------- host-side primitives with response accounting
    def write(self, e, addr, words):
        words = [int(w) for w in words]
        self.h.write(e, addr, words, two=self.two)
        self.stats["write_flits"] += (len(words) + 1) // 2 if self.two else len(words)
        for i, w in enumerate(words):
            self.known[e][addr + i] = w

    def write_desc(self, e, addr, words):
        """descriptor write; with diff, only the words that differ from the host's last write (runs of them)"""
        words = [int(w) for w in words]
        if not self.diff:
            self.stats["descriptor_words_written"] += len(words)
            return self.write(e, addr, words)
        i = 0
        while i < len(words):
            if self.known[e].get(addr + i) == words[i]:
                i += 1
                continue
            j = i
            while j < len(words) and self.known[e].get(addr + j) != words[j]:
                j += 1
            self.write(e, addr + i, words[i:j])
            self.stats["descriptor_words_written"] += j - i
            i = j

    def write_nonzero(self, e, mem, lo=0, hi=None):
        """load every nonzero word of mem[lo:hi] into engine e (the engine memory is zero after reset)"""
        hi = len(mem) if hi is None else hi
        nz = [int(a) for a in np.nonzero(mem[lo:hi])[0] + lo]
        i = 0
        while i < len(nz):
            a = nz[i]
            if self.two and i + 1 < len(nz) and nz[i + 1] == a + 1:    # R2: two consecutive words in one WR2
                self.h.send(e, MU.WR2, addr=a, d0=int(mem[a + 1]), d1=int(mem[a]))
                i += 2
            else:
                self.h.send(e, MU.WR, addr=a, d1=int(mem[a]))
                i += 1
            self.stats["write_flits"] += 1
        return len(nz)

    def _place(self, e, p):
        """resident: pc of program p on engine e (loaded on first use)"""
        key = tuple(p)
        if key in self.res[e]:
            self.stats["resident_hits"] += 1
            return self.res[e][key]
        if self.top[e] + len(p) > self.IM:                        # instruction memory full: start over
            self.res[e].clear()
            self.top[e] = 0
            self.stats["resident_flushes"] += 1
        pc = self.top[e]
        self.h.program(e, p, base=pc)
        self.stats["program_flits"] += 2 * len(p)
        self.stats["resident_loads"] += 1
        self.res[e][key] = pc
        self.top[e] += len(p)
        return pc

    def _run(self, progs):
        """progs: {engine: [instructions]} -> program (or find the resident copy), start all, wait for all DONE"""
        pcs = {}
        for e, p in progs.items():
            p = list(p) + [A.h2_ins("END")]
            if self.resident:
                pcs[e] = self._place(e, p)
            else:
                self.h.program(e, p)
                self.stats["program_flits"] += 2 * len(p)
                pcs[e] = 0
        for e in progs:
            self.h.start(e, pc=pcs[e])
            self.stats["start_flits"] += 1
        self.n[MU.DONE] += len(progs)
        self.h.wait(MU.DONE, self.n[MU.DONE])

    def _copy(self, src, addr, n, dst, daddr):
        self.h.copy(src, addr, n, dst, daddr)
        self.n[MU.CDONE] += 1
        self.rx[dst] += n
        self.stats["copy_requests"] += 1

    def _copym(self, src, addr, n, dsts, daddr):
        self.h.copym(src, addr, n, dsts, daddr)
        self.n[MU.CDONE] += 1
        for d in dsts:
            self.rx[d] += n
        self.stats["copy_requests"] += 1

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
        if self.multicast and others:                             # 1. broadcast x (and the expert index)
            self._copym(0, x, K, others, x)
            self.stats["x_words_broadcast"] += K * len(others)
            if idx != NOIDX:
                self._copym(0, idx, 1, others, idx)
        else:
            for e in others:
                self._copy(0, x, K, e, x)
                self.stats["x_words_broadcast"] += K
                if idx != NOIDX:
                    self._copy(0, idx, 1, e, idx)
        for e, r0, n in sl:                                       # 2. slice descriptors
            self.write_desc(e, da, [cb + r0 * G * 32, mb + r0 * G * 4, n, K, x, y + r0, idx, cst, mst, flags & ~1,
                                    blk])
        if others:
            self._settle(others)
        self._run({e: [ins] for e, _, _ in sl})                   # 3. every engine runs its slice
        for e, r0, n in sl[1:]:                                   # 4. gather
            self._copy(e, y + r0, n, 0, y + r0)
            self.stats["y_words_gathered"] += n
        if others:
            self._settle([0])
        self.write_desc(0, da, P)                                 # 5. restore engine 0's descriptor
        self.stats["qmvd"] += 1
