# VOID ZERO — Kimi K3.1 Pro vs GPU: the fixed comparison protocol and where we stand

Labels: CPU (measured in this container), ARCH (model from measured inputs), PUB (published by others; their
conditions, not re-measured here). No VOID tokens/s, power or "faster than GPU" claim is made in this file: none of
those exists yet on real hardware.

## 1. Status

| item | status |
|---|---|
| Protocol (this file, §2) | DONE (written) |
| Fixed harness implementing it (S15) | NOT DONE — metrics are recorded per run in the trace, not yet one harness |
| VOID measurement on the target laptop (24 GB + external SSD) | NOT DONE — needs the laptop (H-KIMI) |
| GPU measurement by us under the same protocol | NOT DONE — no GPU here and none to be purchased; only PUB rows exist |
| Fair comparison table | NOT POSSIBLE YET — both sides must run the same protocol |

## 2. The fixed protocol (both sides must match exactly)

* Model: `moonshotai/Kimi-K3.1-Pro`, same pinned revision, same weights (MXFP4 experts, BF16 dense; any VOID pack
  format must be reported and its quality measured against BF16).
* Prompt set: fixed files in the repo (chat prompt `results/kimi_k31/gen_paris.json` + longer contexts 2 K / 8 K / 32 K
  when the long-context path exists). Same tokenizer, same chat template.
* Output length, context length, precision, sampling (greedy for parity checks; T / top-p stated otherwise),
  concurrency (1 for per-user latency; system throughput reported separately, never mixed).
* Speculative decoding: off in the base row; on in a separate row with the drafter, k and measured acceptance length
  on the same prompts (no synthetic acceptance).
* Metrics: TTFT, prefill tok/s, decode tok/s, TPOT, total time, peak RAM, SSD read bandwidth, bytes read per token,
  cache / residency hit rate, expert wait time, CPU utilisation, copies, energy (only with a real meter), quality
  (token match vs reference + logit deltas + a perplexity text), peak memory.
* Repeats: ≥ 3, report median and spread; record machine, OS, storage device, commit hash.

## 3. What we know today (never compared across rows)

| side | number | label |
|---|---|---|
| 8 × GB300, TP8, batch 1, 32 K | TPOT 9.35 ms (≈ 107 tok/s per user); fused DCP8 5.96 ms | PUB |
| 8 × GB300 + DSpark preview | AL 4.597 (GSM8K, T = 1), 3.0× decode | PUB |
| GB300 / Rubin AgentX | 375.9 / 815.6 tok/s per user — synthetic AL, agentic mix: NOT comparable to a chat test | PUB |
| VOID CPU path, whole model, this container | correct tokens (same as BF16 reference), 83.9 GB read per decode token, weights over the network | CPU |
| VOID decode cost model, container disk | serial 71–87 s / token, overlapped 42–59 s / token | ARCH |
| VOID + residency (14 GiB) | 68.9 GB / token (−18 %) | ARCH |
| VOID + multi-token verify (real routes) | 51.1 GB / token at AL 2; 33.4 GB at AL 4.6 | ARCH |
| Laptop estimate at 2–7 GB/s | 4–35 s / token → 400–4,000× slower than GB300 batch 1 | ARCH |

## 4. Gap explained with numbers

The GPU node keeps every weight in HBM and reads none from storage per token. VOID on a laptop must read
30–84 GB per token from an SSD whose bandwidth (2–7 GB/s, to be measured) is 3 orders of magnitude below HBM.
Software levers (residency, multi-token verify, overlap, Q4 packs) cut bytes and hide latency several-fold; they cannot
close a ~1,000× bandwidth gap. GPU parity needs the VOID hardware line (weights in high-bandwidth memory next to the
engines, multi-engine expert parallelism), measured on FPGA and then ASIC under this same protocol. Until then the
laptop goal is capability (runs, correct, inside 24 GB), not speed parity.

## 5. Next

1. S15 harness implementing §2 on CPU (this container) — re-test: `python3 tools/vz_kimi_generate.py ...` (to be
   wrapped).
2. Laptop run of the harness (needs the hardware).
3. GPU row: only from someone running the same harness on a GPU; until then PUB rows stay labelled PUB.
