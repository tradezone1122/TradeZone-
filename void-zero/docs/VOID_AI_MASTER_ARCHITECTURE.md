# VOID AI — Master Architecture and Repository Audit

Date: 2026-12-24. Branch `claude/void-zero-memory-computing-qcfhzy`. This document answers the first task of the
VOID AI directive: a full audit of what exists, then the architecture of the three separate results the owner asked
for — **VOID AI** (understands, analyses and writes whole projects), **VOID Memory** (keeps that understanding and
retrieves it fast), **VOID Hardware** (runs the AI on VOID's own architecture, no mandatory GPU).

Status words used everywhere: **IMPLEMENTED** (code exists), **TESTED** (a test fails when it breaks),
**PARTIAL**, **SIMULATED** (HDL or architecture model, not silicon), **PLANNED**, **BLOCKED** (needs something this
environment does not have). Number labels: CPU / ARCH / HDL-SIM / FORMAL / SYNTH-EST / FPGA / ASIC / PUB.

## 1. What already exists (audit, by reading the tree and running its tests)

The repository (`void-zero/`, 1,774 files at the audit: 220 Python, 19 C, 83 SystemVerilog, 131 Markdown, the rest
results / logs) is a **model-execution platform**, not yet an intelligence platform.

| Area | What exists | Status | Evidence |
|---|---|---|---|
| Inference engine (C) | `src/vz_llm.c` streaming engine: VZM loader with full validation, RAM / stream modes, O_DIRECT, residency planner, expert cache + prefetch, paged F32 / INT8 KV, batch decode | TESTED (CPU) | `tests/test_vz.py`, `test_serve.py`, regression 2026-12-11 23/23 |
| Models that run | Qwen2.5-0.5B, OLMo-1B, OLMoE-1B-7B (bit-exact vs PyTorch); Kimi K3.1 on real weights (CPU, streamed) | TESTED (CPU) | `results/full_model/`, `docs/VOID_ZERO_KIMI_K3_1_EXECUTION_REPORT.md` |
| Quantisation | Q8, Q4, Q4-mix, activation-aware Q4, GPTQ, MXFP4, BF16 | TESTED (CPU) | `docs/QUANTIZATION_REPORT.md`, `test_quant_*.py`, `test_mxfp4.py` |
| Tokenisation | HF tokenizers via `tools/vz_lib.load_tokenizer`; Kimi tokenizer rebuilt from data files only (`tools/vz_kimi_tok.py`) | IMPLEMENTED | used by every generate tool |
| VOID LANG / ISA / runtime | `lang/*.void` → `tools/voidc` → VZX → `src/vz_rt.c`, CPU + NDP + FPGA-mock backends | TESTED (CPU) | `test_voidc.py`, `test_void_*.py` |
| Hardware RTL | engine2, QMV unit, VPU, attention, MoE top-k, VC mesh, multi-engine top, ECC, MBIST | TESTED (HDL-SIM), parts FORMAL | `rtl/`, `tests/test_rtl_*.py`, `results/a_items/formal/` |
| VOID 1600 | 1–1600 **logical** workers mapped onto P physical workers (threads now, engines later); static and dynamic (pull) scheduling; RTL task-pull unit | TESTED (CPU, HDL-SIM) | `tools/vz_parallel_exec.py`, `rtl/vz_task_pull.sv`, `test_parallel.py` |
| Serving | multi-request scheduler, KV session per request, batched decode | TESTED (CPU) | `tools/vz_serve.py` |
| Evaluation | perplexity / logit comparison against PyTorch | TESTED (CPU) | `tools/vz_eval.py` |
| Existing "VOID Intelligence Engine" / "VOID Memory Engine" | **model-side**: Kimi expert prediction, routing analysis, drafting, residency, expert cache — about running a model faster, not about understanding projects | PARTIAL (CPU / ARCH) | `docs/VOID_ZERO_INTELLIGENCE_ENGINE.md`, `docs/VOID_ZERO_MEMORY_ENGINE.md` |
| **Training / fine-tuning** | **none** (only quantisation calibration). No optimizer, no backward pass, no dataset pipeline | **MISSING** | `git grep` for backward / optimizer / train: no hit |
| **Project understanding** (scan, dependency graph, call graph) | none before this phase | **MISSING → now IMPLEMENTED v0** | `tools/vz_ai.py` |
| **Project memory** (persistent, incremental) | none before this phase (only `.claude/napkin.md`, a text runbook) | **MISSING → now IMPLEMENTED v0** | `tools/vz_ai.py` |
| Knowledge engine, reasoning / planning, code generation, project generator, self-improvement | none | MISSING / PLANNED | — |

## 2. What can be reused

* **Execution of an open-weight coding model** — the whole `vz_llm` engine, tokenizer loading, quantisation and the
  serving scheduler are reusable as-is to run a reasoning model on CPU inside a 24 GB budget.
* **VOID 1600 scheduler** — the logical / physical worker model and the dynamic pull queue are general: the same
  mapping fits "analyse 1,600 files on 16 cores" as it fits "1,600 expert shards on 16 engines".
* **Backend interface** — `vz_rt` already separates the program (VZX) from the backend (CPU / NDP / FPGA), which is
  the hardware-independent interface the directive asks for.
* **Verification habits** — bit-exact comparison, mutation testing, honest result files: reused for VOID AI tests.

## 3. What needs improvement (found by this audit)

1. Loader drops three disk-read errors (`src/vz_llm.c:550`, `:360-363`, `:1371-1373`) — wrong outputs without an
   error on a failing disk. Small fixes, listed in the ponytail audit of 2026-12-24. **Not yet fixed.**
2. Multi-token verify on real Kimi weights is not exact (2nd token, layer-1 MoE output differs by 1.9e-3).
3. Formal proofs F2 (QMV OUTS 8) and F7 (whole-mesh delivery) time out.

## 4. What is missing for a complete AI intelligence platform

* **A model trained or tuned for project work.** VOID runs models; it has never trained one.
* Knowledge engine with retrieval (semantic search over code and docs).
* Reasoning / planning loop that calls tools (index, read, edit, run tests) and checks results.
* Code generation + verification loop (generate → build → test → fix).
* Project generator (templates + generated code + tests).
* Self-improvement harness (evaluate → propose → compare → keep or roll back), with frozen stable versions.

## 5. What prevents VOID from being a complete AI platform today

| Blocker | Kind | Way out |
|---|---|---|
| No model good at code reasoning runs inside VOID yet | software | run an open-weight coder model through `vz_llm` (Qwen2.5-Coder class, Apache-2.0 for most sizes — licence to be re-checked per size) |
| No training pipeline, and training on this 4-vCPU container is slow (ARCH: ≈ 25 h at peak for a 10 M-token tune of a 0.5 B model) | compute | LoRA on small models on CPU first; larger tuning needs a bigger machine (see §7) |
| No accelerator is allowed to be mandatory (no NVIDIA / CUDA rule) | rule | CPU path for development; VOID engines (FPGA, later ASIC) for acceleration |
| No FPGA board, no PDK | hardware | `docs/H1_BOARD_REQUIREMENTS.md` |
| Large models (Kimi) are bound by bytes per token: ≈ 68.9 GB/token after R1 (`docs/KIMI_SPEED_BOTTLENECKS.md`) | physics | weights resident in fast memory, not SSD; SSD bandwidth cannot replace HBM |

## 6. Architecture (three results, seven components)

```
                 ┌──────────────────────────── VOID AI ────────────────────────────┐
   user task ──► │ E Reasoning engine: plan → pick components → run workers → review │
                 │      │ uses                │ calls                   │ writes      │
                 │ B Code intelligence   F Project generator    G Self-improvement   │
                 │ (understand, generate, (templates + code +    (eval, compare,      │
                 │  verify, fix)           tests + deploy)        keep / roll back)   │
                 └──────┬───────────────────────────┬───────────────────────────────┘
                        │ queries                   │ reads / writes
                 ┌──────▼──── VOID Memory ──────────▼─────┐
                 │ A Project analyzer  (scan, classify, deps, calls)   ← tools/vz_ai.py │
                 │ C Project memory    (SQLite, incremental, per repo) ← tools/vz_ai.py │
                 │ D Knowledge engine  (facts verified / assumption, retrieval, versions)│
                 └──────┬──────────────────────────────────────────┘
                        │ model calls (prompt + retrieved context)
                 ┌──────▼──── VOID Hardware ───────────────────────────────────────┐
                 │ model runtime vz_llm / vz_rt  →  backend: CPU (today) │ NDP │ FPGA │ ASIC │
                 │ VOID 1600 scheduler: N logical workers on P physical units       │
                 └──────────────────────────────────────────────────────────────────┘
```

| Component | Status after this phase | Code |
|---|---|---|
| A Project analyzer | **IMPLEMENTED + TESTED v0** (Python, C/C++, SystemVerilog, JS/TS, Markdown) | `tools/vz_ai.py` |
| B Code intelligence | **PARTIAL**: call graph (heuristic, by name), definitions; no generation / explanation yet | `tools/vz_ai.py` |
| C Project memory | **IMPLEMENTED + TESTED v0**: persistent, incremental by content hash | `tools/vz_ai.py` |
| D Knowledge engine | **PARTIAL**: fact store with verified / assumption status; no retrieval ranking, no embeddings | `tools/vz_ai.py` |
| E Reasoning engine | PLANNED | — |
| F Project generator | PLANNED | — |
| G Self-improvement | PLANNED (design in `VOID_AI_MODEL_ROADMAP.md` §4) | — |
| Model execution | TESTED (CPU) for Qwen / OLMo / OLMoE / Kimi | `src/vz_llm.c`, `tools/vz_kimi_*` |

### Interfaces between modules (v0, stable from now on)

* **Analyzer / memory → everyone**: `vz_ai.Memory(repo).index()` returns `{files, processed, unchanged, removed,
  errors, seconds}`; queries `deps(path)`, `rdeps(path)`, `defs(name)`, `callers(name)`, `callees(name)`,
  `search(text)`, `stats()`; facts `add_fact(key, text, status, source)`, `facts(key)`. CLI: `tools/vz_ai.py`.
* **Reasoning → model** (planned): one function `generate(prompt, context_ids, max_tokens) -> text` over
  `vz_llm`; the context is chosen by queries to memory, never by sending the whole repository.
* **Reasoning → workers** (planned): tasks go to the VOID 1600 pull queue (`vz_parallel_exec` model): N logical
  tasks (one per file / per check) on P physical workers.

## 7. Implementation order (exact)

1. **Done in this phase**: A + C + fact part of D, tested on this repository and on three outside repositories.
2. Fix the three loader read-error findings (`VOID_AI_EXECUTION_LOG.md` item L1).
3. Retrieval (D): lexical index first (SQLite FTS5 over files and symbols), measured recall on real questions;
   embeddings later, only if FTS recall is measured too low.
4. Run an open-weight coder model through `vz_llm` (convert to VZM, Q4-mix, bit-exact check against PyTorch).
5. Reasoning loop v0 (E): plan → query memory → model → apply patch in a scratch work tree → run tests → keep or
   discard. Every step logged.
6. Code-generation evaluation set from this repository's own history (commit = task, tests = judge).
7. LoRA fine-tuning pipeline on CPU for a small model (see `VOID_MODEL_TRAINING_PLAN.md`).
8. Project generator (F) and self-improvement harness (G) on top of 5–7.
9. Hardware track in parallel: FPGA board run of engine2 (needs a board).

## 8. Hardware: first real development setup, and large-model execution

See `VOID_HARDWARE_INDEPENDENCE.md` §4 for the full reasoning. Short form (no prices quoted, none verifiable here):

**First development setup** (VOID AI + VOID Memory; runs a 7–14 B coder model at Q4 on CPU):
* x86-64 CPU, 16+ cores with AVX-512 (the engine has AVX-512 / AMX paths), 128 GB DDR5;
* 2 × NVMe (Gen4 or Gen5), 4 TB each — models on one, work trees / indexes on the other (the 5 TB target fits);
* Linux; no GPU required.
* **Hardware track**: one PCIe FPGA development board with ≥ 8 GB DDR4 (classes in `docs/H1_BOARD_REQUIREMENTS.md`)
  plus the vendor tool licence for that board.

**Large models (Kimi class)**: ≈ 68.9 GB read per token after R1 and ≈ 1.56 TB for all weights in unit memory.
From SSD at ~14 GB/s (PUB: one PCIe 5.0 NVMe, spec sheet class) the floor is ≈ 4.9 s per token (ARCH, bytes ÷
bandwidth); with the weights resident in ~400 GB/s memory (PUB: 12-channel DDR5 server class) the floor is ≈ 0.17 s
per token (ARCH). Both are lower bounds, not measurements. Kimi-class speed therefore needs ≥ 1.6 TB of RAM / HBM
across one or more nodes — far beyond the 24 GB target machine, where it can only run slowly from SSD.
