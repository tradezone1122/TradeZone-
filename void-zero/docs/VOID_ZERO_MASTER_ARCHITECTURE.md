# VOID ZERO — Master Architecture

## Goal (owner's vision, 2026-12-24 — a GOAL, not a result)
Run complete AI projects locally with no cloud and no GPU; host large application platforms; later a dedicated
VOID processor with its own software stack, meant to exceed GPUs; "1600 units" = AI workers on that processor,
scalable to 10 k / 100 k+ (set by the processor). Today's status of each part is in the last table.

## Layers (what exists now)

```
 ┌──────────────── VOID LOCAL AI CLOUD  tools/vz_platform.py (127.0.0.1, token, offline) ─────────────────┐
 │  models: import · report · prepare · load/unload/pause/restart · run · logs   projects: import · analyze│
 │                                                                                · query · tasks          │
 ├──────────── MODEL PLATFORM ───────────────┬──────────── PROJECT INTELLIGENCE ──────────────────────────┤
 │ vz_model_import.py  inspect + compat state │ vz_ai.py       project memory (SQLite, incremental)         │
 │ vz_orchestrator.py  lifecycle · registry   │ vz_projects.py knowledge map · test selection · task engine │
 │   validation vs PyTorch · resources        │                (worktree, KEEP/ROLLBACK, suspects)          │
 │   worker process per model · recovery      │                                                             │
 ├──────────── EXISTING RUNTIME (unchanged formats VZM / VZX / VZX-H) ──────────────────────────────────────┤
 │ vz_import.py → VZM v1 → src/vz_llm.c + vz_qgemm.c (CPU, AVX-512 VNNI)  ·  vz_kimi_real.py (Kimi, CPU)      │
 │ voidc / VZX runtime · RTL engine2 + multi-engine mesh (HDL SIMULATION / FORMAL)                            │
 └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Data flow: a model directory to an answer
1. `inspect`: config, safetensors headers (bounds-checked, no data loaded), tokenizer, custom code (never run),
   architecture → adapter plan → every tensor and shape checked → required vs implemented operators → size per
   weight type → a compatibility state.
2. `prepare`: convert with the existing converter, or adopt an existing VZM (header = adapter fields, all
   checksums verify). Then validation against PyTorch fp32 (quality and engine checks). READY only if it passes.
3. `load`: admission from kernel numbers → RAM or STREAM → worker process (`python3 -I`, offline guard, engine
   memory limit, RSS watchdog).
4. `generate`: greedy decode, each token checkpointed; a dead worker → RECOVERING → new worker → resume (identical).

## Status of each part of the vision
| part | status |
|---|---|
| local AI without cloud / GPU | CPU MEASURED: Qwen2.5-0.5B 46 tok/s, OLMo-1B 21 tok/s, offline namespace |
| faster than GPUs | NOT MEASURED — no fair benchmark; on this CPU a strong GPU is faster |
| application hosting ("like Shopify") | NOT STARTED |
| dedicated VOID processor | RTL + HDL SIMULATION + FORMAL proofs of units; no FPGA / ASIC |
| 1600 units | logical software workers (`tools/vz_parallel_exec.py`); count is a parameter |
