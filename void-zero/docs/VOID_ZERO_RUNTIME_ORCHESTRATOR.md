# VOID ZERO — Runtime Orchestrator  (`tools/vz_orchestrator.py`, SOFTWARE IMPLEMENTED)

Sits on top of the existing runtime (no second engine): conversion `vz_import.py`, execution `vz_llm` via `vz_lib`.

## Lifecycle
`IMPORTED → INSPECTING → COMPATIBILITY_CHECK → PREPARING → READY → LOADING → RUNNING ⇄ PAUSED`,
`RUNNING / PAUSED → STOPPING → STOPPED → LOADING`, `RUNNING → RECOVERING → RUNNING`, any → `FAILED`.
Transitions outside the table raise `TransitionError`. Each transition is written to the registry history
(`VZ_HOME/registry.json`, atomic) and to `VZ_HOME/logs/events.jsonl`. Orchestrator restart → RUNNING models become
STOPPED (workers do not outlive it).

## Operations
import · inspect · report · prepare (convert or adopt + validate) · load (admission, RAM / STREAM) · generate ·
pause / resume · unload · terminate (SIGKILL) · restart · stats (engine + RSS) · remove (registry only, files kept).

## Isolation and recovery
- One worker process per model, started as `python3 -I`, cwd = VZ_HOME, offline guard, JSON lines over pipes.
- Each generated token is written atomically to a checkpoint. If a worker dies, the model goes RECOVERING, a new
  worker starts, and the request resumes from the checkpoint. A request fails after 2 restarts (FAILED).
- Watchdog: RSS above the model's limit → worker killed (resource limit).

## Measured (CPU MEASURED)
| test | result |
|---|---|
| SIGKILL during generation, tiny model | resumed from token ≥ 10, tokens identical |
| SIGKILL during generation, Qwen2.5-0.5B Q4 | resumed from token 8, identical |
| crash loop (worker dies every time) | FAILED after 2 restarts; reload afterwards works |
| two real models resident | Qwen 366 MB RSS + OLMo 1141 MB RSS; both answer "Paris" |
| two models concurrently | outputs = sequential outputs; killing one leaves the other running |
| greedy tokens vs PyTorch `generate` (tiny, f32) | identical |
| prepare + validate time | Qwen 16.6 s, OLMo 26.5 s (adopting existing VZM files) |
| load time | Qwen 0.43 s (RAM mode) |
