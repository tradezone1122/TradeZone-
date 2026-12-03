# S6 — Multi-device runtime (`tools/vz_cluster.py`)

**What the devices are:** separate OS processes running the VOID runtime **on a CPU**, on this machine or on another
one over TCP. They are **not** VOID hardware, FPGAs or GPUs. Two CPU processes are not "a multi-device VOID system".
What is tested is the runtime structure that such a system needs.

| Requirement | Implementation |
|---|---|
| Device abstraction | `Device` (client) / `DeviceServer` (process). Each device reports `kind = "cpu-process (VOID runtime on a CPU; not VOID hardware)"`, pid, host, threads, RSS and its loaded stage. |
| Discovery | `HELLO` on each address (`--devices host:port,...`), or `spawn_local(n)` (ephemeral port reported through a pipe). |
| Initialisation | `LOAD`: the device compiles **its own stage program** from the model's VOID LANG source (`stage_source`: same functions and same per-layer body as the whole-model entry, layers a..b; stage 0 also embeds, the last stage also applies norm and head) and opens the model. |
| Layer placement | `place_layers`: contiguous ranges balanced by per-layer weight bytes from the VZM table, or an explicit placement. |
| Expert placement | Not in S6. Experts stay with their layer's stage; expert partitioning over units exists in the NDP device (phase 8.1). Cross-device expert parallelism is the next step (see below). |
| Work distribution / data exchange | One step sends the [T][d] activations from stage 0 to the last stage over TCP. Wire format: 4-byte length + JSON header + raw little-endian array. **No pickle**; only float32/int32 payloads; payload and header sizes are bounded. |
| Synchronisation | Request/response per stage, in pipeline order. |
| Failure handling | Socket errors and timeouts mark a device failed (`DeviceError`), and the failure is counted. A device that stays dead surfaces as an error (no silent result). |
| Recovery | `recover()` restarts a local device (or reconnects to its address), reloads its stage, and **rebuilds its KV cache** by replaying that stage's recorded inputs in one run. The step is then retried. |
| Network serving frontend | HTTP JSON (`python3 tools/vz_cluster.py serve`): `POST /generate`, `GET /health`, `GET /metrics`; input bounds → 400, device failure → 503. |
| Monitoring | Host side: requests, wait time, bytes to/from, failures, restarts. Device side: requests, compute seconds, bytes in/out, errors. |
| Safety | A device opens model files only below `--root` and program sources only from the project's `lang/`. Locally spawned devices exit when their parent process is gone. |

## Results (`tests/test_cluster.py`, 7 tests: 7 OK)
* Tiny OLMoE (MoE) / Qwen2 / OLMo fixtures in **2 processes**: prefill (8 tokens) + 4 decode steps. The logits are
  **bit-identical** to single-process execution.
* **Real Qwen2.5-0.5B (Q4 VZM) in 3 processes** (layers placed by weight bytes): 32-token prefill + 8 decode steps.
  The logits are **bit-identical** to single-process execution.
* **Failure:** stage 1 is SIGKILLed after the 5th generated token. The failure is detected, the device is restarted,
  its KV is rebuilt by replay, and the 10 generated tokens are **identical** to the run without failure. A device
  that stays dead raises `DeviceError`.
* HTTP: `/generate` returns the same tokens as the direct call, `/health` lists 2 devices with their real kind,
  `/metrics` shows the device-side counters, and an empty request gets 400.
* Path confinement: a model outside the root, or a program outside `lang/`, is refused.

Why bit-identical: every layer runs the same VZX instructions on the same rows as in the single-process program.
Rows are independent in every kernel, so a replayed prefill gives the same KV as incremental decoding.

## Not done / next
* Cross-device **expert** placement (each device holds a subset of experts of a layer and returns per-expert outputs
  for the ordered reduction, which keeps the results bit-identical).
* Pipelining several requests through the stages at once (today one step occupies the whole pipeline).
* Multi-machine runs: the code is address-based, but only 127.0.0.1 was tested (one VM).
* Speed was not a goal; one TCP hop per stage per step.
