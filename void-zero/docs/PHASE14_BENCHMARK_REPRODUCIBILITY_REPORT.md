# PHASE 14 — Benchmark Reproducibility

## 1. What was added
- `tools/vz_repro.py`: benchmark **manifest** (machine: CPU model, logical CPUs, RAM, kernel, hypervisor, AVX-512 VNNI /
  AMX-INT8 flags, cgroup limit; build: gcc version, Makefile CFLAGS, sha256 of `libvoidzero.so`; git commit + dirty flag;
  OpenMP / VOID environment variables; Python and numpy versions; **sha256 of every model and dataset file**; cache
  policy) and **statistics** (n, median, mean, stdev, min, max, coefficient of variation) plus a conservative comparison
  (`distinct` only if the measured ranges do not overlap, else `within noise`).
- `tools/vz_phase10_bench.py`: `--warmup` (unrecorded rounds), ≥ 5 measured rounds, one process per run, configurations
  interleaved, raw runs + summary + manifest in one JSON.
- Rules applied: no cache manipulation (the system page cache is never dropped; stated in every manifest); same token
  ids and settings for both sides; precision differences stated; every run kept.

## 2. Re-measurement with the new protocol (1 warm-up + 5 runs, RAM-resident models)
| Model | Metric | vz_llm median (min–max, stdev) | VOID median (min–max, stdev) | Change | Verdict |
|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4 | prefill tok/s | 204.0 (183.0–235.0, 21.1) | 223.4 (174.0–275.8, 43.1) | +9.5% | **within noise** |
| Qwen2.5-0.5B Q4 | decode tok/s | 52.2 (48.3–53.5, 2.0) | 51.0 (46.8–51.6, 2.1) | −2.1% | **within noise** |
| OLMoE-1B-7B Q4 | prefill tok/s | 59.0 (46.6–64.7, 7.2) | 67.0 (61.6–77.6, 6.3) | +13.6% | **within noise** |
| OLMoE-1B-7B Q4 | decode tok/s | 25.3 (23.2–25.6, 1.0) | 25.7 (25.1–26.5, 0.7) | +1.7% | **within noise** |

Raw data + manifests: `results/phase14/repro_*.json`.

**Correction of an earlier claim:** docs/10D reported VOID prefill "+20–35%" over the engine from 3 rounds. Under this
stricter protocol the medians are +9.5% / +13.6% and the run ranges overlap: **the prefill advantage is not established**
on this noisy VM. docs/10D is left unchanged as a historical record; this report supersedes its conclusion.

Re-check of the phase 10E prefetch result with the same criterion (5 runs each, `results/phase10e/prefetch/`):
decode +25% (engine) and +28% (VOID) with prefetch on — ranges **do not overlap → distinct**.

## 3. Reproducing any benchmark
```
make
python3 tools/vz_phase10_bench.py --program qwen2 --vzm qwen2.5-0.5b-q4.vzm --tokens qwen_eval.npy \
        --rounds 5 --warmup 1 --out out.json          # manifest + raw + summary inside out.json
```
Compare `manifest.files[*].sha256`, `manifest.build`, `manifest.git.commit` before comparing numbers across machines.

## 4. Remaining limits
- The VM's run-to-run variation is 5–20% (coefficient of variation in the JSON); small differences cannot be resolved.
- No energy counters (RAPL not exposed in the VM).
- Older result files (phases 6B–10) have no manifest; they are kept unchanged.
