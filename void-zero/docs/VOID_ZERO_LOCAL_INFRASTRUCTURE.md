# VOID ZERO — Local Infrastructure  (`discover`, `plan_load` in `tools/vz_orchestrator.py`)

## Discovery (read from the kernel, nothing invented)
CPU count (affinity), model and SIMD flags (`/proc/cpuinfo`), RAM total / available (`/proc/meminfo`), cgroup
limit, budget = min(available, cgroup limit − usage), store free / total (`statvfs`), block device and rotational
flag (`/sys/block`). Accelerators: none used.

This host (CPU MEASURED): 4 vCPU Intel Xeon @ 2.30 GHz (AVX2, AVX-512F/BW, AVX-512 BF16, FMA, F16C); 15.7 GiB RAM,
14.3 GiB available; storage = virtual disk reported as rotational; 1.8 GB free at the time of the run.

## Strategy (per load)
1. RAM mode if VZM + KV ≤ budget × 0.9 − memory used by loaded models.
2. Otherwise STREAM mode (layers from storage per token) if ring buffers + KV fit.
3. Otherwise refuse with the numbers.
Then the engine limit (`set_mem_limit`) is set in the worker. Tested: 4 / 26 GiB models on a 24 GiB budget →
RAM / STREAM; 18 GiB already in use → STREAM; nothing fits → refused; a refused load leaves the state unchanged.
STREAM and RAM produce identical tokens (tiny model).

## Not done
No storage bandwidth probe in the admission step (the measured storage suites exist separately); no NUMA or CPU
pinning per worker; parallelism = OpenMP threads per worker (`threads=`), no automatic split between concurrent
models.
