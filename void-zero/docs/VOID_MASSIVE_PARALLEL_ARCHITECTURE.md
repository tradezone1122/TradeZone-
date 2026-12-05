# VOID MASSIVE PARALLEL COMPUTING ENGINE — architecture (directive 2026-12-05 e)

Date 2026-12-05. Branch `claude/void-zero-memory-computing-qcfhzy`. Labels: CPU (measured in this 4-core container),
ARCH (software simulation of a parameterised machine), HDL-SIM (Verilator cycles), FORMAL, SYNTH-EST. **No FPGA or
ASIC result exists; nothing here is a hardware measurement; 1600 units are NOT claimed to give 1600×.**
Numbers: `docs/VOID_PARALLEL_BENCHMARKS.md` (generated). Tools: `tools/vz_parallel_sim.py` (scheduler + simulator),
`tools/vz_parallel_exec.py` (real execution engine), `tools/vz_kimi_parallel_check.py` (real Kimi weights),
`tools/vz_parallel_report.py` (benchmark document). Tests: `tests/test_parallel.py`.

## 1. Inspection — what existed before this task (checked in the repository, not taken from reports)

| Component | Where | Status before this task |
|---|---|---|
| VOID CORE / engine2 | `rtl/vz_engine2.sv` (+ `_axi`, `_node`) | RTL, HDL-SIM; whole Qwen / OLMoE / OLMo models; FPGA wrapper prepared, no board |
| QMV / MAC | `rtl/vz_qmv_unit.sv`, `vz_qmv_lane.sv`, `vz_mx_lane.sv`, `vz_q8_lane.sv` | RTL, HDL-SIM, FORMAL (QMV unit; OUTS 8 times out) |
| VPU / SIMD | `rtl/vz_vpu.sv`, `vz_vpu_simd.sv`, fp32 lanes | RTL, HDL-SIM, FORMAL |
| ATTENTION | `rtl/vz_attn.sv`, `vz_attn2.sv` | RTL, HDL-SIM incl. Kimi MLA with real data |
| MoE | `rtl/vz_moe.sv` (routing / top-k) | RTL, HDL-SIM (736 real Kimi routes), FORMAL top-k |
| KDA | engine2 programs (conv / gate / delta rule ops) | HDL-SIM per op class; no dedicated KDA unit |
| DMA | `rtl/vz_dma.sv`, `vz_dma_mo.sv`, `vz_dma_w.sv` | RTL, HDL-SIM, FORMAL |
| MEMORY ENGINE | `tools/vz_kimi_real.py`, `vz_kimi_hub.py`, residency planner, S19 / S19b / S25 / S26 | CPU, measured; bit-identical |
| NoC | `rtl/vz_mesh_vc.sv` (2 VCs, XY), `vz_mesh_router_vc.sv`, `vz_noc_ring.sv` | RTL, HDL-SIM; deadlock CDG analysis to 8 × 8; FORMAL delivery on small meshes |
| Multi-engine | `rtl/vz_multi_engine2.sv`, `tools/vz_tp.py`, `tools/vz_multi.py` | RTL, HDL-SIM on a **2 × 2 mesh (host + 3 engines)**; row-split tensor parallelism bit-exact on a real OLMoE layer; multicast COPYM limited to an **8-node mask** |
| EP dispatch | `rtl/vz_ep_dispatch.sv` | RTL, HDL-SIM on real routes, FORMAL, SYNTH-EST 1,542 LUT |
| Runtime / scheduler | `tools/vz_tp.py` (TP split), `tools/vz_dyn_exec.py` (dependency graph, dev worktree) | software |
| Large-scale models | `tools/vz_ep_stream_sim.py`, `tools/vz_cim_model.py` | ARCH only |

S19 (non-blocking expert fetch) and S19b (arrival-order compute) are in the executor and unchanged by this task
(bit-identical, `tests/test_kimi_real.py`). **Nothing existed above 3 engines in RTL or above 64 nodes in any analysis.**

## 2. Execution-unit taxonomy (what "1600 units" means here)

| Kind | Definition in VOID | Status |
|---|---|---|
| Hardware compute engine | the QMV lanes / VPU inside one engine2 (16 lanes) | RTL |
| Physical execution unit | one engine2 + local memory slice + NoC node | RTL (3 instantiated) |
| Logical execution unit (worker) | a fixed weight shard (rows of matrices / heads) with its own task queue; owns the same rows every token (weight-stationary) | software: `ParallelExperts`, simulator |
| Virtual worker | several logical workers time-multiplexed on one physical unit; share its memory, exchange no NoC data | software; overhead measured in the simulator (22–29 % at 1600 → 16–256) |

Logical workers are the unit of placement and scheduling; physical units are the unit of bandwidth. Running more
logical than physical workers gives placement freedom (the same plan runs on 16 or 1600 engines), but costs a switch
per task — so the plan should use as many logical workers as physical units when they exist.

## 3. Distributing Kimi K3.1 Pro (decode, T = 1)

| Operation | Parallel width available | Placement | Dependency | Traffic after the stage |
|---|---|---|---|---|
| MoE experts (16 × w1/w3 3072 rows, w2 3584 rows, MXFP4) | 16 × 3072 rows | row shards of EVERY expert on every unit (fixed) | after routing; w2 after the gather of h | x multicast; h all-gather; combine LOCAL (rows co-sharded) |
| Expert routing (896 × 7168 + top-16) | 896 rows; top-k serial | router rows sharded; top-k on one unit per cluster | after the norm | 16 ids + weights broadcast |
| KDA (q/k/v/g 4 × 12288 rows, 96 heads × 128² state) | 49 k rows; 96 heads | **head-aligned**: q/k/v/g rows and the state of head h on the same units | conv → recurrence → norm → o_proj | only f_a / b (224 values) before; o (12288) after |
| MLA (q_a, q_b, kv_a, o) | up to 18 k rows | row shards | q_a → q_b → attention → o | latent vectors |
| DSA indexing (32 heads × 128 over context) | context positions | positions sharded with the index-key cache | before sparse attention | top-2048 merge |
| Dense (shared expert, latent up / down, LM head 163 840 rows) | up to 163 k rows | row shards | per stage | outputs all-gathered |
| Normalisation (RMS / gated / attn-res) | vector | replicated on every unit (no traffic) | — | — |
| Memory transfers | — | weights never move (stationary); only activations | — | counted per stage |
| KV cache / KDA state | per head / per position | with the head / position owner | — | none |

## 4. Scheduler (`tools/vz_parallel_sim.py`, real version for experts `tools/vz_parallel_exec.py`)

* A layer is a chain of dependency stages (KDA: in-proj → f_b/conv → recurrence → o; MLA: in → q_b/indexer → DSA →
  sparse attention → o; MoE: front (router, latent down, shared gate/up) → top-k → experts w1/w3 + shared down →
  experts w2 → latent up). Inside a stage every operation is independent.
* Every operation is cut into granules (16 rows = one QMV lane pass, or finer when a matrix has fewer than 16 rows
  per unit — "auto"), placed largest-first on the least-loaded unit; for the stationary machine the placement is
  fixed so that a unit always owns the same rows (no weight moves, ever).
* Data-movement rules: head alignment for KDA (no all-gather before the recurrence); expert outputs combined where
  they are (row co-sharding); activations multicast once per stage, never sent twice.
* Sizes differ by 1000× between operations (top-k vs LM head): small stages leave units idle — this is the measured
  Amdahl part (§6).

## 5. VOID PARALLEL INTERCONNECT — compared, then chosen

Simulated topologies (same workload and parameters): 2-D mesh with multicast, 2-D mesh with unicast copies, ring, and
hierarchical (16-unit crossbar clusters, clusters on a 2-D mesh with 4× links). Results (`VOID_PARALLEL_BENCHMARKS.md`):
* **unicast mesh collapses** beyond 64 units (communication 93–100 %): multicast is mandatory;
* **ring** peaks near 512 units, then gets slower (synchronisation 58 % at 1600);
* **2-D mesh with multicast**: efficiency 0.33 at 1600 (communication 22 %, synchronisation 24 %);
* **hierarchical: best at every size**, efficiency 0.90 / 0.81 / 0.50 at 256 / 512 / 1600, communication 8 %,
  synchronisation 9 % at 1600 → **chosen**. Its remaining loss at 1600 is idle time (33 %) of stages too small to fill
  1600 units, not the interconnect.
* Per-unit ingress needed at 1600 units ≈ 12 GB/s (all-gathers are latency-bound, not bandwidth-bound): hop latency
  matters more than link width (sensitivity table).
Design rules kept from the existing RTL: XY dimension-order routing on 2 virtual channels (request / response),
deadlock-free by the channel-dependency analysis (`tools/vz_mesh_cdg.py`), FORMAL delivery on small meshes. New
pieces needed: cluster crossbar, hierarchical multicast (COPYM's 8-node mask → cluster masks), barrier / reduction
tree, per-cluster fault isolation (a failed unit's shards remapped to its cluster; ECC on resident weights).

## 6. Memory and storage

* **Weight-stationary capacity:** 1,478 GB resident (31.2 GB Q4 dense + 1,446.5 GB MXFP4 experts + KDA state and
  KV) → 92 GB per unit at 16, 5.8 GB at 256, 2.9 GB at 512, **0.92 GB at 1600**. Aggregate local bandwidth 80 TB/s at
  1600 × 50 GB/s. The units' memory is a design requirement, not an assumption: none of it exists today.
* **The 24 GB + 5 TB SSD laptop:** all units would share the host memory; 42.35 GB per token must come from the SSD
  → **6.05 s per token at 7 GB/s, 21.2 s at 2 GB/s, for every unit count**: more parallel units do not help a
  storage-bound machine. On the laptop the levers stay bytes per token (residency, Q4 where quality allows,
  multi-token verify) and the SSD bandwidth.
* Weights stay on the external SSD in the VOID pack store and are loaded on demand (S18 / R1 residency, S26 I/O
  scheduler); nothing requires copying the model to the internal disk.

## 7. Results summary (ARCH) and Amdahl

Hierarchical, row-sharded experts, default parameters: 73.9 / 18.8 / 5.13 / 2.83 / 1.48 ms per token at 16 / 64 /
256 / 512 / 1600 units; speed-up over one unit 16 / 63 / 230 / 417 / 795. The Karp–Flatt serial fraction is ≈ 0.0006
at 1600 units — tiny, yet it halves the efficiency at that size (Amdahl: S = 1 / (e + (1 − e) / N)). The serial part is
the small stages (top-k, DSA merge, 96-head recurrences and attentions), the per-stage barriers and hop latency.
Scaling turns over: unicast mesh after 64 units, ring after 512, mesh-with-multicast efficiency < 0.5 after 512.

## 8. Integration with real Kimi execution

* `tools/vz_parallel_exec.py` `ParallelExperts(n_logical, n_physical)` is connected to the real executor:
  `KimiReal.par` makes `ffn` compute every routed expert through N logical workers on P physical workers, with the
  same two dependency stages as the simulator. Results are **bit-identical** to the serial expert path for 1, 4, 16,
  64 and 1600 logical workers on 1–4 physical workers, async and blocking fetch (`tests/test_parallel.py`).
* Real Kimi weights (first 4 layers, prefill + 2 decode): `tools/vz_kimi_parallel_check.py` →
  `results/kimi_k31/parallel_check.json` (CPU; on 4 physical threads the time is a CPU measurement, not engine
  speed).
* Not yet through the parallel engine: KDA / attention heads, dense projections, the whole token. The simulator covers
  them (ARCH); real execution of those stages through `ParallelExperts`-style workers is the next step.

## 9. RTL / formal plan (in order; none of it is built in this task)

1. **Shard dispatch:** extend `vz_ep_dispatch` from whole-expert to (expert, row-shard) descriptors; keep its FORMAL
   credit / FIFO invariants; add a tag-ordering proof.
2. **Cluster crossbar + hierarchical multicast:** 16-port crossbar node, cluster-mask COPYM; deadlock analysis of the
   two-level network with `vz_mesh_cdg.py`; FORMAL delivery on a 2-cluster instance.
3. **Barrier / reduction tree** on the NoC (needed per stage: ≈ 840 barriers per token).
4. **Resident weight store per unit** with ECC / parity and memory-conflict checks (concurrent QMV reads vs host
   writes) — SystemVerilog tests with error injection.
5. Multi-engine top beyond 3 engines (4 × 4, then 2 clusters × 16) in HDL-SIM with a real Kimi expert stage, compared
   bit-exactly with `ParallelExperts`.
FPGA: one cluster fits a large board only with a reduced number of lanes; the full 1600-unit machine is an ASIC /
multi-board question (PDK, SRAM / HBM, packaging) — not reachable here.
