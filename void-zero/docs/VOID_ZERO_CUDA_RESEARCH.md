# VOID ZERO — CUDA Samples Research

## 1. Input and integrity
The user supplied `cuda-samples-master` as four zip files, each holding one raw split part
(`cuda-samples-master.part{1..4}.of4`, 29,149,043 B ×3 + 29,149,040 B). They were extracted into a scratch directory
(outside the repository, treated as untrusted data), concatenated **in order 1→4**, and checked:

| Check | Result |
|---|---|
| concatenated size | 116,596,169 B |
| SHA-256 | `738c18071251d7e93c8f52bb80558525337751967a67b345f98713223e78739b` |
| `unzip -t` | **No errors detected** |
| entries | 1,792 files (216 MB uncompressed) |

Nothing from the archive was added to the repository. No CUDA code was compiled or run (no NVIDIA GPU here; and VOID
must not depend on CUDA).

## 2. License
`LICENSE`: **BSD 3-Clause**, © 2022 NVIDIA Corporation (redistribution with notice; no endorsement). The samples
also reference the CUDA EULA for the toolkit itself. VOID uses **no code** from the samples — only well-known
algorithms that predate them (bitonic networks: Batcher 1968; tiled matrix multiply; tree reduction; double
buffering). Had code been copied, the BSD notice would have to be kept; it was not.

## 3. Samples studied and what VOID takes from each (ideas, not code)

| Sample (cpp/…) | Technique | Relevance to VOID | Used in VOID? |
|---|---|---|---|
| `2_Concepts_and_Techniques/sortingNetworks` (bitonicSort, oddEvenMergeSort) | data-independent compare-exchange networks; fixed log²n stages | a **parallel top-k for MoE routing** must be data-independent to be a fixed-latency hardware block | **yes, as an idea** → A3 parallel top-k (`rtl/vz_topk.sv`, see VOID_ZERO_INTEGRATION_STATUS.md) |
| `3_CUDA_Features/globalToShmemAsyncCopy` | multi-stage pipeline: copy tile k+1 while computing tile k | double buffering in the QMV / DMA path (A4) | design note; see REMAINING_WORK |
| `0_Introduction/matrixMul` | tiling into on-chip memory for reuse | VOID's QMV already tiles weights per pass and reuses the activation vector | confirms the existing design |
| `3_CUDA_Features/immaTensorCoreGemm` | int8 MMA tiles, int32 accumulate, skewed shared memory against bank conflicts | VOID's Q8 / Q4 lanes are int8×int8 → int32 per group; bank rotation already used in `vz_vpu_simd` | confirms the existing design |
| `2_Concepts_and_Techniques/reduction`, `scan` | log-depth tree reduction, sequential-addressing to avoid conflicts | VPU reduction tree (`S_TREE`), MV tree | confirms the existing design |
| `0_Introduction/simpleStreams`, `asyncAPI` | overlap transfer and compute with independent queues | the engine executes one instruction at a time; overlapping DMA with compute is a future engine change | not used; listed in REMAINING_WORK |
| `0_Introduction/simpleP2P`, `4_CUDA_Libraries/conjugateGradientMultiDeviceCG` | peer-to-peer copies, grid-wide sync across devices | multi-tile / multi-device VOID (S6 simulator, mesh) | idea only |
| `3_CUDA_Features/cudaCompressibleMemory` | hardware-compressed allocations | compression of weights is done by quantisation in VOID | not used |
| `9_CUDA_Tile/tileRope`, `tileLayerNorm` | tile-level RoPE / LayerNorm | VOID has RoPE / RMSNorm / LayerNorm as VPU programs | confirms coverage |

## 4. What VOID deliberately does not take
- No CUDA runtime, driver, PTX, cooperative groups or libraries anywhere in VOID's build or runtime. The repository's
  `nvidia_harness` exists only to *compare* against a GPU if one is ever present; its GPU path is BLOCKED here and
  VOID never needs it.
- No sample source text in the repository.
