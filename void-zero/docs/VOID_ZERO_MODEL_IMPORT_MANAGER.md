# VOID ZERO — Model Import Manager  (`tools/vz_model_import.py`, SOFTWARE IMPLEMENTED)

`python3 tools/vz_model_import.py <model_dir | archive.zip | archive.tar> [--budget-gb 24] [--out report.json]`

## What it reads (data only, nothing executed)
| item | how |
|---|---|
| file inventory | walk without following links; symlinks leaving the directory ignored + warned |
| config.json | ≤ 4 MiB JSON; architecture, model_type, dims, rope, activation, quantization_config |
| weights | safetensors headers only: length ≤ 100 MiB, inside the file, every tensor's offsets = shape × dtype; shard index entries must exist in their shard and stay in the directory |
| tokenizer | `tokenizer.json` parsed by `tokenizers` (JSON data); vocabulary must not exceed `vocab_size` |
| custom code (`*.py`) | listed, never imported |
| pickle weights (`.bin/.pt/.pth/.ckpt`) | refused: loading a pickle can execute code |
| archives | `safe_extract`: no absolute paths, `..`, links, devices; member-count and declared-size limits; every member checked before anything is written |

## Report fields
status, reasons, warnings, files, architecture, model_type, format, quantization, required_ops, supported_ops,
unsupported_ops, missing_files, tensors, parameters, source_dtypes, tokenizer, execution_path, adaptations,
estimates (VZM bytes and KV bytes for f32 / q8 / q4, RAM budget from `/proc/meminfo` + cgroup).
A report never says READY (READY is a runtime state after validation).

## Measured (CPU MEASURED, this host)
| directory | status (24 GB budget) | params | note |
|---|---|---|---|
| Qwen2.5-0.5B | SUPPORTED | 494 M | f32 1.89 GiB |
| OLMo-1B-0724 | SUPPORTED | 1.28 B | f32 5.27 GiB |
| OLMoE-1B-7B | SUPPORTED_WITH_ADAPTATION | 6.92 B | f32 26.3 GiB > budget → Q8 7.35 GiB |
| kimi_meta, calib | INVALID_MODEL_DIRECTORY | — | no config.json (metadata folders) |

Size estimate vs the real converter output: < 5 % on all three weight types (tiny model) and on the existing
Qwen Q4 file (`test_estimate_matches_converter`, `test_estimate_vs_existing_vzm`). Inspection time: 0.4 s (Qwen).
