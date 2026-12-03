# Failed first benchmark run (kept as evidence)
All 6 configurations FAILED with `vz_rt_run failed (-1): bad T/pos`: the perplexity windows were taken at token
offset 1000 of the prompt file, which has only 200 (Qwen) / 1024 (OLMoE) tokens, so the window was empty or short.
Bug in `tools/vz_bench.py` (not in the runtime). Fixed: a dedicated perplexity file per model (`*_ppl1024.npy`,
windows at 0 and 128) and the worker now refuses prompts / windows shorter than requested. Re-run in results/bench/.
