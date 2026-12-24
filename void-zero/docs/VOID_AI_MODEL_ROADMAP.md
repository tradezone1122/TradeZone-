# VOID AI — Model Roadmap

## 1. Platform is not a foundation model

* **An AI platform** (what VOID is building now) = execution engine + memory + tools + a reasoning loop around a
  model. It can be excellent while using a model someone else trained.
* **Training a foundation model from scratch** = trillions of tokens of curated data and very large compute for weeks.
  That is not possible in this environment and is not claimed. Fine-tuning an existing model is a third, much smaller
  thing.
* Nothing in this repository has been trained. VOID runs models (TESTED, CPU); it has not trained one.

## 2. Decision: hybrid (option 4), in this order

| Stage | What | Status |
|---|---|---|
| H0 | Use an existing open-weight coding model as the temporary reasoning base, run through the VOID engine | PLANNED (engine TESTED for Qwen2.5 / OLMo / OLMoE / Kimi) |
| H1 | Retrieval + project memory give the model the right context (VOID Memory) | **v0 IMPLEMENTED** (`tools/vz_ai.py`) |
| H2 | LoRA fine-tuning on project-analysis tasks built from real repositories and their tests | PLANNED (`VOID_MODEL_TRAINING_PLAN.md`) |
| H3 | VOID model architecture work: small custom models trained from scratch for narrow jobs (e.g. ranking files, predicting the files a change touches), where data and compute allow | PLANNED |
| H4 | Independent VOID model: a larger custom model, only after H2/H3 have measured gains and the compute exists | PLANNED, compute BLOCKED |

Why hybrid: a model trained from zero on our compute would be far weaker than an open-weight coder model; a
platform with no model of its own would never become independent. Starting from H0 gives a working system now and
the evaluation set needed to judge every later VOID model.

## 3. Candidate base models (PUB, licence to be re-checked before use)

Requirement: open weights, a licence that allows modification and redistribution, fits 24 GB RAM at Q4 with room for
KV and the index. Qwen2.5-Coder family (several sizes are Apache-2.0); the already-supported Qwen2.5 code path in
`vz_llm` makes it the cheapest to bring up. No model is downloaded or converted in this phase.

## 4. Controlled self-improvement (component G, design)

1. Every candidate change (prompt, retrieval setting, LoRA adapter, code patch) runs the frozen evaluation set.
2. It is kept only if the score is better and no regression test fails; otherwise it is discarded.
3. Stable versions are tagged (git tag + adapter hash); roll-back = check out the tag.
4. Never: changing production code or weights without the evaluation gate; training on its own unverified outputs.
5. "Learning" before H2 means *storing verified facts in memory*, not changing weights — reported as such.
