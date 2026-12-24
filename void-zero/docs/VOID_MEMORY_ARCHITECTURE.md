# VOID Memory — Architecture

VOID has two different memories; they must not be confused.

| Memory | Holds | Where | Status |
|---|---|---|---|
| **Model memory** (existing) | weights, experts, KV cache, residency between RAM and SSD | `src/vz_llm.c` planner, expert cache, paged KV | TESTED (CPU) — detail: `docs/VOID_ZERO_MEMORY_ENGINE.md` |
| **Project memory** (new) | what VOID knows about a software project | `tools/vz_ai.py`, `<repo>/.void/memory.db` | **v0 IMPLEMENTED + TESTED** |

## 1. Project memory v0 (SQLite, one file per repository)

| Table | Content |
|---|---|
| `files` | path, language, kind, size, lines, SHA-1 of the content, parsed flag, time indexed |
| `symbols` | path, name, kind (function, method, class, macro, module, …), line |
| `refs` | path, kind (import, include, instance, link), raw text, line, resolved target file or NULL (external) |
| `calls` | path, caller, callee, line |
| `facts` | key, text, **status** (`verified` or `assumption`, enforced by a CHECK constraint), source, time |
| `meta` | last index time |

Rules:
* **Incremental**: a file is parsed again only when its SHA-1 changed; removed files leave the index; references are
  re-resolved only when something changed. Tested: change 1 of 5 files → 1 parsed, 4 unchanged.
* **Verified vs assumption**: a `verified` fact must name its source (test, file:line, result file), else it is
  refused. Tested.
* **Persistence**: the database survives restarts (tested by reopening). It lives in `.void/`, ignored by git.
* The index is derived data: deleting `.void/` loses nothing that cannot be rebuilt; project files are never changed.

## 2. Measured (CPU, this container, 4 vCPU; `results/vz_ai/`)

| Repository | Files | Full index | Re-index, no change | DB size |
|---|---:|---:|---:|---:|
| void-zero (this repo) | 1,788 | 1.45 s | 0.21 s | 4.0 MB |
| claude-mem (external, TypeScript) | 5,087 | 7.20 s | 0.15 s | 15.2 MB |
| ponytail (external, JS) | 234 | 0.71 s | 0.02 s | 0.3 MB |

## 3. Planned

* Re-index fast path: skip hashing when size and mtime are unchanged (today every file is read and hashed).
* Retrieval (FTS5 full-text over files, symbols, docs, facts), ranked by dependency distance from the task's files.
* Versions: store the git commit per index run; answer "what changed since X".
* Model-side link: retrieved context goes into the prompt of the model run by `vz_llm`; KV prefix caching of a
  project's stable context (PLANNED, needs measurement).
