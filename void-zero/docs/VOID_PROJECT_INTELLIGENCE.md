# VOID Project Intelligence — Analyzer and Code Intelligence v0

Code: `tools/vz_ai.py` (standard library only: ast, re, sqlite3). Tests: `tests/test_vz_ai.py` (8 tests, real code).

## 1. What it does

| Job | How | Exact or heuristic | Status |
|---|---|---|---|
| Repository scan | `git ls-files -co --exclude-standard` inside a work tree, else a directory walk (skips .git, node_modules, build…) | exact | TESTED (equals git, 1,788 files) |
| File classification | extension / name → language and kind (code, hdl, script, doc, data, config, schema, web, binary) | exact by rule | TESTED |
| Python | imports, functions, classes, methods, calls by name (`ast`) | definitions exact; calls heuristic (not type-resolved) | TESTED vs `pyclbr`: 510 / 510 |
| C / C++ | `#include "…"` resolved to repo files, `#define`, function definitions, calls per function (comment/string stripping + brace depth) | heuristic | TESTED vs compiler (`gcc` + `nm`): precision 1.000, recall 0.944 (271 / 287) |
| SystemVerilog | modules / interfaces / packages, instantiations resolved to the defining file | resolved against indexed modules | TESTED (`vz_multi_engine2` → engine2, engine2_node, mesh_vc) |
| JS / TS | `import … from`, `require()`, dynamic `import()`; function / class names | relative paths exact | measured on external repos, no ground-truth test yet |
| Markdown | relative links → files | exact | IMPLEMENTED |
| Dependency graph | file → file edges from imports / includes / instances / links | as above | TESTED |
| Call graph | caller → callee by name | heuristic | TESTED (every `read_full(` call site in `src/vz_llm.c` equals a text search) |
| Parse errors | recorded per file in `index()['errors']`, file kept as not parsed | — | TESTED |

## 2. Known limits (measured, not hidden)

* C functions created by macro token pasting (`##`) have no written name: 16 such functions in `src/vz_kernels.c`
  are missed (the whole recall gap). Compiler-generated OpenMP bodies (`._omp_fn`) are excluded as not in the source.
* Calls are matched by name, so two functions with the same name in different files are not told apart.
* JS / TS calls are not extracted yet; database schemas, API routes and frontend ↔ backend links are not extracted
  yet (PLANNED: SQL `CREATE TABLE`, HTTP route decorators / `app.get(...)`, `fetch('/api/...')` matching).
* No semantic understanding: this is static structure, the input a model will reason over, not reasoning itself.

## 3. Use

```
python3 tools/vz_ai.py index  .                        # first time full, then incremental
python3 tools/vz_ai.py query  . deps src/vz_llm.c
python3 tools/vz_ai.py query  . callers read_full
python3 tools/vz_ai.py query  . stats
python3 tools/vz_ai.py fact   . add verified loader.read_full "RAM mode ignores read_full" --source src/vz_llm.c:550
```

## 4. Next (Phase 3 → 4)

FTS5 retrieval over files / symbols / docs with a measured recall set; schema and API extraction; JS / TS call graph;
then the reasoning loop that uses these queries to pick context for a model (`VOID_AI_MASTER_ARCHITECTURE.md` §7).
