# VOID ZERO — Local AI Cloud  (`tools/vz_platform.py`, SOFTWARE IMPLEMENTED)

`python3 tools/vz_platform.py serve --port 8765` → open `http://127.0.0.1:8765/`.

One page (no external scripts, fonts or images; works offline): models table with state, compatibility, weights and
mode, plus actions (load, unload, pause, resume, restart, prepare); import field; resources (CPU, RAM, budget, in
use, storage); run box; projects (import, analyze, query); details; live event log. Refreshes every 3 s.

JSON API: listed in the module docstring (health, resources, models, report, logs, jobs, projects, query, task).
Long operations (prepare, analyze, task) run as jobs.

Also CLI: `vz_platform.py status | resources | logs`, `vz_orchestrator.py import | prepare | run | status |
resources`, `vz_projects.py import | analyze | resume | task`.

Tested over real HTTP (6 tests): token required (401), foreign Host (403), non-loopback bind refused, token file
0600, page has no external references, import → report → prepare job → load → generate → pause (409) → resume →
live stats → unload → logs; invalid model shown as FAILED and cannot be loaded; project import / analyze / query /
continuity; KEEP and ROLLBACK tasks.
Not done: authentication beyond the local token, multi-user, TLS (loopback only by design), streaming tokens to
the page.
