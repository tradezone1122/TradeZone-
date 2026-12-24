# VOID ZERO — Security Report (platform)

| control | implementation | test |
|---|---|---|
| safe model inspection | headers only, bounds-checked; JSON size limits; nothing imported from the model directory | corrupt header → INVALID |
| no code execution from models | `*.py` listed, never imported; pickle refused; transformers `trust_remote_code=False`, `local_files_only`, `use_safetensors` | marker file not created by `modeling_evil.py` |
| safe archive extraction | no absolute / `..` / links / devices; count and size limits checked before writing | `../../escape.txt`, symlink member, size bomb |
| path traversal | shard index paths and task edits must resolve inside their directory; symlinks outside ignored | `/etc/passwd` symlink ignored |
| integrity | VZM per-tensor FNV-1a checksums verified on adoption; directory fingerprint re-checked before preparation | tampered bytes → refused; changed directory → refused |
| numerical gate | READY only after validation | altered weights → refused |
| isolation | worker process per model, `python3 -I`, cwd = VZ_HOME | crash of one model does not affect another |
| resource limits | admission, engine memory limit, RSS watchdog, request restart limit | refusal, crash loop → FAILED |
| permission boundaries | API: loopback bind only, per-install token (0600), Host check, body ≤ 1 MiB, CSP; tasks change the user's tree only by explicit `apply_patch` of a KEEP task | HTTP tests |
| no external services | offline guard in every platform / worker / validator process; whole suite run in a network namespace | 44 / 44 passed with no network |
| loader read errors (L1) | failed reads now fail the open / step instead of running on wrong bytes | `tests/test_loader_errors.py` |

Residual risks: running a project's own tests in a task executes that project's code (worktree only, only on
request); the token protects against other web pages, not against other local users with the same account;
`tokenizers` and `transformers` are trusted libraries.
