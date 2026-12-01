# Known limitations
| Capability | Status |
|---|---|
| Streaming responses, conversation log, session memory (SQLite) | INTEGRATED, tested with mock upstream |
| RAG (parse, chunk, FTS5/BM25) | INTEGRATED, lexical only. No embeddings, vector search or reranker (need chromadb/fastembed, not installable here) |
| File upload and processing | INTEGRATED for formats the vendored parser reads (md, txt, pdf via pymupdf if installed, code, json, docx/xlsx if libs installed) |
| Skills | PARTIAL: indexed and listed/readable; nothing auto-selects or executes them |
| Tool execution / code execution | PARTIAL: allowlisted command runner, off by default. Backend `local` is NOT a secure sandbox. Backend `docker` (config `sandbox.backend`) builds a locked-down `docker run` command and never falls back to local, but was tested only with a FAKE docker binary: no Docker daemon exists here, so real isolation and the image build (sandbox_image/Dockerfile) are UNVERIFIED. Allowlist is argv-only (no shell), so `python3 -c` can still run arbitrary code inside the container |
| Artifacts + viewer | PARTIAL: store, versions, CSP-sandboxed iframe viewer. The chat UI does not create artifacts automatically |
| Model providers / routing | PARTIAL: OpenAI-compatible upstreams only; no Anthropic-native or Bedrock/Gemini; no fallback/retry |
| Agents, tool-calling loop, delegation (lead -> specialists), bounded steps/depth | INTEGRATED, tested with a scripted mock model only; quality with real models untested. Tool calling needs an upstream that supports OpenAI `tools` |
| Task planning | PARTIAL: only what the lead agent's prompt does via delegation; no separate planner/workflow engine |
| MCP client | MISSING (knowledge-rag is an MCP *server*; open-multi-agent has an MCP client but could not be built offline) |
| Long-term memory | INTEGRATED: keyword recall over SQLite, saved by agents or via /api/memory; no semantic recall |
| Image generation, document generation | MISSING |
| Auth / multi-user | MISSING: binds to 127.0.0.1, no user accounts; tools use a startup token |
| Logging/monitoring | MINIMAL: /health only |
| Frontend | Chat page keeps chats in browser localStorage and does not show RAG sources inline. A separate /panel page shows agents + tool activity, knowledge upload/search, memory, artifacts, skills, sessions |
| Terminal UI, project workspace, plugins | MISSING |
| Frontend /app (new UI) | INTEGRATED: right-to-left Arabic UI on /v1/models + /v1/chat/completions (streaming, reasoning_content, reasoning_effort when the model reports efforts), images only for models reporting image input or named *vision*, /api/upload knowledge base. Personas are system prompts, not /api/agent/run tool agents. Voice uses the browser's Web Speech API (availability depends on the browser). Tested end-to-end with a MOCK upstream only |
| Coding agent /api/coder + /app projects | INTEGRATED, off by default: tool loop (list/read/glob/grep/edit/write/run_command/web_fetch/todo_write) over any OpenAI-compatible model with tool calling; per-call permission prompts (ask / edits / auto), read-before-edit and stale-file checks, project-root path confinement, secret env vars stripped from commands, private-network block for web_fetch, retries, cancel, automatic context compaction, persisted sessions with reattach. run_command is NOT sandboxed: it runs as the server user inside the project folder. Guarded against cross-site use (Host/Origin checks + X-Unified-Agent header). Phase 2 adds: syntax check after every edit (py/json/toml/yaml/js), detection of the project's own test/lint/build commands, a finish gate that sends the agent back when it changed files without running a check or left plan items open, an independent self-review pass over the run's diff whose findings go back to the agent, and per-run checkpoints with one-click undo. Undo covers files changed through edit_file/write_file only, not files changed by shell commands (rm, formatters, generators). The review and gates cost extra model calls (switchable in the UI). Tested with a SCRIPTED mock model only; real-model quality (Kimi tool calling) unmeasured. No sub-agents yet |
Agents do not run from the chat page; they run from /panel or /api/agent/run.
Not claimed: that this "matches Claude". It is a small chat+RAG gateway.
