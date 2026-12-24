# Run guide
Requires Python 3.11+, with `starlette`, `uvicorn`, `requests` (and `pymupdf` for PDFs, optional).
```
cp config/platform.example.json config/platform.json   # point upstreams at your OpenAI-compatible server
python3 run.py --port 8000                              # http://127.0.0.1:8000
# Coding agent: UP_AGENT=1 python3 run.py (or "agent": {"enabled": true}), then /app → المشاريع → مشروع جديد (empty, a zip, or a folder under agent.allowed_roots)
# Benchmark the agent on 12 hidden-test tasks: python3 bench/bench.py --validate ; UP_CONFIG=config/platform.json python3 bench/bench.py --model kimi/<model> (see bench/README.md)
# New Arabic-first UI (agents, model/reasoning picker, files, images, knowledge base, voice): http://127.0.0.1:8000/app
UP_TOOLS=1 python3 run.py                               # also enables /api/tools/run (prints the admin token)
python3 -m pytest tests -v                              # needs pytest
```
Docker sandbox (needs a running Docker daemon): `docker build -t unified-sandbox:latest sandbox_image/`, then set `"sandbox": {"backend": "docker"}` in config/platform.json. Not verified on a real daemon.
Upload a document: `curl -X POST --data-binary @file.md "http://127.0.0.1:8000/api/upload?filename=file.md"`.
Local models: any server that speaks `/v1/chat/completions` (e.g. a Splaude/Splash server on a Mac, llama.cpp server). Hosted APIs need `api_key_env` set to the name of an env var holding the key.
Connect models from the UI: /app → النماذج والـ API (drawer, or the model picker → ربط نموذج جديد). Pick a provider (OpenAI, Gemini, DeepSeek, Kimi, Qwen, Mistral, Groq, xAI, OpenRouter, Together, Ollama, LM Studio, or any OpenAI-compatible URL), paste the key, press «اختبار الاتصال», choose models, save. Models then appear in the picker as `<name>/<model>`. Stored in storage/providers.json (mode 600); keys never go back to the browser. With accounts on, only admins can manage providers. Upstreams in config/platform.json still work and win on a name clash.
Accounts: set "auth": {"enabled": true} (or UP_AUTH=1), create an admin with `python3 -m backend.auth add-user NAME --role admin`, then open /login. Only expose the server beyond 127.0.0.1 with accounts on and behind HTTPS (set auth.secure_cookie). Isolate the agent's commands with "agent": {"sandbox": "docker"} (needs Docker; image in agent.docker.image).
