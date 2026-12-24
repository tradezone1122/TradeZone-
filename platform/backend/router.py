"""Model routing to OpenAI-compatible upstreams (Kimi K3 Pro, Ollama, local models...).
Routing: "<upstream>/<model>" prefix, else first upstream that lists the model,
else the default upstream."""
from __future__ import annotations
import json, os
from concurrent.futures import ThreadPoolExecutor
import requests

class RouteError(Exception):
    def __init__(self, msg: str, status: int = 502):
        super().__init__(msg); self.status = status

class Router:
    def __init__(self, cfg: dict, with_ui_providers: bool = True):
        self.ups = {u["name"]: u for u in cfg.get("upstreams", [])}
        if with_ui_providers:
            from . import providers
            for u in providers.upstreams():      # config/platform.json wins on a name clash
                self.ups.setdefault(u["name"], u)
        self.default_model = cfg.get("default_model")

    def _headers(self, up: dict) -> dict:
        key = up.get("api_key") or (os.environ.get(up["api_key_env"], "") if up.get("api_key_env") else "")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def probe(self, up: dict) -> list[str]:
        """Ask an upstream for its models. Raises RouteError with a readable reason."""
        try:
            r = requests.get(up["base_url"].rstrip("/") + "/models", headers=self._headers(up), timeout=8)
        except requests.RequestException as e:
            raise RouteError(f"unreachable: {type(e).__name__}") from e
        if r.status_code in (401, 403):
            raise RouteError("the API key was refused (HTTP %d)" % r.status_code, r.status_code)
        if r.status_code != 200:
            raise RouteError(f"HTTP {r.status_code}: {r.text[:160]}", r.status_code)
        try:
            data = r.json().get("data", [])
        except (ValueError, AttributeError):
            raise RouteError("the server did not answer with an OpenAI-style model list")
        return [str(m.get("id", "")) for m in data if isinstance(m, dict) and m.get("id")]

    def resolve(self, model: str | None) -> tuple[dict, str]:
        if not self.ups:
            raise RouteError("no upstream configured (set upstreams in config/platform.json)", 503)
        model = model or self.default_model
        if model and "/" in model:
            name, rest = model.split("/", 1)
            if name in self.ups:
                return self.ups[name], rest
        for up in self.ups.values():
            ms = up.get("models", ["*"])
            if "*" in ms or (model and model in ms):
                return up, model or ""
        raise RouteError(f"no upstream serves model {model!r}", 404)

    def models(self) -> list[dict]:
        def one(item):
            name, up = item
            if up.get("list_models"):                 # models typed in by the user: no network call
                return [{"id": f"{name}/{m}", "object": "model", "owned_by": name} for m in up["list_models"]]
            try:
                r = requests.get(up["base_url"].rstrip("/") + "/models", headers=self._headers(up), timeout=5)
                r.raise_for_status()
                out = []
                for m in r.json().get("data", []):
                    m = dict(m); m["id"] = f"{name}/{m.get('id','')}"
                    out.append(m)
                return out
            except Exception as e:
                return [{"id": f"{name}/(unreachable)", "object": "model", "error": str(e)[:120]}]
        items = list(self.ups.items())
        if len(items) <= 1:
            return [m for it in items for m in one(it)]
        with ThreadPoolExecutor(max_workers=min(8, len(items))) as ex:
            return [m for part in ex.map(one, items) for m in part]

    def _post(self, payload: dict, stream: bool):
        up, model = self.resolve(payload.get("model"))
        body = dict(payload)
        if model:
            body["model"] = model
        else:
            body.pop("model", None)
        try:
            return requests.post(up["base_url"].rstrip("/") + "/chat/completions", json=body,
                                 headers=self._headers(up), stream=stream,
                                 timeout=(5, up.get("timeout", 300)))
        except requests.RequestException as e:
            raise RouteError(f"upstream {up['name']} unreachable: {e}") from e

    def complete(self, payload: dict) -> tuple[int, dict]:
        r = self._post({**payload, "stream": False}, False)
        try:
            return r.status_code, r.json()
        except ValueError:
            raise RouteError(f"upstream returned non-JSON ({r.status_code})")

    def stream(self, payload: dict):
        """Return (status, iterator of raw SSE bytes)."""
        r = self._post({**payload, "stream": True}, True)
        if r.status_code != 200:
            return r.status_code, iter([r.content])
        return 200, r.iter_content(chunk_size=None)

    # ── QueryEngine-compatible helpers ────────────────────────────────────────

    def chat(self, payload: dict) -> dict:
        """Non-streaming chat. Returns parsed JSON response dict."""
        status, data = self.complete(payload)
        if status != 200:
            exc = RouteError(f"upstream returned {status}", status)
            exc.status_code = status
            raise exc
        return data

    def stream_chat(self, payload: dict):
        """Streaming chat. Yields parsed SSE chunk dicts."""
        status, chunks = self.stream(payload)
        if status != 200:
            exc = RouteError(f"upstream returned {status}", status)
            exc.status_code = status
            raise exc
        buf = b""
        for raw in chunks:
            buf += raw
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line or line == b"data: [DONE]":
                    continue
                if line.startswith(b"data: "):
                    try:
                        yield json.loads(line[6:])
                    except (json.JSONDecodeError, ValueError):
                        continue
