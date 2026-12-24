"""Model providers added from the UI: any OpenAI-compatible API (OpenAI, Gemini, DeepSeek,
Groq, Mistral, OpenRouter, Kimi, Ollama, LM Studio, vLLM...).

Stored in storage/providers.json (mode 600). API keys stay on the server: the API returns
only a masked hint, never the key itself. Entries are merged into the Router after the
upstreams from config/platform.json."""
from __future__ import annotations
import json, os, re, tempfile, threading
from pathlib import Path
from urllib.parse import urlparse

from . import settings

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
MODEL_RE = re.compile(r"^[\w.:/@+-]{1,128}$")
_LOCK = threading.Lock()

# base_url is the part before /chat/completions. Keys are entered by the user.
PRESETS = [
    {"id": "openai", "label": "OpenAI", "base_url": "https://api.openai.com/v1", "needs_key": True,
     "hint": "gpt-5, gpt-5-mini..."},
    {"id": "gemini", "label": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "needs_key": True,
     "hint": "gemini-2.5-pro, gemini-2.5-flash..."},
    {"id": "deepseek", "label": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "needs_key": True,
     "hint": "deepseek-chat, deepseek-reasoner"},
    {"id": "kimi", "label": "Kimi (Moonshot)", "base_url": "https://api.moonshot.ai/v1", "needs_key": True,
     "hint": "kimi-k2..."},
    {"id": "qwen", "label": "Qwen (DashScope)", "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "needs_key": True,
     "hint": "qwen-max, qwen-plus..."},
    {"id": "mistral", "label": "Mistral", "base_url": "https://api.mistral.ai/v1", "needs_key": True,
     "hint": "mistral-large-latest..."},
    {"id": "groq", "label": "Groq", "base_url": "https://api.groq.com/openai/v1", "needs_key": True,
     "hint": "llama, qwen, gpt-oss..."},
    {"id": "xai", "label": "xAI (Grok)", "base_url": "https://api.x.ai/v1", "needs_key": True,
     "hint": "grok-4..."},
    {"id": "openrouter", "label": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "needs_key": True,
     "hint": "مئات النماذج بمفتاح واحد"},
    {"id": "together", "label": "Together AI", "base_url": "https://api.together.xyz/v1", "needs_key": True,
     "hint": "نماذج مفتوحة المصدر"},
    {"id": "ollama", "label": "Ollama (على جهازك)", "base_url": "http://127.0.0.1:11434/v1", "needs_key": False,
     "hint": "نماذج محلية بدون إنترنت"},
    {"id": "lmstudio", "label": "LM Studio (على جهازك)", "base_url": "http://127.0.0.1:1234/v1", "needs_key": False,
     "hint": "نماذج محلية"},
    {"id": "custom", "label": "مزوّد آخر (متوافق مع OpenAI)", "base_url": "", "needs_key": False,
     "hint": "أي API بيدعم \u2066/chat/completions\u2069"},
]
PRESET_IDS = {p["id"] for p in PRESETS}


class ProviderError(ValueError):
    pass


def _path() -> Path:
    return settings.STORAGE / "providers.json"


def _read() -> list[dict]:
    p = _path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text("utf-8"))
    except (OSError, ValueError):
        return []
    return [d for d in data.get("providers", []) if isinstance(d, dict) and NAME_RE.match(str(d.get("name", "")))]


def _write(items: list[dict]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".providers.")
    try:
        if hasattr(os, "fchmod"):          # POSIX; on Windows the file stays in the user's profile ACLs
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"providers": items}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def mask(key: str) -> str:
    if not key:
        return ""
    return ("…" + key[-4:]) if len(key) > 8 else "••••"


def public(d: dict) -> dict:
    """What the browser may see: everything except the key."""
    return {"name": d["name"], "label": d.get("label") or d["name"], "preset": d.get("preset", "custom"),
            "base_url": d["base_url"], "models": d.get("models") or [], "enabled": d.get("enabled", True),
            "has_key": bool(d.get("api_key")), "key_hint": mask(d.get("api_key", "")), "source": "ui"}


def _clean_url(url: str) -> str:
    url = str(url or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.netloc or u.username or u.password:
        raise ProviderError("رابط الـ API لازم يبدأ بـ http:// أو https:// ومن غير اسم مستخدم أو كلمة سر")
    if len(url) > 300:
        raise ProviderError("رابط الـ API طويل جدًا")
    return url


def _clean_models(models) -> list[str]:
    if models is None:
        return []
    if isinstance(models, str):
        models = re.split(r"[,\n]", models)
    if not isinstance(models, list):
        raise ProviderError("قائمة النماذج غير صحيحة")
    out = []
    for m in models:
        m = str(m).strip()
        if not m:
            continue
        if not MODEL_RE.match(m):
            raise ProviderError(f"اسم نموذج غير صالح: {m[:40]}")
        if m not in out:
            out.append(m)
    if len(out) > 100:
        raise ProviderError("أقصى عدد 100 نموذج")
    return out


def _clean_key(key) -> str:
    key = str(key or "").strip()
    if len(key) > 512 or any(c in key for c in "\r\n\0"):
        raise ProviderError("مفتاح الـ API غير صالح")
    return key


def list_all() -> list[dict]:
    with _LOCK:
        return _read()


def upstreams() -> list[dict]:
    """Enabled providers in Router upstream format."""
    out = []
    for d in list_all():
        if not d.get("enabled", True):
            continue
        out.append({"name": d["name"], "base_url": d["base_url"], "api_key": d.get("api_key", ""),
                    "models": d.get("models") or ["*"], "list_models": d.get("models") or None,
                    "timeout": 300})
    return out


def add(body: dict, reserved: set[str]) -> dict:
    name = str(body.get("name", "")).strip().lower()
    if not NAME_RE.match(name):
        raise ProviderError("الاسم لازم يكون حروف إنجليزي صغيرة أو أرقام أو - (لحد 32 حرف)")
    preset = str(body.get("preset") or "custom")
    if preset not in PRESET_IDS:
        preset = "custom"
    item = {"name": name, "label": str(body.get("label") or "").strip()[:60] or name, "preset": preset,
            "base_url": _clean_url(body.get("base_url")), "api_key": _clean_key(body.get("api_key")),
            "models": _clean_models(body.get("models")), "enabled": bool(body.get("enabled", True))}
    with _LOCK:
        items = _read()
        if name in reserved or any(d["name"] == name for d in items):
            raise ProviderError(f"فيه مزوّد بنفس الاسم \"{name}\" بالفعل")
        if len(items) >= 50:
            raise ProviderError("أقصى عدد 50 مزوّد")
        items.append(item)
        _write(items)
    return item


def update(name: str, body: dict) -> dict:
    with _LOCK:
        items = _read()
        for d in items:
            if d["name"] != name:
                continue
            if "label" in body:
                d["label"] = str(body.get("label") or "").strip()[:60] or name
            if "base_url" in body:
                d["base_url"] = _clean_url(body["base_url"])
            if "models" in body:
                d["models"] = _clean_models(body["models"])
            if "enabled" in body:
                d["enabled"] = bool(body["enabled"])
            if body.get("api_key"):          # empty means "keep the current key"
                d["api_key"] = _clean_key(body["api_key"])
            if body.get("clear_key"):
                d["api_key"] = ""
            _write(items)
            return d
    raise KeyError(name)


def remove(name: str) -> bool:
    with _LOCK:
        items = _read()
        keep = [d for d in items if d["name"] != name]
        if len(keep) == len(items):
            return False
        _write(keep)
        return True


def get(name: str) -> dict | None:
    return next((d for d in list_all() if d["name"] == name), None)
