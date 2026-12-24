"""Connecting model providers from the UI (/api/providers)."""
import json, os
import pytest, requests
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from conftest import serve

KEY = "sk-test-secret-123456"
H = {"X-Unified-Agent": "1"}


def keyed_upstream():
    """TEST FIXTURE ONLY: an OpenAI-compatible server that demands a Bearer key."""
    def ok(r):
        return r.headers.get("authorization") == f"Bearer {KEY}"
    async def models(r):
        if not ok(r):
            return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
        return JSONResponse({"data": [{"id": "alpha-1"}, {"id": "beta-2"}]})
    async def chat(r):
        if not ok(r):
            return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
        b = await r.json()
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "keyed:" + b["model"]}}]})
    return Starlette(routes=[Route("/v1/models", models), Route("/v1/chat/completions", chat, methods=["POST"])])


@pytest.fixture(scope="module")
def keyed():
    srv, url = serve(keyed_upstream()); yield url + "/v1"; srv.should_exit = True


def test_presets_and_empty_list(platform):
    url, _ = platform
    d = requests.get(url + "/api/providers").json()
    ids = {p["id"] for p in d["presets"]}
    assert {"openai", "gemini", "deepseek", "ollama", "custom"} <= ids
    assert d["providers"] == [] and d["config"][0]["name"] == "mock"


def test_add_test_use_and_remove(platform, keyed):
    url, A = platform
    # wrong key is reported, not saved
    bad = requests.post(url + "/api/providers/test", json={"base_url": keyed, "api_key": "nope"}, headers=H).json()
    assert bad["ok"] is False and "refused" in bad["error"]
    good = requests.post(url + "/api/providers/test", json={"base_url": keyed + "/chat/completions", "api_key": KEY}, headers=H).json()
    assert good == {"ok": True, "models": ["alpha-1", "beta-2"], "count": 2}

    r = requests.post(url + "/api/providers", json={"name": "myapi", "preset": "custom", "label": "My API",
                                                    "base_url": keyed, "api_key": KEY}, headers=H)
    assert r.status_code == 201
    pub = r.json()["provider"]
    assert pub["has_key"] and pub["key_hint"] == "…3456" and "api_key" not in pub
    # the key never comes back to the browser
    listing = requests.get(url + "/api/providers").text
    assert KEY not in listing
    # stored with owner-only permissions
    f = A.settings.STORAGE / "providers.json"
    assert oct(f.stat().st_mode & 0o777) == "0o600"

    ids = [m["id"] for m in requests.get(url + "/v1/models").json()["data"]]
    assert "myapi/alpha-1" in ids and "mock/echo-1" in ids
    out = requests.post(url + "/v1/chat/completions", json={"model": "myapi/beta-2", "messages": [{"role": "user", "content": "hi"}]}).json()
    assert out["choices"][0]["message"]["content"] == "keyed:beta-2"

    # pin a model list: no network call needed to list it
    requests.patch(url + "/api/providers/myapi", json={"models": "beta-2"}, headers=H).raise_for_status()
    ids = [m["id"] for m in requests.get(url + "/v1/models").json()["data"]]
    assert "myapi/beta-2" in ids and "myapi/alpha-1" not in ids
    # test a stored provider by name (uses the stored key)
    assert requests.post(url + "/api/providers/test", json={"name": "myapi"}, headers=H).json()["ok"] is True

    # disable hides it
    requests.patch(url + "/api/providers/myapi", json={"enabled": False}, headers=H).raise_for_status()
    assert not any(m["id"].startswith("myapi/") for m in requests.get(url + "/v1/models").json()["data"])

    assert requests.delete(url + "/api/providers/myapi", headers=H).status_code == 200
    assert requests.get(url + "/api/providers").json()["providers"] == []
    assert requests.delete(url + "/api/providers/myapi", headers=H).status_code == 404


def test_validation(platform, keyed):
    url, _ = platform
    def add(**kw):
        body = {"name": "x1", "base_url": keyed, **kw}
        return requests.post(url + "/api/providers", json=body, headers=H)
    assert add(name="Bad Name!").status_code == 400
    assert add(name="mock").status_code == 400                      # clashes with config upstream
    assert add(base_url="ftp://example.com").status_code == 400
    assert add(base_url="https://user:pw@example.com/v1").status_code == 400
    assert add(api_key="a\nb").status_code == 400
    assert add(models="ok-1, bad model;rm").status_code == 400
    assert add().status_code == 201
    assert add().status_code == 400                                 # duplicate


def test_csrf_and_host_protection(platform, keyed):
    url, _ = platform
    body = {"name": "evil", "base_url": keyed}
    assert requests.post(url + "/api/providers", json=body).status_code == 403            # no custom header
    assert requests.post(url + "/api/providers", json=body,
                         headers={**H, "Origin": "https://evil.example"}).status_code == 403
    assert requests.get(url + "/api/providers", headers={"Host": "evil.example"}).status_code == 403


def test_admin_only_when_accounts_on(platform, keyed):
    url, A = platform
    from backend import auth
    A.S.cfg["auth"]["enabled"] = True
    try:
        auth.add_user("boss", "correct-horse-9", "admin")
        auth.add_user("guest", "correct-horse-9", "member")
        def sess(name):
            s = requests.Session()
            s.post(url + "/api/auth/login", json={"username": name, "password": "correct-horse-9"}).raise_for_status()
            return s
        assert requests.get(url + "/api/providers").status_code == 401
        assert sess("guest").get(url + "/api/providers").status_code == 403
        boss = sess("boss")
        assert boss.get(url + "/api/providers").status_code == 200
        assert boss.post(url + "/api/providers", json={"name": "b1", "base_url": keyed, "api_key": KEY}, headers=H).status_code == 201
    finally:
        A.S.cfg["auth"]["enabled"] = False


def test_router_merges_ui_providers(tmp_path, monkeypatch):
    from backend import settings, providers
    from backend.router import Router
    monkeypatch.setattr(settings, "STORAGE", tmp_path)
    providers.add({"name": "local", "base_url": "http://127.0.0.1:9/v1", "models": "m1"}, set())
    providers.add({"name": "cfgname", "base_url": "http://127.0.0.1:9/v1", "api_key": "k"}, set())
    r = Router({"upstreams": [{"name": "cfgname", "base_url": "http://config/v1"}]})
    assert r.ups["cfgname"]["base_url"] == "http://config/v1"          # config file wins
    assert r.resolve("local/m1")[0]["name"] == "local"
    assert [m["id"] for m in r.models() if m["id"].startswith("local/")] == ["local/m1"]
    assert "local" not in Router({}, with_ui_providers=False).ups
