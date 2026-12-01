"""Optional web search for the agent. Configure one provider in agent.search:
  {"provider": "searxng", "url": "http://localhost:8888"}                  self-hosted, no key
  {"provider": "brave",   "api_key_env": "BRAVE_API_KEY"}                   https://api.search.brave.com
  {"provider": "tavily",  "api_key_env": "TAVILY_API_KEY"}                  https://api.tavily.com
"""
from __future__ import annotations

import os

import requests

from .tools import ToolFailure, ToolResult


def make_search(cfg: dict):
    s = cfg.get("search") or {}
    provider = s.get("provider")
    if provider not in ("searxng", "brave", "tavily"):
        return None
    key = os.environ.get(s.get("api_key_env", ""), "") if s.get("api_key_env") else ""
    if provider in ("brave", "tavily") and not key:
        return None

    def web_search(query: str, max_results: int = 8) -> ToolResult:
        q = str(query or "").strip()
        if not q:
            raise ToolFailure("query is empty")
        n = max(1, min(int(max_results or 8), 15))
        try:
            if provider == "searxng":
                r = requests.get(s["url"].rstrip("/") + "/search", params={"q": q, "format": "json"}, timeout=20)
                r.raise_for_status()
                items = [(x.get("title", ""), x.get("url", ""), x.get("content", "")) for x in r.json().get("results", [])]
            elif provider == "brave":
                r = requests.get("https://api.search.brave.com/res/v1/web/search", params={"q": q, "count": n},
                                 headers={"X-Subscription-Token": key, "Accept": "application/json"}, timeout=20)
                r.raise_for_status()
                items = [(x.get("title", ""), x.get("url", ""), x.get("description", ""))
                         for x in (r.json().get("web") or {}).get("results", [])]
            else:
                r = requests.post("https://api.tavily.com/search", json={"query": q, "max_results": n},
                                  headers={"Authorization": f"Bearer {key}"}, timeout=30)
                r.raise_for_status()
                items = [(x.get("title", ""), x.get("url", ""), x.get("content", "")) for x in r.json().get("results", [])]
        except requests.RequestException as e:
            raise ToolFailure(f"search failed: {e}")
        except ValueError:
            raise ToolFailure("search provider returned an invalid response")
        items = [i for i in items if i[1]][:n]
        if not items:
            return ToolResult(True, "(no results)", {"count": 0})
        text = "\n\n".join(f"{k}. {t}\n{u}\n{c[:400]}" for k, (t, u, c) in enumerate(items, 1))
        return ToolResult(True, text + "\n\nOpen a result with web_fetch to read it.", {"count": len(items)})

    return web_search


SEARCH_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"},
                                                  "max_results": {"type": "integer", "description": "1-15, default 8"}},
                 "required": ["query"]}
SEARCH_DESC = ("Search the web and get titles, links and snippets. Use it for current documentation, error messages, library "
               "versions and anything after your training; then read a page with web_fetch.")
