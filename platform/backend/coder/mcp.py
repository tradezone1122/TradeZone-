"""MCP (Model Context Protocol) client for the coding agent, written from the public specification.

Servers are configured in agent.mcp_servers:
  {"github": {"command": ["npx", "-y", "@modelcontextprotocol/server-github"], "env": {"GITHUB_TOKEN": "..."}},
   "docs":   {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}, "trust": true}}

Their tools reach the agent as mcp__<server>__<tool>. Calls need the user's approval unless the permission mode is
"auto" or the server is marked "trust": true. Connections start on first use and are shared by all sessions.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time

import requests

PROTOCOL = "2024-11-05"


class McpError(Exception):
    pass


class _Stdio:
    def __init__(self, command: list[str], env: dict | None, cwd: str | None):
        full_env = {**os.environ, **{k: str(v) for k, v in (env or {}).items()}}
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     env=full_env, cwd=cwd, start_new_session=True)
        self.lock = threading.Lock()
        self.pending: dict[int, dict] = {}
        self.next_id = 0
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _send(self, msg: dict) -> None:
        data = (json.dumps(msg) + "\n").encode()
        with self.lock:
            if not self.alive or self.proc.poll() is not None:
                raise McpError("server process has exited")
            self.proc.stdin.write(data)
            self.proc.stdin.flush()

    def _reader(self) -> None:
        for raw in self.proc.stdout:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue  # servers sometimes print logs on stdout
            if not isinstance(msg, dict):
                continue
            if "method" in msg and "id" in msg:  # a request from the server
                result = {"roots": []} if msg["method"] == "roots/list" else {}
                reply = {"jsonrpc": "2.0", "id": msg["id"]}
                if msg["method"] in ("ping", "roots/list"):
                    reply["result"] = result
                else:
                    reply["error"] = {"code": -32601, "message": "method not supported by this client"}
                try:
                    self._send(reply)
                except McpError:
                    pass
                continue
            if "id" in msg and msg["id"] in self.pending:
                slot = self.pending[msg["id"]]
                slot["msg"] = msg
                slot["event"].set()
        self.alive = False
        for slot in list(self.pending.values()):
            slot["event"].set()

    def request(self, method: str, params: dict | None, timeout: float) -> dict:
        with self.lock:
            self.next_id += 1
            rid = self.next_id
        slot = {"event": threading.Event(), "msg": None}
        self.pending[rid] = slot
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
            if not slot["event"].wait(timeout):
                raise McpError(f"{method} timed out after {timeout:.0f}s")
            msg = slot["msg"]
            if msg is None:
                raise McpError("server closed the connection")
            if "error" in msg:
                err = msg["error"]
                raise McpError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
            return msg.get("result") or {}
        finally:
            self.pending.pop(rid, None)

    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def close(self) -> None:
        self.alive = False
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class _Http:
    """Streamable HTTP transport: JSON-RPC POSTs answered with JSON or an SSE stream."""
    def __init__(self, url: str, headers: dict | None):
        self.url = url
        self.headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **(headers or {})}
        self.session_id = None
        self.next_id = 0
        self.lock = threading.Lock()

    def _post(self, msg: dict, timeout: float):
        h = dict(self.headers)
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        r = requests.post(self.url, json=msg, headers=h, timeout=timeout, stream=True)
        if r.headers.get("mcp-session-id"):
            self.session_id = r.headers["mcp-session-id"]
        return r

    def request(self, method: str, params: dict | None, timeout: float) -> dict:
        with self.lock:
            self.next_id += 1
            rid = self.next_id
        try:
            r = self._post({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}, timeout)
        except requests.RequestException as e:
            raise McpError(f"cannot reach MCP server: {e}")
        if r.status_code >= 400:
            raise McpError(f"HTTP {r.status_code}: {r.text[:300]}")
        msgs = []
        if "text/event-stream" in r.headers.get("content-type", ""):
            for line in r.iter_lines(decode_unicode=True):
                if line and line.startswith("data:"):
                    try:
                        msgs.append(json.loads(line[5:].strip()))
                    except ValueError:
                        continue
                    if msgs[-1].get("id") == rid:
                        break
        else:
            try:
                body = r.json()
            except ValueError:
                raise McpError("server returned non-JSON")
            msgs = body if isinstance(body, list) else [body]
        for msg in msgs:
            if isinstance(msg, dict) and msg.get("id") == rid:
                if "error" in msg:
                    err = msg["error"]
                    raise McpError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
                return msg.get("result") or {}
        raise McpError(f"no response to {method}")

    def notify(self, method: str, params: dict | None = None) -> None:
        try:
            self._post({"jsonrpc": "2.0", "method": method, "params": params or {}}, 15).close()
        except requests.RequestException:
            pass

    def close(self) -> None:
        pass


class McpServer:
    def __init__(self, name: str, spec: dict):
        self.name = name
        self.spec = spec
        self.trust = bool(spec.get("trust"))
        self.timeout = float(spec.get("timeout", 60))
        self.t = None
        self.tools: list[dict] = []
        self.error = ""

    def connect(self) -> None:
        if self.spec.get("url"):
            self.t = _Http(self.spec["url"], self.spec.get("headers"))
        else:
            cmd = self.spec.get("command")
            if isinstance(cmd, str):
                cmd = [cmd]
            if not cmd:
                raise McpError("needs either command or url")
            self.t = _Stdio([*cmd, *self.spec.get("args", [])], self.spec.get("env"), self.spec.get("cwd"))
        self.t.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {"roots": {"listChanged": False}},
                                      "clientInfo": {"name": "unified-agent", "version": "1.0"}}, 30)
        self.t.notify("notifications/initialized")
        tools, cursor = [], None
        for _ in range(20):
            res = self.t.request("tools/list", {"cursor": cursor} if cursor else {}, 30)
            tools += res.get("tools", [])
            cursor = res.get("nextCursor")
            if not cursor:
                break
        self.tools = [t for t in tools if isinstance(t, dict) and t.get("name")]

    def call(self, tool: str, arguments: dict) -> tuple[bool, str]:
        res = self.t.request("tools/call", {"name": tool, "arguments": arguments}, self.timeout)
        parts = []
        for c in res.get("content", []) or []:
            if c.get("type") == "text":
                parts.append(c.get("text", ""))
            elif c.get("type") == "resource":
                r = c.get("resource", {})
                parts.append(r.get("text") or f"[resource {r.get('uri', '')}]")
            else:
                parts.append(f"[{c.get('type', 'content')} omitted]")
        if res.get("structuredContent") is not None and not parts:
            parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
        return not res.get("isError"), "\n".join(parts) or "(no content)"

    def close(self) -> None:
        if self.t:
            self.t.close()


def tool_name(server: str, tool: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp__{server}__{tool}")[:64]


class McpManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.servers: dict[str, McpServer] = {}
        self.signature = None

    def ensure(self, cfg_servers: dict) -> list[McpServer]:
        sig = json.dumps(cfg_servers or {}, sort_keys=True, default=str)
        with self.lock:
            if sig != self.signature:
                for s in self.servers.values():
                    s.close()
                self.servers = {n: McpServer(n, spec) for n, spec in (cfg_servers or {}).items()
                                if isinstance(spec, dict) and re.fullmatch(r"[A-Za-z0-9_-]{1,30}", n)}
                self.signature = sig
            for s in self.servers.values():
                alive = s.t is not None and (not isinstance(s.t, _Stdio) or s.t.alive)
                if not alive and (not s.error or time.time() - getattr(s, "failed_at", 0) > 60):
                    try:
                        s.connect()
                        s.error = ""
                    except Exception as e:
                        s.error = str(e)[:300]
                        s.failed_at = time.time()
                        s.close()
                        s.t = None
            return list(self.servers.values())

    def close_all(self) -> None:
        with self.lock:
            for s in self.servers.values():
                s.close()
            self.servers, self.signature = {}, None


MANAGER = McpManager()
