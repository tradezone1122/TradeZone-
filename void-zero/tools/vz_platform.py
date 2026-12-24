#!/usr/bin/env python3
"""VOID LOCAL AI CLOUD — the local control surface (stdlib HTTP, 127.0.0.1 only, works offline).

One page (GET /) + a JSON API over the orchestrator (tools/vz_orchestrator.py) and project intelligence
(tools/vz_projects.py). Nothing is fetched from the network: the page has no external scripts, fonts or images.

Security: binds to the loopback interface only (any other address is refused); every API call needs the
per-installation token (VZ_HOME/token, mode 0600) in the X-VOID-Token header and a loopback Host header, so a web
page in the user's browser cannot drive the API (CSRF / DNS rebinding); the offline guard refuses outbound sockets.

    python3 tools/vz_platform.py serve [--port 8765]        # then open http://127.0.0.1:8765/
    python3 tools/vz_platform.py status | resources | logs

API (all JSON):
  GET  /api/health  /api/resources  /api/models  /api/models/<id>  /api/models/<id>/report  /api/logs?n=100
       /api/projects  /api/projects/<id>  /api/jobs/<job>
  POST /api/models/import {path}          /api/models/<id>/prepare {wtype | from_vzm}   (background job)
       /api/models/<id>/{load|unload|pause|resume|restart|terminate}   /api/models/<id>/generate {prompt, max_new}
       /api/projects/import {path}  /api/projects/<id>/analyze (job)  /api/projects/<id>/query {q}
       /api/projects/<id>/task {goal, edits, tests} (job)
"""
import argparse
import http.server
import json
import os
import secrets
import sys
import threading
import time
import traceback
import urllib.parse
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_orchestrator as O  # noqa: E402
import vz_projects as P  # noqa: E402

LOOPBACK = ("127.0.0.1", "::1")


class Platform:
    def __init__(self, home=None):
        self.home = home or O.default_home()
        self.orch = O.Orchestrator(self.home)
        self.projects = P.ProjectStore(self.home)
        self.tasks = P.TaskEngine(self.projects)
        self.jobs = {}
        self.started = time.time()
        tp = os.path.join(self.home, "token")
        if not os.path.exists(tp):
            fd = os.open(tp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.write(fd, secrets.token_hex(24).encode())
            os.close(fd)
        self.token = open(tp).read().strip()

    def job(self, fn, *a, **kw):
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = {"state": "running", "started": time.time()}

        def run():
            try:
                self.jobs[jid].update(state="done", result=fn(*a, **kw))
            except Exception as e:                            # noqa: BLE001  (reported to the caller)
                self.jobs[jid].update(state="failed", error=f"{type(e).__name__}: {e}")
            self.jobs[jid]["finished"] = time.time()
        threading.Thread(target=run, daemon=True).start()
        return {"job": jid}

    def logs(self, n=100):
        if not os.path.exists(self.orch.log_path):
            return []
        return [json.loads(x) for x in open(self.orch.log_path).read().splitlines()[-n:]]

    def health(self):
        return {"ok": True, "uptime_s": time.time() - self.started, "models": len(self.orch.reg["models"]),
                "running": [m for m, r in self.orch.reg["models"].items() if r["state"] == "RUNNING"],
                "projects": len(self.projects.data["projects"]), "offline_guard": True,
                "home": self.home}

    # -- routing
    def handle(self, method, path, query, body):
        o, parts = self.orch, [p for p in path.split("/") if p][1:]      # strip "api"
        if method == "GET":
            if parts == ["health"]:
                return self.health()
            if parts == ["resources"]:
                return O.discover(self.home) | {"in_use_bytes": o.in_use()}
            if parts == ["models"]:
                return o.models()
            if len(parts) == 2 and parts[0] == "models":
                r = dict(o.get(parts[1]))
                if r["state"] == "RUNNING":
                    try:
                        r["live"] = o.stats(parts[1])
                    except Exception as e:                    # noqa: BLE001
                        r["live"] = {"error": str(e)}
                return r
            if len(parts) == 3 and parts[0] == "models" and parts[2] == "report":
                return o.report(parts[1])
            if parts == ["logs"]:
                return self.logs(int(query.get("n", ["100"])[0]))
            if parts == ["projects"]:
                return {k: {"root": v["root"], "tasks": len(v["tasks"]), "analysed": bool(v.get("last_analysis"))}
                        for k, v in self.projects.data["projects"].items()}
            if len(parts) == 2 and parts[0] == "projects":
                return self.projects.resume(parts[1])
            if len(parts) == 2 and parts[0] == "jobs":
                return self.jobs[parts[1]]
        if method == "POST":
            if parts == ["models", "import"]:
                mid, rep = o.import_model(body["path"])
                return {"id": mid, "status": rep["status"], "reasons": rep["reasons"], "state": o.get(mid)["state"]}
            if len(parts) == 3 and parts[0] == "models":
                mid, act = parts[1], parts[2]
                if act == "prepare":
                    return self.job(o.prepare, mid, body.get("wtype"), body.get("from_vzm"))
                if act == "load":
                    o.load(mid, int(body.get("max_seq", 1024)), body.get("mode"))
                elif act == "unload":
                    o.unload(mid)
                elif act == "terminate":
                    o.unload(mid, kill=True)
                elif act == "pause":
                    o.pause(mid)
                elif act == "resume":
                    o.resume(mid)
                elif act == "restart":
                    o.restart(mid)
                elif act == "generate":
                    return o.generate(mid, body.get("prompt"), max_new=int(body.get("max_new", 32)))
                else:
                    raise KeyError(act)
                return {"id": mid, "state": o.get(mid)["state"]}
            if parts == ["projects", "import"]:
                return {"id": self.projects.import_project(body["path"])}
            if len(parts) == 3 and parts[0] == "projects":
                pid, act = parts[1], parts[2]
                if act == "analyze":
                    return self.job(self.projects.analyze, pid)
                if act == "query":
                    m = self.projects.memory(pid)
                    try:
                        q = body["q"]
                        return {"search": m.search(q), "defs": m.defs(q), "callers": m.callers(q)[:50],
                                "deps": m.deps(q), "rdeps": m.rdeps(q)}
                    finally:
                        m.close()
                if act == "task":
                    return self.job(self.tasks.run, pid, body["goal"], body["edits"], tests=body.get("tests"))
        raise KeyError(f"{method} {path}")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>VOID ZERO — local AI cloud</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#1d1d1b}
header{padding:12px 20px;background:#1d1d1b;color:#fff;display:flex;gap:16px;align-items:baseline}
header b{font-size:16px} main{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px 20px}
section{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px 14px;overflow:auto}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.05em;margin:0 0 8px;color:#555}
table{border-collapse:collapse;width:100%} td,th{text-align:left;padding:4px 6px;border-bottom:1px solid #eee;vertical-align:top}
.st{font-weight:600} .RUNNING{color:#14753d} .FAILED{color:#b3261e} .READY,.STOPPED{color:#1f4e8c}
button{font:inherit;padding:2px 8px;margin:1px;border:1px solid #bbb;border-radius:4px;background:#fafafa;cursor:pointer}
input,textarea{font:inherit;width:100%;box-sizing:border-box;padding:4px;border:1px solid #ccc;border-radius:4px}
pre{white-space:pre-wrap;margin:0;font-size:12px;max-height:320px;overflow:auto} .wide{grid-column:1/3}
</style>
<header><b>VOID ZERO</b><span>local AI cloud · offline · 127.0.0.1</span><span id="health"></span></header>
<main>
<section><h2>Models</h2><table id="models"></table>
<p><input id="mpath" placeholder="/path/to/model-directory"> <button onclick="imp()">Import model</button></p></section>
<section><h2>Resources</h2><table id="res"></table></section>
<section><h2>Run</h2><select id="msel"></select> <input id="prompt" value="The capital of France is">
<button onclick="gen()">Generate</button><pre id="out"></pre></section>
<section><h2>Projects</h2><table id="projects"></table>
<p><input id="ppath" placeholder="/path/to/project"> <button onclick="pimp()">Import project</button></p>
<p><input id="pq" placeholder="symbol or file (query project memory)"> <button onclick="pquery()">Query</button></p></section>
<section class="wide"><h2>Details</h2><pre id="detail">Select a model or project.</pre></section>
<section class="wide"><h2>Event log</h2><pre id="logs"></pre></section>
</main>
<script>
const T="__TOKEN__";let cur=null;
async function api(p,b){const r=await fetch(p,{method:b?"POST":"GET",headers:{"X-VOID-Token":T,"Content-Type":"application/json"},body:b?JSON.stringify(b):undefined});
 const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const gb=b=>b?(b/2**30).toFixed(2)+" GiB":"-";
async function refresh(){try{
 const h=await api("/api/health");document.getElementById("health").textContent=`${h.models} models · ${h.running.length} running · ${h.projects} projects`;
 const m=await api("/api/models");let rows="<tr><th>id</th><th>state</th><th>compatibility</th><th>weights</th><th></th></tr>";
 const sel=document.getElementById("msel"),keep=sel.value;sel.innerHTML="";
 for(const[id,r]of Object.entries(m)){rows+=`<tr><td><a href="#" onclick="show('${id}');return false">${esc(id)}</a></td><td class="st ${r.state}">${r.state}</td><td>${esc(r.compat)}</td><td>${esc(r.wtype)} ${esc(r.mode||"")}</td><td>`+
  ["load","unload","pause","resume","restart"].map(a=>`<button onclick="act('${id}','${a}')">${a}</button>`).join("")+(r.state=="COMPATIBILITY_CHECK"||r.state=="FAILED"||r.state=="READY"?`<button onclick="prep('${id}')">prepare</button>`:"")+"</td></tr>";
  if(r.state=="RUNNING")sel.innerHTML+=`<option ${id==keep?"selected":""}>${esc(id)}</option>`}
 document.getElementById("models").innerHTML=rows;
 const s=await api("/api/resources");document.getElementById("res").innerHTML=
  `<tr><td>CPU</td><td>${s.cpus} × ${esc(s.cpu_model)} (${s.simd.join(", ")})</td></tr><tr><td>RAM</td><td>${gb(s.ram_available)} available of ${gb(s.ram_total)} · budget ${gb(s.ram_budget)} · in use ${gb(s.in_use_bytes)}</td></tr>`+
  `<tr><td>Storage</td><td>${gb(s.disk_free)} free of ${gb(s.disk_total)} (${esc(s.store)})</td></tr><tr><td>Accelerators</td><td>${esc(s.accelerators)}</td></tr>`;
 const p=await api("/api/projects");document.getElementById("projects").innerHTML="<tr><th>id</th><th>root</th><th>tasks</th><th></th></tr>"+
  Object.entries(p).map(([id,r])=>`<tr><td><a href="#" onclick="pshow('${id}');return false">${esc(id)}</a></td><td>${esc(r.root)}</td><td>${r.tasks}</td><td><button onclick="pan('${id}')">analyze</button></td></tr>`).join("");
 const l=await api("/api/logs?n=40");document.getElementById("logs").textContent=l.reverse().map(e=>`${new Date(e.t*1000).toLocaleTimeString()}  ${e.model||""}  ${e.event}  ${e.state||""} ${e.why||e.error||""}`).join("\\n");
}catch(e){document.getElementById("health").textContent="error: "+e.message}}
async function show(id){cur=id;document.getElementById("detail").textContent=JSON.stringify(await api("/api/models/"+id),null,1)}
async function act(id,a){try{await api(`/api/models/${id}/${a}`,{})}catch(e){alert(e.message)}refresh()}
async function prep(id){const w=prompt("weights: f32 / q8 / q4 (or a path to an existing .vzm)","q8");if(!w)return;
 const j=await api(`/api/models/${id}/prepare`,w.endsWith(".vzm")?{from_vzm:w}:{wtype:w});poll(j.job)}
async function poll(j){const r=await api("/api/jobs/"+j);document.getElementById("detail").textContent=JSON.stringify(r,null,1);refresh();if(r.state=="running")setTimeout(()=>poll(j),1500)}
async function imp(){try{const r=await api("/api/models/import",{path:document.getElementById("mpath").value});document.getElementById("detail").textContent=JSON.stringify(await api(`/api/models/${r.id}/report`),null,1)}catch(e){alert(e.message)}refresh()}
async function gen(){const id=document.getElementById("msel").value;if(!id)return alert("load a model first");document.getElementById("out").textContent="…";
 try{const r=await api(`/api/models/${id}/generate`,{prompt:document.getElementById("prompt").value,max_new:48});document.getElementById("out").textContent=r.text+`\\n\\n[${r.ids.length} tokens, ${r.tok_s.toFixed(1)} tok/s CPU, restarts ${r.restarts}]`}catch(e){document.getElementById("out").textContent=e.message}}
async function pimp(){await api("/api/projects/import",{path:document.getElementById("ppath").value});refresh()}
async function pan(id){cur=id;const j=await api(`/api/projects/${id}/analyze`,{});poll(j.job)}
async function pshow(id){cur=id;document.getElementById("detail").textContent=JSON.stringify(await api("/api/projects/"+id),null,1)}
async function pquery(){if(!cur)return alert("select a project");document.getElementById("detail").textContent=JSON.stringify(await api(`/api/projects/${cur}/query`,{q:document.getElementById("pq").value}),null,1)}
refresh();setInterval(refresh,3000);
</script></html>"""


def make_handler(plat, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

    class H(http.server.BaseHTTPRequestHandler):
        server_version = "VOID/1"

        def log_message(self, fmt, *a):
            pass

        def _send(self, code, obj, ctype="application/json"):
            data = obj.encode() if isinstance(obj, str) else json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; "
                                                        "style-src 'unsafe-inline'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(data)

        def _do(self, method):
            if self.headers.get("Host") not in hosts:
                return self._send(403, {"error": "host not allowed"})
            u = urllib.parse.urlparse(self.path)
            if method == "GET" and u.path == "/":
                return self._send(200, PAGE.replace("__TOKEN__", plat.token), "text/html; charset=utf-8")
            if not u.path.startswith("/api/"):
                return self._send(404, {"error": "not found"})
            if not secrets.compare_digest(self.headers.get("X-VOID-Token", ""), plat.token):
                return self._send(401, {"error": "missing or wrong X-VOID-Token"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 1 << 20:
                    return self._send(413, {"error": "body too large"})
                body = json.loads(self.rfile.read(n) or b"{}") if method == "POST" else {}
                return self._send(200, plat.handle(method, u.path, urllib.parse.parse_qs(u.query), body))
            except KeyError as e:
                return self._send(404, {"error": f"not found: {e}"})
            except (O.TransitionError, MemoryError, ValueError, FileNotFoundError) as e:
                return self._send(409, {"error": f"{type(e).__name__}: {e}"})
            except Exception as e:                            # noqa: BLE001
                plat.orch.log(None, "api_error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:])
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def do_GET(self):
            self._do("GET")

        def do_POST(self):
            self._do("POST")
    return H


def serve(home=None, host="127.0.0.1", port=8765, ready=None):
    if host not in LOOPBACK:
        raise PermissionError(f"VOID serves on the loopback interface only, not {host!r}")
    O.install_offline_guard()
    plat = Platform(home)
    srv = http.server.ThreadingHTTPServer((host, port), make_handler(plat, port))
    srv.platform = plat
    if ready:
        ready(srv)
    try:
        srv.serve_forever()
    finally:
        plat.orch.shutdown()
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description="VOID local AI cloud")
    ap.add_argument("--home")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8765); s.add_argument("--host", default="127.0.0.1")
    sub.add_parser("status"); sub.add_parser("resources"); s = sub.add_parser("logs"); s.add_argument("-n", type=int, default=50)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        print(f"VOID local AI cloud on http://{a.host}:{a.port}/  (home {a.home or O.default_home()})", flush=True)
        serve(a.home, a.host, a.port)
        return
    plat = Platform(a.home)
    try:
        out = {"status": plat.orch.models, "resources": lambda: O.discover(plat.home),
               "logs": lambda: plat.logs(a.n)}[a.cmd]()
        print(json.dumps(out, indent=1, default=str))
    finally:
        plat.orch.shutdown()


if __name__ == "__main__":
    main()
