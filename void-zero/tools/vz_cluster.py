#!/usr/bin/env python3
"""VOID ZERO — S6: multi-device runtime (layer placement over several device processes).

WHAT THE "DEVICES" ARE: every device here is a separate OS process running the VOID runtime on a CPU (this machine or
another one reachable over TCP). They are NOT VOID hardware, NOT FPGAs and NOT GPUs; the point is the runtime
structure (placement, exchange, synchronisation, failure handling, recovery) that a multi-chip VOID system needs.

Design
  device      : `python3 tools/vz_cluster.py device --listen HOST:PORT --root DIR` — owns one pipeline stage: a VOID
                LANG program for layers [a, b) compiled against the model, its KV cache, and its own runtime.
  discovery   : HELLO on each address -> device kind, pid, host, threads, RSS, loaded stage (or `spawn_local(n)`).
  placement   : contiguous layer ranges, balanced by per-layer weight bytes read from the VZM (place_layers); stage 0
                also embeds the tokens, the last stage applies the final norm and the head.
  execution   : one step = the activations [T][d] flow stage 0 -> 1 -> ... -> last over the sockets (data exchange);
                each stage runs to completion before the next one starts (synchronisation by the request/response).
                Because every layer runs the same instructions on the same rows as in one process, the logits are
                BIT-IDENTICAL to single-process execution (tested).
  failures    : socket errors and timeouts mark the device failed; `recover()` restarts a local device (or reconnects
                to its address), reloads its stage and REBUILDS its KV cache by replaying the stage's recorded inputs
                (the orchestrator keeps the [pos][d] input history of every stage) — results stay bit-identical.
  monitoring  : per device: requests, compute seconds, bytes in / out, failures, restarts (`stats()`); the HTTP
                frontend serves them at /metrics.
  frontend    : `python3 tools/vz_cluster.py serve ...` — HTTP JSON: POST /generate {"tokens":[...],"n_new":k}
                (greedy), GET /health, GET /metrics. One request at a time (sequence state is per cluster).
Wire format: 4-byte length + JSON header, then raw little-endian array bytes (no pickle: nothing is executed from
the network). A device only opens model / program files below its --root.
"""
import argparse
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
MAX_MSG = 1 << 31


# ------------------------------------------------------------------------------------------------ wire format
def send(sock, hdr, arr=None):
    if arr is not None:
        arr = np.ascontiguousarray(arr)
        hdr = dict(hdr, dtype=str(arr.dtype), shape=list(arr.shape), nbytes=arr.nbytes)
    h = json.dumps(hdr).encode()
    sock.sendall(struct.pack("<I", len(h)) + h)
    if arr is not None:
        sock.sendall(memoryview(arr).cast("B"))
    return 4 + len(h) + (arr.nbytes if arr is not None else 0)


def _recvn(sock, n):
    b = bytearray()
    while len(b) < n:
        c = sock.recv(min(n - len(b), 1 << 20))
        if not c:
            raise ConnectionError("peer closed")
        b += c
    return bytes(b)


def recv(sock):
    n = struct.unpack("<I", _recvn(sock, 4))[0]
    if n > 1 << 20:
        raise ConnectionError("header too large")
    hdr = json.loads(_recvn(sock, n))
    arr = None
    if "nbytes" in hdr:
        if hdr["dtype"] not in ("float32", "int32") or hdr["nbytes"] > MAX_MSG:
            raise ConnectionError("bad payload")
        arr = np.frombuffer(_recvn(sock, hdr["nbytes"]), dtype=hdr["dtype"]).reshape(hdr["shape"])
        if arr.nbytes != hdr["nbytes"]:
            raise ConnectionError("payload size mismatch")
    return hdr, arr, 4 + n + (hdr.get("nbytes") or 0)


# ------------------------------------------------------------------------------------------------ stage programs
def stage_source(lang_path, a, b, first, last):
    """VOID LANG source of one pipeline stage (layers a..b) generated from the model's whole-model entry: same
    functions, same per-layer body, so each layer compiles to the same instructions as in the full program."""
    src = open(lang_path).read()
    m = re.search(r"entry\s+(\w+)\s*\(tokens:[^)]*\)\s*->\s*tensor<f32,\s*\[OUT,\s*V\]>\s*exact\s*\{\s*"
                  r"let x = (embed\([^;]*\));\s*for l in 0 \.\. L \{(.*?)\}\s*return (.*?);\s*\}", src, re.S)
    if not m:
        raise ValueError(f"{lang_path}: no whole-model entry of the expected form")
    emb, body, head = m.group(2), m.group(3), m.group(4)
    loop = f"for l in {a} .. {b} {{{body}}}"
    if first:
        params, pre = "tokens: tensor<i32, [T]>", f"let x = {emb};"
    else:
        params, pre = "xin: tensor<f32, [T, d]>", "let x = xin;"
    if last:
        ret, out = f"return {head};", "tensor<f32, [OUT, V]>"
    else:
        ret, out = "return x;", "tensor<f32, [T, d]>"
    return src + f"\n// S6: pipeline stage, layers {a} .. {b}\nentry vz_stage({params}) -> {out} exact {{\n    {pre}\n    {loop}\n    {ret}\n}}\n"


def place_layers(vzm, n_dev):
    """contiguous layer ranges with balanced weight bytes (embedding / head bytes counted on the first / last stage)"""
    import vz_import as I
    meta, ents = I.read_vzm(vzm)
    L = max(e["layer"] for e in ents) + 1
    per = np.zeros(L)
    for e in ents:
        if e["layer"] >= 0:
            per[e["layer"]] += e["nbytes"]
    n_dev = max(1, min(n_dev, L))
    cuts, acc, tot, k = [0], 0.0, per.sum(), 1
    for l in range(L):
        acc += per[l]
        if k < n_dev and acc >= tot * k / n_dev and l + 1 < L and L - (l + 1) >= n_dev - k:
            cuts.append(l + 1)
            k += 1
    while len(cuts) < n_dev:                      # degenerate weights: split the rest evenly
        cuts.append(cuts[-1] + 1)
    cuts.append(L)
    return [(cuts[i], cuts[i + 1]) for i in range(n_dev)], L


# ------------------------------------------------------------------------------------------------ device process
class DeviceServer:
    def __init__(self, root):
        # model files: below --root; program sources: the project's lang/ directory (read-only use)
        self.roots = [os.path.realpath(root), os.path.realpath(os.path.join(ROOT, "lang"))]
        self.model = self.rt = None
        self.stage = None
        self.st = dict(requests=0, compute_s=0.0, bytes_in=0, bytes_out=0, errors=0)

    def _path(self, p):
        rp = os.path.realpath(p)
        if not any(rp == r or rp.startswith(r.rstrip(os.sep) + os.sep) for r in self.roots):
            raise PermissionError(f"{p} is outside the device's allowed directories")
        return rp

    def handle(self, hdr, arr):
        import vz_lib
        from voidc.voidc import compile_source
        cmd = hdr.get("cmd")
        if cmd == "hello":
            rss = 0
            try:
                rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            except OSError:
                pass
            return dict(ok=True, kind="cpu-process (VOID runtime on a CPU; not VOID hardware)", pid=os.getpid(),
                        host=socket.gethostname(), threads=os.cpu_count(), rss=rss, stage=self.stage), None
        if cmd == "load":
            if self.rt:
                self.rt.close(); self.model.close()
                self.rt = self.model = None
            vzm, lang = self._path(hdr["vzm"]), self._path(hdr["lang"])
            a, b, first, last = hdr["a"], hdr["b"], hdr["first"], hdr["last"]
            out = os.path.join("/tmp", f"vz_stage_{os.getpid()}_{a}_{b}.vzx")
            compile_source(stage_source(lang, a, b, first, last), out, entry="vz_stage", model_override=vzm)
            self.model = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=hdr["max_seq"])
            self.rt = vz_lib.Runtime(out, self.model, max_t=hdr["max_t"], max_seq=hdr["max_seq"])
            self.rt.set_backend("cpu", None, True)
            self.stage = dict(a=a, b=b, first=first, last=last)
            return dict(ok=True, stage=self.stage), None
        if cmd == "run":
            if not self.rt:
                raise RuntimeError("no stage loaded")
            t0 = time.perf_counter()
            if self.stage["first"]:
                y = self.rt.run(tokens=arr.astype(np.int32), pos=hdr["pos"], out_all=hdr["out_all"])
            else:
                self.rt.set_input(self.rt.prog["in_reg"], np.ascontiguousarray(arr, dtype=np.float32))
                y = self.rt.run(T=arr.shape[0], pos=hdr["pos"], out_all=hdr["out_all"])
            self.st["compute_s"] += time.perf_counter() - t0
            self.st["requests"] += 1
            return dict(ok=True), y
        if cmd == "stats":
            return dict(ok=True, stats=self.st, stage=self.stage), None
        if cmd == "quit":
            return dict(ok=True, quit=True), None
        raise ValueError(f"unknown command {cmd!r}")

    @staticmethod
    def watch_parent(ppid):
        """a locally spawned device exits when the process that started it is gone (no orphans)"""
        def run():
            while True:
                if os.getppid() != ppid:
                    os._exit(3)
                time.sleep(0.5)
        threading.Thread(target=run, daemon=True).start()

    def serve(self, host, port, ready_fd=None):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(4)
        if ready_fd is not None:
            os.write(ready_fd, f"{srv.getsockname()[1]}\n".encode())
            os.close(ready_fd)
        while True:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with conn:
                while True:
                    try:
                        hdr, arr, nin = recv(conn)
                    except (ConnectionError, OSError):
                        break
                    self.st["bytes_in"] += nin
                    try:
                        rh, ra = self.handle(hdr, arr)
                    except Exception as e:  # noqa: BLE001 — every failure goes back to the orchestrator
                        self.st["errors"] += 1
                        rh, ra = dict(ok=False, error=f"{type(e).__name__}: {e}"), None
                    self.st["bytes_out"] += send(conn, rh, ra)
                    if rh.get("quit"):
                        srv.close()
                        return


# ------------------------------------------------------------------------------------------------ orchestrator
class DeviceError(RuntimeError):
    pass


class Device:
    """client side of one device process"""

    def __init__(self, addr, proc=None, timeout=120.0):
        self.addr, self.proc, self.timeout = addr, proc, timeout
        self.sock = None
        self.failed = False
        self.info = None
        self.st = dict(requests=0, wait_s=0.0, bytes_to=0, bytes_from=0, failures=0, restarts=0)

    def connect(self):
        h, p = self.addr
        self.sock = socket.create_connection((h, p), timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.info = self.call(dict(cmd="hello"))[0]
        self.failed = False

    def call(self, hdr, arr=None):
        if self.sock is None or self.failed:
            raise DeviceError(f"device {self.addr} is not connected")
        t0 = time.perf_counter()
        try:
            self.st["bytes_to"] += send(self.sock, hdr, arr)
            rh, ra, n = recv(self.sock)
        except (OSError, ConnectionError) as e:
            self.failed = True
            self.st["failures"] += 1
            raise DeviceError(f"device {self.addr}: {type(e).__name__}: {e}") from e
        self.st["bytes_from"] += n
        self.st["wait_s"] += time.perf_counter() - t0
        self.st["requests"] += 1
        if not rh.get("ok"):
            raise DeviceError(f"device {self.addr}: {rh.get('error')}")
        return rh, ra

    def close(self, quit_=True):
        try:
            if quit_ and self.sock and not self.failed:
                self.call(dict(cmd="quit"))
        except DeviceError:
            pass
        if self.sock:
            self.sock.close()
        self.sock = None
        if self.proc:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def spawn_local(root, env=None):
    """start one device process on this machine (an ephemeral port is reported through a pipe)"""
    r, w = os.pipe()
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "device", "--listen", "127.0.0.1:0",
                          "--root", root, "--ready-fd", str(w), "--parent-pid", str(os.getpid())], pass_fds=(w,),
                         env={**os.environ, **(env or {})}, stdout=subprocess.DEVNULL)
    os.close(w)
    with os.fdopen(r) as f:
        line = f.readline()
    if not line:
        p.kill()
        raise DeviceError("device process did not start")
    return Device(("127.0.0.1", int(line))), p


class Cluster:
    def __init__(self, vzm, lang, devices, max_t=64, max_seq=512, root=None, local=True, placement=None, thread_env=None):
        """devices: list of (host, port) to connect to, or an int = number of local device processes to spawn"""
        self.vzm, self.lang, self.max_t, self.max_seq = os.path.abspath(vzm), os.path.abspath(lang), max_t, max_seq
        self.root = root or "/"
        self.thread_env = thread_env
        self.devs = []
        if isinstance(devices, int):
            for _ in range(devices):
                d, p = spawn_local(self.root, thread_env)
                d.proc = p
                self.devs.append(d)
        else:
            self.devs = [Device(tuple(a)) for a in devices]
        for d in self.devs:
            d.connect()
        if placement:
            if len(placement) != len(self.devs):
                raise ValueError("one layer range per device")
            self.stages, self.L = list(placement), placement[-1][1]
        else:
            self.stages, self.L = place_layers(self.vzm, len(self.devs))
        self.hist = [[] for _ in self.devs]          # per stage: list of (pos, input array) for KV rebuild
        self.pos = 0
        for i, d in enumerate(self.devs):
            self._load(i)

    def _load(self, i):
        a, b = self.stages[i]
        self.devs[i].call(dict(cmd="load", vzm=self.vzm, lang=self.lang, a=a, b=b, first=i == 0,
                               last=i == len(self.devs) - 1, max_t=self.max_t, max_seq=self.max_seq))

    def discover(self):
        return [dict(addr=list(d.addr), **(d.call(dict(cmd="hello"))[0] if not d.failed else {"failed": True})) for d in self.devs]

    def step(self, tokens, pos, out_all=False):
        """run T tokens at position pos through all stages; returns the logits of the last stage"""
        x = np.asarray(tokens, dtype=np.int32)
        for i, d in enumerate(self.devs):
            last = i == len(self.devs) - 1
            rh, y = d.call(dict(cmd="run", pos=pos, out_all=bool(out_all) if last else True), x)
            self.hist[i].append((pos, x.copy()))
            x = y
        self.pos = pos + len(tokens)
        return x

    def reset(self):
        self.hist = [[] for _ in self.devs]
        self.pos = 0

    def recover(self):
        """restart / reconnect every failed device, reload its stage and replay its recorded inputs (rebuilds the KV)"""
        n = 0
        for i, d in enumerate(self.devs):
            alive = not d.failed and (d.proc is None or d.proc.poll() is None)
            if alive:
                try:
                    d.call(dict(cmd="hello"))
                    continue
                except DeviceError:
                    pass
            st = d.st
            if d.proc is not None:
                if d.proc.poll() is None:
                    d.proc.kill()
                d.proc.wait()
                nd, p = spawn_local(self.root, self.thread_env)
                nd.proc = p
            else:
                nd = Device(d.addr)
            nd.st = st
            nd.st["restarts"] += 1
            nd.connect()
            self.devs[i] = nd
            self._load(i)
            keep = [(p, a) for p, a in self.hist[i] if p < self.pos]
            if keep:                                   # one replay run: the same rows as before -> the same KV
                pos0 = keep[0][0]
                xs = np.concatenate([a for _, a in keep])
                for s in range(0, len(xs), self.max_t):
                    nd.call(dict(cmd="run", pos=pos0 + s, out_all=False), xs[s:s + self.max_t])
            n += 1
        return n

    def generate(self, prompt, n_new, retries=1):
        """greedy generation; on a device failure: recover, then redo the failed step (at most `retries` times)"""
        self.reset()
        out = []
        logits = self._step_retry(prompt, 0, retries)
        for _ in range(n_new):
            t = int(np.argmax(logits[-1]))
            out.append(t)
            if len(out) == n_new:
                break
            logits = self._step_retry([t], self.pos, retries)
        return out

    def _step_retry(self, toks, pos, retries):
        for k in range(retries + 1):
            try:
                return self.step(toks, pos)
            except DeviceError:
                if k == retries:
                    raise
                for h in self.hist:                     # drop partial records of the failed step
                    while h and h[-1][0] >= pos:
                        h.pop()
                self.pos = pos
                self.recover()

    def stats(self):
        out = []
        for i, d in enumerate(self.devs):
            dev = None
            if not d.failed:
                try:
                    dev = d.call(dict(cmd="stats"))[0]["stats"]
                except DeviceError:
                    pass
            out.append(dict(addr=list(d.addr), layers=list(self.stages[i]), host_side=dict(d.st), device_side=dev))
        return out

    def close(self):
        for d in self.devs:
            d.close()


# ------------------------------------------------------------------------------------------------ HTTP frontend
def serve_http(cluster, port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                with lock:
                    self._json(200, dict(devices=cluster.discover()))
            elif self.path == "/metrics":
                with lock:
                    self._json(200, dict(devices=cluster.stats()))
            else:
                self._json(404, dict(error="not found"))

        def do_POST(self):
            if self.path != "/generate":
                return self._json(404, dict(error="not found"))
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 1 << 20:
                    return self._json(413, dict(error="request too large"))
                req = json.loads(self.rfile.read(n))
                toks = [int(t) for t in req["tokens"]]
                k = int(req.get("n_new", 16))
                if not toks or len(toks) + k > cluster.max_seq or len(toks) > cluster.max_t or k < 0:
                    return self._json(400, dict(error="tokens / n_new out of range"))
                with lock:
                    t0 = time.perf_counter()
                    out = cluster.generate(toks, k)
                    dt = time.perf_counter() - t0
                self._json(200, dict(tokens=out, seconds=dt, label="CPU device processes, not VOID hardware"))
            except (ValueError, KeyError, TypeError) as e:
                self._json(400, dict(error=str(e)))
            except DeviceError as e:
                self._json(503, dict(error=str(e)))

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    return srv


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("device")
    d.add_argument("--listen", default="127.0.0.1:0")
    d.add_argument("--root", default=os.path.expanduser("~"))
    d.add_argument("--ready-fd", type=int)
    d.add_argument("--parent-pid", type=int)
    s = sub.add_parser("serve")
    s.add_argument("--vzm", required=True)
    s.add_argument("--lang", required=True)
    s.add_argument("--devices", default="2", help="N local processes, or host:port,host:port")
    s.add_argument("--port", type=int, default=8077)
    s.add_argument("--max-seq", type=int, default=512)
    a = ap.parse_args()
    if a.cmd == "device":
        h, p = a.listen.rsplit(":", 1)
        if a.parent_pid:
            DeviceServer.watch_parent(a.parent_pid)
        DeviceServer(a.root).serve(h, int(p), a.ready_fd)
        return
    devs = int(a.devices) if a.devices.isdigit() else [(x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in a.devices.split(",")]
    c = Cluster(a.vzm, a.lang, devs, max_seq=a.max_seq)
    srv = serve_http(c, a.port)
    print(f"serving on 127.0.0.1:{a.port}; stages {c.stages}", file=sys.stderr)
    try:
        srv.serve_forever()
    finally:
        c.close()


if __name__ == "__main__":
    main()
