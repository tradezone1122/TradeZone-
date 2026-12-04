#!/usr/bin/env python3
"""Q6: mesh-level deadlock-freedom check by channel-dependency-graph (CDG) analysis (Dally & Seitz; extended with
message-dependency edges for request / response protocols, as in Song & Pinkston / Hansson et al.).

Model of rtl/vz_mesh_vc.sv + rtl/vz_engine2_node.sv (exactly what the RTL implements):
  * channels: every router input FIFO (node, input port, VC) — port 0 = local injection, 1 N, 2 E, 3 S, 4 W —
    plus every local ejection (node, VC);
  * routing edges: a flit at the head of channel c may wait for the next channel on its dimension-order (XY) path:
    a FIFO of the neighbour router (same VC; the router never changes the VC) or the local ejection;
  * message-dependency edges (protocol): a node that must inject class-B flits before it can accept more class-A
    flits adds  eject(n, A) -> inject(n, B).  rtl/vz_engine2_node.sv: VC 1 (requests) waits for VC 0 (responses,
    COPY data); VC 0 is consumed unconditionally (no outgoing edge). The host sink consumes both VCs.
A network + protocol is deadlock-free if this graph is acyclic (sufficient condition; all buffers finite, every
consumer of an acyclic-sink class always accepts — proven per router in rtl/formal/fv_mesh_vc_wait.ys).
Negative controls (must contain cycles, showing the check can fail): (1) one VC for requests and responses
(protocol deadlock), (2) XY and YX routing mixed in one VC (routing deadlock), (3) a ring-like wrap link.
Usage: python3 tools/vz_mesh_cdg.py [--json out.json]
"""
import argparse
import itertools
import json

DIRS = {1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}           # output port -> (dx, dy); 1 N, 2 E, 3 S, 4 W
OPP = {1: 3, 3: 1, 2: 4, 4: 2}                                   # arriving through output o of a -> input OPP[o] of b


def route_xy(x, y, tx, ty):
    if tx > x:
        return 2
    if tx < x:
        return 4
    if ty > y:
        return 3
    if ty < y:
        return 1
    return 0


def route_yx(x, y, tx, ty):
    if ty > y:
        return 3
    if ty < y:
        return 1
    if tx > x:
        return 2
    if tx < x:
        return 4
    return 0


def build(X, Y, V=2, routing=None, protocol=((1, 0),), wrap=False):
    """routing: {vc: [route functions]} (a VC may carry flits routed by several functions -> union of edges).
    protocol: (A, B) pairs: eject on VC A may wait for injection on VC B at every node.
    Returns (nodes, edges) of the CDG."""
    routing = routing or {v: [route_xy] for v in range(V)}
    edges = set()
    nodes = set()
    for v in range(V):
        for fn in routing[v]:
            for sx, sy, tx, ty in itertools.product(range(X), range(Y), range(X), range(Y)):
                # path of a flit from (sx, sy) to (tx, ty), starting in the injection FIFO
                x, y, port = sx, sy, 0
                cur = ("in", x, y, port, v)
                nodes.add(cur)
                for _ in range(4 * (X + Y) + 4):
                    o = fn(x, y, tx, ty)
                    if o == 0:
                        nxt = ("ej", x, y, v)
                        nodes.add(nxt)
                        edges.add((cur, nxt))
                        break
                    dx, dy = DIRS[o]
                    nx, ny = x + dx, y + dy
                    if wrap:
                        nx, ny = nx % X, ny % Y
                    nxt = ("in", nx, ny, OPP[o], v)
                    nodes.add(nxt)
                    edges.add((cur, nxt))
                    cur, x, y = nxt, nx, ny
                else:
                    raise RuntimeError("routing does not terminate")
    for a, b in protocol:
        for x, y in itertools.product(range(X), range(Y)):
            ea, ib = ("ej", x, y, a), ("in", x, y, 0, b)
            nodes |= {ea, ib}
            edges.add((ea, ib))
    return nodes, edges


def find_cycle(nodes, edges):
    """returns None if acyclic, else one cycle (list of channels)"""
    succ = {n: [] for n in nodes}
    for a, b in edges:
        succ[a].append(b)
    color = {n: 0 for n in nodes}
    stack_path = []
    for s in sorted(nodes):
        if color[s]:
            continue
        it = [(s, iter(succ[s]))]
        color[s] = 1
        stack_path = [s]
        while it:
            n, ch = it[-1]
            nxt = next(ch, None)
            if nxt is None:
                color[n] = 2
                it.pop()
                stack_path.pop()
                continue
            if color[nxt] == 1:
                return stack_path[stack_path.index(nxt):] + [nxt]
            if color[nxt] == 0:
                color[nxt] = 1
                it.append((nxt, iter(succ[nxt])))
                stack_path.append(nxt)
    return None


def analyse():
    res = dict(label="STRUCTURAL ANALYSIS (graph theory on the routing / protocol model of the RTL; not simulation)",
               design={}, negative_controls={})
    for X, Y in [(2, 2), (3, 3), (4, 4), (8, 8), (16, 16), (4, 2), (2, 8)]:
        n, e = build(X, Y)
        cyc = find_cycle(n, e)
        res["design"][f"{X}x{Y}"] = dict(channels=len(n), dependencies=len(e), acyclic=cyc is None)
    # (1) one VC for requests and responses: eject(VC0) waits for inject(VC0)
    n, e = build(3, 3, V=1, routing={0: [route_xy]}, protocol=((0, 0),))
    c = find_cycle(n, e)
    res["negative_controls"]["single_vc_request_response"] = dict(acyclic=c is None, cycle=[str(x) for x in (c or [])])
    # (2) XY and YX mixed in one VC, no protocol edges
    n, e = build(3, 3, V=1, routing={0: [route_xy, route_yx]}, protocol=())
    c = find_cycle(n, e)
    res["negative_controls"]["xy_and_yx_in_one_vc"] = dict(acyclic=c is None, cycle_length=len(c or []))
    # (3) wrap-around links: a unidirectional ring (always "east", wrapping) in one VC
    ring = lambda x, y, tx, ty: 0 if (x, y) == (tx, ty) else 2      # noqa: E731
    n, e = build(4, 1, V=1, routing={0: [ring]}, protocol=(), wrap=True)
    c = find_cycle(n, e)
    res["negative_controls"]["unidirectional_ring_one_vc"] = dict(acyclic=c is None, cycle_length=len(c or []))
    # the protocol with the classes swapped wrongly (responses wait for requests as well): must be cyclic
    n, e = build(3, 3, protocol=((1, 0), (0, 1)))
    c = find_cycle(n, e)
    res["negative_controls"]["both_classes_wait_on_each_other"] = dict(acyclic=c is None, cycle_length=len(c or []))
    res["all_design_meshes_acyclic"] = all(v["acyclic"] for v in res["design"].values())
    res["all_negative_controls_cyclic"] = not any(v["acyclic"] for v in res["negative_controls"].values())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    r = analyse()
    s = json.dumps(r, indent=1)
    if a.json:
        with open(a.json, "w") as f:
            f.write(s)
    print(s)
