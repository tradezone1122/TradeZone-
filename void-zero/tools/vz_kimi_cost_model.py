"""VOID ZERO — per-token cost model of Kimi K3.1 decode from MEASURED pieces (labels kept per input).

Inputs (all measured, files cited): per-op CPU times of the real path on layers 0-3 (results/kimi_k31/profile_ops.json,
CPU), dense / expert bytes of the real whole-model Q8 run (results/kimi_k31/gen_paris_q8pack.json, CPU), and the read
bandwidth of THIS container's disk (results/kimi_k31/storage_container_disk.json — a cloud virtio disk, NOT the laptop
SSD).  Output: ARCH estimate of where one decode token's time goes if the weights came from a disk of that bandwidth,
with I/O and compute (a) serialised as today and (b) perfectly overlapped.  It is a model, not a measurement.
"""
import json

P = json.load(open("results/kimi_k31/profile_ops.json"))
Q = json.load(open("results/kimi_k31/gen_paris_q8pack.json"))
D = json.load(open("results/kimi_k31/storage_container_disk.json"))
IO = ("quantisation (one-time on target)", "moe.expert_fetch (network, blocking)",
      "weight_io.wait (dense prefetch not hidden)")
dec = [p for p in P["phases"] if p["phase"].startswith("decode")]
ops = {}
for p in dec:
    for k, v in p["ops"].items():
        if k not in IO:
            ops[k] = ops.get(k, 0) + v / len(dec)
# layer 0 is the only dense-MLP layer; layers 1-3 are MoE (2 KDA, 1 MLA): scale MoE-layer ops by 92 / 3
l0 = ops.pop("dense.mlp_layer0", 0.0)
moe_ops = {k: v * 92 / 3 for k, v in ops.items()}
compute = sum(moe_ops.values()) + l0
tr = [x for x in Q["trace"] if x.get("pos") == 7 and isinstance(x.get("layer"), int)]
pk = Q["pack"]
dense_gb = pk["packed_bytes"] / pk["bf16_bytes"] * sum(x["dense_bytes"] for x in tr) / 1e9
exp_gb = sum(x.get("expert_bytes", 0) for x in tr) / 1e9


def bw(d):
    out = {}
    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, path + "/" + str(k))
        elif isinstance(o, (int, float)) and "GBps" in path or (isinstance(o, (int, float)) and path.endswith("gbps")):
            out[path] = o
    walk(d)
    return out


res = dict(label="ARCH model from measured inputs (CPU profile; container-disk bandwidth, not the laptop SSD)",
           decode_token=dict(dense_GB_q8=round(dense_gb, 2), expert_GB_mxfp4=round(exp_gb, 2),
                             total_GB=round(dense_gb + exp_gb, 2),
                             cpu_compute_s=round(compute, 1),
                             cpu_compute_by_op_s={k: round(v, 2) for k, v in sorted(moe_ops.items(), key=lambda kv: -kv[1])}))
for name, gbs in (("container disk sequential 1 thread", 1.43), ("container disk expert blocks QD8", 1.99)):
    io = (dense_gb + exp_gb) / gbs
    res[name] = dict(read_GBps=gbs, io_s=round(io, 1), serial_s=round(io + compute, 1),
                     overlapped_s=round(max(io, compute), 1), io_share_serial=round(io / (io + compute), 3))
res["disk_numbers_found"] = bw(D)
print(json.dumps(res, indent=1))
json.dump(res, open("results/kimi_k31/cost_model_decode.json", "w"), indent=1)
