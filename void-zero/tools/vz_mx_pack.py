"""VOID ZERO A7: MXFP4 weight image for the QMV lane layout, and the integer-activation reference (decision D2 data).

Non-conflicting A7 work: both D2 options need the weight image; only the activation path differs.

VZM MXFP4 tensor (tools/vz_import.py quant_mxfp4): codes u8[M][K/2] (element 2i = low nibble, 2i+1 = high nibble),
pad64, E8M0 u8[M][K/32], pad64.
Lane layout (rtl/vz_mx_lane.sv): per row and 64-element group g, 32 bytes with byte j = code[64g + j] (low nibble)
| code[64g + 32 + j] << 4 (high nibble): MX block 2g in the low nibbles, MX block 2g + 1 in the high nibbles; plus
the two E8M0 scales (e0, e1) of the group.

Option (a) of D2 (int8 activations, the engine's existing MAC path): per 64-group the activation is quantised as
for Q4 / Q8 (tools/vz_hdl.py quant_act: x ~= xq * sx), the lane computes the exact integers
dot_lo = sum_{j<32} 2*e2m1(c_j) * xq_j and dot_hi (same for the high block), and
    y = sum_g sx_g * (dot_lo * 2^(e0 - 128) + dot_hi * 2^(e1 - 128))
(2^(e-128) because the lane integer is 2 * e2m1). mx_int8_ref computes this in float64 from the exact integers, i.e.
the value an exact epilogue would produce; an RTL epilogue in float32 would differ from it by float rounding only.
Option (b) (fp32 activations, VZ_DT_MXFP4 = src/vz_qgemm.c matmul_mxfp4) needs no reference here: it is the CPU kernel.
"""
import numpy as np

import vz_hdl as H
import vz_import as I

E2M1 = I.E2M1


def split_blob(blob, M, K):
    nw = M * K // 2
    p = np.frombuffer(blob, np.uint8, count=nw).reshape(M, K // 2)
    e8 = np.frombuffer(blob, np.uint8, count=M * K // 32, offset=I.padn(nw)).reshape(M, K // 32)
    code = np.empty((M, K), np.uint8)
    code[:, 0::2], code[:, 1::2] = p & 15, p >> 4
    return code, e8


def vzm_to_lane(blob, M, K):
    """-> (lane bytes uint8 [M, K/64, 32], e8 uint8 [M, K/64, 2]) in the rtl/vz_mx_lane.sv layout"""
    if K % 64:
        raise ValueError("K must be a multiple of 64 (one lane group = two MX blocks)")
    code, e8 = split_blob(blob, M, K)
    c = code.reshape(M, K // 64, 64)
    lane = (c[:, :, :32] | (c[:, :, 32:] << 4)).astype(np.uint8)
    return lane, e8.reshape(M, K // 64, 2).copy()


def lane_codes(lane):
    """lane bytes [M, G, 32] -> codes [M, G*64]"""
    M, G, _ = lane.shape
    c = np.empty((M, G, 64), np.uint8)
    c[:, :, :32], c[:, :, 32:] = lane & 15, lane >> 4
    return c.reshape(M, G * 64)


def lane_dequant(lane, e8):
    M, G, _ = lane.shape
    sc = np.repeat(e8.reshape(M, 2 * G).astype(np.int32) - 127, 32, axis=1)
    out = np.ldexp(E2M1[lane_codes(lane)], sc).astype(np.float32)
    out[np.repeat(e8.reshape(M, 2 * G) == 255, 32, axis=1)] = np.nan
    return out


def lane_dots(lane, xq):
    """exact integer lane outputs: (dot_lo, dot_hi) int64 [M, G] for int8 activations xq [K]"""
    M, G, _ = lane.shape
    v = (2 * E2M1[lane_codes(lane)]).astype(np.int64).reshape(M, G, 64)
    a = np.asarray(xq, np.int64).reshape(G, 64)
    return (v[:, :, :32] * a[None, :, :32]).sum(2), (v[:, :, 32:] * a[None, :, 32:]).sum(2)


def mx_int8_ref(lane, e8, x):
    """D2 option (a): MXFP4 weights x int8-quantised activations, exact epilogue in float64 -> [M]"""
    xq, sx, _ = H.quant_act(np.asarray(x, np.float32))
    lo, hi = lane_dots(lane, xq)
    s0 = np.ldexp(1.0, e8[:, :, 0].astype(np.int64) - 128)
    s1 = np.ldexp(1.0, e8[:, :, 1].astype(np.int64) - 128)
    return ((lo * s0 + hi * s1) * sx.astype(np.float64)[None, :]).sum(1)
