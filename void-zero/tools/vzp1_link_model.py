#!/usr/bin/env python3
"""VZP-1 memory-link reference model (protocol: hardware/void_zero_processor/VZP1_LINK_PROTOCOL.md).

Written independently of the RTL from the protocol document. Used two ways:
  * encode / decode helpers (crc8, request / response builders) for firmware, FPGA software and tests;
  * check_trace(): reads the pin-level byte trace a testbench writes ("T xx" chip->FPGA, "R xx" FPGA->chip, "X" link
    reset) and checks every packet: framing, CRC, sequence numbers (restart at 0 after each link reset), response
    type / status against the model's own range check, and read data against a memory model that applies every
    complete write. Injected faults show up as counted anomalies (bad response CRC, wrong sequence, missing
    response), never as silently accepted data.
"""
import argparse
import json
import sys

CMD_READ, CMD_WRITE = 0x1, 0x2
RSP_RDATA, RSP_WACK, RSP_ERR = 0x8, 0x9, 0xE
ST_OK, ST_CRC, ST_RANGE, ST_CMD = 0, 1, 2, 3


def crc8(data, c=0):
    """CRC-8, polynomial x^8 + x^2 + x + 1 (0x07), initial value 0, no reflection, no final XOR."""
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


def request(cmd, seq, addr, words):
    """words: list of 32-bit words for a write, or an int word count for a read."""
    n = len(words) if cmd == CMD_WRITE else int(words)
    assert 1 <= n <= 65536 and addr % 4 == 0
    b = [(cmd << 4) | (seq & 15), (n - 1) & 0xFF, (n - 1) >> 8] + list((addr & 0xFFFFFFFF).to_bytes(4, "little"))
    if cmd == CMD_WRITE:
        for w in words:
            b += list((w & 0xFFFFFFFF).to_bytes(4, "little"))
    return bytes(b + [crc8(b)])


def response(typ, seq, status=0, words=()):
    b = [(typ << 4) | (seq & 15), status]
    for w in words:
        b += list((w & 0xFFFFFFFF).to_bytes(4, "little"))
    return bytes(b + [crc8(b)])


def pattern(wa):
    """Initial content of the testbench memory (rtl/tb/tb_vzp1_link.sv pat())."""
    return ((wa * 0x9E3779B1) ^ 0x5A5A0000 ^ (wa >> 3)) & 0xFFFFFFFF


def parse_trace(path):
    """-> list of epochs, each (tx_bytes, rx_bytes); a new epoch starts after every run of X lines."""
    epochs, tx, rx, in_rst = [], [], [], False
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "X":
                if not in_rst:
                    epochs.append((tx, rx))
                    tx, rx = [], []
                in_rst = True
                continue
            in_rst = False
            (tx if p[0] == "T" else rx).append(int(p[1], 16))
    epochs.append((tx, rx))
    return epochs


def check_trace(path, maw):
    nwords = 1 << maw
    mem = {}
    unknown = set()
    st = dict(epochs=0, requests=0, reads=0, writes=0, words_read=0, words_written=0, responses=0,
              resp_ok=0, resp_err_range=0, resp_err_other=0, bad_req_crc=0, bad_resp_crc=0, seq_mismatch=0,
              type_mismatch=0, status_mismatch=0, data_mismatch=0, words_unchecked=0, missing_responses=0,
              truncated_responses=0, truncated_requests=0, extra_rx_bytes=0, problems=[])

    def rd(wa):
        return mem.get(wa, pattern(wa))

    for tx, rx in parse_trace(path):
        st["epochs"] += 1
        reqs, i, seq = [], 0, 0
        while i < len(tx):
            if len(tx) - i < 8:
                st["truncated_requests"] += 1
                break
            cmd, sq = tx[i] >> 4, tx[i] & 15
            n = (tx[i + 1] | tx[i + 2] << 8) + 1
            addr = int.from_bytes(bytes(tx[i + 3:i + 7]), "little")
            ln = 7 + (4 * n if cmd == CMD_WRITE else 0) + 1
            if len(tx) - i < ln:
                st["truncated_requests"] += 1
                if cmd == CMD_WRITE:                     # partly applied by the endpoint: memory unknown there
                    unknown.update(range(addr // 4, addr // 4 + n))
                break
            pk = tx[i:i + ln]
            i += ln
            if crc8(pk[:-1]) != pk[-1]:
                st["bad_req_crc"] += 1
                st["problems"].append(f"request CRC at byte {i - ln}")
            if sq != seq:
                st["problems"].append(f"request seq {sq} != {seq}")
            seq = (seq + 1) & 15
            st["requests"] += 1
            if cmd not in (CMD_READ, CMD_WRITE):
                want = ST_CMD
            elif addr % 4 or addr // 4 + n > nwords:
                want = ST_RANGE
            else:
                want = ST_OK
            if cmd == CMD_WRITE and want == ST_OK:
                for k in range(n):
                    mem[addr // 4 + k] = int.from_bytes(bytes(pk[7 + 4 * k:11 + 4 * k]), "little")
                    unknown.discard(addr // 4 + k)
                st["writes"] += 1
                st["words_written"] += n
            # expected read data, snapshot now: the endpoint serves requests one at a time, in order
            exp = [None if (addr // 4 + k) in unknown else rd(addr // 4 + k) for k in range(n)] \
                if (cmd == CMD_READ and want == ST_OK) else None
            reqs.append(dict(cmd=cmd, seq=sq, n=n, addr=addr, want=want, exp=exp))
        j = 0
        for q in reqs:
            if len(rx) - j < 3:
                if len(rx) - j == 0:
                    st["missing_responses"] += 1
                else:                                    # cut by a link reset: still check what arrived
                    st["truncated_responses"] += 1
                    if rx[j] & 15 != q["seq"]:
                        st["seq_mismatch"] += 1
                j = len(rx)
                continue
            typ, sq, status = rx[j] >> 4, rx[j] & 15, rx[j + 1]
            data_n = q["n"] if (typ == RSP_RDATA and q["cmd"] == CMD_READ) else 0
            ln = 2 + 4 * data_n + 1
            if len(rx) - j < ln:
                st["truncated_responses"] += 1
                if sq != q["seq"]:
                    st["seq_mismatch"] += 1
                j = len(rx)
                continue
            pk = rx[j:j + ln]
            j += ln
            st["responses"] += 1
            if crc8(pk[:-1]) != pk[-1]:
                st["bad_resp_crc"] += 1
            if sq != q["seq"]:
                st["seq_mismatch"] += 1
            want_typ = RSP_ERR if q["want"] != ST_OK else (RSP_RDATA if q["cmd"] == CMD_READ else RSP_WACK)
            if typ != want_typ:
                st["type_mismatch"] += 1
            if (status if typ == RSP_ERR else ST_OK) != q["want"]:
                st["status_mismatch"] += 1
            key = "resp_ok" if q["want"] == ST_OK else ("resp_err_range" if q["want"] == ST_RANGE else "resp_err_other")
            st[key] += 1
            if data_n:
                st["reads"] += 1
                for k in range(data_n):
                    w = int.from_bytes(bytes(pk[2 + 4 * k:6 + 4 * k]), "little")
                    e = q["exp"][k]
                    if e is None:
                        st["words_unchecked"] += 1
                    elif w != e:
                        st["data_mismatch"] += 1
                        if len(st["problems"]) < 20:
                            st["problems"].append(f"read {q['addr']:#x}+{k}: {w:#010x} != {e:#010x}")
                    st["words_read"] += 1
        st["extra_rx_bytes"] += len(rx) - j
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace")
    ap.add_argument("--maw", type=int, default=14)
    a = ap.parse_args()
    st = check_trace(a.trace, a.maw)
    print(json.dumps(st, indent=1))
    return 0 if not st["problems"] and st["data_mismatch"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
