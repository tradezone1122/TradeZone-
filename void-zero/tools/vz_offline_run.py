#!/usr/bin/env python3
"""Run a command with NO network: inside a fresh network namespace (`unshare -n`, needs root) whose only interface
is loopback, brought up here. Used for acceptance test N: everything must work without external APIs or cloud.

    unshare -n python3 tools/vz_offline_run.py <command ...>
"""
import fcntl
import os
import socket
import struct
import sys


def loopback_up():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ifr = struct.pack("16sH14s", b"lo", 0, b"")
    flags = struct.unpack("16sH14s", fcntl.ioctl(s, 0x8913, ifr))[1]            # SIOCGIFFLAGS
    fcntl.ioctl(s, 0x8914, struct.pack("16sH14s", b"lo", flags | 1, b""))        # SIOCSIFFLAGS: IFF_UP
    s.close()


def check_isolated():
    try:
        socket.create_connection(("192.0.2.1", 443), timeout=2).close()
    except OSError as e:
        return str(e)
    raise SystemExit("network is reachable: not an isolated namespace (run under `unshare -n`)")


if __name__ == "__main__":
    loopback_up()
    print(f"[offline] outbound: {check_isolated()}; loopback up", flush=True)
    os.environ["VZ_TEST_NETNS"] = "1"
    os.execvp(sys.argv[1], sys.argv[1:])
