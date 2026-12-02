#!/bin/sh
# Build the native library and tools from a clean tree.
set -e
cd "$(dirname "$0")/.."
make clean >/dev/null
make -j"$(nproc)"
ls -la build/libvoidzero.so build/vz_ndp_device
