#!/bin/sh
# Report what this machine provides for VOID ZERO (nothing is installed or changed).
echo "== VOID ZERO environment check"
ok() { printf '  %-28s %s\n' "$1" "$2"; }
for t in gcc make python3 iverilog vvp verilator yosys nvidia-smi; do
    if command -v "$t" >/dev/null 2>&1; then ok "$t" "found ($(command -v $t))"; else ok "$t" "MISSING"; fi
done
python3 - <<'PY'
import importlib
for m in ("numpy", "safetensors", "torch", "llama_cpp"):
    try:
        v = importlib.import_module(m).__version__
        print(f"  {'python: ' + m:28s} {v}")
    except Exception:
        print(f"  {'python: ' + m:28s} MISSING (optional except numpy)")
PY
flags=$(grep -o -w -E 'avx512f|avx512_vnni|avx512vnni|amx_int8|amx_tile' /proc/cpuinfo 2>/dev/null | sort -u | tr '\n' ' ')
ok "CPU features" "${flags:-none of avx512f/vnni/amx}"
ok "CPU threads" "$(nproc)"
ok "RAM" "$(awk '/MemTotal/ {printf "%.1f GB", $2/1048576}' /proc/meminfo)"
ok "GPU" "$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L | head -1 || echo 'none (NVIDIA comparison BLOCKED)')"
ok "FPGA tools" "$(command -v vivado >/dev/null 2>&1 && echo vivado || echo 'none (FPGA implementation BLOCKED)')"
