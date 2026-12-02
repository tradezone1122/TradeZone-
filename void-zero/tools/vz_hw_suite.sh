#!/usr/bin/env bash
# VOID ZERO — real-storage hardware suite (phase 8 part C). NOT run in the cloud sandbox: it needs a real device.
#
# usage: sudo tools/vz_hw_suite.sh <mount_point_of_device> <label> <kind: nvme|sata-ssd|usb-ssd|hdd> [budget_mb...]
#   e.g. sudo tools/vz_hw_suite.sh /mnt/usb "Samsung T7 USB 3.2" usb-ssd 768 1024 2048
#
# Steps (all results JSON under results/phase8/hardware/<label>/):
#   1. raw device benchmark (tools/vz_storage_bench.py) on a test file ON THAT DEVICE
#   2. copies the OLMoE Q4 VZM model onto the device (the model must be read from the device under test)
#   3. for every budget: phase-7 policy, phase-7B planner, phase-8 adaptive controller, under a real cgroup limit
# Requirements: Linux with cgroup v1 memory controller writable (root), Python 3 + numpy, `make` done,
# the VZM model and calibration files of this repository. cgroup v2-only systems: the cgroup helpers in
# tools/vz_budget.py must be adapted (memory.max instead of memory.limit_in_bytes) — not done yet.
set -euo pipefail
DEV=$1; LABEL=$2; KIND=$3; shift 3
BUDGETS=${*:-"768 1024 2048"}
HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE"
SAFE=$(echo "$LABEL" | tr -c 'A-Za-z0-9_-' '_')
OUT=results/phase8/hardware/$SAFE; mkdir -p "$OUT"
MODEL_SRC=${VZ_MODEL:-/home/user/models/vzm/olmoe-1b-7b-q4.vzm}
CAL=results/phase8/step3/calibration_mixed.json
CAL7=results/phase7b/calibration_olmoe_q4.json   # has the reference logits used by vz_budget.py
python3 tools/vz_storage_bench.py --path "$DEV/vz_bench.dat" --size-gb 8 --label "$LABEL" --kind "$KIND" \
        --thermal-seconds 120 --out "$OUT/storage.json"
cp "$MODEL_SRC" "$DEV/olmoe-q4.vzm"; sync
echo 3 > /proc/sys/vm/drop_caches || true
D=/home/user/models/data
SEG="$D/olmoe_en_wiki_eval.npy $D/olmoe_code_eval.npy $D/olmoe_ar_wiki_eval.npy $D/olmoe_chat_eval.npy"
[ -f "$OUT/reference.json" ] || python3 tools/vz_adaptive_bench.py --make-reference --vzm "$DEV/olmoe-q4.vzm" --segments $SEG --out "$OUT/reference.json"
for b in $BUDGETS; do
  python3 tools/vz_budget.py --vzm "$DEV/olmoe-q4.vzm" --calib $CAL7 --budget-mb $b --policy baseline --out "$OUT/phase7_policy_${b}MB.json"
  python3 tools/vz_budget.py --vzm "$DEV/olmoe-q4.vzm" --calib $CAL7 --budget-mb $b --policy planner  --out "$OUT/phase7b_planner_${b}MB.json"
  python3 tools/vz_adaptive_bench.py --vzm "$DEV/olmoe-q4.vzm" --calib $CAL --budget-mb $b --policy adaptive \
          --segments $SEG --reference "$OUT/reference.json" --out "$OUT/phase8_adaptive_${b}MB.json"
done
rm -f "$DEV/olmoe-q4.vzm"
echo "results in $OUT"
