#!/bin/sh
# S8: coverage-guided fuzzing (libFuzzer + ASan + UBSan) of the VZM and VZX loaders.
#   scripts/fuzz_check.sh [runs_per_target]   (default 1000000)
# Needs clang with compiler-rt (Ubuntu: libclang-rt-18-dev). Seeds: a valid tiny synthetic Qwen2 VZM and its
# compiled VZX program (tools/vz_fuzz.py), plus the saved crash cases of phase 17. Output: results/s8/.
set -e
cd "$(dirname "$0")/.."
RUNS=${1:-1000000}
W=build/fuzz; mkdir -p $W results/s8
SRC="src/vz_llm.c src/vz_qgemm.c src/vz_ndp.c src/vz_rt.c src/vz_fpga.c src/vz_ops2.c src/vz_kimi.c"
FL="-O1 -g -march=native -Wno-unknown-pragmas -Wno-invalid-feature-combination -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined -lm -lpthread"
clang $FL -o $W/fuzz_vzm fuzz/vz_fuzz_loader.c $SRC
clang $FL -DFUZZ_VZX -o $W/fuzz_vzx fuzz/vz_fuzz_loader.c $SRC
python3 - "$W" <<'PY'
import os, sys, shutil, glob
sys.path.insert(0, "tools")
import vz_fuzz
from voidc.voidc import compile_source
w = sys.argv[1]
vzm = vz_fuzz.tiny_model(w)
for t in ("vzm", "vzx"):
    os.makedirs(f"{w}/seed_{t}", exist_ok=True)
shutil.copy(vzm, f"{w}/model.vzm")
shutil.copy(vzm, f"{w}/seed_vzm/tiny.vzm")
compile_source(open("lang/qwen2.void").read(), f"{w}/seed_vzx/tiny.vzx", model_override=vzm)
for f in glob.glob("results/phase17/fuzz_cases/*"):
    kind = "vzx" if "vzx" in os.path.basename(f) else "vzm"
    shutil.copy(f, f"{w}/seed_{kind}/")
PY
for t in vzm vzx; do
    mkdir -p $W/corpus_$t $W/crash_$t
    echo "== fuzz $t: $RUNS runs"
    VZ_FUZZ_MODEL=$W/model.vzm $W/fuzz_$t -runs=$RUNS -timeout=10 -rss_limit_mb=4096 -max_len=1048576 \
        -close_fd_mask=3 -print_final_stats=1 -artifact_prefix=$W/crash_$t/ $W/corpus_$t $W/seed_$t \
        > results/s8/fuzz_$t.log 2>&1 && echo "   exit 0" || echo "   EXIT $? (see results/s8/fuzz_$t.log)"
    grep -E "^stat::|Done|ERROR" results/s8/fuzz_$t.log | tail -12
    ls $W/crash_$t | wc -l | sed 's/^/   artifacts: /'
done
