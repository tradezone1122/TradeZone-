#!/bin/sh
# S8: ThreadSanitizer run of the library's explicit thread concurrency (Makefile target `tsan`, built without OpenMP:
# libgomp is not TSan-instrumented). Covered: stream-mode I/O worker threads, expert prefetch workers, the FPGA device
# mutex under concurrent caller threads, KV sessions / batching. Any data race report fails the run (exitcode 66).
set -e
cd "$(dirname "$0")/.."
make tsan
mkdir -p results/s8
export VZ_LIB_PATH="$PWD/build/tsan/libvoidzero.so"
export LD_PRELOAD="$(gcc -print-file-name=libtsan.so)"
export TSAN_OPTIONS="halt_on_error=1 exitcode=66 report_signal_unsafe=0"
for t in ${*:-tests/test_void_tiny.py tests/test_threads_tiny.py tests/test_mxfp4.py tests/test_fpga_backend.py tests/test_serve.py}; do
    echo "== $t (TSan)"
    log=results/s8/tsan_$(basename $t .py).log
    if python3 "$t" > $log 2>&1; then rc=0; else rc=$?; fi
    grep -E "^Ran|^OK|FAILED|WARNING: ThreadSanitizer" $log || true
    echo "   exit $rc, races reported: $(grep -c 'WARNING: ThreadSanitizer' $log || true)"
    [ $rc -eq 0 ] || fail=1
done
exit ${fail:-0}
