#!/bin/sh
# Run the synthetic-fixture tests and the saved fuzz cases against an AddressSanitizer/UBSan build of the library.
# Any out-of-bounds access, use-after-free, double free or undefined behaviour aborts with a report.
set -e
cd "$(dirname "$0")/.."
make asan
ASAN_LIB=$(gcc -print-file-name=libasan.so)
UBSAN_LIB=$(gcc -print-file-name=libubsan.so)
export VZ_LIB_PATH="$PWD/build/asan/libvoidzero.so"
export LD_PRELOAD="$ASAN_LIB $UBSAN_LIB"
export ASAN_OPTIONS=detect_leaks=0:abort_on_error=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
export OMP_NUM_THREADS=2
for t in tests/test_void_tiny.py tests/test_security.py tests/test_serve.py tests/test_fpga_backend.py tests/test_mxfp4.py tests/test_threads_tiny.py; do
    echo "== $t (ASan/UBSan)"
    python3 "$t"
done
