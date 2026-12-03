CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter
# -march=native enables AMX on CPUs that have it; the AMX path is still OFF unless VZ_AMX=1 at run time
LDLIBS  = -lm -lpthread

BIN = build/vz_bench build/vz_stream build/libvoidzero.so build/vz_compute_bench build/vz_ndp_device

all: $(BIN)

build:
	mkdir -p build

build/vz_bench: src/vz_bench.c src/vz_kernels.c src/vz_kernels.h | build
	$(CC) $(CFLAGS) -o $@ src/vz_bench.c src/vz_kernels.c $(LDLIBS)

build/vz_stream: src/vz_stream.c src/vz_kernels.c src/vz_kernels.h | build
	$(CC) $(CFLAGS) -o $@ src/vz_stream.c src/vz_kernels.c $(LDLIBS)

build/libvoidzero.so: src/vz_llm.c src/vz_qgemm.c src/vz_ndp.c src/vz_rt.c src/vz_fpga.c src/vz_ops2.c src/vz_kimi.c src/vz_ops2.h src/vz_llm.h src/vz_ndp.h src/vz_rt.h src/vz_fpga.h | build
	$(CC) $(CFLAGS) -fPIC -shared -o $@ src/vz_llm.c src/vz_qgemm.c src/vz_ndp.c src/vz_rt.c src/vz_fpga.c src/vz_ops2.c src/vz_kimi.c $(LDLIBS)

build/vz_ndp_device: src/vz_ndp_device.c src/vz_ndp.h build/libvoidzero.so | build
	$(CC) $(CFLAGS) -o $@ src/vz_ndp_device.c -Lbuild -lvoidzero -Wl,-rpath,'$$ORIGIN' $(LDLIBS)

build/vz_compute_bench: src/vz_compute_bench.c build/libvoidzero.so | build
	$(CC) $(CFLAGS) -o $@ src/vz_compute_bench.c -Lbuild -lvoidzero -Wl,-rpath,'$$ORIGIN' $(LDLIBS)

clean:
	rm -rf build

.PHONY: all clean

# phase 17: AddressSanitizer + UBSan build of the library for the security tests (scripts/asan_check.sh)
build/asan/libvoidzero.so: src/vz_llm.c src/vz_qgemm.c src/vz_ndp.c src/vz_rt.c src/vz_fpga.c src/vz_ops2.c src/vz_kimi.c src/vz_ops2.h src/vz_llm.h src/vz_ndp.h src/vz_rt.h src/vz_fpga.h
	mkdir -p build/asan
	$(CC) -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -fPIC -shared -o $@ src/vz_llm.c src/vz_qgemm.c src/vz_ndp.c src/vz_rt.c src/vz_fpga.c src/vz_ops2.c src/vz_kimi.c $(LDLIBS)

asan: build/asan/libvoidzero.so

# S8: ThreadSanitizer build (scripts/tsan_check.sh). Built WITHOUT -fopenmp: libgomp is not TSan-instrumented, so
# OpenMP regions would only give false reports; this build checks the explicit pthread concurrency (I/O and prefetch
# workers, FPGA device mutex, caller threads). OpenMP regions are covered by the ASan build and serial-equality tests.
build/tsan/libvoidzero.so: src/vz_llm.c src/vz_qgemm.c src/vz_ndp.c src/vz_rt.c src/vz_fpga.c src/vz_ops2.c src/vz_kimi.c src/vz_ops2.h src/vz_llm.h src/vz_ndp.h src/vz_rt.h src/vz_fpga.h
	mkdir -p build/tsan
	$(CC) -O1 -g -march=native -Wno-unknown-pragmas -fsanitize=thread -fno-omit-frame-pointer -fPIC -shared -o $@ src/vz_llm.c src/vz_qgemm.c src/vz_ndp.c src/vz_rt.c src/vz_fpga.c src/vz_ops2.c src/vz_kimi.c $(LDLIBS)

tsan: build/tsan/libvoidzero.so
