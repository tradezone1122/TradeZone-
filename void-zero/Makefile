CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter
LDLIBS  = -lm -lpthread

BIN = build/vz_bench build/vz_stream build/libvoidzero.so

all: $(BIN)

build:
	mkdir -p build

build/vz_bench: src/vz_bench.c src/vz_kernels.c src/vz_kernels.h | build
	$(CC) $(CFLAGS) -o $@ src/vz_bench.c src/vz_kernels.c $(LDLIBS)

build/vz_stream: src/vz_stream.c src/vz_kernels.c src/vz_kernels.h | build
	$(CC) $(CFLAGS) -o $@ src/vz_stream.c src/vz_kernels.c $(LDLIBS)

build/libvoidzero.so: src/vz_llm.c src/vz_qgemm.c src/vz_llm.h | build
	$(CC) $(CFLAGS) -fPIC -shared -o $@ src/vz_llm.c src/vz_qgemm.c $(LDLIBS)

clean:
	rm -rf build

.PHONY: all clean
