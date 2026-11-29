CC ?= clang
CFLAGS ?= -O3 -Wall -Wextra -std=c11
SRC = src/kernels/q4_dot_scalar.c src/kernels/q4_dot_neon.c bench/bench_matmul.c

bench_matmul: $(SRC) src/kernels/q4_dot.h
	$(CC) $(CFLAGS) -o $@ $(SRC)

run: bench_matmul
	./bench_matmul

clean:
	rm -f bench_matmul

.PHONY: run clean
