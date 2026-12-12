CC ?= clang
# Build for the host CPU so SDOT is used where available. Override when the
# compiler can't detect the CPU, e.g. ARCH=-march=armv8.2-a+dotprod.
ARCH ?= -mcpu=native
CFLAGS ?= -O3 -Wall -Wextra -std=c11 $(ARCH)
LDFLAGS += -lpthread -lm
KERNELS = src/kernels/q4_dot_scalar.c src/kernels/q4_dot_neon.c src/kernels/q4_matmul.c src/kernels/q4q8.c src/kernels/q8q8.c src/kernels/q6k.c src/kernels/qk.c src/kernels/q41.c src/kernels/q4x4.c src/kernels/qkx4.c src/kernels/rowmm.c src/pool.c src/gguf.c src/model.c src/tokenizer.c
HEADERS = src/kernels/q4_dot.h src/kernels/q4_matmul.h src/kernels/q4q8.h src/kernels/q8q8.h src/kernels/qxq8_common.h src/kernels/q6k.h src/kernels/qk.h src/kernels/q41.h src/kernels/q4x4.h src/kernels/qkx4.h src/kernels/lane_dot.h src/kernels/rowmm.h src/pool.h src/gguf.h src/model.h src/tokenizer.h src/unicode_tables.h
BINS = neoncoder bench_matmul bench_q4_matmul bench_model bench_spec test_matmul test_q4q8 test_gguf test_tokenizer test_server test_model gguf_inspect

all: $(BINS)

bench_matmul: $(KERNELS) $(HEADERS) bench/bench_matmul.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) bench/bench_matmul.c $(LDFLAGS)

bench_q4_matmul: $(KERNELS) $(HEADERS) bench/bench_q4_matmul.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) bench/bench_q4_matmul.c $(LDFLAGS)

test_matmul: $(KERNELS) $(HEADERS) tests/test_matmul.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) tests/test_matmul.c $(LDFLAGS)

test_q4q8: $(KERNELS) $(HEADERS) tests/test_q4q8.c tests/kquant_golden.h
	$(CC) $(CFLAGS) -o $@ $(KERNELS) tests/test_q4q8.c $(LDFLAGS)

test_gguf: $(KERNELS) $(HEADERS) tests/test_gguf.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) tests/test_gguf.c $(LDFLAGS)

bench_model: $(KERNELS) $(HEADERS) bench/bench_model.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) bench/bench_model.c $(LDFLAGS)

bench_spec: $(KERNELS) $(HEADERS) src/chat.c src/chat.h src/json.c src/json.h src/spec.c src/spec.h bench/bench_spec.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) src/chat.c src/json.c src/spec.c bench/bench_spec.c $(LDFLAGS)

test_tokenizer: $(KERNELS) $(HEADERS) tests/test_tokenizer.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) tests/test_tokenizer.c $(LDFLAGS)

APP = src/sample.c src/json.c src/http.c src/server.c src/chat.c src/spec.c
APP_H = src/sample.h src/json.h src/http.h src/server.h src/chat.h src/spec.h

neoncoder: $(KERNELS) $(HEADERS) $(APP) $(APP_H) src/main.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) $(APP) src/main.c $(LDFLAGS)

test_model: $(KERNELS) $(HEADERS) tests/test_model.c src/spec.c src/spec.h
	$(CC) $(CFLAGS) -o $@ $(KERNELS) src/spec.c tests/test_model.c $(LDFLAGS)

test_server: src/json.c src/http.c src/chat.c src/gguf.c src/tokenizer.c src/sample.c src/json.h src/http.h src/chat.h src/gguf.h src/tokenizer.h src/sample.h tests/test_server.c
	$(CC) $(CFLAGS) -o $@ src/json.c src/http.c src/chat.c src/gguf.c src/tokenizer.c src/sample.c tests/test_server.c $(LDFLAGS)

gguf_inspect: $(KERNELS) $(HEADERS) src/chat.c src/chat.h src/json.c src/json.h tools/gguf_inspect.c
	$(CC) $(CFLAGS) -o $@ $(KERNELS) src/chat.c src/json.c tools/gguf_inspect.c $(LDFLAGS)

test: test_matmul test_q4q8 test_gguf test_tokenizer test_server test_model
	./test_matmul
	./test_q4q8
	./test_gguf
	./test_tokenizer
	./test_server
	./test_model

run: bench_matmul bench_q4_matmul
	./bench_matmul
	./bench_q4_matmul

clean:
	rm -f $(BINS)

.PHONY: all test run clean
