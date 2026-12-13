CC = gcc
CFLAGS = -O3 -std=gnu11 -Wall -Wextra -fopenmp -fno-math-errno
ARCH ?= -march=native -mprefer-vector-width=512
LDLIBS = -lm
COMMON = src/kernel.c src/dot.S src/kernel.h
.PHONY: all check clean sanitize
all: build/llm
build:
	mkdir -p build
build/llm: src/llm.c $(COMMON) | build
	$(CC) $(CFLAGS) $(ARCH) -Isrc $(filter-out %.h,$^) $(LDLIBS) -o $@
build/check: tests/check.c $(COMMON) | build
	$(CC) $(CFLAGS) $(ARCH) -Isrc $(filter-out %.h,$^) $(LDLIBS) -o $@
check: build/check
	./build/check
sanitize:
	$(MAKE) clean
	$(MAKE) CFLAGS='-O1 -g -Wall -Wextra -fopenmp -fsanitize=address,undefined -no-pie' check all
clean:
	$(RM) build/llm build/check build/bench build/check-bf build/qwen build/draft.o build/llama-reference build/check-compat build/draft-san.o build/qwen-san build/check-bf-san build/check-bf-generic

build/bench: tests/bench.c $(COMMON) | build
	$(CC) $(CFLAGS) $(ARCH) -Isrc $(filter-out %.h,$^) $(LDLIBS) -o $@
.PHONY: micro
micro: build/bench
	./build/bench
.PHONY: integration
integration: all
	python3 tests/integration.py

# The BF16 runner targets Zen 4 / Cooper Lake or newer with AVX-512 BF16.
QWFLAGS = -std=c++20 -O3 -Wall -Wextra -Wno-maybe-uninitialized -Wno-uninitialized -fopenmp -fno-math-errno -march=native -mprefer-vector-width=512 -Isrc/qwen
build/draft.o: src/kernel.c src/kernel.h | build
	$(CC) $(CFLAGS) $(ARCH) -c $< -o $@
BF = src/qwen/bf16.S src/qwen/weights.hpp src/qwen/draft.hpp src/dot.S build/draft.o
build/check-bf: tests/bf16.cpp $(BF) | build
	$(CXX) $(QWFLAGS) $(filter-out %.hpp,$^) -o $@
build/qwen: src/qwen/main.cpp src/qwen/engine.hpp src/qwen/compat.hpp $(BF) | build
	$(CXX) $(QWFLAGS) $(filter-out %.hpp,$^) -o $@
.PHONY: qwen check-bf
qwen: build/qwen
check-bf: build/check-bf
	build/check-bf

LLAMA ?= .deps/llama.cpp-v1.1.1
build/llama-reference: src/qwen/main.cpp src/qwen/llama_reference.hpp src/qwen/weights.hpp src/qwen/draft.hpp | build
	$(CXX) $(QWFLAGS) -DWITH_LLAMA -Wno-deprecated-declarations -I$(LLAMA)/include -I$(LLAMA)/ggml/include $< -L$(LLAMA)/build/bin -Wl,-rpath,$(abspath $(LLAMA)/build/bin) -lllama -o $@

build/check-compat: tests/bf16.cpp $(BF) | build
	$(CXX) $(QWFLAGS) -DCOMPARE_GGML $(filter-out %.hpp,$^) -L$(LLAMA)/build/bin -Wl,-rpath,$(abspath $(LLAMA)/build/bin) -lggml-cpu -o $@

.PHONY: integration-bf check-bf-generic sanitize-bf
integration-bf: build/qwen
	python3 tests/qwen_integration.py

build/check-bf-generic: tests/bf16.cpp $(BF) | build
	$(CXX) $(QWFLAGS) -mno-avx512vbmi $(filter-out %.hpp,$^) -o $@
check-bf-generic: build/check-bf-generic
	build/check-bf-generic

SAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie
build/draft-san.o: src/kernel.c src/kernel.h | build
	$(CC) $(CFLAGS) $(ARCH) $(SAN) -c $< -o $@
build/check-bf-san: tests/bf16.cpp $(subst draft.o,draft-san.o,$(BF)) | build
	$(CXX) $(QWFLAGS) $(SAN) $(filter-out %.hpp,$^) -o $@
build/qwen-san: src/qwen/main.cpp src/qwen/engine.hpp src/qwen/compat.hpp $(subst draft.o,draft-san.o,$(BF)) | build
	$(CXX) $(QWFLAGS) $(SAN) $(filter-out %.hpp,$^) -o $@
sanitize-bf: build/check-bf-san build/qwen-san
	build/check-bf-san
	BF16_PROGRAM=build/qwen-san python3 tests/qwen_integration.py
