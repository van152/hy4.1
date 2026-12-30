ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
MODEL ?= /mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4
export PATH := $(ROCM)/bin:$(PATH)
export LD_LIBRARY_PATH := $(ROCM)/lib:$(LD_LIBRARY_PATH)
export CCACHE_DIR ?= /mnt/z/aiproject/hy4-infra/cache/ccache
ARCH := --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack-
CPU := -std=c++17 -O3 -mavx2 -mfma -fopenmp -Wall -Wextra -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include
GPU := -std=c++17 -O3 $(ARCH) -Wall -Wextra
objects := $(patsubst %.hip,build/%.o,$(wildcard *.hip)) $(patsubst %.cpp,build/%.o,$(wildcard *.cpp))

.PHONY: all manifest
all: build/bench manifest

manifest: | build
	python3 slices.py "$(MODEL)" > build/tensors.tsv

build:
	mkdir -p $@

# Match the standalone HYCB reference's weighted reduction. Explicit
# AVX2 FMA intrinsics inside each dot are unchanged.
build/cold_mixedbit.o: CPU += -ffp-contract=off
# Native GGUF cold panels on oak: hardware FP16 scales with FP32 dots.
build/moe_q_avx2.o: CPU += -mf16c -mtune=znver2

build/%.o: %.cpp $(wildcard *.hpp) ../kv.hpp | build
	$(CXX) $(CPU) -c $< -o $@

build/%.o: %.hip $(wildcard *.hpp) ../kv.hpp | build
	hipcc $(GPU) -c $< -o $@

build/bench: $(objects)
	hipcc $(ARCH) $^ -lgomp -o $@
