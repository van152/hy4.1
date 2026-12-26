ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
PYTHON ?= python3
K := ../../engine/kernels
export PATH := $(ROCM)/bin:$(PATH)
export LD_LIBRARY_PATH := $(ROCM)/lib:$(LD_LIBRARY_PATH)
export CCACHE_DIR ?= /mnt/z/aiproject/hy4-infra/cache/ccache
FLAGS := -std=c++17 -O3 -Wall -Wextra
ARCH := --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack-
OBJS := $(K)/build/moe_avx2.o $(K)/build/moe.o $(K)/build/fp8.o

.PHONY: all kernels metrics panel-cpu
all: build/simulate build/replay

# Optional paired CPU replay. Supply the pre-change moe_avx2.cpp explicitly;
# do not require a Git checkout or link the HIP bench into the CPU reference.
panel-cpu: | build
	test -s "$(BASE_CPP)"
	$(MAKE) -C ../../engine/target build/safe
	$(MAKE) -C ../../engine/core build/safetensors.o
	$(MAKE) -C $(K) build/moe_avx2.o
	$(CXX) $(FLAGS) -mavx2 -mfma -fopenmp -I$(K) -Dcpu_moe=baseline_moe \
	    -Dcpu_grouped=baseline_grouped -c "$(BASE_CPP)" -o build/baseline.o
	$(CXX) $(FLAGS) -mavx2 -mfma -fopenmp -I$(K) -I../../engine/core panel_cpu.cpp \
	    build/baseline.o $(K)/build/moe_avx2.o ../../engine/core/build/safetensors.o \
	    -l:libjansson.so.4 -o build/panel_cpu

# NumPy only. A fresh local capture takes precedence over the shipped trace.
metrics: build/simulate
	$(PYTHON) analyze.py $(if $(VERIFY),--verification $(VERIFY))
	build/simulate > build/sim.tsv
	$(PYTHON) report.py $(LOGS)

build:
	mkdir -p $@

build/simulate: simulate.cpp trace.hpp policy.hpp | build
	$(CXX) $(FLAGS) $< -o $@

kernels:
	$(MAKE) -C $(K) build/moe_avx2.o build/moe.o build/fp8.o

build/replay.o: replay.cpp trace.hpp policy.hpp $(wildcard $(K)/*.hpp) | build
	$(CXX) $(FLAGS) -I$(K) -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include -c $< -o $@

build/replay: build/replay.o kernels
	hipcc $(ARCH) $< $(OBJS) -lgomp -o $@
