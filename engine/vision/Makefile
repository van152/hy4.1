ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
export PATH := $(ROCM)/bin:$(PATH)
export LD_LIBRARY_PATH := $(ROCM)/lib:$(LD_LIBRARY_PATH)
export CCACHE_DIR ?= /mnt/z/aiproject/hy4-infra/cache/ccache
ARCH := --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack-
FLAGS := -O3 -std=c++17 -Wall -Wextra -fPIC
HEADERS := vit_hip.hpp vit_schedule.hpp

.PHONY: all replay check-ir
all: build/libhy4_vit.so
replay: build/libvit_replay.so

build:
	mkdir -p $@

build/vit_hip.o: vit_hip.hip vit_wmma.hpp $(HEADERS) ../core/hip_util.hpp | build
	hipcc $(FLAGS) $(ARCH) -c $< -o $@

# Compile only. No runtime initialization or GPU lease needed.
build/gfx1201.ll build/gfx906.ll: build/%.ll: vit_hip.hip vit_wmma.hpp $(HEADERS) ../core/hip_util.hpp | build
	hipcc $(FLAGS) --offload-arch=$*$(if $(filter gfx906,$*),:sramecc+:xnack-) --cuda-device-only -S -emit-llvm $< -o $@

check-ir: build/gfx1201.ll build/gfx906.ll
	grep -q '+wavefrontsize32' build/gfx1201.ll
	grep -q 'call .*llvm.amdgcn.wmma.*\.bf16' build/gfx1201.ll
	grep -q 'call .*llvm.amdgcn.wmma.*\.f16' build/gfx1201.ll
	grep -q '+wavefrontsize64' build/gfx906.ll
	grep -q 'call .*llvm.amdgcn.fdot2' build/gfx906.ll
	! grep -q 'llvm.amdgcn.wmma' build/gfx906.ll

build/libhy4_vit.so: build/vit_hip.o
	hipcc $(ARCH) -shared $< -o $@

build/libvit_replay.so: test_replay.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) -shared $< -o $@
