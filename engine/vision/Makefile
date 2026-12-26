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

# ROCm 10.2 can omit the default wavefront size from LLVM IR. Check
# every kernel in the actual linked code objects instead.
LLVM_BIN ?= $(ROCM)/lib/llvm/bin
build/vit.fatbin: build/libhy4_vit.so
	$(LLVM_BIN)/llvm-objcopy --dump-section .hip_fatbin=$@ $< /dev/null

build/gfx1201.co build/gfx906.co: build/%.co: build/vit.fatbin
	$(LLVM_BIN)/clang-offload-bundler --type=o --unbundle --input=$< --output=$@ \
	    --targets=hip-amdgcn-amd-amdhsa--$*$(if $(filter gfx906,$*),:sramecc+:xnack-)

check-ir: build/gfx1201.ll build/gfx906.ll build/gfx1201.co build/gfx906.co
	@for arch in gfx1201 gfx906; do \
	    $(LLVM_BIN)/llvm-readelf --notes build/$$arch.co | awk -v arch=$$arch \
	        '/\.wavefront_size:/ {n++; bad+=($$NF!=(arch=="gfx1201"?32:64))} \
	         /\.(vgpr_spill_count|sgpr_spill_count|private_segment_fixed_size):/ {fields++; bad+=($$NF!=0)} \
	         END {exit (!n || fields!=3*n || bad)}' || { echo "$$arch: check wave size, scratch and spills"; exit 1; }; \
	done
	grep -q 'call .*llvm.amdgcn.wmma.*\.bf16' build/gfx1201.ll
	grep -q 'call .*llvm.amdgcn.wmma.*\.f16' build/gfx1201.ll
	grep -q 'call .*llvm.amdgcn.fdot2' build/gfx906.ll
	! grep -q 'llvm.amdgcn.wmma' build/gfx906.ll

build/libhy4_vit.so: build/vit_hip.o
	hipcc $(ARCH) -shared $< -o $@

build/libvit_replay.so: test_replay.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) -shared $< -o $@
