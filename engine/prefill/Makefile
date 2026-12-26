ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
export PATH := $(ROCM)/bin:$(PATH)
export LD_LIBRARY_PATH := $(ROCM)/lib:$(LD_LIBRARY_PATH)
export CCACHE_DIR ?= /mnt/z/aiproject/hy4-infra/cache/ccache
ARCH := --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack-
FLAGS := -O3 -std=c++17 -Wall -Wextra -mavx2 -mfma -fopenmp
CPU := $(FLAGS) -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include -MMD -MP
KERNELS := $(addprefix ../kernels/build/,fp8.o ihc.o indexer.o mla.o moe.o moe_avx2.o cold_mixedbit.o)
OBJECTS := build/main.o

.PHONY: all deps check
all: build/prefill

deps:
	$(MAKE) -C ../target build/libtarget.a deps

# A0 on oak: link the gfx1201 prefill objects before the generic archive.
# Decode, the worker protocol and CLI come from the normal target build.
.PHONY: turbo
TURBO_BIN ?= target
turbo: build/engine.o build/dispatch.o build/turbo.o
	$(MAKE) -C ../target build/main.o build/libtarget.a build/profiles.bin deps
	hipcc $(ARCH) ../target/build/main.o $^ ../target/build/libtarget.a $(KERNELS) \
	    ../runtime/build/libhy4_runtime.a ../core/build/libhy4_tier.a \
	    -lgomp -l:libjansson.so.4 -pthread -o ../target/build/$(TURBO_BIN)

build/engine.o build/dispatch.o: CPU += -DHY4_TURBO_HIP

build/turbo.o: turbo.hip turbo.hpp ../kernels/device.hpp ../kernels/gpu.hpp ../kernels/moe.hpp ../kv.hpp | build
	hipcc -std=c++17 -O3 $(ARCH) -Wall -Wextra -c $< -o $@

build:
	mkdir -p $@

build/%.o: %.cpp | build
	$(CXX) $(CPU) -c $< -o $@

build/profiles.bin: ../../tracks/hotset/profiles.bin | build
	cp $< $@

build/prefill: $(OBJECTS) build/profiles.bin deps
	hipcc $(ARCH) $(OBJECTS) ../target/build/libtarget.a $(KERNELS) ../runtime/build/libhy4_runtime.a ../core/build/libhy4_tier.a \
	    -lgomp -l:libjansson.so.4 -pthread -o $@

check: build/check
	OMP_NUM_THREADS=4 build/check

build/check: check.cpp plan.hpp history.hpp ../kernels/moe_avx2.cpp ../kernels/moe.hpp ../geometry.hpp | build
	$(CXX) $(FLAGS) check.cpp ../kernels/moe_avx2.cpp -o $@

-include $(wildcard build/*.d)
