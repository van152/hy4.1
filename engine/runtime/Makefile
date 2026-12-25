ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
CPPFLAGS += -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -pthread -MMD -MP
LDLIBS += -L$(ROCM)/lib -lamdhip64 -l:libjansson.so.4 -pthread
objects = build/cache.o build/prefix_tree.o build/weights.o build/engram.o build/residual.o build/dfly.o

.PHONY: all core
all: build/libhy4_runtime.a build/measure
core:
	$(MAKE) -C ../core build/libhy4_tier.a

build/measure: build/measure.o build/libhy4_runtime.a core
	$(CXX) $(LDFLAGS) $(filter %.o %.a,$^) ../core/build/libhy4_tier.a $(LDLIBS) -o $@

build/bench_hybrid: build/bench_hybrid.o
	$(CXX) $(LDFLAGS) $< -o $@

build/libhy4_runtime.a: $(objects)
	$(AR) rcs $@ $^

build/%.o: %.cpp
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/%.o: %.hip
	@mkdir -p build
	$(ROCM)/bin/hipcc --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack- $(CXXFLAGS) -c $< -o $@

-include $(objects:.o=.d) build/measure.d build/bench_hybrid.d
