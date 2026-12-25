ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
CXX ?= g++
CPPFLAGS += -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -pthread -MMD -MP
LDLIBS += -L$(ROCM)/lib -lamdhip64 -l:libjansson.so.4 -pthread
objects = build/safetensors.o build/engram.o build/tier_loader.o

.PHONY: all cpu-check check-engram check-engram-real
all: build/libhy4_tier.a build/measure

# CPU-only. No HIP context or weight arena when building the sidecar.
build/pack_mixedbit: pack_mixedbit.cc mixedbit_cache.hpp cpu_affinity.hpp build/safetensors.o \
                     tier_loader.hpp ../kernels/moe.hpp ../geometry.hpp \
                     ../kernels/cold_mixedbit.cpp ../kernels/cold_mixedbit.pack.cc ../kernels/cold_mixedbit.hpp
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -mavx2 -mfma -ffp-contract=off -Wno-unknown-pragmas \
	    $(filter %.cc %.cpp %.o,$^) -l:libjansson.so.4 -o $@

.PHONY: check-mixedbit
check-mixedbit: build/test-mixedbit
	$(MAKE) -C ../target build/safe
	HY4_COLD_FORMAT=mixedbit HY4_COLD_CACHE=cache ../target/build/safe ./$<

build/test-mixedbit: tier_loader.test.cc loader_mock.hpp expert_morph.hpp tier_loader.cpp tier_loader.hpp mixedbit_cache.hpp \
                     expert_plan.hpp cpu_affinity.hpp ../geometry.hpp ../kv.hpp ../runtime/cache.hpp \
                     ../target/layout.hpp ../target/cold.hpp \
                     ../prefill/plan.hpp ../kernels/cold_mixedbit.hpp ../kernels/moe.hpp \
                     ../kernels/cold_mixedbit.cpp ../kernels/cold_mixedbit.pack.cc ../kernels/moe_avx2.cpp
	@mkdir -p build
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -DHY4_TEST_MIXEDBIT -mavx2 -mfma -ffp-contract=off \
	    -fopenmp $< $(filter ../kernels/%.cpp ../kernels/%.cc,$^) -o $@

check-engram: build/test-engram
	./$<

build/test-engram: engram.test.cc engram.cpp tier_loader.hpp ../runtime/engram.cpp ../runtime/engram_io.hpp ../runtime/cache.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< ../runtime/engram.cpp -o $@

# CPU-only Linux AIO parity against the original checkpoint's direct pread.
check-engram-real: build/test-engram-real
	./$< "$(MODEL)"

build/test-engram-real: engram.test.cc build/engram.o build/safetensors.o ../runtime/engram.cpp ../runtime/engram_io.hpp
	$(CXX) $(CXXFLAGS) -DHY4_REAL_AIO $(filter %.cc %.o %.cpp,$^) -l:libjansson.so.4 -o $@

cpu-check: build/test-loader build/test-morph check-engram
	./build/test-loader ../../tracks/hotset/profiles.bin
	./build/test-morph ../../tracks/hotset/profiles.bin

build/test-affinity: cpu_affinity.test.cc cpu_affinity.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

build/test-loader: tier_loader.test.cc
build/test-morph: morph.test.cc
build/test-loader build/test-morph: loader_mock.hpp mixedbit_cache.hpp tier_loader.cpp tier_loader.hpp expert_plan.hpp expert_morph.hpp ../geometry.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(filter %.cc,$^) -o $@

build/measure: build/measure.o build/libhy4_tier.a
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/libhy4_tier.a: $(objects)
	$(AR) rcs $@ $^

build/%.o: %.cpp
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

-include $(objects:.o=.d) build/measure.d build/test-loader.d build/test-morph.d
