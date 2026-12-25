ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
CXX ?= g++
CPPFLAGS += -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -pthread -MMD -MP
LDLIBS += -L$(ROCM)/lib -lamdhip64 -l:libjansson.so.4 -pthread
objects = build/safetensors.o build/engram.o build/tier_loader.o

.PHONY: all check-engram check-engram-real
all: build/libhy4_tier.a build/measure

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

build/measure: build/measure.o build/libhy4_tier.a
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/libhy4_tier.a: $(objects)
	$(AR) rcs $@ $^

build/%.o: %.cpp
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

-include $(objects:.o=.d) build/measure.d
