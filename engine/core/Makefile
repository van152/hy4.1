ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
CXX ?= g++
CPPFLAGS += -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -pthread -MMD -MP
LDLIBS += -L$(ROCM)/lib -lamdhip64 -l:libjansson.so.4 -pthread
objects = build/safetensors.o build/engram.o build/tier_loader.o

.PHONY: all cpu-check
all: build/libhy4_tier.a build/measure

cpu-check: build/test-loader
	./build/test-loader ../../tracks/hotset/profiles.bin

build/test-loader: tier_loader.test.cc tier_loader.cpp tier_loader.hpp expert_plan.hpp expert_morph.hpp ../geometry.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

build/measure: build/measure.o build/libhy4_tier.a
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/libhy4_tier.a: $(objects)
	$(AR) rcs $@ $^

build/%.o: %.cpp
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

-include $(objects:.o=.d) build/measure.d
