ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
export PATH := $(ROCM)/bin:$(PATH)
export LD_LIBRARY_PATH := $(ROCM)/lib:$(LD_LIBRARY_PATH)
export CCACHE_DIR ?= /mnt/z/aiproject/hy4-infra/cache/ccache
ARCH := --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack-
FLAGS := -O3 -std=c++17 -Wall -Wextra -fPIC
HEADERS := vit_hip.hpp vit_schedule.hpp

.PHONY: all replay
all: build/libhy4_vit.so
replay: build/libvit_replay.so

build:
	mkdir -p $@

build/vit_hip.o: vit_hip.hip $(HEADERS) ../core/hip_util.hpp | build
	hipcc $(FLAGS) $(ARCH) -c $< -o $@

build/libhy4_vit.so: build/vit_hip.o
	hipcc $(ARCH) -shared $< -o $@

build/libvit_replay.so: test_replay.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) -shared $< -o $@
