ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
export PATH := $(ROCM)/bin:$(PATH)
export LD_LIBRARY_PATH := $(ROCM)/lib:$(LD_LIBRARY_PATH)
export CCACHE_DIR ?= /mnt/z/aiproject/hy4-infra/cache/ccache
ARCH := --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack-
FLAGS := -O3 -std=c++17 -Wall -Wextra
CPU := $(FLAGS) -mavx2 -mfma -fopenmp -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include -MMD -MP
kernels := $(addprefix ../kernels/build/,fp8.o ihc.o indexer.o mla.o moe.o moe_avx2.o moe_q_avx2.o cold_mixedbit.o)
objects := build/target.o build/spec.o build/routing.o build/memory.o build/ops.o build/prefill.o build/dispatch.o build/turbo.o build/host_gate.o build/agent_index.o
objects += build/sampling.o

.PHONY: all deps cpu-check agent-check
all: build/target build/safe

# Must run before the exec of libgomp-linked binaries.
build/safe: ../core/cpu_affinity.launch.cc ../core/cpu_affinity.hpp | build
	$(CXX) $(FLAGS) $< -o $@

cpu-check: build/test_profiles build/profiles.bin build/test_decode build/test_kv build/test_greedy build/test_overlap
	./build/test_decode
	./build/test_kv
	./build/test_greedy
	./build/test_overlap
	./build/test_profiles build/profiles.bin

agent-check: build/check_agent build/check_routes build/check_agent_cold build/check_compact build/profiles.bin build/agent.bin
	./build/check_agent
	./build/check_routes
	OMP_NUM_THREADS=4 ./build/check_agent_cold
	./build/check_compact build/profiles.bin build/agent.bin

build/check_routes: check_routes.cpp route_select.hpp ../kernels/moe.hpp ../kernels/gguf_q.hpp | build
	$(CXX) $(FLAGS) -mavx2 -mfma -MMD -MP $< -o $@

build/check_agent: check_agent.cpp decode.hpp peer_gap.hpp engram_batch.hpp engram_carry.hpp layout.hpp ../kernels/mla_tile.hpp | build
	$(CXX) $(FLAGS) -pthread -MMD -MP $< -o $@

# Standalone CPU check: do not depend on the HIP library or the recursive
# build/target make, which may run concurrently with agent-check.
build/check_agent_cold: check_agent_cold.cpp ../prefill/plan.hpp ../kernels/moe_q_avx2.cpp ../kernels/moe.hpp ../kernels/gguf_q.hpp ../geometry.hpp | build
	$(CXX) $(FLAGS) -mavx2 -mfma -mf16c -mtune=znver2 -fopenmp $< ../kernels/moe_q_avx2.cpp -o $@

# Simulate delayed DMA only for this host test; never expose the mock
# include path to the HIP build.
build/test_overlap: tests/overlap.cpp tests/mock/hip/hip_runtime_api.h routing.cpp memory.cpp \
                    ../runtime/engram.cpp ../kernels/cold_mixedbit.cpp $(wildcard *.hpp ../runtime/*.hpp ../kernels/*.hpp ../core/*.hpp) | build
	$(CXX) $(FLAGS) -mavx2 -mfma -ffp-contract=off -pthread -Itests/mock -I. $(filter %.cpp,$^) -o $@

build/test_greedy: test_greedy.cpp greedy.hpp | build
	$(CXX) $(FLAGS) -MMD -MP $< -o $@

build/test_greedy_gpu: test_greedy.cpp greedy.hpp runtime.hpp build/ops.o | build
	hipcc $(FLAGS) $(ARCH) -DHY4_TEST_GPU $< build/ops.o -o $@

build/test_profiles: test_profiles.cpp layout.hpp ../core/expert_morph.hpp | build
	$(CXX) $(FLAGS) -MMD -MP $< -o $@

build/test_kv: test_kv.cpp layout.hpp ../kv.hpp ../core/expert_plan.hpp ../prefill/history.hpp | build
	$(CXX) $(FLAGS) -MMD -MP $< -o $@

build/test_decode: test_decode.cpp decode.hpp state.hpp ../server/worker.hpp ../runtime/proposal.hpp ../runtime/hybrid.hpp ../runtime/cache.hpp ../kernels/moe.hpp | build
	$(CXX) $(FLAGS) -MMD -MP $< -o $@

# Delegate dependency checks to the component builds.
deps:
	$(MAKE) -C ../runtime build/libhy4_runtime.a
	$(MAKE) -C ../core build/libhy4_tier.a
	$(MAKE) -C ../kernels $(patsubst ../kernels/%,%,$(kernels))

build:
	mkdir -p $@

build/%.o: %.cpp | build
	$(CXX) $(CPU) -c $< -o $@

# Keep CLI, serve-text and the prefill driver on the same HIP implementation.
build/prefill.o build/dispatch.o: CPU += -DHY4_TURBO_HIP
build/prefill.o build/dispatch.o: Makefile

build/host_gate.o: ../prefill/host_gate.hip ../prefill/dispatch.hpp ../prefill/plan.hpp runtime.hpp engram_batch.hpp engram_carry.hpp target.hpp ../kernels/moe.hpp ../kernels/gguf_q.hpp | build
	hipcc $(FLAGS) $(ARCH) -c $< -o $@

build/turbo.o: ../prefill/turbo.hip ../prefill/turbo.hpp ../geometry.hpp ../kv.hpp $(wildcard ../kernels/*.hpp) | build
	hipcc $(FLAGS) $(ARCH) -c $< -o $@

build/prefill.o: ../prefill/engine.cpp | build
	$(CXX) $(CPU) -c $< -o $@

build/dispatch.o: ../prefill/dispatch.cpp | build
	$(CXX) $(CPU) -c $< -o $@

build/agent_index.o: agent_index.hip ops.hpp greedy.hpp ../kv.hpp ../geometry.hpp $(wildcard ../kernels/*.hpp) | build
	hipcc $(FLAGS) $(ARCH) -c $< -o $@

build/sampling.o: sampling.hip sampling.hpp ops.hpp greedy.hpp state.hpp ../runtime/proposal.hpp ../runtime/cache.hpp ../kv.hpp ../geometry.hpp $(wildcard ../kernels/*.hpp) | build
	hipcc $(FLAGS) $(ARCH) -c $< -o $@

build/ops.o: ops.hip ops.hpp greedy.hpp state.hpp decode.hpp sampling.hpp ../runtime/proposal.hpp ../runtime/cache.hpp ../kv.hpp ../geometry.hpp $(wildcard ../kernels/*.hpp) | build
	hipcc $(FLAGS) $(ARCH) -c $< -o $@

build/libtarget.a: $(objects)
	$(AR) rcs $@ $^

build/agent.bin: ../../tracks/hotset/agent.bin | build
	cp $< $@

build/profiles.bin: ../../tracks/hotset/profiles.bin | build
	cp $< $@

build/bench_packed: build/bench_packed.o build/ops.o deps
	hipcc $(ARCH) build/bench_packed.o build/ops.o $(kernels) ../core/build/libhy4_tier.a \
	    -lgomp -l:libjansson.so.4 -pthread -o $@

# Optional native GGUF regression checks. The HIP test links the same ops
# object as the target; no extra projection instantiations.
build/check_compact: ../core/check_compact.cpp ../core/expert_plan.hpp ../core/tier_loader.hpp ../kernels/gguf_q.hpp | build
	$(CXX) $(FLAGS) -I../core $< -o $@

build/check_draft_mla: check_draft_mla.hip $(wildcard ../runtime/*.hpp) ../kv.hpp ../geometry.hpp | build
	hipcc $(FLAGS) $(ARCH) $< -o $@

build/check_draft_norm: check_draft_norm.hip $(wildcard ../runtime/*.hpp) ../geometry.hpp | build
	hipcc $(FLAGS) $(ARCH) $< -o $@

build/check_mla_tile: build/check_mla_tile.o build/turbo.o deps
	hipcc $(ARCH) build/check_mla_tile.o build/turbo.o $(kernels) -lgomp -o $@

build/check_agent_verify: build/check_agent_verify.o build/libtarget.a deps
	hipcc $(ARCH) build/check_agent_verify.o build/libtarget.a $(kernels) ../runtime/build/libhy4_runtime.a ../core/build/libhy4_tier.a -lgomp -l:libjansson.so.4 -pthread -o $@

build/check_sampling: build/check_sampling.o build/sampling.o build/ops.o deps
	hipcc $(ARCH) $(filter %.o,$^) ../core/build/libhy4_tier.a -lgomp -l:libjansson.so.4 -pthread -o $@

build/check_agent_device: build/check_agent_device.o build/ops.o build/host_gate.o build/agent_index.o deps
	hipcc $(ARCH) build/check_agent_device.o build/ops.o build/host_gate.o build/agent_index.o $(kernels) ../runtime/build/libhy4_runtime.a ../core/build/libhy4_tier.a -lgomp -l:libjansson.so.4 -pthread -o $@

build/check_quant: build/check_quant.o build/ops.o deps
	hipcc $(ARCH) build/check_quant.o build/ops.o $(kernels) ../runtime/build/libhy4_runtime.a ../core/build/libhy4_tier.a -lgomp -l:libjansson.so.4 -pthread -o $@

build/target: build/main.o build/libtarget.a build/profiles.bin build/agent.bin deps
	hipcc $(ARCH) build/main.o build/libtarget.a $(kernels) ../runtime/build/libhy4_runtime.a ../core/build/libhy4_tier.a \
	    -lgomp -l:libjansson.so.4 -pthread -o $@

-include $(wildcard build/*.d)
