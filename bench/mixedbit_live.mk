# From the repository root, with ROCm 10.2 on PATH.
ROCM ?= /mnt/z/aiproject/qwen4-infra2/rocm102
T := engine/target/build
K := engine/kernels/build
kernels := $(addprefix $(K)/,fp8.o ihc.o indexer.o mla.o moe.o moe_avx2.o)
.PHONY: live
live:
	$(MAKE) -C engine/target
	$(CXX) -std=c++17 -O3 -Wall -Wextra -fopenmp -mavx2 -mfma -D__HIP_PLATFORM_AMD__ \
	    -isystem $(ROCM)/include -c bench/mixedbit_live.cc -o $(T)/mixedbit_live.o
	$(CXX) -std=c++17 -O3 -Wall -Wextra -fopenmp -mavx2 -mfma -ffp-contract=off \
	    -DHY4_REFINEMENT -c engine/kernels/cold_mixedbit.cpp -o $(T)/refined.o
	hipcc --offload-arch=gfx1201 --offload-arch=gfx906:sramecc+:xnack- \
	    $(T)/mixedbit_live.o $(T)/libtarget.a $(T)/refined.o $(kernels) engine/runtime/build/libhy4_runtime.a \
	    engine/core/build/libhy4_tier.a -lgomp -l:libjansson.so.4 -pthread -o $(T)/mixedbit_live
