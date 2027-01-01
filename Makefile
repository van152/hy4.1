.DEFAULT_GOAL := help
PYTHON ?= python3
SHELL := /bin/bash

SH_FILES := bin/hy4-engine bin/hy4-server \
	control/launch.sh control/oak_scope.sh control/recover_oak.sh \
	engine/core/gpu_idle.sh engine/core/run_l1.sh \
	engine/kernels/guard.sh engine/kernels/run.sh \
	engine/prefill/run.sh engine/runtime/run_l3.sh engine/runtime/run_l6.sh \
	engine/server/launch.sh engine/target/run.sh engine/vision/run.sh \
	scripts/agent_bench.sh scripts/fast_bench.sh tracks/hotset/run.sh

.PHONY: help check check-python check-shell check-native
help:
	@printf '%s\n' \
	  'make check         Offline Python syntax + shell syntax checks (no GPU/model)' \
	  'make check-native  Native CPU checks (Linux toolchain required)' \
	  'make check-python  Python syntax check (PYTHON=...)' \
	  'make check-shell   bash -n syntax check for wrappers and scripts' \
	  'make -C engine/target  Build the ROCm/HIP target (Linux only)'

check: check-python check-shell
	"$(PYTHON)" -B -m unittest engine.server.test_sampling

check-python:
	"$(PYTHON)" -B scripts/check_python.py

check-shell:
	bash -n $(SH_FILES)
	@echo 'Shell syntax OK'

check-native:
	$(MAKE) -C engine/target agent-check
