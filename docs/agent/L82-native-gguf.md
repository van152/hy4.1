# L82: native GSQ-RCO expert path

This experiment uses A0 and a fixed hot profile. Keep both source checkpoints
accessible. Only the non-expert weights are emitted in the engine layout.
The four large Engram tables are external links. Vision and DFly use the
base checkpoint. No expert tensor is converted or cached as W4.

## Reproduce on oak

From this worktree, set PYTHON to a Python with NumPy, the server dependencies
and gguf (or put the gguf-py package root in GGUF_PY). Use the ROCm toolchain
from the target Makefile on PATH and LD_LIBRARY_PATH.

~~~bash
export HY4_MODEL="$PWD/var/Hy4.1-GSQ-RCO"
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_BF16_PACK=0 HY4_SERVER_STATS=1
unset HY4_BASE_SLOTS HY4_EXPERT_PROFILE HY4_CHUNK
# Only when creating a new model directory:
# "$PYTHON" scripts/gguf_to_hy4.py --old "$OLD" --gguf "$GGUF" --out "$HY4_MODEL"
"$PYTHON" scripts/bench_gguf.py "$HY4_MODEL" --devices 0 1 --batch 1 2 4 8
make -C engine/target -j10 build/target build/check_quant build/check_compact
engine/target/build/check_compact engine/target/build/profiles.bin
for d in 0 1; do for l in {1..41}; do
    OMP_NUM_THREADS=12 engine/target/build/check_quant "$HY4_MODEL" "$l" 0 "$d" || exit 1
done; done
HY4_BACKBONE=fp6 engine/target/build/target --profile code_zh "$HY4_MODEL" bench 2
HY4_BACKBONE=fp6 bash scripts/fast_bench.sh all 4096
HY4_BACKBONE=off HY4_AGENT=1 bash scripts/agent_bench.sh --profile code --context 6200 --fresh --cases read bash python hello --limit 1200
~~~

The microbench builds only the isolated projection bodies, with 64 real expert
slices per quant and synthetic W4 panels. Routes for a job use different
tokens. HIP events run on the launch stream. Timing excludes input packing,
routing, combining and transfer. Effective GB/s counts compressed weight and
scale bytes once, not physical DRAM transactions. Do not compare GB/s as if
Q2, Q3 and W4 used the same number of bytes.

## Measurements (RX 9070 XT + Radeon VII, Ryzen 3900X)

Median microseconds / effective GB/s, 64 jobs, B=8. U includes gate and up.

| Device | Pass | W4 | Q2_K | Q3_K |
|---|---|---:|---:|---:|
| 9070 XT | U | 570.9 / 272.7 | 323.2 / 306.6 | 402.8 / 322.1 |
| 9070 XT | D | 531.2 / 146.6 | 162.8 / 304.4 | 191.4 / 339.0 |
| VII | U | 2082.7 / 74.8 | 1059.3 / 93.5 | 1163.7 / 111.5 |
| VII | D | 1954.0 / 39.8 | 630.7 / 78.6 | 651.5 / 99.6 |

At B=1 VII Q3 U was only 310.9 vs 316.3 us, 417.3 vs 492.3 GB/s.
Both cards were faster in latency for all tested B and passes, but small
batch U bandwidth does not consistently beat W4. FP16 operands accumulate
into FP32. Expert 0, all layers, both devices, B=1/2/3/4/5/8: 492 checks,
worst relative L2 0.002858. Two-block non-fast replay matched all 16 top-1
predictions with zero logit difference. This is not a quality test vs GGUF.

### Placement

For the 1627/5406 placement, native and legacy assignments at equal counts
were identical. Replaying code holdout routes against 1610/4150 vs 1627/5406
reduced cold hits from 32.571% to 26.969%. With the mapped token embedding,
1877/5412 covered every previous hot ID; the last available slot used rank
7291 instead of 7289 (479232 fewer bytes). Same active-route histogram across
the five short prompts including prompt processing: CPU 35035 vs 19516 of
189040. This is a counterfactual placement comparison on a fixed trace, not
an independent W4 generation. Approximate routing depends on residency.

### Integrated runs

4K code_zh, FP6: post-first tokens/s and end-to-end tokens/s: Fib 48.63 /
41.52, LIS 131.01 / 79.71, Math 67.10 / 51.84, ZH 38.46 / 34.02, EN 42.21 /
37.42. Fast Fib produced explanatory text instead of only code. A separate
HY4_CHUNK=64 control returned correct code in 56 tokens, at 98.39 post-first
tokens/s but 886 ms TTFT. The speed suite cuts off answers at fixed limits.

Agent code, 204800 capacity, chunk 1024, no prefix reuse. Read, Bash, Python
and Hello passed the benchmark checks. TTFT seconds / post-first tokens/s:
16.042 / 42.84, 15.760 / 37.06, 15.861 / 46.97, 15.793 / 33.90. A separate
code_zh run produced an unclosed tool envelope on Read. The default W4 turbo
routing budgets are approximate; HY4_PP_TURBO=0 disables the turbo path.
The all-workload +50% throughput target is not met.
