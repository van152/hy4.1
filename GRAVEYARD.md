# hy4-infra Graveyard

Record disproven hypotheses and dead ends here with exact measurements so nobody repeats them.

## 2027-01-01 — Separate lexical loops, tool loops and budget exhaustion

On oak, exact nucleus sampling alone did not guarantee a final answer. The 200K
GGUF Agent, high, no LoRA, seed 42, 36-token prompt ran to 4,096 tokens with
no repeated 64-character thought substring and no visible answer. A separate
DSH run with LoRA repeated successful file calls across eight completed steps
without a runaway repeated thought substring. Neither supports blaming the
quantizer or LoRA alone. Measure tool progress, visible output and finish reason
alongside text repetition. See [sampling ledger](control/ledger/spec-sampling.json).

## L0 — Hy4.1-flash-INT4, 2026-12-25

- Do not plan for 10 DSA / 32 SWA or individual expert keys. All 132 headers match the index: 12 compressed indexers, 30 wide SWA blocks and 41 fused expert sets (76,611,059,712 bytes including scales). Engram config 2/12/22/32 maps to keys 1/11/21/31.
- Mathematical equivalence is not bit parity. For the 64×96 vision fixture, reshaping a transpose changed the singleton batch stride and CPU convolution path (max abs 1.13249e-6 vs HF); reshape NHWC then permute gives 0. In the draft cross-check, dividing positions by powers rather than multiplying a rounded inverse changed D0 Q by 1.00136e-5.
- Dynamic A8 and widened-weight FP32 are separate targets: max abs 0.09295058 across the three-layer `Hello, world!` probe logits despite identical last top-5. See [spec](docs/model_spec.md).

## L1 — 2026-12-25 (gpu-host)

- Repeated whole-table `mincore` scans are too expensive inside the 30 s GPU lock. The first run loaded in 23.20 s and finished resident checks at 24.05 s but timed out in the lookup phase. Two idle-cache scans plus the lookup benchmark alone used 3.357 s of system time. Kernel `cachestat` over all four files took ~1 ms in a standalone probe; the full instrumented run now completes in 24.71 s.
- Do not size arenas from `hipMemGetInfo` alone. With weights loaded, Radeon VII reported 1,769,996,288 B free vs 862,728,192 B physical free (sysfs). Use the tighter budget, account for HIP overhead and recheck physical free after loading.

## L2-core-kernels · 5c852f2 · gpu-host

- **Streaming every miss instead of AVX2:** for W4A8 K1/U16, pinned H2D + compute took 9209.487/5280.637 µs (GPU0/1) vs 1353.569 µs CPU. At K8/U115: 67694.061/36671.497 vs 9804.300 µs. Even K8/U16 was 9469.728/6592.476 vs 2837.877 µs. These are all-miss single-stream measurements, not a rejection of asynchronous promotion.
- **Single-block full-history top-k:** score + select at 1,048,576 tokens cost 2121.561/3733.280 µs. With two-stage exact radix selection and reuse of each key across heads: 557.961/649.440 µs, same selected IDs as stable FP64 reference.
- **FP8 exponent rebias alone:** real-weight relative L2 below 2e-6 hid a factor-of-two subnormal error. E4M3FN code 0x01 is 2^-9, not 2^-10. Keep the exhaustive code and midpoint checks in the attention benchmark.

## L3 — 2026-12-25 (gpu-host)

- Approximate `rsqrtf` was not interchangeable with explicit FP32 sqrt/divide at Engram BF16 rounding boundaries. Even after reproducing the wave32 reduction order on CPU, 187 and 71 live outputs differed at layers 21 and 31 (max abs 0.0078125). With `__fdiv_rn(1.f,__fsqrt_rn(mean))` all 245,760 live outputs matched on this fixture; ordinary BLAS reduction still differs in four values. This is a local replay check, not upstream bit parity.

## L4-e2e-target-engine · gpu-host

- The default full L1 residency failed the RAM check (56,319 MiB available vs 54,828 + 2,048 required). Text-only inference omits ViT and draft (2,210,968,560 bytes) before partitioning. A 256 MiB planning allowance also failed the Radeon VII physical reserve check. Use 512 MiB overhead here, keeping the 768 MiB/device and 2 GiB host guards.
- libgomp with OMP_PLACES=cores and OMP_PROC_BIND=close set both the initial thread and a new thread to CPUs {0,12}, a single physical core, before the parallel MoE. Let the load readers use the union of places and restore the initial binding before decode.
- The 30 s lock includes cold load and release. Under concurrent CPU work, even 26.258 s load plus 425 ms prefill left insufficient time for a 24-token + replay run. Do not count partial runs, or treat K=8 verified positions/s as accepted generation speed.

## L5-expert-trace-and-hotset · 6591180 · gpu-host

- **Maximizing GPU hits alone loses.** On 1,103 held-out rows, 8 RAM-backed replica slots/layer on GPU1 gave LRU 66.28%, decayed LFU 64.63%, and 4-of-8 probation 63.97% hits vs static 58.55%. But the fills cost 803.92 / 98.37 / 31.36 GB of H2D payload. Matched K1 means on layers 21–22: LRU 3625, LFU 1261, probation 926, static 871, prefix 1264 µs. Across all 41 layers synchronous probation cost 839 vs static 785 µs and worsened p95. Not a verdict on asynchronous admission.
- **Do not relax merge parity to save a capture.** In a discarded run, L25 expert 395 was common to all 15 bad rows (coordinates 17–18). L0 recomputation and L2 AVX2 reproduced the GPU discrepancy. A fresh pass, not patched outputs, passed all rows. Cause unresolved; 130/45,223 held-out top-16 sets changed between passes. Use the [ledger](control/ledger/L5-expert-trace-and-hotset.json) fingerprints. Rotate policies every eight rows; separate multi-second timing passes even reversed the apparent winner in a pilot.

## L6 — 2026-12-26 (gpu-host)

- Do not select by L2 or wall alone. Early gfx1201 WMMA + 128-row mixing gave 6595.65/8757.68 µs at 64/2048; full ctx2048 logits rel L2 0.08891317 passed the 0.1 gate but **only 6/7** top-1. Splitting the FP32 latent into two BF16 WMMA operands gave 4879.55/5614.57 µs and still 6/7 at 2048. Keep FP32 attention reductions.
- gfx906 decoder-wide V_DOT2 cost 11715.9/14276.6 µs and missed one top-1 at 2048. Keep it for the head and INT4 LC, not the decoder. Two-row decoder tiles plus vectorized mix and two-key scores also regressed to 9500.62/11150.2 µs.
- Fixed-input HIP Graph p50 minus eager including collect was −12.73/+1.89 µs on gfx1201 and +6.09/−10.91 µs on gfx906 (64/2048). Replay is not an advancing-request optimization: it freezes the anchor, position and views. GPU0 2048 score + mix alone took 984.899 µs in separate event passes. See [L6 ledger](control/ledger/L6-dfly-sub3ms.json).

## L7-spec-e2e-and-sync-kill · 4b0de37 · gpu-host

- HIP graphs did not move short-context K1 here. With the same HOT placement, 690 GPU0 SWA graph launches and 9.327 ms of capture/instantiation gave 16.711 vs 16.713 tok/s over 24 steps. Leave `HY4_GRAPH=1` opt-in. Disabling SDMA gave 16.43 K1 and **22.31** K8 positions/s vs 16.71 and 39.02 before batched MLA.
- High confidence is not a guarantee. The pilot math check verified 38 rows for 10 commits (2.57× serial cold bytes). Backoff reduced that to 14 rows (1.24×), but in the final longer math check still achieved only 15.55 vs 17.73 tok/s serial. Across code/math/zh/en the final 64 commits required 92 verified rows, 79.96 vs 68.09 GB cold, and **17.23 vs 17.71** tok/s. Do not extrapolate from Fibonacci or counting (27.19 and 30.57 net).
- AL alone misses rejected work. On Fibonacci both adaptive and fixed-full committed 16 in four rounds, but verified 17 vs 25 rows (14.81 vs 19.98 GB cold), yielding 27.19 vs 21.51 tok/s. See the [round ledger](control/ledger/L7-spec-e2e-and-sync-kill.json). Four early 30 s timeouts with 23.48–24.88 s loads are excluded even where output was printed.

## L11-vit-and-bench-suite · 4e8e037 · Windows CPU

- Bounded memory does not imply acceptable latency. The full 2048² run exceeded 900 s on four threads. A separate real block 0 took 90.69 s tiled vs 81.68 s with CPU Flash (max absolute difference 5.72e−6). This one-block comparison does not justify changing the reference path. The 4,160-row projector/scatter check used block 0, not the full 27 layers.
- Do not rebaseline oak's gold on Windows. The 64×96 fixture matched the local unmodified L0 at all five stages (max error 0), but only the patches matched the archived hashes; the first mismatch was `vision_embed`. See the [L11 ledger](control/ledger/L11-vit-and-bench-suite.json).

## L8-hotset-and-panel-gemm · gpu-host

- One scalar parity pass did not establish CPU repeatability. Alternating original vs exact-m on K8/U16 produced intermittent differences. Repeating *each* kernel with fixed inputs, the first divergent gate/up output stripes were on OpenMP workers 9/11 (25/240 old, 12/240 new). Reversing places to 11..0 moved the divergence to workers 2/0 (28/240 new), still physical cores 9/11. SSH dropped during the reversed old run. This is a correlation, not a hardware diagnosis. Isolate those cores and SMT siblings 21/23 via process affinity before relying on timings; no system tuning or reboot attempted.
- L5's 1.71× was six-layer block8 replay, not full verification or the hot profile. At L4 capacity 72.1% of held-out K8 cold panels have just one live row, and only 6.69% of padded rows disappear. Do not multiply the MoE replay speedup by a GEMM microbenchmark.

## L9 — double-buffer event reuse (offline)

- A DMA stream wait protects a device slot but does **not** complete its event on the host. Re-recording a still-pending HIP event is undefined. A delayed-event stub rejected the third panel of `7518463`; the corrected feeder repacks after upload and retires the same slot's compute event before its next DMA (96 panels in the stub). This is an ordering check, not a GPU timing or parity result. See the [L9 ledger](control/ledger/L9-fast-prefill-and-longctx.json).

## L13 — rollback and physical budgets (offline)

- A bare 512-row SWA ring overwrites live rows when a whole tile is published before attention. The negative control fails; 512 + max(8, chunk) passes 32K handoff and full/partial rejection. The 128K reference allocation is not a fit guarantee: 16,030 host panels plus reader buffers, staging and reserve require 63,015,174,144 B available at chunk 128, more than 57 GiB. Never add the 720 MiB back to free VRAM after already reducing the KV reserve. See the [L13 ledger](control/ledger/L13-grand-unification-v1.json).

## L19 — WMMA precision and page locality (offline)

- FP32 accumulation does not restore discarded input bits. At 64×96 the 27-layer CPU operand-rounding model missed L11 at V26: max abs 5.204 (BF16) / 0.160 (FP16) vs 0.01. Keep FP32 default; compensated FP16 passed the two CPU fixtures, not yet device-verified. Even at 195 dense FP16 TFLOP/s, 2048² costs ≥242 ms useful and ≥261 ms with the single-component tiles (72→80 attention, 4304→4352 MLP up), before softmax and transfers.
- Repeating one trigram saved 87.5% of requested pages at V=8, but L7 final + fib8 saved **none** (7,828 → 7,828 over 43 rounds). A single submission creates an overlap window, not proof the SSD met the deadline. Use the synchronized profile's `engram_aio.late_rounds` and `pending_after_l0`, not just row-copy-inclusive `aio_wait_us`. See the [L19 ledger](control/ledger/L19-vit-wmma-and-engram-prefetch.json).

## L16 — truncation and service headroom (offline)

- Buffering tool arguments alone is insufficient. A stop halfway through a structural tag between calls made final parsing raise `Unexpected text in tool envelope` instead of stopping. Validate the whole group on natural EOS and native completion only. Both stop and length now pass all 849 cut boundaries of the two-call sample without publishing any tool.
- Do not count the CPU tower twice. At 4096 FP32 and even with 16 GiB free on each simulated card, adding 2 GiB on top of the 4 GiB runtime envelope fails the 57 GiB cap. Splitting that envelope into 2 GiB service and 2 GiB remaining reserve charges 61,026,871,520 B; at 16/15 GiB free the planner still rejects. Synthetic boundaries, not a live fit. See the [L16 ledger](control/ledger/L16-anthropic-vision-handoff.json).

## L20 — placement caps are not admission (offline)

- The B25 32K W4 slot calculation passes a lower bound for both BF16 and Q8_0. The full loader rejects both at 57 GiB once the padded arena, runtime, page tables, metadata and workers are included. Even A0 4K FP32 service has only 8,738,592 B of budget slack with two empty simulated 16 GiB cards, 8 pinned credits and the 192 MiB runtime charge. Keep the live checks; do not infer a hardware fit from slot counts. See the [L20 ledger](control/ledger/L20-grand-unification-v2.json).

## L18 — missing joins and noisy A/B (offline)

- Dropping the GPU0 hot-complete join failed the delayed-copy fixture with `shard not joined`. The router D2H fence publishes inputs, **not** the later local expert output. Join both local hot and return H2D before consuming the merged shard.
- Separate Windows runs were not a stable speed baseline. Even with balanced triples, unchanged W4 K8/U115 moved from 85.52 to 345.08 ms between 24- and 54-round 10-thread batches. The latter's U128 median paired HYCB/W4 was 1.017. Keep stock W4; do not extrapolate to oak. See the [L18 ledger](control/ledger/L18-device-greedy-and-overlap.json).

## L23 — an idle GPU is not an admission guarantee (offline)

- A0 4K FP32 on the ten-core fixture left just 8,738,592 B under uniform columns. Filling partial stripes lifts this to 261,048,096 B, but taking 160 MiB away on **each** GPU still spills too many W4 experts into RAM at both core counts. The idle check alone cannot prove fit. Keep the independent loader and READY checks.
- Low-`m` HYCB is not a blanket speedup: K8/U16 (all experts shared across the batch) had median paired new/old time **1.011**, 23/54 wins, versus **0.899** for K8/U115. Windows synthetic, not oak decode. See the [L23 ledger](control/ledger/L23-l18-merge-and-packaging.json).

## L24 — payload savings are not service headroom (offline)

- Do not carry a B25 CLI admission over to the worker. With audited boundaries, DFly and the HTTP/CPU ViT reserve, even B25 4K BF16/Q8_0 W4 failed the 57 GiB cap. B25 128K BF16 HYCB saves 19.38 GiB of expert payload but leaves **15.78 GiB** after all charges. Neither number is peak RSS. See the [L24 ledger](control/ledger/L24-cold-mixedbit-e2e.json).

## L25 — a green trace is not a recovery receipt (offline)

- The old verdict accepted a synthetic width of 3, no verified leaf hits and 10^15 B per GPU. Equal Top-5 sets also hid a rank 2/3 swap below the numeric tolerance. Require actual K8, a checked hit and miss when swapping, physical headroom and ordered ranks. The negative suite includes a NaN outside the winning logits.
- W16 reproduced a false K8/leaf PASS with main widths [7,7], sibling appends [1,0] and **zero** eligible misses. Count single-call DFly K8 separately. A pruned slot, earlier rejection, correct main token or EOS is not a sibling miss. Keep both independently failing traces and a true K8 + hit + eligible miss control on the PowerShell → shell → checker path.
- A 30 s child timeout does not limit lock acquisition or prove cleanup. Test failures in every absolute window, stale receipts, a leaked process/lock/AIO and the failure latch separately. CPU/mock regression is not a live Oak drain or a release approval.

## L28 — cross-lane evidence mismatches

- The older loader verdict rejected a valid seven-slot code profile and a dense HYCB arena with final page padding, yet accepted logs missing current load fields. Bind the ring to profile selection, round HYCB once to 4 KiB, and require the actual format, slack, overlap, greedy and head-return counters. A five-row prefill is not an eight-row head transfer.
- The old mixed-kernel marker failed despite exit 0 and eight exact F32/QDQ comparisons. Require the current line for **each** multiplicity and the byte ratio, not just a generic PASS. Keep fixed HYCB separate from A70R; a no-shadow cold arena cannot supply a lossless W4 promotion.

## L31 — queue waits and split-tail cost (gpu-host, ROCm 10.2)

- Replacing the overlap host event wait with a wait on its recording stream did **not** recover K1 (5.87 → 6.03 tok/s vs A0 12.96). No cross-device stream joins in the trace. With the original events and `GPU_MAX_HW_QUEUES=1`, median GPU0 router wait fell from 2814 to 704 µs (14.15 tok/s). Retest that process-local workaround, not a global default.
- Retire **B25 as a K8 speed optimization on this pair**, not as a capacity option. With global W4, no graphs and device greedy, A0/B25 delivered 37.55/28.54 pos/s. Of B25's 225.17 ms host wait over two tiles, just 1.55 ms was in explicit bridge waits; 137.61 ms was at VII routers. Fencing every VII launch moved the time out of the wait counter without improving throughput (27.90 pos/s, slightly different slot caps). See the [L31 ledger](control/ledger/L31-live-server-vit-and-b25-diag.json) for attribution, spill experiment and limits.

## 2026-12-30 audit snapshot (post-L80b)

- L81 N2/N4 were rejected; L81b HC-edge was reverted; L81c (FP6 P-cross + HC-edge) remained unmerged and showed an intermediate regression. Do not mix candidate arms into one lane before single-arm acceptance.
- Offline replay of `tracks/hotset/routes.npz` at equal VRAM slots: a last-miss Foresight pool reduced cold panels only ~1–4% for K4/K8 windows; naive online expert swaps mostly regressed because a 3.65 MB H2D copy (0.15–0.30 ms) needs 2–4 future GPU hits to pay back.
- Performance evidence boundary: 74.40 vs 64.33 tok/s and the Engram 98→660 ms wait were self-reported without raw per-round logs; `aio_wait_us` is host wait, not SSD latency. See `docs/research/AUDIT-2026-12-30.md`, `COMMUNITY-2026-12-30.md` and `WHY-NO-BREAKTHROUGH-2026-12-30.md`.

## 2027-01-01 L106 — lossy speed debt & hidden routing/attention cuts (oak, GSQ-RCO)

- **Reference bisection (`llama-server` on `Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf` + `ple.map`)**: the 305-integer Portuguese list prompt also hits `finish=length` with zero answer on stock `llama.cpp` under both greedy (`4096` tok) and official `T=0.9, top_p=1.0, rep=1.0` (`6144` tok). Do not chase model/quant-native reasoning instability as an engine weight bug before bisecting against `llama-server`.
- **Decode routing distortion is non-negotiable on 512-expert top-16 reasoning**: L82–L102's `routes_for("agent")` (`local=+0.14, peer=+0.035, unrestricted=9, reuse=+0.02`, plus two-pass multiplicative `cold=0.38` × `tail=0.42` dropping 64% of mass) warped the true expert distribution (66% CPU → 2.8% CPU), halving DFly2.1 acceptance (`78% → 37%`) and making tasks ramble 5× longer (`bash` 118 → 658 tok). Even zero-bias `cold=0.10` in decode broke `code` convergence under greedy (`think=1135`, `finish=length`, slower wall time than exact decode). Keep decode routing exact (`0/0/0/0/16`) and rely on lossless systems optimizations (`graphs`, `agent_draft=graph`, `pace_vii`, `agent_io`, `agent.bin` heat placement).
- **`HY4_BACKBONE=fp6` & silent prefill cuts**: re-quantizing L1–41 attention projections to FP6 saved only 781 MiB (~1.3% of experts) while causing `max_abs=1.59, rel_l2=8.65%, KL=0.0243` by token 4 on a 5-token prompt; default `off`. Prefill `wide_batch` silently cut DSA keys `2048 → 512`; bounding sparse MLA tiles to 8 queries at 2048 keys keeps `splits` <= 34 MiB so `pipe=1` overlap runs at full `DSA=2048` for only +83 ms (+1%) on 6.2K prefill.
- **`Q2_K` FP16 cancellation**: evaluating `q*dl - ml` in FP16 produced 4–5× higher GPU error (`rel=0.00265` vs `Q3_K` `0.00048`) and caused multi-GPU router flips (`max_abs=1.25`). Computing the 4-entry sub-block LUT in FP32 and rounding once to FP16 cut `Q2_K` error to `0.00064` and multi-GPU `parity` drift to `0.0025` (`KL=0.000000`).
