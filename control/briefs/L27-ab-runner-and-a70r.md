# L27: Executable ABBA/BAAB Paired A/B Runner (`bench/ab_runner.py`) + A70R 1.70× Layer-Adaptive Cold Screener (`engine/kernels/a70r_pack.py`)

Read `CHARTER.md`, `docs/research/R2-wave16-layer-adaptive-bits.md`, `docs/research/R2-wave17-ab-protocol.md`, and `engine/kernels/cold_mixedbit.py` first. Branch: `exp/L27-ab-runner-and-a70r`.

## Direction
Keep all changes strictly self-contained in new files (zero conflict with `L24`/`L25`/`L26`!):

1. **Executable ABBA/BAAB Interleaved Paired A/B & Auto-Promotion Runner (`bench/ab_runner.py`)**:
   - Implement R2 Wave 17's exact ABBA/BAAB interleaved 4-leg block runner (16+ blocks single-domain / 25+ blocks 5-domain), paired bootstrap confidence intervals, strict quality & memory gates (ordered Top-5, $\Delta\text{PPL}$, 32K/128K needle recall, 57 GiB cap), and fail-closed promotion decision JSON report.
   - Add presets for all our live A/B comparisons (`A0 vs B25`, `global vs code profile`, `B=1 vs B=2/4 LC beam`, `full-logit vs 64B device-greedy`, `W4 vs HYCB 1.534×`, `BF16 vs Q8_0 DSA KV`).
   - Include comprehensive local unit tests (`bench/test_ab_runner.py`) covering synthetic drift injection (verifying ABBA cancels monotonic thermal drift!), insufficient-sample rejection, and quality-gate failure rejection.
2. **A70R 1.70× Layer-Adaptive Cold Bit-Allocator & 60s Rejection Screener (`engine/kernels/a70r_pack.py`)**:
   - Implement R2 Wave 16's sensitivity-per-byte allocator (`A65` / `A70R` keeping unseen experts W4, reaching **1.70×** cold compression) + 60-second CPU rejection screener + unit tests (`engine/kernels/test_a70r_pack.py`) verifying exact compression ratio, W4 preservation on unseen experts, and round-trip integrity.

Commit clean code + `control/ledger/L27-ab-runner-and-a70r.json` to `exp/L27-ab-runner-and-a70r`. Implementation is completely yours.
