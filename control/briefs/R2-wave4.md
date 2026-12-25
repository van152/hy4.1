# R2 Wave 4: Pushing Beyond 50–100 tok/s — Unconventional Speculative, Routing & Dual-GPU Memory Math

Continue in your persistent session. `docs/research/R2-wave3-topology-and-spec.md` and `L3-kv-engram-dfly` (Engram 4L = 1.23 ms, DFly 7-query = 10.6–14.0 ms) are now in `main`.

## Direction for Wave 4 (Zero GPU usage)
Think like a competition grandmaster — what **unconventional, high-leverage mathematical/algorithmic breakthroughs** can push `Hy4.1-flash-INT4` on our exact machine past the 40–50 tok/s barrier toward **60–100+ tok/s**?

Explore and rigorously analyze:
1. **Cross-Layer Pipelining & Speculative Router Prediction (Hiding CPU Cold-Expert Latency Behind GPU)**:
   - Can we predict layer $L$'s top-16 experts from layer $L-1$'s residual stream (or run a lightweight early router / linear probe) to start AVX2 cold-expert prefetch/compute earlier, OR overlap GPU's MLA/SWA/DSA + hot experts of layer $L+1$ with CPU's cold experts of layer $L$ (for `V_eff > 1` micro-batched tokens)? Quantify exact pipeline bubble vs exact latency saved.
2. **Exact Lossless vs Near-Lossless Expert Pruning / Mass-Threshold Top-k**:
   - In Hy4.1's 512-expert top-16 sigmoid router (`a_e = 3.998 * s_e / sum(s)`), what is the mathematical distribution of the bottom-k of the 16 selected experts? Can **cold-expert-only tail skipping** (always compute all GPU-resident hot experts, only skip RAM-resident experts whose normalized weight `a_e < τ`) cut cold RAM reads by 25–45% with near-zero perplexity impact? Derive exact error bounds and design a 1-minute perplexity/logit parity test on L0's oracle!
3. **Optimal Mixed-Bit Cold Expert Representation (Lossless Entropy / Zero-Run / 3-bit / 2.5-bit Asymmetric)**:
   - Beyond naive uniform 3-bit: can **group-adaptive bit-width** (e.g., high-variance groups keep 4-bit, low-variance groups use 2–3 bit, or bit-plane / Huffman-free fast AVX2 nibble compression) break the 1.32× barrier you found in Wave 2?

Write to `E:\dev\projects\hy4\hy4-infra\docs\research\R2-wave4-frontier.md`.
