# R2 Wave 12: Device-Side Greedy Packet + Intra-Layer Overlap Spec, Cheap Mid-Pass Draft Pruning & Master Algo Synthesis

Continue in your persistent session. `docs/research/R2-wave11-vram-cascade-and-overlap.md` is committed to local `main`.

## Direction for Wave 12 (Zero GPU / zero SSH)
1. **Concrete Spec: Device-Side Greedy Return Packet + Intra-Layer Event Overlap (`engine/target/`)**:
   - Turn your Wave 11 recommendation into a sharp implementation spec: moving greedy argmax + next-token/confidence packing onto GPU (cutting 120,832-vocab D2H!) and overlapping GPU hot-experts + shared-expert + Engram AIO with CPU cold-expert execution within each layer without breaking panel reuse.
2. **Ultra-Cheap Mid-Pass / Early-Layer Pruning Analysis**:
   - Since a separate 42-layer VRAM pass costs ~15 ms, analyze whether **intra-pass early stopping** (e.g., checking cheap layer-0..3 / DFly `w_conf` + cold-expert union cost BEFORE entering the 38 remaining MoE layers) or **adaptive per-slot dynamic width** yields a clean net win.
3. **Master Algorithmic Synthesis (`docs/research/R2-master-synthesis.md`)**:
   - Distill all 12 waves of R2 research into one crisp, ranked, evidence-backed decision table (`Idea → Status → Exact Physics/Math → Expected Gain → Priority after oak-direct reboot`), clearly separating **Proven/Lossless**, **High-Leverage Next**, and **Disproven/Graveyard**.

Write both `docs/research/R2-wave12-overlap-and-pruning.md` and `docs/research/R2-master-synthesis.md`.
