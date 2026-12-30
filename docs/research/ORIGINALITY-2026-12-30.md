# hy4-infra 自研原创性与社区对比评估（2026-12-30）

> 口径：把“机制原创性/技术突破”与“工程成熟度/可复现证据”分开。所有外部结果来自各项目在其硬件/模型下的自报，未在本机同条件复现；未合入 main 或未完成实机验收的候选不计作已取得突破。

## 1. 一句话判断

**hy4-infra 不是通用框架的复刻品：它在低比特无损压缩、RDNA4 低层内核、DFly 领域化投机这三个方向有真正有辨识度的原创/前沿工作，在“2×16GB AMD + 60GiB RAM + 200.6GiB 模型”这种极端受限硬件上的系统集成能力也明显强于通用框架的默认路径；但生产成熟度、动态调度策略、长尾稳定性和证据闭环落后于 Strata/llama.cpp/Basalt。现在是“有原创尖刀的专精引擎”，还不是“证据完备的生产引擎”。**

## 2. 真正有原创性/领先性的部分

| 项 | 自研成果 | 为什么算原创/突破 | 证据状态 |
| --- | --- | --- | --- |
| **Z0 可逆无损 BF16 W12 压缩** | 206 张量 / 13.02 亿 BF16 权重逐位零差；K1–4 微核较原 BF16 快 16–17%；净释放 595.69 MiB GPU0 VRAM（2048 槽场景 +160 热专家槽）；与 FP6 合计释放约 1.34 GiB；单线叠加 main 报 +22.6%（4K）/ +9.83%（Agent） | 通用框架的 Q4_K/IQ4_XS 等都是有损格式；对已有检查点做**逐位可逆的 12-bit BF16 位打包 + 例外目录**，同时提速并省显存，社区未见同级通用机制 | 已合入 L80/L80b 主线并有微核/端到端自报；仍建议补独立原始日志/复现脚本 |
| **无损 W4 默认 + AVX2 W4A8 冷专家 43.14 GB/s** | 旧 INT4 路由专家不做有损重压；CPU 冷路径 K1/U16 达 43.14 GB/s，约为 DDR4 46.4 GB/s 的 93%；L2 96/96 核检查通过 | 在 60GiB DDR4 上把 CPU 冷专家带宽压到内存屋顶，同时保持原 INT4 逐位精度，是高质量底层实现；但 W4A8/热冷分离概念本身有 Fiddler/KTransformers/Strata 等先例，突破在实现质量与无损约束 | 主线/历史 L2/L23 等有记录 |
| **RDNA4 FP6 g32 自适应流式量化 + P-cross/P-pair 内核设计** | FP6 编码 0.679% 误差、1460/4150 槽、合并 70.36 tok/s（自报，随后 Z0 扩到 1610/4150）；P-live/P-pair/P-cross 保留 8 波并行，双片交叉 XOR16 把 XOR16 13.96M→1.74M（−87.5%）、LDS 写 −75%、激活请求 −50%，预算 1.40–3.14 ms/轮 | 针对 gfx1201 Wave32 8 波结构做的双 tile 交叉残差交换与 FP6 自适应编码，是非常具体的原创低层设计；社区 llama.cpp/Strata 内核没有相同结构 | FP6 已进主线；**P-cross 仍在 L81c 未验收且中间曾回退，不能算已兑现突破** |
| **DFly2.1 领域化投机栈** | 7 槽 LC beam/leaf swap、动态宽度/价格、ClockFree、phrase rescue、Z-edge、ΔArray/ΔPatch 结构化草稿、精确三阶段校验 | 通用框架多为 EAGLE/ngram/MTP 通用路径；针对 Hy4+中文/代码/Agent/JSON 做动态宽度和结构化外推具有原创研究价值，R15/R16 已看出 1.24→4.39 推进量等潜力 | LC/动态宽度/ClockFree 部分已落地；ΔArray/ΔPatch/R2 等多为研究/影子阶段，未全面进生产 |
| **双卡异构 + P2P 直写系统集成** | A0 保持骨干在 9070 XT，Radeon VII 做尾部专家，CPU 冷池并行，VII 归约经 peer memory 直写 GPU0；配合 57GiB/768MiB 守卫、1610/4150 槽、7 域 profile 原地 morph | 在 32GB VRAM + 60GiB RAM 上塞下 200.6GiB 模型并跑出 4K 峰值 74.40 tok/s，系统整合难度和结果都高于通用框架默认路径；不过 P2P peer、静态 profile、域热集在 Strata/Basalt/KTransformers 中也有同类思想，**概念不是独有** | 主线路由/Peer 已实现；74.40 与 64.33 两轮波动、Agent 最终 3/3 尚缺闭环 |

## 3. 属于“高水平工程复现/整合”而非概念原创的部分

- DFly2.1 草稿模型本身是模型自带的；投机解码框架、suffix/ngram 草稿、MLA/DSA 稀疏注意力、Q8 KV、CUDA/HIP Graph、chunked prefill、热专家缓存、CPU 卸载、Engram 提前读取（FirstSite）等，社区/论文和 Basalt/Strata/llama.cpp 都已验证同类机制；hy4 的强项是把它们针对双 AMD + 极端内存约束调到可用。
- 7 个静态专家 profile / 原地 morph 与 KTransformers 的 `frequency`、Strata 的 expert-profile/adaptive cache 是同一族思路；hy4 的域划分和零停顿原地交换更细，但不应包装成“社区没人做过的动态专家调度”。
- CPU 冷专家输出在 CPU 侧汇总成单 partial 再 merge，与 ik_llama.cpp PR #2901（CPU combine 减少 CPU→GPU 拷贝 9.4GB→1GB）方向一致；hy4 已对齐。
- MADV_HUGEPAGE/hipHostRegister、O_DIRECT AIO、双卡 DISJOINT（hy4 owner 单宿主）等属于与 Strata/llama.cpp 对齐的成熟工程。

## 4. 与社区框架的真实差距（必须承认）

1. **动态专家缓存/调度策略落后半代**：llama.cpp 2026-12 已有 CRF（半衰期 128 token、8 频率类 LRU）+ CPU share carry + in-graph/设备侧填槽 + side-stream 重叠 + warmup；Strata 有 ForesightSwap、RouterLookahead v2、AsyncPromo（热密度/迟滞/冷却/prompt 预热/平滑预算）、CpuMoeMissPool 在线自校准、DISJOINT_ADAPT；KTransformers 有动态专家更新且低 GPU 比例收益大。hy4 目前只有 `HY4_PROMOTE_VII` 的 `hits>=3` 简化晋升，策略成熟度明显不如。
2. **长尾稳定性没有闭环**：L80 两轮 74.40→64.33，Engram AIO 98→660ms 未定位；Strata/llama.cpp 已有常驻 worker/多线程直读 ring/预热/内存守门等工程化答案（hy4 的 R16 也设计出 E0/E1 但尚未实装验收）。
3. **模型/量化格式宽度**：Strata 支持多种 IQ2/IQ3/IQ4/Q2_0 原生 pack、CPU/GPU 多后端、多硬件和大量开关；llama.cpp 支持全生态 GGUF。hy4 只针对当前 INT4 模型深度特化，遇到新模型 Q3_K_S（Q2_K/Q3_K/IQ4_XS/Q4_K 混合）需要重做内核或走 llama.cpp 基线。这是特化速度与通用性的真实取舍。
4. **生产化与可复现证据**：Strate/llama.cpp/Basalt 有较完整的开关/回退/测试/遥测/社区复现；hy4 的 README/SCOREBOARD 仍停在 L28，大量有效工作只在归档分支/补丁里，L81c/L79c 未收口，服务层 `tool_choice`/sampling/超时契约仍有缺陷，L64 94K 防护未移植。

## 5. 横向定位（不跨条件硬比数）

- **对 llama.cpp**：在 Hy4.1 + 双 AMD 16GB+16GB 这个点上，llama.cpp 通用路径没有 DFly 原生实现（PR #35929 仍 open）、无本机这套无损 W4/Z0/FP6 定制和双卡 P2P 深度调度，短期难以达到 hy4 的 74.4 峰值；但 llama.cpp 的动态缓存/通用性和生产成熟度高一个层级。
- **对 Strata**：最直接的同类竞争者（专攻 AMD/Hy4 风格模型）。Strata 在自适应缓存策略、PLE/RAM 策略、EXPDEC、ROCm 兼容与工程完整度上领先；hy4 在无损 W4/Z0 压缩、RDNA4 FP6/P-cross 内核、DFly 领域化投机和本机 75 tok/s 级别成绩上更有锋芒。Strata 在 RX 9070 XT 16GB 上公开的 30–35 tok/s 结果来自不同模型/旧版本，不能直接与本机 74.4 比高低，但说明 hy4 的本机成绩值得继续打磨，不应妄自菲薄。
- **对 Basalt**：Basalt Hy4.1 NVFP4 在 RTX 5090+5060Ti 16GB + 121GiB RAM 上报 88/169/88 tok/s；hy4 的 74.40 是更弱得多的双 AMD + 60GiB RAM + 更早峰值/更短 4K 五题口径，不能简单说谁绝对更快；Basalt 在多 slot 服务、NVFP4、结构草稿/生产成熟度上更领先，hy4 在无损压缩与双 AMD 特化上更极致。

## 6. 结论与建议

- **原创突破评级**：局部一线/领先（Z0 无损 W12、无损 W4+93% DDR、RDNA4 FP6/P-cross 设计、DFly 领域化投机研究）；系统级集成在极端硬件上很有分量；但约一半现有能力属于“高水平复刻+深度调优”，不是全新范式。
- **把“研究突破”变成“交付突破”**：先用真实原始日志和固定 SHA 复现 74.4/64.3 与 Agent 3/3，让 Z0/FP6 的收益可审计；再把 P-cross、H-flat/H-x、D-W8、HC-edge 逐项单臂验收，未过门槛就撤回，别让未兑现候选稀释原创含金量。
- **优先吸收社区最强的两个策略面**：① llama.cpp/Strata 的 CRF+CPU share+冷却/热密度动态缓存，用于跨域/多请求自适应（单 4K 静默场景静态 profile 仍是强基线，需 trace 门槛）；② Strata 的 Engram/PLE 常驻/worker 池与长尾处理，优先解决 98→660ms 的稳定性洞。
- **保持差异化护城河**：无损 W4/Z0、RDNA4 低层内核、DFly 领域化投机是别人短期难抄的部分；不要把资源平均撒到通用框架已经成熟的通用动态池/多量化格式上，除非新 Q3_K_S 路线证明有净收益。