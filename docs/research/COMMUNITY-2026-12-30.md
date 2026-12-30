# 社区框架优化机制拆解与 hy4-infra 借鉴路线（2026-12-30）

> 目的：按用户要求，**只把通用框架当作机制参考，不把框架整体当生产方案**。重点看 2026-12 最新合并/活跃的 MoE 缓存、异构专家调度、CPU/GPU 混合内核、投机解码和 ROCm/AMD 实战经验，并对照 `hy4-infra` 现有代码给出可落地切口与淘汰项。
> 说明：本报告中的外部性能数字都是原项目在其硬件/模型/配置下的报告，不是本机 gpu-host 复现；本地新增的只有基于 `tracks/hotset/routes.npz` 的离线回放。

## 1. 结论先说

1. **最值得借鉴的不是某个大框架，而是 3 个已工程化的机制族**：
   - **llama.cpp `llama_moe_cache`（2026-12 已合入主线）**：CRF（combined recency/frequency，半衰期 128 token）+ 多级 LRU/直读环 + in-graph/设备侧查找填槽 + side-stream 异步填槽 + `cpu_share`（CPU 分担 miss，设备侧 carry 保证比例）。它把“通用 MoE 缓存”做成了生产级状态机，但 hy4 已有静态热表+CPU 冷池+双卡分片，不能整体照搬；应借它的 **淘汰/晋升策略、CPU 分担、直读环、预热**。
   - **Strata（面向 Hy4-Flash/AMD 的专用引擎）**：`ForesightSwap`（近期 miss/路由器前瞻预取到少量 VRAM 槽）、`RouterLookahead v2`（用当前层 shared 输出预测 L+1/L+2 top-k）、`AsyncPromo`（热密度+迟滞+冷却+prompt 预热+分轮平滑预算，零阻塞异步晋升）、`CpuMoeMissPool`（按实测链路/CPU 速度自校准 PCIe DMA 与 CPU 分担比例）、`EXPDEC`（分组专家激活在 LDS 中暂存，逐位一致）、`DISJOINT_ADAPT`（禁止两卡重复驻留同一专家）。这些文件名和注释本身就是最贴近本机的优化清单。
   - **KTransformers / ik_llama.cpp**：KTransformers 的 `frequency` 与 `dynamic-expert-update` 在低 GPU 专家比下显著优于 uniform/random（其 Qwen3-Next 80B 4×4090 10% GPU 专家：random 56.63、uniform 56.57、frequency 58.60、dynamic 70.22 tok/s；20%：58.75→61.92→74.73），说明**动态专家放置**在真实多请求负载上确有高上限；ik_llama 的 `--moe-cache-cpu-share`、CPU 侧 combine、`--prefetch-experts` 修复（80GB IQ4_XS / i9-14900F / 64GB：2.79→5.47 tok/s）则证明“少拷贝/正确预取”本身就是倍级杠杆。
2. **但对 hy4 的单序列 4K/Agent 场景，不能盲目上动态换入**：我用仓库真实路由 trace 做了离线回放（见 §4），**同显存总槽位下**，简化的近期 miss/前瞻槽位池对 K4/K8 冷面板只降约 1–4%（F=2–8/层/41 层），朴素在线换入策略甚至多数退化；原因是每块 3.65 MB 面板 H2D 成本约 0.15–0.30 ms（PCIe 4/3），而一次 CPU 冷读 DDR 约 0.08–0.09 ms，**一次搬入至少需要未来 2–4 次 GPU 复用才回本**，静态 profile 已经吃掉了大部分重复性。
3. **hy4 已经领先/对齐通用框架的部分很多，不要重复造**：静态 profile+动态 morph、VII P2P 直写、CPU 冷池并行、异步 Engram producer、MADV_HUGEPAGE/hipHostRegister、CPU 侧合并冷专家 partial、系统 57GiB/768MiB 守卫等已经存在。剩余最大杠杆仍是：① 稳定 Engram 长尾；② 9070 XT 有效带宽（P/H/D 单臂）；③ 新 GGUF Q3_K_S 带来的 **−20GB 骨架/腾出 RAM** 与冷专家字节压缩；④ 服务契约/长上下文安全。

## 2. 社区框架机制清单（按对本机价值排序）

### 2.1 llama.cpp `llama_moe_cache`（主线 2026-12 新合并，直接相关）

关键 PR/文档：#33248（disk-backed host cache）、#34267（在 graph 内计算 CPU share）、#34577（in-graph lookup 在 pin 之后决定）、#35301（cache warmup）、#35385（env 文档）、#35512（shared expert 与 cache fill 重叠）、#34310（pipelined quantized MoE MMQ）。设计文档 `docs/moe-cache.md`。

- **CRF 淘汰策略**：`src/llama-moe-cache.cpp:49-57`：每个专家维护 CRF，按 token 衰减、半衰期 128、0–7 共 8 个频率类；每类一条 LRU；victim 不在当前 plan 内且 `age / 2^class` 最大；cache 满后 **CRF 最低的 miss 留给 CPU**（cpu_share 用 `carry` 分数累积保证比例精确，不是简单取整）。
- **两级缓存**：`GGUF/文件 -> host RAM tier(pinned，可 pageable 降级，最多 512MiB 分块) -> device cache`；host tier 未命中用 8 线程 O_DIRECT 读入 pinned ring（64MiB/GPU），哪个 slot 读完立刻上传；显存双向 LRU。
- **设备内查找/填槽**：小 ubatch（≤8 tokens）在 CUDA/HIP graph 内做 lookup/fill，副本在侧流异步执行；shared expert 被 hoist 到 join 之前，与 cache fill 重叠（#35512：Qwen3.5 35B 上 +1.3–1.4%）。#34577 的实测反例：host slot-map 路径在 RTX 2070 上只有 24.3 tok/s，而 cache off 41–43 tok/s；修复后走 in-graph 路径才恢复收益——**每层 host 往返很贵**。
- **预热**：上下文创建时按层从前到后填充 cache（可用 `LLAMA_MOE_CACHE_WARMUP=0` 关），降低首请求 TTFT。
- **对我们**：hy4 无 SSD 专家层、热表静态且已按域训练，**不要导入两级 cache 整体**；但 `promote_vii` 可升级成 CRF/半衰期/分级 LRU/冷却的版本，并在未来任何动态/Foresight 路径里采用 **carry 式精确 CPU share** 和 **in-graph/设备侧 slot 决策**，避免每层再加一次 host 同步。Engram 的 SSD 读取也可借鉴 host-tier 的“O_DIRECT ring：谁先读完谁先 feature/上传”和 warmup。

### 2.2 Strata 专用引擎（AMD/Hy4 生产经验）

Strata 仓库 `engine/include/strata/core/` 中与 hy4 直接相关的头文件/文档：

| 机制 | 文件/证据 | 对本机的启示 |
| --- | --- | --- |
| **ForesightSwap** | `foresight_swap.hpp` | 每层每卡少量 VRAM 槽独立于缓存，用独立 copy stream 填近期 miss；只有 copy landed 才在第 N 轮使用，未 land 就仍走 CPU；按完成窗口数做深度保护（默认 depth=4），有 `STRATA_FS_BUDGET`（每卡每窗口拷贝数，默认 32）与 admit 门槛；`predict()` 允许 router lookahead 提前填。 |
| **RouterLookahead v2** | `router_lookahead_v2.hpp` | 用当前层 post-attn residual + shared expert 输出构成 `x_pred`，把 RMSNorm gain 折进 router 权重，预测 L+1/L+2 top-k；只预取、不改变真实 router 结果；最新提交覆盖旧任务 mailbox（不丢弃最新）。 |
| **AsyncPromo 零阻塞晋升** | `async_promo.hpp` | 候选/受害者按 **heat/字节密度**、迟滞 `admit_margin=1.25`、最小热度 2、冷却 2 轮、prompt 路由热启动（权重 0.5，上限 +6）；每轮平滑预算（C1 全量，batch 越大上限越低），在 adapt_stream 上 fence 后排队，非阻塞 event query 落地；避免一次性 192 专家复制造成 15–35ms stall。 |
| **CpuMoeMissPool 在线自校准** | `cpu_moe_pool.hpp` | 按 runtime `pool_frac` + 测得 pinned H2D 带宽（`link_gbs`）+ CPU 池速度在线校准 `pcie_frac`：≥20GB/s 快链在 link≥0.8×R_cpu 时跳到纯 DMA；≥10GB/s 慢链可切换纯 DMA；份额夹在 [0.10,0.95]；要求连续 2 次慢读数才切纯 DMA，并每 256 次重新探测，避免瞬时内存压力永久关掉 CPU；batch rows>staging_cap 时不放弃 CPU workers。 |
| **DISJOINT_ADAPT** | `docs/DISJOINT_EXPERT_CACHE.md` | 双卡时禁止主卡晋升 helper 已持有的专家；文档记录曾观察到 1900–2000 个重复槽位，开启 ownership guard 后某 32K JSON 任务生成 81.5→94.1 tok/s（+15.5%）、请求 12.997→11.417s。 |
| **EXPDEC** | `docs/EXPERTDEC.md` | verify window 内按 expert group 把激活条目一次暂存到 LDS（4 条一组、无 bank conflict、scale 预转 float、支持 R 行/lane、rb 行/block），权重/累加顺序逐位不变；RTX 2080 Ti gate/up kernel T=1..4 降 11/20/22/23%，端到端 +1.1%（该场景专家核只占 20% 关键路径）。 |
| **PLE 常驻策略** | `docs/AMD_HIP.md:478-496`、`ple_residency.hpp` | 26.8GiB PLE 表在有 RAM 时驻留：32GB R9700/IQ3_S 上 8K prompt 2045→2506 tok/s（+22.5%），32K 2522→2754（+9.2%），decode 不变、答案 md5 相同；但同时要按 PLE+专家 arena+headroom 整体准入，避免 pinned arena 抢光锁页额度导致加载失败。 |
| **pcie_frac 实测** | `AMD_HIP.md:487-494` | 在 RDNA4 32GB R9700 上，解码 miss 的 PCIe 比例默认从 0.55 降到 0.15（更多交给 CPU 池）：8K decode 86.1→94.6（+9.9%），32K 67.2→84.4（+25.6%），64K 69.1→72.3（+4.7%）；短聊天 84.4→93.2（+10.4%）。说明 **CPU/PCIe 分担必须按机型和上下文靠实测决定，不能套固定比例**。 |
| **shared-expert 侧流开关** | `AMD_HIP.md:295-311` | 只有在 CPU 等待暴露时 fork shared expert 到侧流才划算；当专家全驻 GPU 时额外跨流依赖在 R9700 上反而 43.4 vs 62.9 tok/s（−31%）。要按本机实测/上下文动态开关，而不是默认常开。 |
| **ROCm 注意** | `AMD_HIP.md:280-291,425-444` | 大块 pinned host 分配可能失败；可选 mmap/pageable；gfx103x SVM DMA 风暴可设 `GPU_PINNED_MIN_XFER_SIZE=1MiB`（非 gfx906/1201 直接结论，但提示 pin/页表风险）；`MemoryHigh` 会把 page cache 计入，mmap 用 `MemoryMax` 而非 MemoryHigh。 |

**Strata 与本机的差异**：它是完整专用引擎（C++ 源码在 `engine/`），支持多卡/多 slot/多量化格式，且很多开关绑定自己的 pack 格式；我们只借策略和内核结构，不引入其架构依赖。`DISJOINT_ADAPT` 在 hy4 当前 A0/B25 里 `Placement::owner[l][e]` 是单 owner（−1/0/1），天然不重复驻留——**这是一个已达成项，不要误立项**。

### 2.3 ik_llama.cpp（llama.cpp 性能/kernel fork）

- `--moe-cache-mib N`：GPU cache for host MoE experts（PR #2644，移植自 llama.cpp 动态分配思想，适配不等显存双卡 `-ts`）。
- `--moe-cache-cpu-share N`（PR #2883）：cache 满后按比例把 miss 交给 CPU 而不是上传，命中仍在 GPU；作者称对 GLM5.3/DSV4 有稳定收益，对某些模型无收益——**必须实测**。
- **CPU combine 留在 CPU**（PR #2901）：`-ot 'ffn_.*_exps=CPU'` 时在 CPU 做 MUL_MULTI_ADD，而不是把每个专家输出拷回 GPU；2048-token ubatch CPU→GPU 拷贝 9.4GB→1GB，pp2048 约 +20%（PCIe 3.0 x16）。**hy4 已经做到**（`routing.cpp` 冷池汇总为单 partial 再 merge），验证了现有设计方向。
- `--prefetch-experts`（PR #2667 修复）：仅对 CPU-only graph/正确 ids 做按需专家预取，避免过读；80GB IQ4_XS 在 i9-14900F/64GB 上 2.79→5.47 tok/s。对 hy4 的 Engram O_DIRECT 或未来 mmap 冷专家层，可按已知 route ids 做类似精确预取，不要无脑整表预读。
- `--fused-indexer-topk`（PR #2098）：DSA indexer top-k 专用融合算子，CPU-only 长上下文 prompt 提升大、TG 较小；hy4 长 Agent 已有 DSA/IndexPool 优化（L79），可参考其融合思路但 4K 主场景收益有限。
- `--smart-expert-reduction`（Kmin,t）/`--merge-up-gate-experts`/Hadamard KV 等：hy4 已有动态裁剪与 W4 合并；Hadamard KV 可作为未来更低比特 KV 的质量保护候选，但需独立质量门。

### 2.4 KTransformers / PowerInfer / vLLM / SGLang / TensorRT-LLM / ExLlama

- **KTransformers**：CPU-GPU 专家调度提供 `uniform/frequency/front-loading/random` + `dynamic-expert-update`（prefill token 阈值触发重分布），其 4×4090 多请求基准显示低 GPU 专家比例下 dynamic 明显高于静态（数值见 §1）。对 hy4 的启示：静态 profile 已实现 `frequency` 的基础版；`dynamic` 更适合**混合域/多请求服务**，而不是单请求短 4K；如果做，优先接在现有 VII shadow 路径上并加 prompt 预热/冷却/平滑预算，先用真实 trace 回放验证。
- **PowerInfer**：热/冷 FFN 神经元或专家级 offload + 激活预测器；粒度比专家更细，但 hy4 已有 gate-first、块复用、动态裁剪等路由级优化；只借“预测器+GPU 预算分配”思想，不把神经元稀疏声称套到 Hy4 MoE。
- **vLLM / SGLang / TensorRT-LLM**：主战场在 NVIDIA 多请求高吞吐（fused MoE/continuous batching/EP/FP8/FP4/PagedAttention/RadixAttention）；对单序列 32GB 双 AMD 混合 60GB RAM + SSD Engram 不适用。可参考 **SGLang HiCache/LMCache 分层 KV（GPU→CPU→SSD）** 思路：如果长上下文 Q8 KV 占用 VRAM，可把冷 prefix KV 放 RAM/SSD 换取更多热专家槽，但当前 L64 94K 硬死机未闭环，先不碰高压长上下文。
- **ExLlamaV2/EXL2**：per-layer mixed-bit 量化（2–8 bpw）与 Marlin 4-bit 内核；无法直接用于 RDNA4/AVX2 双异构路径，但其“逐层/逐张量混合精度”已被 ISTA-DASLab GSQ-RCO Q3_K_S 证明在官方评测里可做到接近 base 的质量（Q3_K_S 3.5 bpw），这就是新 GGUF 路线值得借鉴的核心。

### 2.5 内核/流水线细节（可直接对照 hy4 HIP）

- **llama.cpp #34310 CUDA pipelined quantized MoE MMQ**：两阶段 cp.async pipeline 重叠权重/激活加载与乘加；tile 按 expert 顺序遍历让相邻块在 L2 复用专家权重；按每个专家平均 token 数选择更宽 tile；支持 Q4_K/Q5_K/IQ4_XS + Q8_1 激活、fused gate/up SwiGLU。**思路可迁移到 hy4 `prefill/turbo.hip`/`target/ops.hip`**：预取下一 g/下一 expert 的权重到寄存器/LDS、按 expert 顺序调度提高 L2 命中、按验证窗口 m 分布选 tile 宽。RDNA4 无 NVIDIA cp.async 同名指令，需用 HIP 实际可用的异步加载/双缓冲，先在微核测。
- **llama.cpp #33745 Vulkan fused MoE kernels**：融合 gate+up、down+expert sum。hy4 的 `moe.hip::project<B,Down>` 已融合 gate/up 双输出；down 后仍需按 route 权重合并（`combine`），可试把 down 输出写入并做原顺序加权归约（注意保持 FP32 加法树/逐位一致），但收益量级很小（合并读取 batch×16×1536×4≈786KB at batch8），不要优先于 P/H/D。
- **Strata EXPDEC**：在专家分组内把激活条目暂存 LDS，避免每条目重复分散读 q8_1/激活块；hy4 `project<B,Down>` 每 lane 对每个 route b 从 global 读 8 个 float 激活（FP32、连续、易被 L1/L2 命中），与 EXPDEC 的 Q8 scattered 场景不同，收益可能小；仍建议做一个只影响 `project` 的独立微核，测 B=1..8 的 gate/up/down；要求逐位一致（同树同 FMA）才保留。
- **llama.cpp 近期 HIP PR**：#33411 improve mmq-few + CDNA、#32224 few-row MMQ WMMA RDNA3.5、#32741 RDNA3/4 sparse tile fattn mask、#32930 MMA FA on RDNA、#34507 RDNA3/4 narrow-N int8 tiles、#35322 batch small rows into staged upload chunks、#35594 reuse NVFP4 decoding across MMVQ columns。与 hy4 的 W4/FP6/WMMA 定制方向一致，说明**针对小批/短 K 用 WMMA tile、按上传尺寸合批**是社区共识；但我们的 RDNA4 W4A8 已经是自研高点，不要引入通用 MMQ 替代。

## 3. 映射到 hy4-infra 的具体代码落点

| hy4 现有位置 | 机制 | 候选动作 | 风险/门槛 |
| --- | --- | --- | --- |
| `engine/core/expert_morph.hpp:49-69` `promote_vii` | 当前仅按窗口 `hits>=3` 选 cold、只换 idle VII 槽 | 升级为 Strata AsyncPromo + llama.cpp CRF：衰减半衰期 128 token/8 类 LRU、热密度（heat/bytes）、`admit_margin 1.25`、`min_heat 2`、冷却 2 轮、prompt 路由热启动（+0.5 权重、+6 封顶）、平滑每轮预算；保留 `--profile`/`HY4_PROMOTE_VII` 默认关闭 | 搬入成本 0.15–0.30ms/panel vs 省 0.08ms/panel；至少 2–4 次未来命中才回本；先用 routes.npz 回放+ABBA；默认关闭 |
| `engine/core/expert_plan.hpp:61-88` `vii_shadows` / `tier_loader.cpp:1009-1540` | 已有 shadow 槽与异步 promote 基础设施 | 可加少量 ForesightSwap 专用槽（不抢静态热表）；先仿真 F=1/2/4 得出冷降幅，再决定是否分配 VRAM | 同容量下 K4/K8 仅 0.5–4% 冷降；不要把其当主杠杆 |
| `engine/target/memory.cpp:114-170` Engram producer | 已用 `std::async` + AIO 四站 | 借鉴 llama.cpp host-tier 的**常驻 worker + 读完即处理/特征化（乱序 ready 按原 slot 发布）**；E0/E1 已在 R16 设计中。新 Q3_K 若腾出 ~15–20GB RAM，可做受控 Engram 热页/特征 LRU（先 shadow） | 必须保持 `FirstSite` 快照/回填顺序与错误语义；不能挤占 768MiB/2GiB READY 余量 |
| `engine/target/routing.cpp:345-541` fast A0 dispatch | 已 overlap shared、先发 VII、CPU 冷池合并、P2P 直写 | 若加任何动态填充/前瞻，把 slot 查找和 fill 决策尽量放设备侧/in-graph，copy 走独立流，CPU 分担按 carry 精确比例；维持 CPU 单 partial | host 往返会吃掉收益（#34577 反例）；任何新等待必须计入 `router_us`/wall |
| `engine/target/routing.cpp` / `expert_plan.hpp` | hy4 owner 单卡单一宿主，已无重复槽 | 无需 DISJOINT_ADAPT；新增 shadow/前瞻槽时保持“不晋升另一卡已持有专家”的实时检查 | 否则会重蹈 Strata 1900–2000 重复槽 |
| `engine/kernels/moe.hip:8-54` `project<B,Down>` | 热专家 gate/up/down W4 内核，激活从 global 按 route 读 | 微核对照：EXPDEC 式每 expert 组激活 LDS 暂存（4 条一组、R 行/lane、原加法树），仅 gate/up 先试；要求逐位一致 | 先测 B=1..8 微核；hy4 激活连续 FP32 可能已被缓存，收益可能远小于 Strata 的 Q8 scattered 场景；不达标即弃 |
| `engine/target/ops.hip` / `prefill/turbo.hip` | P-cross/H-flat/D-W8 等 kernel | 继续按 Astra R15/R18 单臂；参考 #34310 的 expert-order tile/L2、按 m 选 tile 宽 | 注意 VGPR/spill/尾波；不能牺牲数值树 |
| `engine/server` | 对外契约 | 采样参数/`tool_choice` 目前被静默降级（R18） | 生产上线前必须实现或显式拒绝；通用框架也不会替我们修这个 |

## 4. 本地 trace 离线验证（真实 `routes.npz` 的结论）

数据：`tracks/hotset/routes.npz`，40 train/20 held-out 请求（code/zh/en/math/chat 各 4 条），A0 静态 profile（global/code）真实槽位 `1610,4150`、`1250,4150`、`704,4370`。脚本在本地工作区 `sim_foresight.py`/`sim_adaptive*.py`（仅 CPU 回放，不是实机）。

### 4.1 ForesightSwap 式近期 miss 池（同显存总槽位）

- 做法：每层 F 个槽作为 LRU 近期 miss 池，其余静态热表槽位等量减少（总槽位不变），窗口 K=1/4/8 非重叠验证。
- 结果（global profile，1610/4150）：
  - K=1：F=1/2/4/8 分别降低冷面板 3.3/6.4/11.8/19.1%；
  - K=4：仅降 1.0/1.9/3.5/6.8%；
  - K=8：仅降 0.5/0.9/1.7/3.4%。
- code profile 趋势相同但冷降幅略高（K4 F=4 约 4.0%，K8 约 2.3%）。**结论**：在 L80 的 K4–K8 投机窗口下，同容量 Foresight 池收益很小；只有 K1/长输出（Agent）或额外空闲 VRAM 时才值得做，且必须先经过该 trace 回放。

### 4.2 朴素动态专家换入（同槽位，全表衰减+置换）

- 简化策略：每窗口/每若干窗口按累计衰减热度把冷门专家换入；K=4 时 B=32/128 的冷面板变化 −4.3%/+0.6%（多数退化），K=8 退化 3–6%；仅在 K=1 每窗口 B=32 这种极端高频换入下才看到约 19% 冷降，但换入次数达数万次，按 3.65MB/次与 PCIe 成本算不一定净赚。
- 说明该简化策略未实现 Strata/llama.cpp 的冷却、迟滞、CPU share、设备侧查询等成熟机制，不能据此否定它们的工程实现；但明确说明：**不要把“动态专家缓存”当免费午餐，静态 profile+域 morph 仍是当前基线；任何动态方案必须把 H2D 成本与未来命中一起建模，并在真实 trace 上过门槛。**

## 5. 建议实验顺序（不改变主线冲刺）

- **P0（先封板，不与社区路线并行上机）**：完成现有 L80/L80b 的稳定验收、Engram E0/E1、Z-price/ClockFree、L64 防护和 P/H/D 单臂；所有实验固定 SHA/模型/槽位/核心数，A/B/B/A。
- **P1（低风险、可离线先验证）**：把 `promote_vii` 的晋升策略升级列为独立实验分支（默认关闭），先用 `routes.npz` 回放（含冷却/迟滞/CRF/prompt 预热）测冷降和换入字节，再上机跑 4K/Agent 对照；必须把 H2D 时间计入后才接受。
- **P1（微核）**：在 `engine/kernels/moe.hip` 做 EXPDEC 式 LDS 激活暂存微核（gate/up 先行，逐位一致），以及 #34310 式 expert-order tile/L2 预取微核；只有微核和端到端都净正才保留。
- **P2（新模型路线）**：Q3_K_S 完成后，用 llama.cpp 主线 + `--moe-cache-fit`/`--moe-cache-cpu-share`/`--moe-cache-host-mib`（以及 #35929 分支体验 DFly）跑基线；同时记录其 `llama_moe_cache` 实际命中/CPU share/PCIe 流量，作为自研动态缓存的调参参照。若侧生路线证明内存/质量有优势，再启动“Q3_K_S 冷专家格式/内核移植”预研。
- **P2（Engram/RAM）**：若 Q3_K_S 或其它优化释放 ~15–20GB RAM，先做受控 Engram 热行/特征 LRU + 更早首站预发，量 TTFT/尾延迟；Strata 的 PLE 全表驻留（+22.5% @8K prompt）说明 prompt 读取价值可能大于 decode，但 hy4 表 126.72GB 无法全驻，只能做部分缓存并严格限流。

## 6. 参考链接

- llama.cpp MoE cache 文档：https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- llama.cpp PR：#33248、#34267、#34577、#35301、#35385、#35512、#34310、#33745、#35929（DFly，open）、#34315（PLE cache，open）
- Strata：https://github.com/Niko1221/Strata （`docs/AMD_HIP.md`、`docs/DISJOINT_EXPERT_CACHE.md`、`docs/EXPERTDEC.md`、`engine/include/strata/core/{foresight_swap,router_lookahead_v2,async_promo,cpu_moe_pool,expert_cache,ple_residency}.hpp`）
- ik_llama.cpp：https://github.com/ikawrakow/ik_llama.cpp （PR #2644、#2883、#2901、#2667、#2098；`docs/parameters.md`）
- KTransformers CPU-GPU Expert Scheduling：https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/experts-sched-Tutorial.md
- PowerInfer：https://github.com/SJTU-IPADS/PowerInfer
- 本项目既有研究：`R-astra-24h.md`、`R-terra-24h.md`、`F1-live-profile.md`（归档 `_archive/untracked-docs/docs/research/`）；前一份审计 `AUDIT-2026-12-30.md`。