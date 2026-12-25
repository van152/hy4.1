# R1 Wave 3 · 9070 XT PCIe、DFly2.1 接受长度与前缀复用

> 2026-12-25 CST · 基线 `hy4-infra main@d50dcf8`。本轮只读 `oak-direct` 的 PCI 配置视图、内核日志、存储拓扑及 L1 源码；**未运行 GPU 命令、未跑新 DMA/推理/服务测试，也未改 BIOS、插槽、驱动或远端文件**。L1/L2 是已有实测，公开 AL 是 SGLang 在 NVIDIA 平台的测量，以下的容量、计时上界和 serving 方案不是本机端到端实测。

| 需要决定什么 | Wave 3 结论 |
|---|---|
| 9070 XT 能否靠软件从 6.5 升到 20–25+ GB/s？ | **当前接法不能。** 卡内链路显示 Gen5 ×16，但主机路径经过 MSI X570 的电气 ×4 下槽且芯片组上行也是 Gen4 ×4；Linux 报 **63.012 Gb/s**。L1 满尺寸双向数字约为物理线码上限的 **83%**。要验证 20–25 GB/s，应在批准的维护窗口把 9070 XT 移到 CPU 直连 Gen4 ×16，再对拍；代价是 VII 降到 Gen3 ×4。 |
| 是否现在开固定 7 候选 DFly？ | **不要默认开。** Hy4.1 INT4 公开 GSM8K AL **3.52**，B300 8 条技术提示 **2.85**，均非本机 trace；未找到可核验的 Hy4.1 coding/chat 分项。L2 的 V=8/K8 在低重合路由下价格过高；先量 target-only 和真路由，再按每轮成本/已提交 token 决定 V。 |
| 长 prompt 与多轮最先省什么？ | **复用已完成且可恢复的精确前缀，而非让每轮重新读 Engram 和冷专家。** 冷 prefill 采用有界 chunk、四项因果 IndexPool 与按层 deadline 的 Engram 页 AIO。缓存同时保全 DSA MLA、SWA 窗口、IndexPool 残组、末两 token 与 MRoPE；只发布完成的 checkpoint，SSE 只接已验提交。 |

## 1. PCIe：6.5 GB/s 已由物理路径解释

### 1.1 把 endpoint、插槽和上行分开看

只读证据：DMI 为 **MSI MPG X570 GAMING PLUS (MS-7C37)，BIOS A.P1**。MSI 手册规格的 `PCI_E1` 对三代 Ryzen 是 Gen4 ×16，`PCI_E3` 外形 ×16、**电气 ×4**；不是两条 CPU ×8。以下 BDF 来自 `lspci -D -t`、`lspci -D -nn -vv -s <BDF>` 与 sysfs realpath、`{current,max}_link_{speed,width}`，省略域 `0000:`。[检索到的 MSI 手册规格页][msiman]

| 路径（CPU → endpoint） | 已观察事实 | 对应插槽 |
|---|---|---|
| `00:01.2 → 20:00.0 → 21:01.0 → 23:00.0 → 24:00.0 → 25:00.0` | CPU→X570 的 `00:01.2 / 20:00.0` 当前 **16 GT/s ×4**；芯片组下行 `21:01.0` 能力 **16 GT/s ×4**，到卡的 switch upstream `23:00.0` 本次空闲快照为 **2.5 GT/s ×4**；`24:00.0 / 25:00.0` 为卡内 **32 GT/s ×16**。显示端点是 Sapphire RX 9070 XT `1002:7550 / 1da2:e490`。 | 9070 XT 对应 **PCI_E3** |
| `00:03.1 → 2d:00.0 → 2e:00.0 → 2f:00.0` | CPU root port `00:03.1` 能力 **16 GT/s ×16**，卡的 upstream `2d:00.0` 能力 **8 GT/s ×16**；两者空闲快照均 **2.5 GT/s ×16**。卡内 `2e:00.0 / 2f:00.0` 是 **8 GT/s ×16**，显示端点 Radeon VII `1002:66af`。 | Radeon VII 对应 **PCI_E1** |

`journalctl -b -k` 报 `pci 0000:25:00.0: 63.012 Gb/s available PCIe bandwidth, limited by 16.0 GT/s PCIe x4 link at 0000:00:01.2 (capable of 504.112 Gb/s with 32.0 GT/s PCIe x16 link)`。Linux 的 `pcie_bandwidth_available()` 沿父链逐跳取最弱链路，不等同于 `lspci` endpoint 的内部链路。**空闲 2.5 GT/s 不代表 L1 历史测量在 Gen1**：就算无协议开销，Gen1 ×4 / ×16 也仅 1.00 / 4.00 GB/s，解释不了已有测量。负载同步链路采样并未执行，不把空闲降档归咎于某个 ASPM/驱动设置。[Linux PCI 路径评估][linuxpci]

| 单方向，十进制单位 | 线码后上限，未扣 TLP 等开销 | L1 pinned H2D / D2H | 测量 / 上限 |
|---|---:|---:|---:|
| 当前 9070 XT，Gen4 ×4 | 7.877 GB/s | 6.5056 / 6.5624 GB/s | 82.6% / 83.3% |
| 当前 Radeon VII，Gen3 ×16 | 15.754 GB/s | 14.1751 / 14.2759 GB/s | 90.0% / 90.6% |
| 换位后 9070 XT，若训练到 Gen4 ×16 | 31.508 GB/s | **未测** | 20–25 GB/s 对应约 63–79%，有物理余量，非保证 |
| 换位后 Radeon VII，若训练到 Gen3 ×4 | 3.938 GB/s | **未测** | 不能保有 14 GB/s |

计算按 `GT/s × lanes × (128/130) / 8`（Gen3–5，每方向）；PCIe 为全双工，不能用 H2D+D2H 和单方向上限比。模式切换不增加焊死的电气 lane；本机 3900X/主板不因 9070 XT 标有 Gen5 而提供 Gen5 CPU 插槽。

### 1.2 已有测量为何不是 pageable 或 BAR 大小假象

- **核对了远端的原文件。** `/mnt/z/aiproject/hy4-infra/wt/L1-memory-tier-loader/engine/core/measure.cpp` 和 `tier_loader.cpp` 的 SHA-256 分别以 `7c8244cf3b383a91…`、`45a84665f5d6746a…` 开头，与本地 `e4037c48dd0a8ece33e545c915e57153c8a4a75d` Git blobs 一致。见 [L1 ledger](../../control/ledger/L1-memory-tier-loader.json#L45-L48)、[bus()](../../engine/core/measure.cpp#L256-L282)、[Pinned](../../engine/core/tier_loader.cpp#L188-L193)。两个 **64 MiB** host buffer 真正用 `hipHostMallocPortable`；每卡 `hipMalloc`，每方向 1 次热身、16 次串行同步 `hipMemcpy`、末尾 device sync，墙钟计十进制 payload GB/s，最后 `memcmp`。没有计入 pageable bounce、磁盘、CPU 造数据或 kernel MoE。未采传输引擎事件；这不是双向并发成绩，也不证明每次一定走某一 SDMA 引擎。
- **ReBAR 能力 ≠ 当前窗口 ≠ PCIe 吞吐。** 普通用户的 `lspci -vv` 对扩展 capability 显示 access denied；sysfs 足以复核：两卡 BAR0 实际均 **256 MiB**；BAR2 **2 MiB**；`resource0_resize=0000000000007f00` 表示支持 BAR0 256 MiB 至 16 GiB 这组大小，非当前值。没有证实 BIOS 开关位置；也没有写 resize。大 BAR 主要改变 CPU 可映射 VRAM 的窗口，不会把 ×4 变 ×16；VII 在同为 256 MiB BAR0 下跑到 14.28 GB/s 也反对“这就是 6.5 上限”的解释。[Linux ReBAR sysfs ABI][pciabi]
- **DMA 仍可 A/B，但先按拓扑分流。** AMD [HIP pinned host 内存][hipmem]与 [ROCr 环境变量][rocr]区分 portable/mapped/WC；ROCr 默认 `HSA_ENABLE_SDMA=1`，`HSA_ENABLE_PEER_SDMA` 关注 D2D，不是 H↔D 旋钮。查到的 [9070 XT PCIe issue #121][loong] 是 LoongArch/3B6000 的训练问题和另一套拓扑，不能当作此 AMD 主机存在 SDMA bug 的证据。公开资料未找到与本机症状和链路匹配的 gfx1201 HIP pinned 缺陷；**不排除**换到宽链后有额外软件瓶颈，但无需用它解释现在的结果。
- **模型盘也接在两条不同路径。** `/mnt/z` 的 dm volume 的两条 slave 是 `nvme0n1`（CPU 直连 `01:00.0`，16 GT/s ×4）和 `nvme1n1`（X570 `22:00.0`，8 GT/s ×4）；后者与 9070 XT 共用 X570↔CPU 上行。NVMe 读与 GPU D2H 主要同向，读盘后 H2D 主要反向；仍共享 PCIe 事务/DDR，且队列和联合延迟会变。不要把空载的 46.44 GB/s DDR、两卡 DMA 和 SSD 读速简单相加。

### 1.3 工程决策与唯一值得做的复验

1. **本轮不换槽、不改 BIOS/ASPM/IOMMU、不写 BAR。** 现配置继续把 RAM 冷专家留给 AVX2，GPU0 做高驻留复用或小 payload，优先让权重常驻；按 BDF/UUID 绑定 role，不写死 HIP ordinal。单一个 3,649,536 B 专家的纯复制在 6.5056 GB/s 约 **561 µs**，即使有 25 GB/s 仍约 **146 µs**（未计同步和 GPU 计算）；L2 已知不能靠同步逐专家导入解决冷尾。
2. **要求 9070 XT 大流量才考虑换位。** 要有批准的停机窗口，先验证 9070 XT 进上槽的长度/厚度、冷却、电源和下槽 VII 兼容；用现位与换位做一变量 A/B，重建 BDF 映射，再看 boot/负载 PCIe 链路。保留 VII 直连的收益、下槽的 I/O/显示成本和 L1/L2 compute 路径，比较总关键路径，不为 9070 XT 单卡成绩牺牲混合吞吐。若两卡都需宽链路，应选明确提供 CPU 双宽插槽的平台；Gen4 ×8 自身也只有 15.75 GB/s/方向。
3. **获准后的最小测试矩阵**：锁外只读链路，锁内重跑相同 64 MiB×16 sync 对照和大块单流 `hipMemcpyAsync` + 末 event；按 BDF 同步记录两端链路、wall/event、完整性和抖动。仅在宽链训练无误而仍异常时，才单独对比复制大小（例如 1/16/64/256 MiB）、pinned Default/Portable/Registered 与 pageable 对照、H2D-only WC、`HSA_ENABLE_SDMA=1/0` 独立进程、默认 copy queue vs [AMD RBT][rbt]。先空载，再加一项 NVMe/D2H/CPU 活动。一次只变一个因素；不把 SDMA 禁用当修复，不用驱动替换作第一步。**本轮这些均未执行。**

## 2. DFly2.1：实测 AL、口径与本机开关

### 2.1 读到的 Hy4.1 实测（截至 2026-12-25）

下表是 [SGLang Day-0 部署档案][sgcook] §2.3、§2.6 的报告值，均为 **Q=7、V=8、greedy**。Q=候选草稿数；V=目标模型验的行数，含已有 anchor。BF16 是该配方的 target 类别（Engram 有 FP8 方案）；INT4 W4A8 工件还有 FP8 draft/private head 等，不是全模型 FP8；NVFP4 也不是 FP8。

| 任务与条件 | 平均接受长度（来源原值） | 证据边界 |
|---|---|---|
| **GSM8K 数学推理**前 200 题，8×H200，温度 0、并发 32、新 token 上限 2048 | **BF16 3.57；官方 INT4 W4A8 3.52** | BF16 TP8，INT4 TP8/EP2 Hopper grouped kernel。不是长推理全域，也不是本机 W4A8/AVX2 矩阵。来源含准确率，不用 accuracy 代替同 prompt greedy parity。 |
| **8 条技术提示**，4×B300 TP4，温度 0、最长输出 256、热身前 flush | **BF16 2.85；INT4 2.85；NVFP4 2.97** | INT4 在此回退 Triton W4A16。技术提示不是公布了逐条输入和标签的 chat/coding 基准；另有 NVFP4 1P1D TP2+TP2 **2.98**，策略不同。 |
| **纯 coding / 纯 chat / 32K–256K+ 分桶**，同代 | **未找到可核验 AL** | GB300/H200 的随机流量表有 2K 与 16K 的 TTFT/TPOT 和吞吐，不是按任务/长度的接受长度。检索中文、英文、官方卡、公开部署与社区日志；无发现不等于无人测过。vLLM 配方的 PD 示例还明确用 **5** 个候选，不能混入 Q=7 表。 |

一个实测警示：B300 的 BF16，DFly 把 `bs=1` 的 **165.40 → 247.11 tok/s**，却把 `bs=8` 总吞吐从 **835.91 → 818.56 tok/s**；该 INT4 的 `bs=8` 是 **333.24 → 298.84**。**AL 相同也不能推出相同加速。** 当缺 coding/chat 数据时，仅用上一代 [AngelSlim Hy4-flash-DFly2-B6][oldfly] 选任务：H20 TP8、Q=5、T=0、含 bonus 的 τ，不思考的 MBPP **4.16**、MT-Bench **3.16**，思考开启分别 **3.06 / 2.81**。这是另一套权重/三层 drafter，**不进入 Hy4.1 的性能预算**。[腾讯模型卡][hycard] · [vLLM 部署配方][vrecipe]

### 2.2 把三个计数分别记账

- 固定 SGLang [`spec_decoding_metrics.py:24–71`][sgal] / [`tokenizer_manager.py:4921–4958`][sgalcall] 的请求级 `spec_accept_length = completion_tokens / verify_ct`，是一轮 target forward 的输出进展（**含**目标侧 token，不是“正确草稿数”）；`spec_accept_rate = num_correct_drafts / num_proposed_drafts`，目标单跑轮另有计数，ragged 模式另报 block AL/cap/histogram。公开聚合表未给逐请求原始计数和加权脚本；不以 `(3.52−1)/7` 充当已测接受率，不拿请求均值和跨轮加权均值混比。
- 本机统一 trace：每轮记录 `P, Q, V_exec, cap, accepted_draft_prefix A, new_committed C, next_anchor, terminal, t_draft/t_target/t_sync, U_l(V), DDR/PCIe/SSD bytes, Engram misses`；target-only 轮单列。正常 anchor-lag：已发/未入 KV 的 anchor 加 Q 个 proposal 做验证；写入 `anchor + A` 行，**新发** `A` 个草稿加一个 correction/bonus（后者下轮才入 KV），本轮通常 `C=A+1`；EOS、length、取消用真实 `C`，不重复计 anchor、不承诺每轮 +1。报 `ΣC/轮数`、`ΣA/ΣQ`、`A=0..7` 直方图、按 workload 的 P50/P95 与 `ΣC/Σwall`，不要只留单个 AL 或某次峰值。
- L4 先跑同 W4A8/QDQ 的 target-only 贪心和逐 token 一致性，再由 L3 插入 Q=7 drafter、裁 verifier（不是先改 checkpoint 的 slot 数）。依次验每个拒绝位置、全收、EOS/len stop、并发与回滚。模型的默认 sampling 不等同于 SGLang greedy；`temperature=0` 或 `top_k=1` 做首版，严格 schema/grammar 先关闭 DFly。`A`、`C` 按冷暖缓存、输入长度、采样、`reasoning_effort`、并发和量化分桶。L5 固定 code editing/补全、MT-Bench 风格多轮/工具、GSM8K/MATH/COT 三组及 4K/32K/128K/256K 上下文，记录固定 prompt/checkpoint/template/engine digest、seed、输出 cap、冷暖状态和真实路由，再报分桶 `ΣC/轮数`。
- **晋级条件是省墙钟**：和同一条 trace 的 V=1 比 `ΣT_round / ΣC`（每个新提交 token 的墙钟成本），纳入 draft、目标、合并、同步、回滚与队列。作为敏感性示例，L2 合成低重合 `V=8/U115` hybrid MoE **5.37 ms/层** vs `V=1` **0.857 ms/层**，单该段约 **6.27×**；若它是暴露关键段且工作不变，AL 3.52 不足以抵消。此判断不能替代真路由；重叠、专家 hot-set、V 裁剪会改变比值。服务先 target-only，随后用 [R2 的自适应 V 控制](R2-wave2-breakthroughs.md#1-dfly-controller从置信分数到可执行最优停止规则) 针对实际承载分布重估。[L2 ledger](../../control/ledger/L2-core-kernels.json) · [模型 DFly slot/oracle](../model_spec.md#dfly21-conditional-block)

## 3. 32K–256K+ chunked prefill：先管容量，再管每个 chunk 的暴露时间

### 3.1 每请求容量底线（不含工作区）

沿用 [L0 MLA/IndexPool 合同](../model_spec.md#mla-and-selection)：每 BF16 MLA 行保存 **512 latent + 64 rotated shared key**，不是按 head 展开 K/V。12 层 DSA 要保留全历史，30 层 SWA 每层只留最后最多 512 行。BF16 pooled IndexPool 每 4 个 token 保存各 DSA 层 128 维 group key。长前缀有效 payload 约 **14.25 KiB/token + 16.875 MiB SWA 窗口**（另有最多三个 raw key/层及页元数据）。下表按 Ki = 1024 token，表示两卡或其它存储层合计的**单份表示**，不自动每卡复制。

| 已提交长度 | 12× DSA MLA | 12× pooled index | 30× SWA | 合计 |
|---|---:|---:|---:|---:|
| 32 Ki | 432 MiB | 24 MiB | 16.875 MiB | **472.875 MiB** |
| 128 Ki | 1,728 MiB | 96 MiB | 16.875 MiB | **1.798 GiB** |
| 256 Ki | 3,456 MiB | 192 MiB | 16.875 MiB | **3.579 GiB** |
| 1 Mi | 13,824 MiB | 768 MiB | 16.875 MiB | **14.266 GiB** |

L1 同时满载两卡的物理 sampled headroom 分别约 **788 / 823 MiB**，主存最低 `MemAvailable=3733 MiB`，且 L1 **未**分配 KV、执行 prefill 或启用服务。128 Ki 的上述 payload 连两卡空余之和都超，先改 tier plan、给 KV/scratch/事务/AIO/服务留硬预算；不能用 `hipMemGetInfo`、合计显存或模型 1M 标称代替实际 per-device reserve。32 Ki 是阶段目标，不是原 L1 布局的默认 SLA。多请求还要加独有 suffix 和各 SWA 活窗口；不能以共享前缀为由忽略独立分支。初版不做 KV 量化、整 KV spill/reload 或额外 drafter 长缓存；允许明确拒绝超预算的请求。[L1 物理测量](../../control/ledger/L1-memory-tier-loader.json#L23-L31) · [R2 KV 账](R2-algo-math.md)

### 3.2 推荐执行顺序

1. **调度用工作预算，不只用 token 数。** 借 [Sarathi-Serve][sarathi] 的分段以减少长 prefill 对 decode 的停顿，借 [vLLM V1][vperf] 的 decode 优先、剩余预算给 prefill；加老化配额避免大 prompt 一直饿死。在本机先用小上下文定正确性，扫描 prefill `N=64/128/256/512/1024`（正常切点对齐 4，允许最终短尾）。每次只准入一段长 cold prefill，依据本机可见的 DDR/IndexPool/AIO、显存峰值和 P95 ITL 再扩大，不能套 NVIDIA 文档的 8192 默认/推荐或把 TTFT 优先与 ITL 优先混为一谈。仅在后端支持并验证依赖时做 mixed prefill+decode；V1 也可在 chunk 边界交错。
2. **MLA / IndexPool 按逻辑位置因果推进。** Layer-first 投影和 route/GEMM 成批；用 MLA latent+RoPE 和稳定在线 softmax/分段归约，从所选 KV rows gather，不对历史物化每头 K/V。当请求内 0-based `t ≤ 2047` 时，全部因果历史本就可用，可省这些位置的打分；**仍生成**之后会读的 pooled key，并验证改路径后的归约顺序/误差。超过后每个查询只排名严格较早的完整 group，**top 511 + 当前组的因果前缀**，在 `t=2048` 有 2045 个有效 slots，而非 2048 个全 token top-k。按 group 页 tile 计算 16 头有权 ReLU 分数、先约简 heads，再合并局部 exact top-511（固定同分规则）；已准备的 chunk 未来 KV/组不能提前对较早查询可见。可借 [vLLM DSA prefill/backend 工程][vdeep]、[FlashMLA][flashmla] 的 ragged/融合思路，不能照搬 DeepSeek 的 token 粒度选法、算子或 CUDA 性能。
3. **把查询 tile 与整段 N 分开。** 256 Ki 末端约 65,536 个历史 group；若一次物化 512 个查询的 FP32 reduced score，是 **128 MiB/层**，逐头物化则 **2 GiB/层**，不合 L1 headroom。用例如 32–64 query × 有界 group tile，按设备与内存实测选择，在 tile 内评分、tile 间同序合并，只保留 winner/ID 和必要 workspace。SWA 以“老 511 行 + 当前 tile 的因果前缀”读；不能先把 N 行全部写进 512 槽环再发前几行查询。每次提交清退窗口外状态，跨块保留 0..3 个规范化 index key 和组首旋转位置。L2 的 **1M/558 µs 是单 query selector**，不是 1M prefill 单层时间。
4. **MoE 优先提升同专家批内复用。** 对每层按专家聚合 token，固定驻留、RAM AVX2、显式 GPU；记录 `U_l(N)`、每专家 multiplicity、每层重读 bytes 和同步。用 L1 的 385/512 个 host 专家和均匀独立路由作示例，`N=256` 的预计 union **511.85**，全 41 层近 **57.59 GB** 冷权重（只读一次理想账），在 L1 独立 DDR 46.44 GB/s 下约 **1.24 s/chunk** 的 DDR 时间，没计 compute、I/O 或真实热点。chunk 太短会反复扫 RAM，太长又阻塞解码；先比真实 `bytes/未命中 token` 与暴露时间，不用均匀示例当实测。保留热点提升和无阻塞 promotion 的空间，不在 prefill 时同步送每个 RAM expert。
5. **Engram 以页为单位，按 deadline 异步排队。** 提示 token 已知，四个站点的 16 个 n-gram row 地址不依赖 hidden；CPU 在 chunk 准入时用完整的已渲染 token IDs/上一段末两 ID、按 L0 的 vocab map/hash 先算 lookup。当前为 pad/image-pad/video-pad 时跳过注入，但按 L0 保留 **raw IDs 的真实历史**。把 `(layer, row)` 请求转为 `(file, aligned_page)`，同页合并、跨页收齐再 scatter（只按“地址差 ≤4 KiB”不对），仅在真正邻接且不伤 deadline 时合并请求；优先接下来要用的物理层 **1/11/21/31**，再带下一小段 lookahead。每个站点数据 ready 再消费，其他独立工作可先走。保留 demand miss 路径；覆盖率没收益就缩窗口，不对尚未知的 draft 分支无限预读。
6. **L1 的 gather 只是正确性基线，不是后台队列。** `EngramReader::gather` 同步等 completion，`max_batch=64`、4/8 KiB 对齐直读、没有跨请求页去重。每 token 最多 64 行 / **12 KiB** 有效数据；L1 seeded random **64 行** p50/p95 **611/712 µs**（带 scatter），波动对照 **3.22/6.65 ms**，非受控 RAID 对比。用已测 `read_bytes/reps` 类比无共享的 64 行集合，平均约 **268 KiB/集合**，32 Ki / 256 Ki 冷输入可对应 **8.38 / 67.05 GiB** 读放大情景，**不是实际 prompt trace**。用独立提交/完成队列和池化对齐 staging，起点例如全局 32–64 在途页、每请求受限，扫 16/32/64 后看 P95、deadline miss、coalesced unique pages、页缓存和 lane 峰值；避免对每 token 同步 barrier。处理部分 submit、EINTR/EAGAIN、short completion；取消后丢结果但等已提交 I/O 退场再回收 buffer，使用 request/slot epoch 防止跨请求写回。[L1 gather 源码](../../engine/core/engram.cpp#L14-L95) · [L1 输入与延迟](../../control/ledger/L1-memory-tier-loader.json#L33-L43) · [Linux AIO 提交合同][aio]

**升档顺序**：先 4 Ki/8 Ki 全重算与不同 chunk cut 对拍 `prefill logits / groups / n-gram / position`；其次 32 Ki（已有活跃 decode 与纯 prefill 两档）；预算和 P95 达标再 128/256 Ki。每挡对照 cold、已知精确 prefix hit、同长度错一个 token 导致 miss；量 TTFT（首 token 和首可见正文分开）、ITL、线程/GPU/IO 等待、各设备峰值和真实页复用。SGLang Hy4.1 实机表的 16K 数字是异构之外的 NVIDIA 工作量，不能证实 32K–256K 在这里能跑多快。

## 4. 多轮 prefix cache：只共享能完整恢复的已计算前缀

上游参照：[vLLM APC][apc] 缓存 full block、父哈希/媒体身份/namespace 与 refcount，[hybrid manager][hybrid] 按 full/SWA 的共同可命中边界决策；SGLang [Hy4.1 HiCache][sgcook] §3.2 公布 Unified Radix 支持 `MLA + FlashIndexPool + FlashEngram` 跨层迁移，另有 GB300 的 1P1D needle 用例（并发 8）120/120、L2 命中 86.88%。这是功能/设计参照，不证明我们的 I/O/RAM 足够，也不是聊天前缀命中率。**首版不做整套 HiCache**：进程内、相同 checkpoint/布局、按 tenant 隔离；不默认启用磁盘 KV、双卡整份复制或跨进程广播。

### 4.1 最小数据结构与续跑规则

| 结构 | 合同 |
|---|---|
| `PrefixKey` | 每轮用固定 Jinja **重渲染、重 tokenize** 整个消息树，以 exact ID 比较最长 prefix。共享块 B=64 起步（B 是 4 的倍数，只是缓存块粒度）；`parent + tokens + local media/position metadata` 的摘要加实际 ID/元数据核对。root namespace 为服务端派生的 tenant/授权域 + 模型 revision、adapter、tokenizer/template/processor、KV/cache ABI/数值路径、位置语义等 epoch；同 token 的不同图片/两次视频帧若含在块里必须 miss，记录媒体内容资源摘要、grid、采样/timestamp/布局和放置位置，不能靠 URL 或 IMG_PAD。后续未进入共享前缀的媒体不应使之前纯文本块失效。Conversation ID 只提示查找起点，不是命中条件。 |
| `Checkpoint(P)`，P 是**已执行的 target rows 数** | `[0,P)` 的 **12 DSA** latent+旋转 key 页和 logical slot 映射；**30 SWA** 在该切点最后最多 512 行的 immutable 页 refs，而不是 producer **现在**的 ring。每 DSA split 保留 `floor(P/4)` pooled keys，未对齐私有 cut 要再存 `P%4` raw normalized keys（或等价的无损中间状态）和组首 THW 旋转位置。附末两 **原始 token IDs**（少于两项按模型左 pad）、逻辑长度、MRoPE 三轴/后续 delta。首版只发布文本/媒体结束后的可支持边界，不从一段媒体的中间凭单个 delta 恢复；若未来允许，必须按重渲染的三轴坐标及帧边界验证。Engram 表固定在 SSD，不缓存请求的 hash 未来状态或整表。 |
| `PageLease / Tail` | DSA 和 pooled index append-only，SWA snapshot 用不可变窗口页的引用，新增页写时复制；不能对每个块 memcpy **16.875 MiB** 的 SWA。共享 block map 只指向真正保全全部组件的 materialized turn/prompt checkpoint（不必每个 64 token 都保存 SWA）。先保留上一稳定 prompt 和最近一轮可用切点；短 partial block 可仅保留在被授权的同会话私有 handle，仍验证 exact IDs 和全部 tail。prefill/verify 的小 overlay 与 partial tail 属于请求，不能因复用 ref 直接覆盖旧块。 |
| **exact full-hit** | KV 命中不等于有首步 logits。V1 使用最长 **可恢复且 `P ≤ prompt_len−1`** 的切点，重放剩余后缀（缺少较近的可恢复切点时可能不止一块），不把已满 snapshot 简单减一——旧 SWA 尾/IndexPool 可能不在。若完整 prompt 重复常见，优先只对已发布的 prompt-end 保存原 dtype 的 3072 维 pre-sampling head input（BF16 仅 6 KiB），对拍后重跑 LM head 并用本请求 sampler 采样，不缓存整段 logits；`prompt_logprobs` 如被请求，缺失部分另算，不能从 KV 自行还原。DFly 还要末个有效 target hidden 和对齐的 **[25,29,33,37,41] recall IDs**，可轻量另存这一个源行或重算；未保全就先走一次 target-only，不把上一会话的 anchor 当缓存条目。[DFly inputs/recall][dinput] · [vLLM last-token rule][vkvm] |

命中时在同一事务 acquire 整套 page leases 和 epoch，校验所有页仍在，再从 P 继续；cache lookup/attach 不做 `O(P)` KV 拷贝。写完所有相关 GPU/CPU/AIO 后才发布一个 immutable descriptor；**写页完成与可见状态是两件事**。用读者/事件引用计数保护内存：失效先摘索引，等 GPU/AIO/HTTP 任务不再持有 lease 再回收，迟到完成按 epoch 丢弃。设每设备 page budget、每 tenant 预算和闲置 LRU；压力下先逐出闲置、只接受可恢复的短命中，再退回 cold 或拒绝请求。短程预取和保留页预算分别记账。

关键反例：在 `P=512` 时把 verify 的 8 行直接写入旧 512 槽，会在首 query 访问前覆盖它仍需的 **7 行**（logical 1..7）；回滚头指针不能恢复数据。应使 `[P,P+V)` 在私有 shadow 中由 causality 决定可见，接受 `A` 后最多把 `anchor + A` 前缀并入 KV/IndexPool/SWA/Engram 历史，terminal 情况还要截到实际保留的计算边界。不把候选、推理流尚未计算的尾 token、取消后的 in-flight 页或下轮 bonus/correction 作为 checkpoint。已发的最后一个 anchor 可以**没有** KV；恢复时必须通过新请求的真实 token 序列重新计算。可先发布完整用户 prompt，生成结束时的 assistant checkpoint 只在 canonical token IDs 仍匹配后使用；模板会裁剪历史 reasoning、重排工具响应，JSON/UTF-8/BPE 也可能改变连接点，不能把显示文本拼回后假定命中。[Wave 2 模板边界](R1-wave2-systems.md#4-hy_v4--hunyuan原始模板工具输出与-sse)

## 5. `hy_v4` SSE：parser 动作与 KV 提交两条线

- **请求入口**：归一化 `reasoning_effort=high/no_think` 并同值传模板、parser；历史消息的工具 JSON string arguments 先解为 object。固定后端的 `:opensource` 标记与 tokenizer；仅在入口而非模板上强制媒体角色。每 choice 单独持有解码状态、reasoning state、tool state 与取消标记。
- **数据通道**：`已验新 token IDs → 增量 detokenize/UTF-8 → reasoning → tool parser → OpenAI delta → SSE`。未计算的 anchor 只有当它**已经由 target 采出**才可发一次，待验草稿不发。保留供解析的 token IDs 和原始标记供 atomic 路径识别，不能先 skip special 导致丢结构；`high` 等完整 `</think:opensource>` 文本闭合，无 end 时还在 reasoning；`no_think` 不做 reasoning 切分，工具仍能解析。对外可固定 vLLM 的 `delta.reasoning`，给需要的客户端显式兼容 SGLang 的 `reasoning_content`，不跟客户端的 TCP 分片走。
- **工具完整性严于“发过 delta”**：V1 先流式正文/理由，有工具则有界缓冲到调用与外层都闭合、工具名在 allowlist 且参数/schema 校验后，再按 `choice.index + tool_calls[].index` 输出，id/name/type 在首 delta 发，arguments 是 JSON 字符串片段（也可一次发全），客户端按 index 合并、不逐片 JSON parse。拒绝未闭合、超限或不合法的工具，不执行模型输出；malformed 可以走有界错误/普通文本回退，但不可发成功的 tool 调用。本轮核对了 [pinned vLLM stream processor][vstream]：`tools_streamed` 可在只有名称 delta 时置 true，因此不能把它当调用完整性信号。
- **结束与用量**：自然 `stop` 且有已验证完整调用、没有未闭合调用 → `tool_calls`；若维持 vLLM 协议，forced named tool 仍 `stop`。`length`、错误、取消不伪装工具成功。正常每 choice 一个 role 起始和一个 terminal `finish_reason` 帧；可选 `include_usage` 发送最终 `choices: []`，`prompt_tokens` 含已缓存的原始 prompt，`cached_tokens` 只算实际省算的子集；`completion_tokens` 以生成 token ID 和明确的 terminal/stop 计数政策为准，不按字符数、隐藏显示状态、待验草稿或重复 anchor 计。最后 `data: [DONE]\n\n`；中断/断开不保证 usage/DONE，DONE 也不能证明工具完成。writer 用按字节预算的队列，只持已序列化的事件，不长期占 KV 页；慢客户端限流/取消，停止发新 work，保留计算侧的 in-flight leases 到事件/IO 完成。SSE 关闭与共享 cache 发布不得互相代替。[Wave 2 固定标记和 parser 合同](R1-wave2-systems.md) · [vLLM SSE][vchat]

## 6. 验收及未决项

| Owner | 下一步验收与停止线 |
|---|---|
| **L1 / 平台（须批准维护与 GPU 测试）** | 先证明负载下上行与 BDF；保留现位基线，只在需要高 GPU0 DMA 且可接受 VII 带宽损失时换槽。对比相同 DMA 与 NVMe/CPU overlap。若换位不符拓扑/双卡稳定性，恢复原布局；不为“20–25”随意触发驱动/BIOS 试错。 |
| **L3 / L4** | 以 L0 同 W4A8 reference 对拍冷/分块/热复用的最后 hidden、首 logits、IndexPool IDs、SWA 物理槽、末两 token 和 media MRoPE。切点含 `P%4=0..3`、511/512/513/2048、媒体结束及并发分叉；试所有接受长度、EOS/length、命中后第一步、cancel 后丢 late completion、淘汰仍持租约。无证明之前不把 SWA 某个孤立数组或 accepted delta 当复用成功。 |
| **L5/Server** | 固定 workload 和 caps，先录 K=1 与 V≤8 的真实 trace，再决定 DFly 和热专家变化；服务从本地 mock（每字节分片、中文/emoji、两个 choice、两次工具、半标记、length/abort、write backpressure、含/不含 usage）推进到实机。在相同 prompt payload 比冷/热 TTFT，量真正 cached tokens、重新计算尾部与最大缓存占用，不用吞吐或命中率代替正确性。 |

**本轮已执行的检查**：源级对拍 L1 远端/本地两个 blob、实际 PCI 路径/内核弱跳、实际 BAR/config 与存储 slaves；从 ledger 程序化复算上限和容量。另用 CPU 内存设计模型跑 **152 个 chunk 续跑、684 个 verify overlay 查询和 684 个 commit 场景**，直接误写 ring 的负例丢 7 行、漏 IndexPool 尾组的负例不等；SSE 合成串通过 **536 个两段字节切点**和逐字节拆分，逐字节独立 UTF-8 解码负例失败。此为设计夹具，不是 Hy 引擎、现行 HTTP server 或 GPU 重新验收。**未验证**换位后的 DMA、真实 32K–256K prefill、oak-direct 的 AL/收益、真实缓存/取消/usage 端到端。

## Sources

- 本仓首要实物依据：[L0](../../control/ledger/L0-oracle-and-spec.json) · [L1](../../control/ledger/L1-memory-tier-loader.json) · [L2](../../control/ledger/L2-core-kernels.json) · [模型规格](../model_spec.md) · [R1 Wave 2](R1-wave2-systems.md)。远端硬件输出的关键内容和复算在 §1，不包含设备序列号或挂载身份标签。
- PCIe/IO：[MSI 手册规格索引][msiman] · [Linux PCI 瓶颈跳][linuxpci] / [ReBAR ABI][pciabi] · [HIP pinned][hipmem] / [ROCr SDMA][rocr] / [AMD RBT][rbt] · [LoongArch issue 仅作区分][loong] · [Linux AIO][aio]。
- DFly/prefill：[Hy4.1 模型卡][hycard] · [SGLang 真实测量/HiCache][sgcook] / [AL 计数][sgal] · [vLLM 配方][vrecipe] · [旧 DFly2-B6 对照][oldfly] · [Sarathi-Serve][sarathi] · [vLLM 调度][vperf] / [DSA 实现][vdeep] · [FlashMLA][flashmla]。
- Serving：[vLLM APC][apc] / [hybrid][hybrid] / [最后 token][vkvm] · [DFly recall][dinput] · [vLLM stream processor][vstream] / [wire][vchat] · [固定模型模板][chat]。

[msiman]: https://manualslib.com/manual/3402558/Msi-Mpg-X570-Gaming-Plus.html?page=15
[linuxpci]: https://raw.githubusercontent.com/torvalds/linux/v6.18/drivers/pci/pci.c
[pciabi]: https://raw.githubusercontent.com/torvalds/linux/v6.18/Documentation/ABI/testing/sysfs-bus-pci
[hipmem]: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/host_memory.html
[rocr]: https://rocm.docs.amd.com/projects/ROCR-Runtime/en/docs-7.2.2/environment_variables.html
[rbt]: https://rocm.docs.amd.com/projects/rocm_bandwidth_test/en/docs-6.3.0/how-to/using_rocm_bandwidth_test.html
[loong]: https://api.github.com/repos/loongson-community/discussions/issues/121
[aio]: https://man7.org/linux/man-pages/man2/io_submit.2.html
[hycard]: https://huggingface.co/tencent/Hy4.1-flash/raw/main/README.md
[sgcook]: https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash.md
[sgal]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/speculative/spec_decoding_metrics.py
[sgalcall]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/managers/tokenizer_manager.py
[vrecipe]: https://recipes.vllm.ai/tencent/Hy4.1-flash
[oldfly]: https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6/raw/main/README.md
[sarathi]: https://arxiv.org/abs/2403.02310
[vperf]: https://docs.vllm.ai/en/latest/configuration/optimization/
[vdeep]: https://blog.vllm.ai/2025/09/29/deepseek-v3-2.html
[flashmla]: https://raw.githubusercontent.com/deepseek-ai/FlashMLA/main/README.md
[apc]: https://docs.vllm.ai/en/latest/design/prefix_caching/
[hybrid]: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/
[vkvm]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/core/kv_cache_manager.py
[dinput]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4/common/dfly_inputs.py
[vstream]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/entrypoints/openai/chat_completion/stream_processor.py
[vchat]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/entrypoints/openai/chat_completion/serving.py
[chat]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/chat_template.jinja
