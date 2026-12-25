# R2 总决策表｜Hy4.1-flash-INT4 · Wave 1–16

**首小时先证 9 核 A0 原 W4/FP32 串行，再过常驻 DFly 的容量门，做修后 DFly 与同槽 coding 对照；随后才短 B25、CPU 冷混位筛查。** 不把 C=2、GPU ViT、DSA Q8_0、冷量化、设备回包和拓扑改动一次叠到基线。没有新版 native coding/chat 的达标测速。

**证据切点（2026-12-26）**：`main@65ea833` 含 [L13](../../control/ledger/L13-grand-unification-v1.json)、[L17](../../control/ledger/L17-vram-cascade-and-b25.json)、[L19](../../control/ledger/L19-vit-wmma-and-engram-prefetch.json)、[L20](../../control/ledger/L20-grand-unification-v2.json) 及 Waves 13–15；新 [L25](../../control/briefs/L25-recovery-hardening-and-gate.md) 是工单。在主线默认 **A0 / beam=1 / cascade off / W4**；L20 已合并 L15 的 LC beam/有序校验和 L16 的 HTTP/vision/handoff。L19 的 GPU ViT 与 Engram AIO 有离线覆盖；HTTP 图像仍走 CPU tower。GPU exact 默认仍回全 logits。125 kernels/架构 IR、68 项 Python 与 loader mock 不是原生链接/双卡全模型结果。

- **活动 loader 已更新。** [Budget](../../engine/core/tier_loader.hpp#L118) / [Layout](../../engine/target/layout.hpp#L78) 在 A0/B25 均执行 **57 GiB** 硬帽；[preflight](../../engine/core/tier_loader.cpp#L241) 计 pad、页表、workers、runtime；默认异步，target 用 8 个 pinned credits，同步只做 `HY4_LOAD_SYNC=1` 对照。逐卡 `min(HIP, sysfs)`、祖先 cgroup、阶段峰值和 post-load/READY 余量仍须现场验，不能用旧 L13 的“只限制 B25”或另一卡显存代替。
- **分支不等于主线。** L18 `7225fe4` / code `689a751` 有 64 B greedy ID、overlap 与 low-m unpack 的 CPU/mock/IR；[L23](../../control/briefs/L23-l18-merge-and-packaging.md) 分支已有联合移植提交 `836b69c`（tail-owner greedy），未进主线；该提交的 native 回包与 9 核 B25 尚无签收。L21 `ac8c22a` 有静态 bank + idle morph 的独立离线实现；其七项 binary bank 的 `code_zh` 是 70/30，不是 W14 的八份文本等权表。L22 `0f31529` / code `49730ae` 已有独立的 radix/C=2 分支实现与夹具，**未合主线**。L24 核对到 `7f7eae8` 的 [集成工单](../../control/briefs/L24-cold-mixedbit-e2e.md)，不以活工作树推断可部署。
- [CHARTER](../../CHARTER.md) 定硬件，[SCOREBOARD](../../SCOREBOARD.md) 区分历史结果，[GRAVEYARD](../../GRAVEYARD.md) 保留负例。此文只更新决策与本地证据：零 GPU、零 SSH，无新推理、恢复或发布。

## 一把尺：什么算赢

- **对象**：[W1](R2-algo-math.md) / [L0](../../control/ledger/L0-oracle-and-spec.json) 按 132 个分片头确认 **12 DSA + 30 SWA**，不是旧摘要的 10+32。41 个 MoE 层，各 512 选 16；Engram 表留 SSD。
- **提交**：单请求 greedy，验证宽度 `V=1…8` 含 pending anchor。无截断时 `C=1+连续命中数`；旧 anchor 不重计，纠错或 bonus 先发、下轮入 KV。EOS/长度限制按实记。
- **速度**：`AL=ΣC/总轮数`（含无草稿轮），`λ=ΣC/ΣT`（tok/ms，T 为整请求的外层 normal decode 墙钟 ms，不累加内层 round_us）。报告 `1000λ`，不平均逐轮速率；首 token、TTFT、prefill、验证 positions/s 另列。
- **工作**：`D=3,649,536 × Σ层 U冷` B；U冷 是该层所有尝试行（含拒绝行）所需非驻留专家的并集大小。跨层不合并，分批重读另加。D 是 W4 逻辑载荷，不是物理 DDR 计数；变长 HYCB 改用该并集的每个 panel 编码长度相加，RAM 准入另算各 panel 对齐/页表。
- **证据**：历史实测只对对应版本、形状和时钟负责；CPU 回放只给样本计数；离线编译/夹具只给覆盖到的行为；证明须满足前提；条件模型只给放行线。**收益不可连乘**。

## 1. 已证事实与无损合同（Proven / Lossless）

“无损”指相对**同一指定 target** 不改变提交语义，不意味着所有硬件与精度逐位相同。以下是应保留的历史基线，不是 L20 联合主线已通过整机验收。

| 思路 Idea | 状态 Status | 物理量 / 数学依据 Exact Physics/Math | 可期收益 Expected Gain | oak-direct 复机优先级 |
|---|---|---|---|---|
| [W1](R2-algo-math.md) 数值锚点 | L0 CPU FP32 夹具 | 短文本 604,160 logits、给定上下文的 draft 845,824 logits 对照最大误差 0；动态 A8 短探针与 FP32 最大差 0.09295 | 锁定参考；不同精度另开验收 | P0 固定金标 |
| [W2](R2-wave2-breakthroughs.md) / [W3](R2-wave3-topology-and-spec.md) A0 三站 | [L1 装载](../../control/ledger/L1-memory-tier-loader.json)、[L2 核](../../control/ledger/L2-core-kernels.json) 历史 | 20,992 个 W4+scale 面板共 76,611,059,712 B；9070 XT 主干、两卡单份热集、CPU 原地算冷，仅桥接激活/结果 | 避免每个 miss 过 PCIe；46.4443 GB/s 是旧 12 核顺读，不是混载 | P0 默认对照 |
| [W5](R2-wave5-waterfall-and-trees.md) 静态真热集 | [L5](../../control/ledger/L5-expert-trace-and-hotset.json) 留出路由 + 硬件 MoE 重放 | 40 请求训练、20 留出；1,066/4,141 槽，K1 前缀表→热表命中 25.39%→58.55% | 41 层 K1 均值 1,264→785 µs/层；K8 的 1.71× 仅六层 block8 | P0 保留静态表 |
| [W7](R2-wave7-vstar-and-coldbits.md) 整块复用 | CPU 教师路由回放 | 963 个同请求 V8 滑窗，总并集均值 67.97/层，均匀独立模型 114.84；每个冷面板供所有命中行 | 同容量 hot / block8 分别 5.287 / 5.056 GB/窗；不推接受率 | P0 记录 U 与活跃行数 m |
| [W8](R2-wave8-l7replay-and-allocator.md) 跨层分槽 | 有限目标精确解 + L13 离线 | 等尺寸、固定预算、只最大化训练命中时，取全局最大边际；K1 数行、K8 数窗，各自选表 | 4,756→4,962 槽回放：K1 55.96%→57.15%，K8 唯一命中 47.43%→48.74%；非同表 | P0 按实容重排，非墙钟最优 |
| [W5](R2-wave5-waterfall-and-trees.md) 同钟解耦 | [L4](../../control/ledger/L4-e2e-target-engine.json) / [L7](../../control/ledger/L7-spec-e2e-and-sync-kill.json) 历史短文本 | 同 jobs 的 fenced PCIe/sync 18.951→3.536 ms/K1，含等待；L7 HOT normal K1/K8 为 59.79/197.18 ms | L7 HOT 无草稿 **16.72 tok/s**；K8 **40.57 positions/s**，不是生成率 | P0 新建同钟基线 |
| [W3](R2-wave3-topology-and-spec.md) Suffix 与快草稿 | [L6](../../control/ledger/L6-dfly-sub3ms.json) 独立夹具 | GPU0 七槽 A8、64/2048 历史 p50 3.93/4.73 ms，7/7 top-1；Suffix 查找 p95 0.06 µs | 强匹配可免 draft，不能免 target；旧 L7 的 94 轮回放未触发绕过 | P0 保留可关闭路径 |
| [W5](R2-wave5-waterfall-and-trees.md) / [W11](R2-wave11-vram-cascade-and-overlap.md) 提案自由、提交唯一 | 逐前缀归纳；L7 六例输出 110/110 一致 | 只按原 target、相同历史与 tie 规则选词；首错发原词并停，只发布经过的输入行，撤销其余 KV、索引和捕获 | 选错宽度只损时间；精确采样另需 target-first 等合同 | P0 任一偏差停测 |
| [W6](R2-wave6-verify97-and-prefill.md) 历史与回滚 | [L3](../../control/ledger/L3-kv-engram-dfly.json) 独立检查；L13 离线 | ≤4K 线性；现行 L20 长窗常驻 SWA 520 行，chunk128 的 640 行是 staging；DSA 只看合法组（旧波长窗预算勿混用） | 32K bulk→verify、跨环回退离线通过；非长文召回实测 | P0 保护历史 |

## 2. Waves 13–16：离线已证的收益与未决门

| 工作 | 能据此决定什么 | 不能据此上线什么 |
|---|---|---|
| [W13](R2-wave13-domain-profiles-and-batching.md) · 分域/并发 | 5,207 槽固定，coding **46.994→70.057%**，W4 逻辑冷读少 **0.552138 GB/token**。数学/中文正确专表各少 **0.317044/0.302656 GB/token**。5,027 槽、9c/38 GB/s 模型中，无草稿 C1/2/4 聚合 **19.99/26.90/32.76**，活跃单用户 **19.99/13.72/8.55 tok/s**；首选短窗 C=2、无 draft，因为 C4 用户尾延迟与容量代价更大。 | 模型不是服务实测。没有并发请求会线性省两份 DDR 的证据；C4 只省 **3.46%** 跨请求冷 panel，增益主要依赖真实共享 per-tick 固定工作。 |
| [W14](R2-wave14-domain-matrix-and-morph.md) · 交付八份 `.order` | 每份 **20,992** ID，request-split 独立复算。纯 code 常驻才用专表，混域用 global 或固定双语；等权 `code+en` 命中 **59.113/62.876%**，`code+zh` **58.970/66.726%**。用实际分卡槽数重新查路由，不用固定 A0 owner map 套 B25。 | 全表换不是 ~200 ms：code→zh **Δ8,270 IDs / 28,783.5 MiB**，A0 canonical 另有 **267** 个共同热迁卡；逐卡历史速率串行 payload **2.844 s**，未计 drain 发布。L21 保 owner 是另一方案，仍需实测。70.06% 不是生产 cap 或整机逐位 parity。 |
| [W14](R2-wave14-domain-matrix-and-morph.md) · coding 组合 | 5,207 槽、10c/40 GB/s 的条件模型，假定 AL8=3.8/6，coding + 修后 DFly + 固定冷 mix 最优 V4/V7，**28.495/37.956 tok/s**。按所选 V 的真实提交收益计价；低 AL 允许绕过草稿。 | AL、错误分支的冷并集、解包与 PPL 未知。即使 AL8=3.8 那行速度模型较高，也比同格式串行 **多读 0.093625 GB/提交**。别把 read/share、DFly、压缩的倍率互乘。 |
| L22 C=2 实现（`0f31529:control/ledger/L22-prefix-tree-and-c2.json`） | 分支支持 **A0 ≤4096、chunk=0、无 DFly/graph** 的两条独立历史、联合路由和 CPU Plan；64-token 不可变页、ACK 后提交 prefix。有 10/10 假 target greedy / 22 个 Python PASS（2 skip）及 m2 夹具。5,027 槽 replay **192,972→190,765 cold panels（−1.14369%）**。 | 主线第二路仍 **429**。这不替代真实两路 42 层 parity、取消隔离、TTFT/吞吐与 RAM 峰值；分支旧基线的 prefix pool/逐卡余量须和 L20 重新合账，不能把 W15 的设计账当其准入结果。 |
| [W15](R2-wave15-memory-envelope.md) · 57 GiB | L20 空卡合成 A0 4K FP32 服务 slack **8.33 MiB**；换 L1 历史逐卡余量和真实张量头，A0 4K 原 W4 常驻 DFly 即便 Q8_0 也超帽。B25 4K 原 W4 CLI 两档可过，HTTP 加 2 GiB 后不过，B25 32K/128K 两种 W4 KV 过不了。固定 1.534× **64/64 建模格都过**；B25 128K Q8_0 CLI **57.91→38.74 GiB**，最坏 mixed 行 **41.24 GiB**。 | 不是物理峰值或 128K 质量；GPU/CPU 各自约束，不能双份 W4/HYCB 常驻。无草稿 C=2 原 W4/FP32 两格超帽，BF16/Q8_0 的条件格虽过但薄；真实分支另验。 |
| [W16](R2-wave16-layer-adaptive-bits.md) · adaptive HYCB | GU 全 W2、D 全 W3 也至多 **1.631681×**。应试 E 层 D3/4 + 低风险 M 层 GU2 / D2，按 `边际输出/KL 风险改善÷实省字节` 分配；A70R 六种冷驻留 **1.7008–1.7029×**，coding L5/code V1/V8 访问比 **1.698/1.691×**，B25 128K Q8 账相对固定包再省 **3.536 GiB**。 | **未证更低 PPL 或更快 native**。优先固定例打通 L24；A65 再 A70/A70R，A75 压力点。先 60 s CPU 拒绝性 gate，再分域 held-out PPL/route/tail 和 32K→128K；variable-length sidecar / W4 promotion / morph 不借固定 stride 场景。 |

## 3. 首 60 分钟｜按门控推进，不为赶时刻跳关

这是 [W15 原定次序](R2-wave15-memory-envelope.md#L175)。只在独立授权后、预置的同一候选 SHA 原生链接到正确 ROCm、冻结提示/金标、同 boot 单调钟及**共享 GPU 锁**下执行。既有 [L20 恢复包装](../../control/recover_and_verify.ps1) 钉住旧 exp ref；它实际 **push 在远端 smoke 前**，不是联合 main 的只读验收。旧 `run.sh` 会先 build、默认 10 核；其 30 s 只限锁内，不包含等锁/比较/清理。首小时使用预建 SAFE/TARGET、锁前与锁内分别查闲、每个阶段有绝对截止；不在现场 build、pack、push 或自动启服务。

| 自 T0 | 动作及放行线 |
|---|---|
| **00–10 min · P0 健康/容量** | 前一 boot 与当前 RAS、挂载、BDF→HIP、GPU idle、试验树 cpuset/SMT/OpenMP、无 swap、祖先 cgroup。旧核号禁 9/11/21/23，候选外层 0–8/12–20、worker 0–8 单核 place；先读回 TID。用现场 `min(HIP_free,sysfs_total−used)` 与 `min(MemAvailable,ancestor headroom)` 重算 57 GiB / 逐卡预算。 |
| **10–22 min · P1 9c A0 保真** | 原 W4、FP32 KV、CLI non-spec（短 prompt 先用约 512 context）、无 DFly/vision/cascade/graph（`HY4_SAFE_CORES=9 HY4_TOPOLOGY=A0 HY4_KV=fp32 HY4_CHUNK=0 HY4_VRAM_CASCADE=0 HY4_GRAPH=0`）：先 parity 再同 prompt normal K1。全部 finite、有序 Top‑5/Top‑1/集合、提交 ID、`max_abs≤.01`、`rel_l2≤5e-4`，记 async/bytes/credits、RAM/VRAM 峰值与低水位。短 CLI 不签 4K worker。 |
| **22–36 min · P2 修后 DFly → 同槽 coding** | 先确认常驻权重真能放下，否则 BLOCKED，不能偷换 KV 或缩 reserve。 `HY4_PRE_NORM=0 HY4_LC_BEAM=1 HY4_LC_LEAF_SWAP=0`，同 anchor `audit 17` / `check8 17`，证明真实 V8/拒绝/回滚覆盖；post-`model.norm` 及五 tap 取最后已提交输入。再同实际槽/KV/cfg 的 global→code 冷启动 A/B。L6 G0 **3.93070 ms/h64**（h2048 4.72571）是独立草稿历史，不是 AL 或净墙钟。 |
| **36–49 min · P3 短 B25 / 64 B 门** | 先原 W4 CLI/full logits/cascade off 同精度，验两桥、尾卡 owner、handoff、exact token/ordered Top‑5；VII DFly h64 **8.49886 ms**，不套 G0 价。主线 64 B 仍 BLOCKED；只有联合 SHA（如 L23 移植经签收后）才做 VII `HY4_GREEDY=host→check→device`、overlap off、cascade off 的同 logits 对拍；再单变量启 overlap/cascade。L17 4 B 是 proxy，不是 64 B。 |
| **49–56 min · P4 HYCB CPU 筛查** | 各 GPU owner/锁/AIO 已退，且有预打包包、同 owner/原 W4 identity stamp、full gold 和固定例对照，才按 [W16](R2-wave16-layer-adaptive-bits.md) 跑**一个** 60 s 拒绝性候选（五行 top‑1、四标签 ΔNLL ≤ ln(1.01)）。不现场 pack；过门也不签 128K 或在线混位。 |
| **56–60 min · 报告与退出门** | 成功或失败均排空全树、AIO/DMA 与 GPU 锁，复查 RAS、两卡和 cgroup，封存首差。仅 P2 单纯空间不足时，可在 P1 可信且独立容量门通过后做 P3；健康/正确性失败不越级。无排空、无完整证据则不启动下一个 owner，不发布。 |

见 [W15](R2-wave15-memory-envelope.md) 的具体入口/冻结 prompt。75/124、非有限、跨核、cgroup/VRAM/RAM 违约、排序/rollback/ACK 偏差即停；L20 的命令名 `check8` 本身不证明送验过 V8。速率一律报外层 normal 的总 commits / 墙钟，逐 V 列拒绝、paid‑V1、真实冷 bytes、draft 与 p95；等锁/装载/TTFT 另列。32K/128K 与 C=2 均留待首小时以后。

## 4. 通过首小时门后：一次只改一个变量

| 思路 | 状态 | 物理量 / 数学依据 | 可期收益 / 放行条件 | 复机优先级 |
|---|---|---|---|---|
| [W12 廉价两次选宽](R2-wave12-overlap-and-pruning.md#L138) | [W2](R2-wave2-breakthroughs.md) 规则，先离线旁路打分 | 对可行 V 全扫 `E[C]−λE[T剩余]`；`E[C]=1+Σ前缀存活率`。草稿前计可免的 draft，之后用已得 confidence、Suffix 一致性和预计冷增量，已付费仍入总账 | 只给前槽已中且送验的槽打标签；截断当删失。胜过同配置串行及最佳固定宽才启用 | **P1.1** |
| [W12 设备端 greedy 回包](R2-wave12-overlap-and-pruning.md#L16) | W12 **160 B 协议提案**，L18 分支另有 **64 B ID 实现**，主线仍回全 logits | 一行 120,832 FP32=483,328 B，V8 3,866,624→64 B。联合版须保留每行 finite（含拒绝尾）、最低 ID ties、全 logits audit 和采样回退 | 差量按 L1 G0/VII 大包 D2H 仅 **0.589199/0.270845 ms 等效**，不等于实际小包净提速；VII owner 先原生同 logits 对拍 | **P1.2** |
| [W11](R2-wave11-vram-cascade-and-overlap.md) / [W12 层内事件](R2-wave12-overlap-and-pruning.md#L62) | 已有并行，增量待测 | 保留[两卡 hot、shared 与 CPU cold 并行](../../engine/target/routing.cpp#L193)和[已有 Engram AIO](../../engine/target/target.cpp#L319)。整块真路由，同一 panel 复用 m 行；就绪才合并，消费者退休才复用 | 只省真正暴露的包等待和词法准备；同宽记录面板重读、各向字节、队列空白与 p95 | **P1.3** |
| [W8](R2-wave8-l7replay-and-allocator.md) / [W10](R2-wave10-lc-beam-and-50tps.md) 分域热表 | 教师路由回放 | 同一容量重选全域表与 coding/chat 等权表；比较 K1/3/5/8，不在留出集选 ID | W10 特定预算下 coding V8 6.58→5.44 GB/窗；先量两域实际冷读/提交及尾站 | **P1.4** |
| [W9](R2-wave9-postbugfix-and-10core.md) 真 m 与第十核 | L13 已接 m=1…8，oak 待验 | 只拆输出条带，保持 GU→mid→down 和原归约；先试 V1/32 行、V8/64 行。10c 仅在安全复测通过后加旧映射 CPU10 | 对照 9c、9c+I/O、10c；仅关键路径和尾延迟实降才留，不预支 10/9 倍 | **P2 条件** |
| [W6](R2-wave6-verify97-and-prefill.md) 长文预填充 | [L9](../../control/ledger/L9-fast-prefill-and-longctx.json) / L13 离线 | 大块按专家复用，小块按因果计算；只把复用高的冷面板交 VII 双缓冲，DMA 和 compute 分别退休 | 先 4K 对拍，再 8K/32K；比较 CPU、split、stream 的 TTFT、峰值和 needle。128K 先过容量 | **P2 独立** |
| [W12 层 0…3 检查点](R2-wave12-overlap-and-pruning.md#L146) | 条件实验，后于廉价门；非 L17 另遍 hot screen | 仅用已付前层信号裁连续提案尾；不跳有效行的真 top-16，不提前判合法。余下 38 层按未发车并集重算，回滚丢弃行 | 仅当 `检查成本 < 节省墙钟 − 损失提交/λ` 才有净值；教师路由 V8→4 晚段少 2.060/2.009 GB（code/chat）；不是提速 | **P2** |
| [W10](R2-wave10-lc-beam-and-50tps.md) 同宽 LC | L15 已由 L20 集成，B1/swap off 默认，联合 native 仍待验 | 固定 V3，B1 对薄 B2；共享草稿骨干，按父 token 重算 LC，只验一条链。不同历史不共享 target KV | `ΔC > λ(Δdraft+Δverify)` 才扩 B4；换叶另计并集、拆批重读和祖先状态 | **P2** |
| [W3](R2-wave3-topology-and-spec.md) / [W10](R2-wave10-lc-beam-and-50tps.md) B25 | [L17](../../control/ledger/L17-vram-cascade-and-b25.json) 已合、默认关、仅离线 | 0…24 在 G0，25…41、五 taps、head 与单份 E 在 VII；全触达 stub `data_legs` 164→86。4 Ki BF16 S+ 例 A0 1,108/4,016，B25 2,773/2,351 槽 | DMA 段非等待；B25 合 CPU sum 与 jobs 的一包 H2D 推迟 hot，量这段净价、尾卡 head/DFly、桥接和真实峰值；不能套 A0 浮点 parity | **P3** |
| [W11](R2-wave11-vram-cascade-and-overlap.md) 的 local-hot 截尾对照 | [L17](../../control/ledger/L17-vram-cascade-and-b25.json) 可选、64/64 mock，质量/墙钟未知 | `HY4_VRAM_CASCADE=1` 不走原 adaptive；A0 42 层或 B25 尾部 17 层，跳 Engram、屏蔽非 owner 不重归一，D2H 4 B mask；exact 段才可提交 | 比同拓扑 on/off 与廉价门；算整遍 proxy、覆盖重写和误裁，4 B 不等于 exact greedy packet | **P3 负对照先行** |
| [W8](R2-wave8-l7replay-and-allocator.md) DSA Q8_0 | **有损**，L13 离线 | 仅 12 层 latent 压缩，RoPE 保留 BF16，1,152→672 B/行/层；32K/128K 省 180/720 MiB | 128K 纯差额最多整买 206 份，不重复入账；先同布局 BF16 对拍质量和召回，再投热槽 | **P3 独立开关** |
| [W7](R2-wave7-vstar-and-coldbits.md) 冷 W2/3/4 | **有损**，L12 Windows 合成；L24 集成待验，当前主线仍 W4 | 示例 3,649,536→2,379,008 B/专家，1.534× 是压缩比；U115/128 合成反而慢 | 热专家不改；固定例先过容量/质量，再试 [W16](R2-wave16-layer-adaptive-bits.md) 行对/投影分配。独验 PPL/任务/路由/AL；近似 target 的实现一致不等于原 W4 | **P3 独立开关** |

## 5. 否决项与负对照（Disproven / Graveyard）

否决的是表中命题及其适用条件，不把一次负例推广成所有实现都不可能。

| 思路 | 状态 | 物理量 / 数学依据 | 收益判断 | 复机优先级 |
|---|---|---|---|---|
| 每次 miss 都搬权重 | [L2 硬件负例](../../GRAVEYARD.md#L16) | 单层 W4A8 K1/U16：CPU 1.354 ms，搬权重到 G0/VII 后算 9.209/5.281 ms | 否决同步全搬，不否决高复用 prefill | 停 |
| 追命中率同步晋升 | L5 实测 + [W7](R2-wave7-vstar-and-coldbits.md) 模拟 | probation 839 vs 静态 785 µs/层；假设每轮 600 µs 空窗、每层 8 租约槽，K1 58.55%→60.96% | 未证 65% 或零停顿；没有可用空窗不发 | 默认关 |
| 固定 V8、置信即真 | [L7](../../control/ledger/L7-spec-e2e-and-sync-kill.json) 旧 pre-norm | code/math/zh/en：64 提交、39 轮、92 行，AL 1.641，投机 **17.23 vs 串行 17.71 tok/s** | 加 fib/计数才有六例 20.44；同 AL 也可能多读拒绝行 | 停外推 |
| 改图或关 SDMA 就能加速 | L7 短窗硬件负例 | Graph K1 16.711 vs 16.713 tok/s；关 SDMA，K8 39.02→22.31 positions/s | 无默认收益；固定输入重放不是推进请求 | 不默认改 |
| [W4](R2-wave4-frontier.md) 无损 W3 / 小权重可删 | 权重抽样、局部反例 | 36,864 个 g128 组中连续 3 bit 精确可装 0；另一小样本裁掉 34.15% 冷面板，latent 扰动 p95 37.44% | 不证所有编码不可能；无证书不得剪原 target 专家 | 排除保真线 |
| [W11](R2-wave11-vram-cascade-and-overlap.md) 热集验真、零 DDR、10 ms | toy 反例 + 条件读价 | 同为 8/16 热命中，重归一可翻 top-1；W11 原 A0 V1 完整鲜读峰值价 15.05/15.28 ms；不是 L17 跳 Engram/单 owner proxy 的墙钟 | 只能提案，不能提交或并入 KV；先做廉价选宽 | 暂缓整遍 |
| [W4](R2-wave4-frontier.md) / [W11](R2-wave11-vram-cascade-and-overlap.md) 同行跨层、免费 4+4 | 因果反例 + 回放定价 | 下一层缺本行归并结果；V8 拆 4+4，coding 多读 0.800 GB W4 等价量，10c mix 条件价 14.13 ms > 13.19 ms 残差预算 | 加流不能消除依赖或保证残差降至 1/4 | 停盲拆 |
| 无保护 SWA / 两卡合池 | L13 离线负例 + W10 算术 | 裸 512 环覆盖活行；旧 A0 给 G0 1,764 槽，光权重已超物理额 467,799,652 B | 拒启动或缩配置，不挪保留量、不借另一卡余额 | 硬拒 |
| 所有 down 保 W3 却承诺 1.70× | [W16](R2-wave16-layer-adaptive-bits.md) 精确 v1 字节 | GU 全 W2 / D 全 W3 仍要 2,236,672 B/panel，最多 1.631681× | 要么接受一部分 D2 并实测质量保护，要么放宽比率；1.70× 不等于速度比 | 禁部署承诺 |

## 最后用整请求判定

**预算而非预测**：[W6](R2-wave6-verify97-and-prefill.md) 的 97 ms 仅指每轮 6 提交、草稿 3 ms、目标 60 tok/s 时的剩余预算。任意目标 r 都要求 `E[T] ≤ 1000 E[C]/r` ms。
[W10](R2-wave10-lc-beam-and-50tps.md) 的 10c、40 GB/s、CC1、线性 FP32 KV、几何接受、残差 1/4 假设下，原 W4 两域过 40 需 AL8 约 7.53，50 即使全收也不够；改冷 mix 后约需 5.70 / 7.39。**均非 9 核预测，更不是 L13 跑分。**

相同镜像、掩码、精度与容量下按请求配对完整生成；coding、chat 分报提交/墙钟、p95 间隔、请求级置信区间、回退和错误。固定 anchor 只作定位，改变提交数会改变后续轨迹。
未过原生一致性、峰值或质量门，就保留已验证的同配置串行对照；不把缺测写成达标。
