# R2 总决策表｜Hy4.1-flash-INT4 · Wave 1–12

**复机先跑可信的 9 核 A0 串行，再校准修复后的 DFly；第一轮优化只减不必要的回传、等待和错验行。**
不先换拓扑、不先加第二遍 42 层、不把有损压缩放进保真基线。普通 coding / chat 尚无新版达标实测。

**证据切点（2026-12-26，`main@47f1e1a`）**：配套 [W12 工程规范](R2-wave12-overlap-and-pruning.md)；[L17](../../control/ledger/L17-vram-cascade-and-b25.json) 合入 `f29394d`（代码 `5714f48`，台账 `d12932c`），B25 和 4 B 热代理为可选路径、**仅离线**。默认仍 A0、cascade off，exact greedy 仍回大包。[L18](../../control/briefs/L18-device-greedy-and-overlap.md) 与 [L19](../../control/briefs/L19-vit-wmma-and-engram-prefetch.md) 仍是工单，不等于运行结果。
[L13](../../control/ledger/L13-grand-unification-v1.json) 代码 `70e177c`、台账 `9f8ccd0`、合入 `e76ee8f`；A0 原生一致性尚待验，不被 L17 mock 或 113 kernels/arch IR 覆盖。本文只汇总本地证据，零 GPU、零 SSH、无新推理。
以 [CHARTER](../../CHARTER.md) 定任务，以 [SCOREBOARD](../../SCOREBOARD.md) 找历史，以各版台账和 [GRAVEYARD](../../GRAVEYARD.md) 限定结论。

## 一把尺：什么算赢

- **对象**：[W1](R2-algo-math.md) / [L0](../../control/ledger/L0-oracle-and-spec.json) 按 132 个分片头确认 **12 DSA + 30 SWA**，不是旧摘要的 10+32。41 个 MoE 层，各 512 选 16；Engram 表留 SSD。
- **提交**：单请求 greedy，验证宽度 `V=1…8` 含 pending anchor。无截断时 `C=1+连续命中数`；旧 anchor 不重计，纠错或 bonus 先发、下轮入 KV。EOS/长度限制按实记。
- **速度**：`AL=ΣC/总轮数`（含无草稿轮），`λ=ΣC/ΣT`（tok/ms，T 为整请求的外层 normal decode 墙钟 ms，不累加内层 round_us）。报告 `1000λ`，不平均逐轮速率；首 token、TTFT、prefill、验证 positions/s 另列。
- **工作**：`D=3,649,536 × Σ层 U冷` B；U冷 是该层所有尝试行（含拒绝行）所需非驻留专家的并集大小。跨层不合并，分批重读另加。D 是 W4 逻辑载荷，不是物理 DDR 计数。
- **证据**：历史实测只对对应版本、形状和时钟负责；CPU 回放只给样本计数；离线编译/夹具只给覆盖到的行为；证明须满足前提；条件模型只给放行线。**收益不可连乘**。

## 1. 已证事实与无损合同（Proven / Lossless）

“无损”指相对**同一指定 target** 不改变提交语义，不意味着所有硬件与精度逐位相同。以下是应保留的基线，不是 L13 已通过整机验收。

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
| [W6](R2-wave6-verify97-and-prefill.md) 历史与回滚 | [L3](../../control/ledger/L3-kv-engram-dfly.json) 独立检查；L13 离线 | ≤4K 线性；长窗 SWA 用 `512+max(8,chunk)`，最少 520，chunk128 为 640；DSA 只看合法组 | 32K bulk→verify、跨环回退离线通过；非长文召回实测 | P0 保护历史 |

## 2. 最值得做的下一步（High-Leverage Next）

### P0：以下四道门按序通过，缺一项就不扩测

| 思路 | 状态 | 物理量 / 数学依据 | 可期收益 / 放行条件 | 复机优先级 |
|---|---|---|---|---|
| [W9](R2-wave9-postbugfix-and-10core.md) 先验 CPU | [L8](../../control/ledger/L8-hotset-and-panel-gemm.json) 历史重复失配，病因未定 | 现场复核 APIC/SMT/L3、RAS；旧映射禁 9/11/21/23，外层 cpuset 限全树，先 0–8 每核一 worker，读回各 TID | 旧/新核曾错 25/240、12/240；各 m 固定输入重跑、对拍标量，有错即停。[入口](../../engine/target/run.sh#L21) 固定 10 核，不能照跑 | **P0.1** |
| [W10](R2-wave10-lc-beam-and-50tps.md) 实际装箱 | [L13 回归审计](R1-wave11-anthropic-and-coldaudit.md#L114) | 逐卡取 sysfs/HIP 较小余量，扣常驻、KV、暂存和保留；主机按 57 GiB、动态可用、有效 cgroup 余量取严，含装载与服务峰值 | 无有效硬闸不联合冷载；4,962 槽、chunk128 参考需 63,015,174,144 B，57 GiB 不足 | **P0.2** |
| A0 原生一致性 | **待验**；L13 109、L17 113 kernels/架构均仅 IR | 预置匹配 ROCm 原生工件和金标；双卡锁前/锁内空闲检查、共享 gpu_lock、30 s 含装卸。A0 原 W4/FP32 串行→check8→自适应 | 查有限值、有序 top-5、提交 ID、下一轮状态；覆盖 511/512、2047–2049、各拒绝点、EOS、两次 rewind、取消 | **P0.3** |
| [W8](R2-wave8-l7replay-and-allocator.md) / [W9](R2-wave9-postbugfix-and-10core.md) 重测 AL | [L10](../../control/ledger/L10-dfly-al-audit-and-server.json) 已修接线，修后 AL 未知 | 同 anchor 比 pre/post-`model.norm`，用最后已提交输入、保留 hnorm、同 epoch 五个 taps；冻结精度/热表，采全宽或随机探针 | 分域校准逐槽命中、冷并集和真实墙钟；audit 不报速度。旧 math/en 和未知负载先走同配置串行 | **P0.4** |

**加载路径要以调用方为准。** [Budget](../../engine/core/tier_loader.hpp#L115) 默认 `host_limit=SIZE_MAX`，[Layout](../../engine/target/layout.hpp#L78) 仅令 **B25** 的 loader 规划取 57 GiB 硬帽，另有 [B25 post-init 余量检查](../../engine/target/main.cpp#L290)。默认 **A0** 仍查 live RAM 和 reserve，但未设 L12 的 57 GiB 帽；两路 [reader](../../engine/core/tier_loader.cpp#L228) 都同步 `hipMemcpy`，[L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json) 的异步 credit ring 不在活动路径。先验证全进程树/cgroup 和各阶段峰值，不得拿 B25 或旧测试给 A0 放行。

### P1–P3：一次只改一个变量

| 思路 | 状态 | 物理量 / 数学依据 | 可期收益 / 放行条件 | 复机优先级 |
|---|---|---|---|---|
| [W12 廉价两次选宽](R2-wave12-overlap-and-pruning.md#L138) | [W2](R2-wave2-breakthroughs.md) 规则，先离线旁路打分 | 对可行 V 全扫 `E[C]−λE[T剩余]`；`E[C]=1+Σ前缀存活率`。草稿前计可免的 draft，之后用已得 confidence、Suffix 一致性和预计冷增量，已付费仍入总账 | 只给前槽已中且送验的槽打标签；截断当删失。胜过同配置串行及最佳固定宽才启用 | **P1.1** |
| [W12 设备端 greedy 回包](R2-wave12-overlap-and-pruning.md#L16) | **提案，无新 GPU 核**；[现状](../../engine/target/target.cpp#L338) | 每行 120,832 个 FP32 logits，即 483,328 B；V≤8 **整包 160 B**。平分取小 ID；只检查原路径要求的行，非有限回全 logits 兼容路 | V8 3,866,624→160 B；按 L1 G0 D2H 6.5624 GB/s 仅 **0.589 ms 线速差**，净收益须扣归约和等待 | **P1.2** |
| [W11](R2-wave11-vram-cascade-and-overlap.md) / [W12 层内事件](R2-wave12-overlap-and-pruning.md#L62) | 已有并行，增量待测 | 保留[两卡 hot、shared 与 CPU cold 并行](../../engine/target/routing.cpp#L193)和[已有 Engram AIO](../../engine/target/target.cpp#L319)。整块真路由，同一 panel 复用 m 行；就绪才合并，消费者退休才复用 | 只省真正暴露的包等待和词法准备；同宽记录面板重读、各向字节、队列空白与 p95 | **P1.3** |
| [W8](R2-wave8-l7replay-and-allocator.md) / [W10](R2-wave10-lc-beam-and-50tps.md) 分域热表 | 教师路由回放 | 同一容量重选全域表与 coding/chat 等权表；比较 K1/3/5/8，不在留出集选 ID | W10 特定预算下 coding V8 6.58→5.44 GB/窗；先量两域实际冷读/提交及尾站 | **P1.4** |
| [W9](R2-wave9-postbugfix-and-10core.md) 真 m 与第十核 | L13 已接 m=1…8，oak 待验 | 只拆输出条带，保持 GU→mid→down 和原归约；先试 V1/32 行、V8/64 行。10c 仅在安全复测通过后加旧映射 CPU10 | 对照 9c、9c+I/O、10c；仅关键路径和尾延迟实降才留，不预支 10/9 倍 | **P2 条件** |
| [W6](R2-wave6-verify97-and-prefill.md) 长文预填充 | [L9](../../control/ledger/L9-fast-prefill-and-longctx.json) / L13 离线 | 大块按专家复用，小块按因果计算；只把复用高的冷面板交 VII 双缓冲，DMA 和 compute 分别退休 | 先 4K 对拍，再 8K/32K；比较 CPU、split、stream 的 TTFT、峰值和 needle。128K 先过容量 | **P2 独立** |
| [W12 层 0…3 检查点](R2-wave12-overlap-and-pruning.md#L146) | 条件实验，后于廉价门；非 L17 另遍 hot screen | 仅用已付前层信号裁连续提案尾；不跳有效行的真 top-16，不提前判合法。余下 38 层按未发车并集重算，回滚丢弃行 | 仅当 `检查成本 < 节省墙钟 − 损失提交/λ` 才有净值；教师路由 V8→4 晚段少 2.060/2.009 GB（code/chat）；不是提速 | **P2** |
| [W10](R2-wave10-lc-beam-and-50tps.md) 同宽 LC | L15 分支 `aff22bd` 台账仅离线，未入上述 main | 固定 V3，B1 对薄 B2；共享草稿骨干，按父 token 重算 LC，只验一条链。不同历史不共享 target KV | `ΔC > λ(Δdraft+Δverify)` 才扩 B4；换叶另计并集、拆批重读和祖先状态 | **P2** |
| [W3](R2-wave3-topology-and-spec.md) / [W10](R2-wave10-lc-beam-and-50tps.md) B25 | [L17](../../control/ledger/L17-vram-cascade-and-b25.json) 已合、默认关、仅离线 | 0…24 在 G0，25…41、五 taps、head 与单份 E 在 VII；全触达 stub `data_legs` 164→86。4 Ki BF16 S+ 例 A0 1,108/4,016，B25 2,773/2,351 槽 | DMA 段非等待；B25 合 CPU sum 与 jobs 的一包 H2D 推迟 hot，量这段净价、尾卡 head/DFly、桥接和真实峰值；不能套 A0 浮点 parity | **P3** |
| [W11](R2-wave11-vram-cascade-and-overlap.md) 的 local-hot 截尾对照 | [L17](../../control/ledger/L17-vram-cascade-and-b25.json) 可选、64/64 mock，质量/墙钟未知 | `HY4_VRAM_CASCADE=1` 不走原 adaptive；A0 42 层或 B25 尾部 17 层，跳 Engram、屏蔽非 owner 不重归一，D2H 4 B mask；exact 段才可提交 | 比同拓扑 on/off 与廉价门；算整遍 proxy、覆盖重写和误裁，4 B 不等于 exact greedy packet | **P3 负对照先行** |
| [W8](R2-wave8-l7replay-and-allocator.md) DSA Q8_0 | **有损**，L13 离线 | 仅 12 层 latent 压缩，RoPE 保留 BF16，1,152→672 B/行/层；32K/128K 省 180/720 MiB | 128K 纯差额最多整买 206 份，不重复入账；先同布局 BF16 对拍质量和召回，再投热槽 | **P3 独立开关** |
| [W7](R2-wave7-vstar-and-coldbits.md) 冷 W2/3/4 | **有损**，L12 Windows 合成；当前解码仍 W4 | 示例 3,649,536→2,379,008 B/专家，1.534× 是压缩比；U115/128 合成反而慢 | 热专家不改；按实访权重算字节，独验 PPL、任务、路由和 AL；同量化标量一致不等于原 W4 | **P3 独立开关** |

## 3. 否决项与负对照（Disproven / Graveyard）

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

## 最后用整请求判定

**预算而非预测**：[W6](R2-wave6-verify97-and-prefill.md) 的 97 ms 仅指每轮 6 提交、草稿 3 ms、目标 60 tok/s 时的剩余预算。任意目标 r 都要求 `E[T] ≤ 1000 E[C]/r` ms。
[W10](R2-wave10-lc-beam-and-50tps.md) 的 10c、40 GB/s、CC1、线性 FP32 KV、几何接受、残差 1/4 假设下，原 W4 两域过 40 需 AL8 约 7.53，50 即使全收也不够；改冷 mix 后约需 5.70 / 7.39。**均非 9 核预测，更不是 L13 跑分。**

相同镜像、掩码、精度与容量下按请求配对完整生成；coding、chat 分报提交/墙钟、p95 间隔、请求级置信区间、回退和错误。固定 anchor 只作定位，改变提交数会改变后续轨迹。
未过原生一致性、峰值或质量门，就保留已验证的同配置串行对照；不把缺测写成达标。
