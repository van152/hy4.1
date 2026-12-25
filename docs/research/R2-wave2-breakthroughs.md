# R2 Wave 2｜跨过 DDR4 单行读取墙：自适应 DFly、三站流水与冷专家压缩

**更新：2026-12-25 CST｜对象：`oak-direct` 上的 Hy4.1-flash-INT4，单请求 steady-state decode。** 本轮只读检查了配置证据、前线工作树和已有 oracle 工件；算例与对照在本地 CPU 复核。没有在 `oak-direct` 跑模型、GPU 命令或构建。收尾时 L0/L1/L2 ledger 已同步，下文引用的是前线的 CPU/装载/原型核实测；`SCOREBOARD.md` 仍无全模型 decode tok/s。下文的 30/40 tok/s 是**条件目标和模型算例，非实机速度**。

**先做三件事。** ① 用真实路由按层重放 18 GiB 静态放置，并实测 CPU 就地跑冷专家的三站关键路径；不要先做动态迁移。② 首版保持原生 7-slot draft，用 8 个候选动作的 $R-\lambda T$ 扫描选择实际验证宽度，冷字节估计先做因果校验。③ 先试 exact placement/reuse；W3 只能理想省 **1.32×**、W2 约 **1.94×**，两者均不能单独交付 2.5×，也不能默认声称质量不变。

## 0. 实机账和可用证据

- [Wave 1](R2-algo-math.md) 的 132 个张量头已核对：**41 个 MoE 层，每层 512 取 16**；第 0 层为 dense，主干为 **12 DSA + 30 SWA**。路由 latent 和专家中间维度都是 1536，主干 3072。专家包 $b_4=3{,}649{,}536$ B，含 INT4 和 128 一组的 BF16 scale；INT4 专家本体 **71.349609 GiB**，另有 **0.720703 GiB** 的每层共享进出投影，不能按路由次数重算。除 118.018 GiB Engram 大表与路由专家外是 **11.231 GiB**（含这两类共享小参数和 **1.190 GiB** DFly）。每行全部 routed 权重 $B_*=41\cdot16b_4=2.394096$ GB，GB/s 为十进制、GiB 为二进制。
- **18 GiB + 53 GiB 是约数，不是可装载配置。** 18.00 GiB 理想装 5,295 个完整专家，RAM 余 **53.352 GiB**，不含缓冲和副本；若 RAM 硬限 53.00 GiB，方案不成立。每层常驻 128 个用 **17.837 GiB**，可以作为 25% 预算对照，余槽全局分配。两卡容量分别扣非专家权重、KV、pinned 暂存对应的设备端 buffer、图/工作区及安全余量；32 GiB 名义总量下，18 GiB 专家 + 11.231 GiB 其他张量已只剩 **2.769 GiB** 给全部 GPU 余项。假设 128 Ki context 的 BF16 latent KV + index 约 1.798 GiB，则余约 0.971 GiB，未证明每卡能装；1 Mi context 约 14.266 GiB，原放置不成立（[Wave 1 §4.1](R2-algo-math.md#41-mla--swa吸收时把-sink门控及精度放回原位)）。
- **先区分规格与微基准。** 9070 XT 640 GB/s、Radeon VII 1024 GB/s 为显存峰值；VII 的 PCIe 3.0 ×16 约 15.75 GB/s/方向为线路峰值，两 GPU 无 P2P。40 GB/s DDR4 是早期扫参点，不是载荷实测；收尾测量见下。只读 sysfs 在 3900X 上看到 **4 组独立的 16 MiB L3**（每组 3 核及其 SMT）；不能假设一块 CPU 任务能用全机统一的 64 MiB。`MemTotal` 约 60.70 GiB 且无 swap，不等于可给专家的安全额度。先做大于 LLC 的 CPU 实验与 CPU+PCIe/SSD 并行对照；不拿单独 STREAM/GEMV 结果相加。
- [R1 的实现证据](R1-web-systems.md#5-dfly21真实-draft-图与验收)：原生 verifier 宽度 8 = 已发但尚未落入 target KV 的 anchor + 7 候选；draft 是 **7 个 query 槽**（anchor + 6 masks），5 层共享 target KV 和 IndexPool 层 `[25,29,33,37,41]`。LC 使用上一提议 token，置信头对 `[h_s; r_s]`（3072+128 维）线性后取 sigmoid。[SGLang 固定源码][sgcommon] 中 `confidence_out` 可选，激活它不代表已校准其含义。[AngelSpec 配方][angelspec] 训练新 drafter，不是 INT4 内建头的接受率证据。
- **可用的最小 oracle 工件。** 只读 `wt/L0-oracle-and-spec/draft.npz`、`replay.npz` 的头确认 `draft_confidence{,_logit}[7]`；当前 oracle 的 `--draft-prev` 是 teacher-forced，**不是**真实 rollout。对 `france.npz` 的六个有 trace 的 MoE 层（1/2/11/21/31/41）重放五行短提示：总并集 **50–62**，固定 ID `0..127` 驻留时冷并集 **35–47**，真实 combine 权重里最大的八项合计占 **54.89–74.71%**。这只证明解析、去重计数和 combine mass 的对照可跑；不估计生产热度、spec 重合、剪枝质量或吞吐，也不把固定 ID 前缀当热榜。

### 收尾更新：已到的 L0/L1/L2 实测，仍无 decode baseline

- **L0** 的 [oracle ledger](../../control/ledger/L0-oracle-and-spec.json) 已发布：6 个 CPU FP32 fixture；42 层短文本的 604,160 个 logits、给定 target context 的 845,824 个 draft logits 与置信度均对照为零误差。这验证工件语义，不是置信度校准、真实 rollout 或设备端 W4A8 parity。动态 A8 相对 FP32 的短 probe 最大差 **0.09295**，不要混用参考。
- **L1** 的 [loader ledger](../../control/ledger/L1-memory-tier-loader.json) 已证全量装载/抽样 byte parity。现有前缀是每层 **26/101/385** 个专家放 9070 XT/VII/RAM，即 GPU 专家 **17.698 GiB**、RAM 专家 **53.652 GiB**；未分配 KV 时两卡采样峰值余 **0.769 / 0.803 GiB** 物理显存，合计 **1.573 GiB**，连 Wave 1 的 128 Ki latent KV+index 1.798 GiB 都不足，更别说额外 scratch。不能用 `hipMemGetInfo` 代替较紧的 sysfs 物理余量；短上下文先原形运行，128 Ki 需重放置或减少其他占用。均匀路由下该前缀仅作 **24.805% 命中**的反事实，不是实测命中。
- **L1 链路**：12 线程、768 MiB/遍的 DDR 顺序读 **46.44 GB/s**，单向 memcpy **20.20 GB/s**；64 MiB pinned H2D 对 9070 XT/VII 分别 **6.51 / 14.18 GB/s**，D2H **6.56 / 14.28 GB/s**。均匀前缀场景 1.800 GB/行若全走一条同速 H2D，单传权重就约 **277 / 127 ms**；若在 CPU 用相同的独立顺序读速率，DDR-only 为 **25.80 tok/s**，再假设 8 ms 暴露段是 **21.39 tok/s**。两者都不是端到端测速，不用独立速率替代并发 kernel。64 随机 Engram 行在 resident loader 实验 p50/p95 **0.611/0.712 ms**，另一次 p50/p95 **3.222/6.646 ms**（不同背景负载，非严格对照）；继续测实际 deadline miss，而不是把固定页延迟硬加给 4 层。
- **L2** 的 [kernel ledger](../../control/ledger/L2-core-kernels.json) 已给真实 layer-1 slices + 合成路由。单层 W4A32 的 $v=1,U=16$：12 核 CPU **1.323 ms**，串行搬权重到 9070 XT/VII 后核 **9.250 / 5.204 ms**；合成 50% CPU/25% 每卡的三站路径含激活桥接与合并 **0.841 ms**。$v=8,U=16$（16 个专家都被 8 行复用）CPU **2.789 ms**，三站 **1.679 ms**。这些排除了 router、plan 上传、latent 投影和 shared/attention，不是真实 placement 或逐层临界路径；它们已支持**cold-first 用 CPU**作为下一轮集成默认对照。AVX2 unpack/scale 的可逆 tile 重排参考 [R1 Wave 2 §1](R1-wave2-systems.md#1-ryzen-9-3900xint4-g128-直接读取重排和验证)，不能移植别的机器增益。

## 1. DFly controller：从置信分数到可执行最优停止规则

### 1.1 奖励是提交数；价格是剩余的墙钟时间

记 verifier $v\in\{1,\ldots,8\}$，候选前缀长 $q=v-1$。无 EOS/长度截断时，一轮提交 $C=1+A_q$ 个新 token，$A_q$ 是通过的连续候选数；原 anchor 不再计，拒绝时 correction 或全过时 bonus 计入。线上以实际提交数记账。用 **同一个原生 draft 前缀**离线标注

$$
s_j(x)=\Pr(A_7\ge j\mid x),\qquad
a_j(x)=\Pr(A_7\ge j\mid A_7\ge j-1,x),\qquad
s_j=\prod_{i=1}^j a_i,\quad
R_v(x)=1+\sum_{j=1}^{v-1}s_j(x).
$$

$x$ 是**决策时已知**的状态：累计上下文桶、策略、7 个 confidence/logit margin、此前路由/驻留状态、Engram 页队列和当前负载。拟合每槽风险集上的 $a_j$（平滑分桶/小表或 isotonic），或者直接校准单调的生存向量 $s_j$；**不能把 7 个 sigmoid 直接相乘**，也不能把未执行的槽当拒绝。单独校准 greedy/采样和领域；首版用全宽 shadow trace 或少量有已知随机抽样率的探针，记录 censoring。已经拒绝的轮可把之后的 prefix survival 记零；没有经验证的后缀不提供 hazard 标签。用 held-out 每槽 reliability / Brier 和按宽度的实际提交数校验，不能用拟合数据宣布最优。

对层 $\ell$ 的真实路由 $S_{\ell,j}$、显存集合 $H_\ell$，一轮理想 DDR 冷权重为

$$
D_v=b_4\sum_{\ell=1}^{41}
 \left|\left(\bigcup_{j=0}^{v-1}S_{\ell,j}\right)\setminus H_\ell\right|.
$$

这是**真路由给定时**的 exact logical bytes，不是 DRAM 总线计数。实物字节还可能含重复 panel、cache-line/对齐放大和其他核读写。全 42 层真路由要 target 前向后才有：在 draft 结束时不能用 $D_v$ 作线上特征。**三档分别记**：离线 oracle 值（标签/性能上界）、线上估计 $\widehat D_v$（实测前缀/相同域冷并集的增量，想定量可用 per-layer 512-bit 抽样估计）、本层 router 结束后已知的精确本层增量（只用于还没发车的 layer panel）。将 8 个前缀分别重放真实耗时训练 $T_v(x)=\mathbb E[T\mid x,\mathrm{do}(v)]$，不能把整块 profile 的各行时间按比例摊给窄块。

**部署规则：用一维价格，线上扫八次。** 在给定的决策状态分布、不跨轮改变其分布的重放模型下，吞吐最优是 $\max_\pi {\mathbb E R_{\pi(x)}}/{\mathbb E T_{\pi(x)}}$，不是每轮最大化 $R_v/T_v$，也不是 $\mathbb E[C/T]$。若每轮平均时间正，从以下严格递减函数的零点取价格（单位 token/ms）：

$$
F(\lambda)=\mathbb E_x\!\big[\max_{v\in\mathcal A(x)}
                (R_v(x)-\lambda T_v(x))\big],\quad
F(\lambda_*)=0,\qquad
v_*=\arg\max_{v\in\mathcal A(x)} [R_v(x)-\lambda_*T_v(x)].
$$

证明：固定 $\lambda$ 时可逐状态分别最大化加性收益；比较其期望与 0，相当于检验某策略是否有 $\mathbb E R/\mathbb E T>\lambda$。离线**二分**或按 Dinkelbach 更新 $\lambda\gets \sum R/\sum T$；平局选窄。$\mathcal A$ 先去掉容量、数值或 p95 gap 预估不可行的动作，保留安全回退。在线只读 7 个 survival、8 个 cost，前缀和与 8 次减法/比较；不在每槽做设备同步。若两动作的打分差小于 $2(\epsilon_R+\lambda\epsilon_T)$（在该桶校验出的收益/代价误差界），不宣称更宽最优，优先保守宽度。建议 controller **≤5 µs host 算术，不含 D2H**，并单测传出 confidence 的同步/调度成本；不达标就缓存表或回退。一般情况下宽度会改变下轮请求状态、缓存、队列，长期最优须用平均奖励 semi-Markov 的 $\max_v\mathbb E[C-\lambda T+h(x')\mid x,v]$ 加 continuation value，所以上述只对固定分布/给定模型精确，最终必须跑请求级 A/B。

从 $v-1$ 扩到 $v$ 的**边际打分**是 $s_{v-1}-\lambda(T_v-T_{v-1})$。扫所有前缀打分的最大值；只有已证明后续边际不会转正，才可第一处负值就停（例如第一个额外槽支付了一次性 launch、后一个很便宜时不成立）。玩具反例：等概率两种状态，一种固定为 1 token/10 ms；另一种可选 1/50 或 2/90，本轮比率会选 2/90，长期却由 1/50 的 **33.33 tok/s** 胜过 **30 tok/s**。

**把是否启动 draft 和是否继续验证分开。** 在未启动时，可用早期特征 $z$ 比较 baseline 的 $R_1-\lambda T_1$ 与 $-\lambda d(z)+\mathbb E_{x\mid z}\max_v[R_v-\lambda T_v^{\rm remain}]$。draft 已经付费后选 $v=1$ 只节省 target 验证，不能把该轮当成没付 drafter。首版保持 7-slot draft、裁 verifier；只在固定 slot/capture 与前缀 logits 对拍后尝试提前停 LC。下一槽/信号的价值应覆盖新增 LC 及同步成本；固定块 backbone 已执行的成本不会随裁 LC 消失。独立记录 `bypass_DFly` 和 `drafted_then_v1`。

### 1.2 50–75% 热命中，不等于更容易靠 DFly 提速

令 $h$ 为每层 128 个显存热门专家吸收的**路由次数占比**（不是 combine mass）。设冷边际 $p_e$，$\sum_{e\in C}p_e=16(1-h)$。各 target 行独立时，$G_v(a)=\sum_{i=0}^{v-1}a^i$，DDR-only 比较：

$$
\frac{D_v}{D_1}
 = \frac{\sum_{e\in C}p_e G_v(1-p_e)}{\sum_{e\in C}p_e},
 \qquad X_v>X_1\quad\Longleftrightarrow\quad
 G_v(a)>\frac{D_v}{D_1}
$$

（恒定条件接受率 $a$，忽略其他时长、相同 placement/格式、未截断）。$v=2$ 的临界值正好是 $1-\sum p_e^2/\sum p_e$；对更长块解单调方程，没有理由用边际命中率代替条件复用。平坦冷尾 $p_C=(1-h)/24$，临界值是 $1-p_C$；在总冷概率相等的独立模型里，平尾由凹性给出最大的并集。右表还计算了 $p_r=\min(1,k r^{-\zeta})$，按 $\sum p_r=16$、前 128 占比 $h$ 解 $k,\zeta$ 的 **合成 clipped Zipf**（不是 Hy4 实测）。

| 热命中 $h$ | $D_1$ GB/行 | 40 GB/s DDR-only 上界 tok/s | 平冷尾 $D_8/D_1$ | $v=8$ 独立临界：平尾 / Zipf | 平冷尾 + 复制 $\rho=.65$ 时 $D_8/D_1$ / 临界 |
|---:|---:|---:|---:|---:|---:|
| 25% | 1.796 | 22.28 | 7.178 | 96.875% / 96.875% | 3.297 / 71.81% |
| 50% | 1.197 | 33.42 | 7.440 | 97.917% / 97.829% | 3.347 / 72.37% |
| 60% | 0.958 | 41.77 | 7.549 | 98.333% / 98.211% | 3.367 / 72.59% |
| 75% | 0.599 | 66.83 | 7.714 | 98.958% / 98.803% | 3.398 / 72.93% |

复制模型：以 $\rho$ 复制上一行完整 top-16，其余时刻独立重抽，仍保持热度分布。单 expert 的访问概率 $1-(1-p_e)[1-(1-\rho)p_e]^{v-1}$。只要冷尾仍近独立，**热度本身降低绝对读量、抬高相对接受率门槛**；真正让门槛从 98% 附近下降的是冷集合在验证行之间复用。$h=.60,\rho=.65,a=.80,v=8$ 算例：每行逻辑摊销 $8/3.367=2.38$×，但每个**提交** token 只减少 $4.161/3.367=1.24$×；算得八行也没有八份收益。核对每层和每请求的冷专家首次出现、reject 行、重用距离及 $r_e$（expert multiplicity），分别比较 `h` 与相关性而不是拟合一个混合常数；L0 的五行 prompt 只能作计数 fixture。

### 1.3 两段、树、suffix：怎样少读失败路径而不改目标

1. **先试「免费边界检测」的两段链。** Stage A 吃 anchor 加前 $m$ 个提案，若前 $m$ 全过，末行 logits 已经可以产生 bonus，亦能**不用前传第 $m+1$ 个候选**就检测其是否为该输出（greedy 或 target-first）。若它不匹配，发正确 bonus，结束；匹配时它已经是新 anchor，Stage B 只须前传它及剩余 $q-m-1$ 个提案。无截断且在命中时总继续，与全块同分布/同 greedy 结果、同 $\bar C_v$，但第二段触发概率是 **$s_{m+1}$**，不是 $s_m$。条件墙钟为
   $$
   \bar T_{\rm split}=\bar T_A+s_{m+1}\,\mathbb E[T_B\mid\mathrm{boundary\ hit}],
   $$
   已付的 drafter 只计一次；$T_B$ 含再 launch/同步、KV/index check、被重复读的 panel。示例（仅 verify）：$m=2,a=.8,T_A=57$ ms，$T_B|\mathrm{hit}=70$ ms，则 92.84 ms 小于单段 110 ms；如果条件尾段为 110 ms，则 113.32 ms，分段应关。是否继续可用新状态比较 $\Delta R-\lambda \Delta T$，不能拿无条件尾段平均代替命中条件。处理 EOS、长度上限和已发输出后的新 pending anchor；不双计 boundary token。
2. **按层真实冷字节二次筛选（先 greedy / target-first）。** 已做前面层的 suffix 不追回成本；在当前层 router 后、DDR 出车前，按精确的 layer prefix unions 更新 $\widehat T^{\rm remain}$，在当前 $v$ 内裁成更短前缀。减少的是真正未发车的冷 panels 和后续层工作；前层浪费算账。只有在原生 lookup、SWA ring、IndexPool partial group 与 mRoPE 对 retained prefix 等价时启用；所有丢弃行均用 sidecar，不写 committed 状态。先用离线 fault injection 逐拒绝位置对拍，再尝试 runtime 裁宽，避免频繁 host/device 栅栏吞掉收益。
3. **树 / suffix 只在相同字节与 gap 预算比。** suffix 用当前请求较早上下文中的重复 token 串或 2/3-gram 辅助；先比较 **便宜 suffix 单链 / DFly 单链 / 至多一条浅层备用分支**，无匹配退 DFly 或 target-only。不要把 suffix 直接提交或跳过其祖先。若 $S$ 是 ancestor-closed 候选节点集，greedy / target-first 下 $R=1+\sum_{n\in S}\Pr(n\text{ 被提交为候选})$（不截断）；冷成本按所有节点路由并集，不按只到达的分支计。每个候选节点贡献其真实新增 cold panels，固定路由时并集代价单调次模；受 ancestor 约束且与 $R-\lambda T$ 联动，小候选集直接枚举，不宣称贪心全局最优。上游 [SuffixDecoding][suffix] 和 [SpecFit][specfit] 是对照；后者针对 H2D 与 Qwen 系列，不是本机 CPU-in-place 的速度证据。Hy4 原生 slot 没有给任意候选树的独立 logits；扩树靠独立合法提案，不能把 7 槽重新贴标签。请求内 suffix 不建立跨用户的文本捷径。
4. **精确性随采样规则判定。** Greedy 直接核验 target argmax，任意先选宽度/树都可以；接受状态只由逐前缀 target 决定。采样第一版可用 **target-first**：在每个到达前缀从真实 $p$ 抽一次，命中已验证子节点才复用，否则发该 token 并停止；选树/宽度不改这个 draw，draft RNG 与 target RNG 分离。其接受可能比 Leviathan $p/q$ 小。[标准拒绝采样][leviathan] 要用真正的逐前缀 proposal $q$，并且在采该 proposal **之前**决定是否调用该 kernel，或严格处理被筛选后的条件 proposal；不能看过随机候选/其后续 LC confidence/真实路由再随意选择用 $p/q$ 还是 $p$。反例：$p=q=(.5,.5)$，只有抽到 A 才走 accept，否则重新从 $p$ 抽，A 概率变 **.75**。两段链若用 $p/q$，必须按预定规则完成边界 proposal 的接受/残差采样，之后才按结果决定是否继续，不能在拒绝时另取无修正 bonus。默认采样与 greedy 分报；不具备 exact sampling 则在该模式关 spec。

## 2. 三站 critical path：先缩 barrier，再谈“完全重叠”

### 2.1 42 层事件图和容量合同

持有每层主干状态的卡记为 $g_\ell$；它常驻 Engram 小权重、iHC、该层 MLA/IndexPool 或 SWA、router、latent 前后投影与 shared expert。第一版让 9070 XT 做更多 FP8/attention，把 VII 作为 resident expert worker；但 **不能**假设同时把 11.231 GiB 固定块及 8–10 GiB 专家都放 9070 XT。若超每卡预算，用**一次或少量连续层切割**让另一卡拥有部分主干层；不做每层搬完整 KV 或轮转两卡当 owner。一个跨 owner 边界的 BF16 iHC state 是 $4\cdot3072\cdot2=24{,}576$ B/row，从 D2H 到 H2D 两跳，另计事件、metadata 与 5 个 draft taps；放置 DFly 时量这 5 处已提交的 KV reads/indices，避免为了重叠把整段 DSA latent KV 复制到每卡。可用于 L1 的一组**试算约束**：专家 8/10 GiB，其余固定块 7.00/4.231 GiB，余 1.00/1.769 GiB 放 KV/scratch/余量；实际固定块分法和可行 context 未验证。每卡留长上下文余量，而不是用总和掩盖单卡 OOM。

以整块同层 barrier 为基线，层 0 是 `read/attn/iHC → dense FFN → residual`，之后 41 层依次：

| 结点 | 真正依赖 / 可重叠范围 |
|---|---|
| $E_\ell$：Engram row/pages 到达 | 只有 0-based 1/11/21/31；token history 一知即可从 SSD 发起，前驱层还在运行也可读。该层融合仍依赖当前 hidden，deadline miss 才暴露；I/O 送达/散射要与 CPU/DDR4 竞争。 |
| $P_\ell$：层入口 → Engram merge → iHC / MLA+SWA 或 DSA+IndexPool → FFN 入口 $x$ | 依赖上一层已完成的 residual/必要的 owner 转移；不能与**本层冷专家计算**重叠到整个 P 块。已预取的 KV/Engram 不代表上游已完成。 |
| $R_\ell,L_\ell,F_\ell$：router、$z=P_\downarrow x$、shared FFN | 都可从同一个 $x$ 发出；shared 不等 routed。设备同流/同 CU 或 HBM 饱和则可能串行，GPU0 本地专家与 shared 可测同流、双流和低占用 tiled overlap，不能把 graph 并发等同于并行。 |
| $C_\ell,G_{0\ell},G_{1\ell}$：三站 routed | 依赖精确 top-16/weights 与 $z$；按 expert-major 形成 per-expert row list。CPU 只 D2H 所需输入，再 H2D 响应；非 owner GPU 是 D2H→主机→H2D，回程反向两跳。本地卡只读本地进出，热权重不走 host。CPU 缓冲与跨卡 DMA 按 host link/DDR 带宽共享排队。 |
| $M_\ell$：combine → $P_\uparrow$、与 shared 相加 → sandwich norm / iHC residual | routed reduction 必须等各站必要的响应；$P_\uparrow$ 可先于 shared 完结，但最后要等两路。完成后才产生同一行下一层的输入。未接受行的 KV/index/SWA/capture 只留试探副本。 |

对给定调度，加入**资源次序边**（实际 stream、DMA 队列、CPU worker、需要串行的 scratch）。测各结点时长 $d_n$，用绝对 finish time

$$
F_n=d_n+\max_{u\in{\rm dep}(n)\cup{\rm serial\ queues}(n)}F_u,\qquad
F_{\ell,{\rm out}}=\max(F_{\ell,{\rm shared}},F_{\ell,{\rm up}})+d_{\ell,{\rm post}},
$$

其中 $F_{\ell,{\rm up}}$ 从三站所有必要的 return 完毕后，加**参考顺序** combine 与 $P_\uparrow$。对不能完全独占的 DDR/显存/CU，按在 **同一重叠配置**下采集的开始、完成与等待时间计算 $d_n$，或将工作分 tile/把 contention 显式作容量约束；仅用单核 standalone 时长套最长路不是实机时间。最终尾部还有 head、验收、状态提交的依赖链；draft 和 verify 用 round DAG，不假设可减去任意相加的 busy 段。逐层的 $\max$ 要**沿层相加**（或按 tile DAG 用全图最长路），不能用 $\max(\sum_\ell T_C,\sum_\ell T_0,\sum_\ell T_1)$ 代替逐层 barrier；例如两层支路 $(4,1)$ 与 $(1,4)$ ms，真实等待 8 ms，而后式只给 5 ms。额外报告 dispatch-ready/start、return-ready、combine-ready 和暴露的 return stall，让 L1/L2 能找到哪条边需要删。

每站只传每行一个 BF16 1536 维输入和一个 latent 部分和时是 **6,144 B/row/layer/站**，41 层合计 **251,904 B**；远程 GPU 两跳各自承受这部分流量，不是搬权重。若 reference 需要原 slot 的乘加、cast 和累加顺序，则传该站 per-expert slot 结果（最多 16 份），主卡按 oracle 顺序规约；**代数上可合并，并非 BF16 partial sums 位相同**。本地和跨站精度（W4A8 与 W4/FP32 或 W4A16）先与 L0 的同一参考对齐，不拿把激活路径换掉的速度证明“无损”。跨链路的大约只有几十至几百 KiB/row，然而 41 个小包/事件的**固定延迟**可暴露；优先合并 dispatch 和结果、持久队列/复用 pinned slab。一个 24 KiB owner state 两跳在都达 15.75 GB/s 时理想线路仅约 3.12 µs；这不是交换实测，需计 host bounce、链路协商与事件等待。

### 2.2 计算 roofline、可执行重叠和目标条件

一个 routed expert 的每行三次 GEMV 逻辑主工作 $o_e=2\cdot3\cdot1536^2=14{,}155{,}776$ op（FMA 按 2，不含量化/非线性/规约）。若 $r_e$ 行共享一次 packed read，强度约 **$3.879r_e$ op/B**。令 $N^C_{\ell,v}=\sum_{e\in\mathrm{cold}}r_{\ell,e}$，分清它与 cold **unique** 数；在相同线程与读写并发下的 CPU 工作下界是

$$
t_{C,\ell}\ge \max\left(\frac{D_{\ell,v}^{\rm DDR}}{\beta_C},
                    \frac{o_e N^{C}_{\ell,v}}{\Pi_C}\right)
$$

（dispatch/return 的串行部分另入 DAG），$\Pi_C$ 是以同一逻辑工作量折算的**有效** CPU rate，不是 AVX2 指令峰值。40 GB/s 的 ridge 要约 **$155.15r_e$ Gop/s**；同一数据重复算越多行，越容易撞 CPU 解包/点积/激活墙。若各候选行边际 $h$ 相同，则 $X_v\le\Pi_C\bar C_v/[41\cdot16(1-h)\,v\,o_e]$；例如 $h=.60,a=.80,v=8$，要达到 30/40 tok/s，仅 cold 运算就要求 **≥214.24/285.65 Gop/s**，即便 DDR/PCIe/SSD 都不阻塞。反之若该轮其他暴露成本合计 20 ms 且 DDR 串行，要到 30/40 tok/s，$D_8$ 还须 **≤4.748/3.361 GB/轮**。二者是独立约束，不要把 2 个上界当可一起达到的实测。

**一条可证伪的 30–40 tok/s 路线。** 先对 $v=1$，若 DDR 是唯一可变串行项，非重叠开销取 8 ms，则
$$
h_{\min}(X)=1-\frac{\beta_C(1/X-0.008)}{B_*}.
$$
40 GB/s 时，30 / 40 tok/s 分别要 **57.67% / 71.60%** 命中；若只有 30 GB/s，则要 **68.26% / 78.70%**。此处 $h=.6$ 只是举例，未安装/量到。把 $a$、$D_v$ 与 $o_eN^C$ 一起代入如下 **均衡层/均值近似**（未把 $\mathbb E[\max]$ 错当实测的 $\max \mathbb E$）：

- $\tau_v=8+0.75(v-1)+3\,\mathbf1_{v>1}$ ms 作为 dense 层、串行前后、增长与 draft 的假设暴露开销；$B_{C,v}$、$B_{H,v}$ 是 §1.2 两桶复制模型的 41 层冷/热逻辑字节。每卡承担一半热请求；真实静态放置不保证均分。
- CPU 路径 $t_{C,v}=1.30+\max(B_{C,v}/(40\cdot10^6),\,o_eN^C_v/(\Pi_C\cdot10^6))$ ms；主卡路径 $t_{0,v}=3+0.30(v-1)+B_{H,v}/(2\cdot320\cdot10^6)$ ms、VII 路径 $t_{1,v}=1.8+B_{H,v}/(2\cdot400\cdot10^6)$ ms。这些 **仅是可替换假设**：320/400 GB/s 不是实测或 GPU 算力；固定项代指 shared 或桥接等。
- $T_v=\tau_v+\max(t_{C,v},t_{0,v},t_{1,v})$，输出用 $1000\,G_v(a)/T_v$。均衡是为了展示量级；真实层不均匀要回上面的 DAG，p95 不能由均值算。

| 命中 $h$ / 冷复制 $\rho$ / 接受 $a$ | $\Pi_C$ Gop/s | $v=1$ tok/s | 最优 $v$ / tok/s | 固定 $v=8$ tok/s |
|---|---:|---:|---:|---:|
| .25 / 0 / .80 | 180 | 18.45 | 1 / 18.45 | 12.25 |
| .60 / 0 / .80 | 180 | 30.08 | 1 / 30.08 | 20.99 |
| .60 / .65 / .80 | 180 | 30.08 | 2 / 33.14 | 22.78 |
| .60 / .65 / .90 | 180 | 30.08 | 3 / 35.80 | 31.18 |
| .65 / .65 / .90 | 200 | 33.06 | 3 / 43.32 | 38.60 |

第四行例，$v=3$ 冷权重 1.615 GB/轮、提交 2.71 个，即 **0.596 GB/提交 token**，较该放置 $v=1$ 的 0.958 GB 再省 1.61×。但 CPU 逻辑计算时间约 61.91 ms，超过理想 DDR 40.37 ms；$v=8$ DDR 只需约 80.62 ms 时 CPU 已需约 165.09 ms。**这给了可检验的否决条件**：即使证明了路由相关性，只看到 DDR bytes 下降也不应加宽。先把实测的 $h_\ell,r_e,\beta_C,\Pi_C,d_n$ 填入，再选择最优动作/速度门槛。

**用 L2 单层数据替换常数 CPU 算力项。** 上表的 180/200 Gop/s 是敏感性算例，不是 3900X 算力上限。实测 W4A32 的 $v=1,U=16$ 与 $v=8,U=16$ 折算是约 **171 / 650 Gop/s**（逻辑 ops ÷ 墙钟，含读权重，不能当指令峰值）。从这两点解出 82.696 µs/首次 panel、13.086 µs/额外调用，可替代 CPU 分支的 $\max$ 作一个**经验**函数：

$$
t_C^{\rm fit}(U,N)\;[\mathrm{ms}]
= t_{\rm bridge}+\frac{82.696\,U + 13.086\,(N-U)}{1000}.
$$

$U$ 是冷唯一 panel 数、$N\ge U$ 是冷调用数，桥接延迟不在 CPU-only 拟合里。按其它 L2 $v=8$ 验证点 $U=72,115,128$，它给 **6.687 / 9.680 / 10.585 ms**，实测 **6.751 / 9.765 / 10.700 ms**（低估 0.87–1.07%）。只是在**同一合成 benchmark 的其他形状**上对照；未验证真实路由、每层冷数不足 16、12 核争用、batch 内的 $r_e$ 分布改变或跨层同步。不能用拟合替代测量，但也不应假定复用时 $N$ 成本按 $v=1$ 线性膨胀。上线用实际 $h_\ell$ 和 $r_e$ 直方图按层查表。

非专家时间也不能乐观取 8 ms：若把 L2 9070 XT **单独**测的 q_b、MLA 核和 o_proj 按参考顺序相加，代表性满 SWA/DSA-2047 的 30/12 层共 **11.33 ms**，还未计 gate（串行再加 **4.31 ms**）、index、iHC、router、shared 或 I/O；最短上下文的对应三项约 9.17 ms。这不是融合后引擎的下界，但表明当前原型不能把 8 ms 作为默认。若把 L1 **独立顺序读** 46.44 GB/s 暂用于 $v=1$，额外串行开销 8→16 ms 会把 30 tok/s 的 $h_{\min}$ 从 **50.85% 抬到 66.37%**，40 tok/s 从 **67.02% 抬到 82.54%**。

**给前线一个可以直接证伪的 40 tok/s 条件。** 保留上表的 GPU 侧假设，将 $\tau_1$ 提到 16 ms，CPU 路径改用上述拟合，桥接 1.3 ms，其他按原模型。在 $h=.60$ 的假设下，若各行冷路由独立且 $a=.80$，最优 $v=3$ 也仅 **28.38 tok/s**；若实际冷复用达到复制模型 $\rho=.65$，则 $v=4$ 的预计 **40.27 tok/s**、固定 $v=8$ 则 **36.33 tok/s**（同场景 $v=1$ 为 **25.64 tok/s**）。此时 $v=4$ 每轮预期提交 2.952 个、冷调用 1,049.6 次，40 tok/s 预算 **73.80 ms**；CPU 分支须满足 **≤538.93 个冷 panel/轮，即 ≤1.967 GB**，GPU 分支和串行段也都要在预算内。该合成路由给 531.75 个 / 1.941 GB / 73.30 ms，**仅约 0.50 ms 余量**。这是量测的决策线，不是 40 已达标：哪怕调度/Engram 额外暴露 0.5 ms 或实际并集更大，该档就不过线。对同一预算，30 tok/s 则容许约 892.33 个 / 3.257 GB，作为分层降级目标。对真实 trace 高方差的层，不用均值拟合的点值给尾延时承诺。

**可以实现的重叠，按这个顺序：**

- **层内**：ready 后先发 CPU/非主卡队列，同时 owner 执行 shared、热专家；双缓冲 *当前层已知* 的 panel，Engram 确定性预取留带宽和优先级。CPU kernel 按 panel 分工，把同一 panel 的多个行留在同一个 L3 域/worker；测试绑物理核的 3/6/12 cores 与 SMT，比较跨 CCX 重复读取和 41 次事件延迟。让 CPU expert worker 少做调度忙等；配合 DDR contention 记录，把额外 DMA 或 SSD sampling 暂停对照。
- **跨层小波前**：$v>1$ 时，早一组因果行完成 $M_\ell$ 后可推进下一层的可用 attention/router，与晚行当前层 CPU 面板并行；先行的所有相关 prefix KV、完整 index group/own group 可见性必须已就绪。等待 barrier 原因可拆成 `router-ready / KV-ready / layer-ready`；分组造成 $U(S_A)+U(S_B)-U(S_A\cup S_B)$ 次重复 panel 读，只有省下的暴露时长超过这些读和额外 launch 才启用。$v=1$ 没有晚行可流水，下一层 exact route 又要前层完成；不能承诺全网 CPU 与 MLA 全重叠。
- **跨 round / DFly**：同一个请求的 verifier 必须先知道候选，下一次常规 draft 等 target 的 anchor/capture/indices，不能把本轮 draft 当 free overlap。安全实验是 **pending anchor 的前几层**与 drafter 并跑（前轮 capture 及先前 KV 作只读 snapshot），再把已经算出的 anchor KV、hidden、routes 拼回 verifier，后续候选仍需读到其祖先。只有 L0 证明两个阶段的 anchor/capture 位置和 commit 等价，且省时超过 KV barrier、跨设备取 KV/index 和丢失的 cold panel 复用，才保留。否则仅跨请求/设备利用率优化，另报并发，不混入单请求速度。

### 2.3 不按熵做静态配额，按「下一槽能省多少暴露毫秒」

若目标只最小化冷字节、每专家尺寸相同，一个候选显存槽的价值是 $b_4\,\Pr(e\in U_{\ell,v})$；有不同宽度/放置的状态按策略混合重放，不能拿 top-16 的 round-frequency 与每行频次混用。时间目标用 bucket 的 $\max$ 与 p95，从一张显式分配表 $\{\text{owner}(\ell,e)\in\{C,0,1\}\}$ 做合法 move / swap 重放：主要收益是减少 $[T_{C,\ell}-\max(T_{0,\ell},T_{1,\ell})]_+$，还要扣多一站同步、去/回程和 GPU kernel 排队。如果 CPU 已不在临界分支，同样的 DDR bytes saving 可能 **零墙钟收益**。每卡容量分别扣 KV/workspace；不要隐含在 RAM 留 18 GiB GPU 专家的镜像。候选有共激活时，拆两卡能降关键路径，也可能为一个小组付两次 AIO/host hop，只有 trace 决策。

机制例：平尾层每专家 $p=16/512=.03125$；尖峰层前 64 个各 $.20$，余 448 个各 $.007143$（两层各总和 16）。前 64 槽先给尖峰层；在两层都已获 128 槽时，把其中 64 从尖峰移到平层，平均减少 **1.543 次专家读取/行**、**5.631 MB**，若全为 40 GB/s 串行暴露约 **0.141 ms/行**。但若平层 CPU 早已被 GPU 路径隐藏，收益会改号。**推荐做法**：先用 L1 的按 ID prefix 作为 A；B 为均等每层频率；C 按下一槽边际字节跨层分配；D 为 C 上带每卡约束和真实路由共现的关键路径局部交换。用冻结的 prompt/request split 和固定预算比 $D/\sum C$、峰值占用和墙钟；只有后续证明有 spare 容量与复用才做 LRU/LFU。

## 3. 冷字节 1.5–2.5×：先区分「同一个目标」和「较小的目标」

### 3.1 严格等价路线：改变读取，不改变 checkpoint 的信息

**首选是命中率和物理 panel 复用。** 同一 $v=1$ 基线的广播、专家位宽和运算不变时，冷权重读改善比 $F=(1-h_{\rm old})/(1-h_{\rm new})$。从 $h_{\rm old}=.25$ 起，达到 **.50/.60/.70** 分别得到 **1.50/1.875/2.50×**；这条线不要求实现 W2，也不要求高投机接受率，但前提是 held-out 真有这样的热度。DFly 额外收益用 $\frac{\bar C_vD_1}{D_v}$ 乘正确的基线，不用 $vD_1/D_v$；阵列级重复 DDR 读、错预取与 CPU 算瓶颈须在墙钟实验中扣回。

- **Exact expert-major loop：** 一个专家所有选择它的 rows 共享其 INT4+scale panel。CPU 端用紧凑的 tile-major layout，把 3 路 packed/scale 就地解包并做多个行的 dot；W4 输入/激活语义保持，tile 不写全 BF16 矩阵到内存。只在设备间传 latent 和合法部分和，$P_\downarrow/P_\uparrow$ 各每层每行一次，不能移过专家激活；不按 token 重读同一站已用过的 panel。该布局消的是重复或额外 traffic，**不是**把 $v=1$ 一次必需的真实权重从 4 bit 变成 2 bit。若路由互不重合、K=1 无跨轮缓存，融合本身不会给 DDR 1.5×。
- **Lossless panel codec 要先做熵/逃逸统计。** 保留原始 BF16 scale，每 128 个真实 nibble 审计 min/max、码值数和数值直方图；按 4–64 KiB tile 计 headers、对齐、索引、解码后 scratch，不先把通用磁盘压缩率套到随机 expert fault。例：一组 128 个连续值跨度 ≤4 时用 base+2 bit，跨度 ≤8 时用 base+3 bit，其余 raw4；以 1 B tag/base 和 2 B scale 示意，三档 **35/51/67 B**，对照原始 **66 B**。只用 BASE2+RAW 时要 **至少 71.875%** 的实际触达组进 BASE2 才可能达 1.5×（平均 ≤44 B，未计 tile metadata）；单此格式的最好情况 66/35≈1.89×，**不可能**达 2.5×。非连续精确 palette（例如 4 个码值 + 2 B LUT）可另测，不和连续 base 假设混报。若统计显示 ~4-bit 熵，保留 raw4/仅 tile 重排。
- **有代价的反码率条件。** 原格式 4.125 bit/weight，保留 g128 BF16 scale 且无其它开销时，1.5/2.5× 的码流必须平均 ≤**2.625/1.525 bit/weight**。任意 4-bit 权重不可能普遍压成这些码率；码流能否达线取决于已访问专家的符号分布与局部相关性，不能用全表的边际直方图单独否定所有相关编码。做逐 tile 选择 `raw vs codec`（带读放大/解码时间），以 DDR 冷窗口下的实际 GB/token 与 µs/panel 决策。生成一次 sidecar 后逐字节还原对照（packed codes、scales、边界/尾部），CPU 直接消费 tile 流，别把 unpacked 全量中间再写回 DDR。若要叫**严格等价**，除 codec 能逐字节 round-trip，实际 kernel 还要证明使用同一量化语义、累加/舍入与目标状态；只有实数恒等且更换了 FP 运算次序，不等于位一致。
- **稀疏读取不是丢作用。** 小概率 expert 即使 combine weight 小也会改结果；无额外正确性证书，不能删目标权重、route、值或强行共用两行 gate。可以在**提案器/代价预测器**用近似路由/低 bit 信息，但原 target 仍要完整验证；这样分布安全，却未自动省 target 的冷权重。热权重也可保留原始 4-bit，先试减少昂贵 RAM reads 的 exact 轨，不改 router、Engram 或 DSA。

### 3.2 可控近似 A：W3 先做，W2 和 W4 逃逸按敏感度挑

按同一个专家 3×1536² = **7,077,888 权重**、BF16 scale、bit-packed 无额外 padding：
$$
b_{b,g}=7{,}077{,}888\,\left(\frac{b}{8}+\frac{2}{g}\right)\ {\rm B},\qquad
n_{\rm cold}=41\cdot512-5295=15{,}697.
$$

| 冷专家格式 | B/专家 | 相对原 W4-g128 理想字节比 | 整个冷集 GiB |
|---|---:|---:|---:|
| 原 W4-g128 | 3,649,536 | 1.000× | 53.352 |
| W3-g128 | 2,764,800 | 1.320× | 40.419 |
| W2-g128 | 1,880,064 | 1.941× | 27.485 |
| W3-g64 | 2,875,392 | 1.269× | 42.035 |
| W2-g64 | 1,990,656 | 1.833× | 29.101 |

1.50× 等于 ≤2.75 effective b/w：如果只有 W3/W2、同样 scale 和实际调用分布，至少 **37.5% 的实际触达权重**要用 W2（加 W4 逃逸需更多）；目标 2.50× 则 ≤1.65 effective b/w，单纯 W2-g128 仍不够。若与削减真正触达 panel 的选择结合，W3 要再减少 **12.0%** 读量才达 1.50×，达 2.50× 要 **47.2%**；W2 达 2.50× 还要 **22.35%**。这些是相同比较基线的理想预算，不计 format metadata/变更的活跃专家分布。缩 RAM 占用**不自动**增加 VRAM；若为了长 context 把更多专家迁回 RAM，需重算 $h$ 和冷算量。有原 checkpoint 的 SSD fallback，估计切换峰值，不能同时留两份 53 GiB 冷权重。

- **按运行时敏感度分层，而不是「所有冷专家重要性一样」。** 4→3/2 是从现有 INT4+scale 的去量化值做第二次量化。按独立校准集取每专家各 projection 的真实输入 $z$（down 用 clamp+SwiGLU 后的输入），用 $\mathbb E\|E z\|^2=\operatorname{tr}(E\Sigma_z E^\top)$ 或分位误差选 scale/outlier 策略。以 held-out 专家新读的概率、tile 字节和当前关键路径作收益；罕见语言/代码/视觉高度专用或 gate/down 敏感的专家/矩阵保留 W4。W3 的 AVX2 解包可能比 W4 慢；跨 3-bit 边界和 LUT/fallback 要计进 CPU effective rate。配对同一 $r_e$ 和搬运路径，只有 $\max(B_b/\beta_b,O/\Pi_b)$ 加额外 sync 小于实际 exposed 路径才有用。
- **局部误差能估，模型质量不能由码率推出。** 同一输入 $z$，设 $E_g,E_u,E_d$ 是近似矩阵减参考矩阵，$P=\mathrm{SiLU}(\operatorname{clip}_{\le10}(W_gz))\odot\operatorname{clip}_{[-10,10]}(W_uz)$。clamp 是 1-Lipschitz、gate 的 SiLU 幅值 ≤10、SiLU 导数绝对值 ≤$1+1/e$，实数域有
  $$
  \|\tilde f-f\|_2
  \le \|E_d\|_2\,\|P\|_2+
   10\|\widetilde W_d\|_2[(1+1/e)\|E_gz\|_2+\|E_uz\|_2].
  $$
  可用 Frobenius 范数作谱范数保守上界，以激活 replay 找松紧；这个界**没处理离散 W4A8 量化/舍入**，也没处理跨层 router/indexer 的不连续跳变，不能作全网质量证书。[QMoE][qmoe] 证明其他 MoE 有专用低比特格式的先例，不能迁移其误差或 GPU 吞吐到本机。

### 3.3 可控近似 B：先算原 top-16，再在冷预算内保留质量

router 选择由 sigmoid 加 correction bias 排序，但归一的**实际 combine** 权重来自未加 bias 的 sigmoid（确认 [R1 MoE 公式](R1-web-systems.md#3-主干数学l0l2-先比中间量)）。记原归一系数 $\alpha_e$、routed scale $\gamma\simeq3.998$，质量保留阈值 $\tau$ 在**原 top-16 集合内**计质量。优先保持全部显存选中项（对 DDR 已无价），再按真权重或校准的贡献上界补冷项直到 $\sum_{e\in R}\alpha_e\ge\tau$；可附 cold-min-K 与 floor，不能用更小的 top-k 直接改变原分母。对同一输入，丢弃冷项 $\delta=\sum_{e\notin R}\alpha_e$，若不重归一：
$$
\|\Delta y_{\rm latent}\|
\le \gamma\sum_{e\notin R}\alpha_e M_e(z)\le\gamma\,\delta M(z),
\qquad M_e(z)\ge\|f_e(z)\|.
$$
若重归一，误差由两组均值差 $\gamma\delta(\mu_{\rm drop}-\mu_{\rm keep})$ 决定，一般上限变 **$2\gamma\delta M$**（方向取决于差的约定）；它不是把 lost mass 补回来。之后至少乘 $\|P_\uparrow\|$，还要传播共享向量上的 RMSNorm、残差和下游状态；接近 top-k/logit ties 时可改离散结果。一处 token 比对或 $\delta<0.05$ 不保证未来 KV 精确。默认先测不重归一以及 $\tau=.99,.975,.95$，以 reference 读出的真实系数计账；平均截断阈值不是质量证明。例：16 项等权时，$\tau=.95$ **一个也不能丢**。L0 短 fixture 的 top-8 mass 只有 54.89–74.71%，至少说明“总能砍到 8 而不丢 5% mass”不成立。

**多验证行不能按删掉的调用数算 DDR 节省。** 当且仅当同一冷专家在该层的**所有**保留行都不再需要时，才释放整个 panel。可在每层小集合中做二元选择 $z_e\in\{0,1\}$（$1$ 表示该 panel 全删），最大化 $\sum_e b_e z_e$ 或省下的暴露时间，满足每个验证行 $j$ 的 $\sum_{e\in S_j}\alpha_{je} M_e(z_j)z_e\le\varepsilon_j$（或对应 mass 预算）；先用按最紧约束的节省/误差排序 + 逐行边界检查。只删一行调用可能省 CPU 算，不省 DDR 权重。按冷专家频率、不同 W2/W3 和剪枝重新实测 DFly 接受曲线与拒绝后的状态；不把这些近似和严格等价路线混在最优案例里。[MoE-Spec][moespec] 的专家预算丢弃也是效果与质量的权衡，不作精确 verifier 的先例。

## 4. 验收顺序：让实验直接决定该不该上线

| 顺序 / 负责人 | 最小可执行对照 | 建议上线门槛（不是测量值） |
|---|---|---|
| **P0 · L0/L1/L2：可回放的 DDR/三站基线** | L0 先用 `france.npz` 的 `L*.route_ids/route_weights` 与 `oracle/extensions.py:37–40` 核对 slot/路由格式；另采真实 rollout 使 `routes[v,41,16]` 含所有 rejected 行。在 `wt/L2-core-kernels/kernels/bench_moe.cpp:105` 的冷工作集路径校验 AVX2，再用同一专家真实 packed+scale 比 CPU/resident GPU/H2D-on-demand。$r=1,2,4,8$，记录 3/6/12 物理核与 CPU+DMA/SSD 并发对照。L2 已给 slice 对照数据，下一步优先真实路由及 42 层尾部；L1 `tier_loader.hpp:109` prefix 只是控制。 | 先有数值和状态 oracle，再看哪段最长；若 CPU 至少比搬冷权重的路径短 15%（含 dispatch/return/reduce）且 p95 不退，设为冷默认。若 $\Pi_C$ 达不到目标线，优先修 CPU tile/unpack 或降低验证宽度，不拿 DDR 峰值补缺口。 |
| **P1 · L1：同容量的全局放置** | A/B/C/D 按 §2.3，交叉验证短/中/长 context、语言/代码，输出每层 $h_\ell$、warm/cold byte 和设备关键路径占比；计两卡分别的峰值与 RAM 唯一容量/副本。 | 对同请求，冷 DDR bytes/commit 降 ≥10%，且关键路径和吞吐改善才部署。测到 40 GB/s 且其它开销近 8 ms 时，30 tok/s 所需命中见 §2.2；不能拿训练集频率或少数长序列补齐失败的 holdout 桶。 |
| **P2 · Draft/L0 + L2：8 宽扫、校准、再自适应** | 先 test target-only、每个固定 $v$、轻量控制；按 $A\ge i-1$ 风险集标注 $a_i$，并做所有拒绝点及 bonus/EOS/上下文边界的次轮 parity。测主机计算、传 confidence 和 draft 已付时间。新模式用 paired 请求端到端，比最优固定宽度而不只比 $v=8$。 | 相同语义，adaptive 较最佳固定吞吐 ≥1.10×（配对区间下界 >1.0），p95 gap 不退 >5%；未见域/成本不准降到保守宽度。用匹配 ref 的 K=1 比较是否真的过 30 tok/s，不能把短窗口 burst 当稳态。 |
| **P3 · L1/L2/Draft：节省的边重叠** | shared 并行 → 小包合并 → 2 段免费边界 → 早行波前 → suffix 小树。一次只改一项；对比真实 critical-path milliseconds、DDR 重读、CPU/GPU 空闲和 p95；两段记录 $\Pr(\mathrm{hit})$ 与条件尾段。 | 需要完整请求/次轮状态 parity；预期省下的暴露时间大于增加的 panel/同步，实际吞吐 ≥1.05× 才保留；SWA/DSA rollback 对拍不过立即关相应模式。 |
| **P4 · L1/L2：可逆压缩** | 先取热/冷访问加权的 expert panel 样本做 BASE2/3、palette/raw 直方图，再合成 codec 的 tile bytes 与 DDR-vs-decode 对照，命中才实现 loader sidecar。 | 逐字节 round-trip（包括 scale）且参考路径 oracle 通过；任一格式若只降低文件大小、不降 CPU 暴露延时，不为速度开。精确路线优先，不承诺 1.5×。 |
| **P5 · L0/L2：独立的近似模式** | 以同 checkpoint 的精确最快方案为基线，分别跑 W3、敏感度选择 W2、mass pruning，再做合并；测实际 bytes/commit、$\Pi_C$、router/index drift、下游 logit/KL、任务成绩与 p95。 | 速度门槛建议 ≥1.50× 冷字节改善、≥1.10× 吞吐、p95 gap 不退 >5%。此外预注册质量门槛（初筛 e.g. **mean NLL 增量 ≤0.02 nats/token**，关键任务分桶正确率差的配对 95% 区间下界 ≥−1 pp）；样本不足报未验证，任一关键桶不过即回退。近似开关独立默认关闭，不把个别 prompt 的 exact tokens 当质量保证。 |

**采集最小合同。** 每轮存无文本 request ID、checkpoint/实现 SHA、模式/seed、context/width、7 个置信分数、cost/survival 预测、实际 $\mathbf1[A\ge i]$ 标签与 censor flag、提交数和发出时间；每层存各站实际 residency/migration、每前缀冷并集/增量、panel 读次数、num rows、全宽路由、score gap、ready/submit/start/end 事件、Engram deadline、DDR/PCIe/显存读字节或标为 proxy。对每种 width 和基线预热后配对；报告 $\sum C/\sum T$、p95 gap、p95 staleness/I/O 和按请求重采样的置信区间，固定排队和探针比例。PMU 若不可得，不把 tensor payload 称作物理 DDR 计数；注明计数器与消耗的监测开销。每轮代价用关键路径，验收时将慢的长上下文、拒绝分支和 aux fallback 都计入分母。记录到前线 ledger；R2 不运行 GPU。

### CPU-only 最小复算

**本轮自检已通过。** 直接运行本文 Python，输出 `v8_cold_growth=3.36741; policy=33.33 tok/s`（均为合成 fixture）。另对照了 160 组穷举宽度策略、128 种两段接受路径、固定 top-k 的复制模型、103 个 nibble codec round-trip、丢掉 layer barrier/错误采样的负例和上文 14 行数表。验证的是数学和字节账，不是 Hy4 的端到端 parity、质量或速度。

以下代码复算主结论并验证「逐轮比率」反例；输入均为显式合成，不调用模型或机器 benchmark。将实际统计代入前，先运行该 fixture 避免宽度/单位错位。

```python
from math import isclose

L, TOP, E = 41, 16, 512
N = 3 * 1536**2
B4 = N * (64 + 2) // 128
B1 = L * TOP * B4

def geom(v, a):
    return sum(a**i for i in range(v))

def cold_growth(v, h, rho=0.0):
    p = (1.0 - h) / 24.0
    return 1 + (1-p)*(1-rho)*geom(v-1, 1-(1-rho)*p)

def choose(actions, price):
    """Actions are [(expected_committed, expected_wall_ms), ...], in width order."""
    return max(range(len(actions)), key=lambda i: actions[i][0] - price * actions[i][1])

def solve(states):
    """Equally weighted counterfactual request states, positive ms, no transitions."""
    price = 0.0
    for _ in range(64):
        picks = [choose(actions, price) for actions in states]
        pairs = [s[i] for s, i in zip(states, picks)]
        result = sum(c for c, _ in pairs) / sum(t for _, t in pairs)
        if isclose(result, price, rel_tol=1e-13, abs_tol=1e-15):
            return result, picks
        price = result
    raise ArithmeticError("price did not converge")

if __name__ == "__main__":
    assert (B4, B1, int(18 * 2**30 // B4)) == (3_649_536, 2_394_095_616, 5295)
    assert isclose(cold_growth(8, .25), geom(8, 31/32))
    assert isclose(cold_growth(8, .60, .65), 3.367413760250054)
    assert isclose(geom(8, .80) / cold_growth(8, .60, .65), 1.235707725946635)
    price, picks = solve([[(1, 10)], [(1, 50), (2, 90)]])
    assert picks == [0, 0] and isclose(1000 * price, 100/3)
    fast, slow = (57 + .8**3 * tail for tail in (70, 110))
    assert isclose(fast, 92.84) and isclose(slow, 113.32)
    assert fast < 110 < slow
    # L2 single-layer W4A32 data (us): 16 unique at v=1 and v=8.
    first, repeat = 1323.137 / 16, (2788.787 - 1323.137) / (128 - 16)
    v, h, a = 4, .60, .80
    n1 = L * TOP * (1-h)
    u = n1 * cold_growth(v, h, .65)
    n = n1 * v
    cpu = 1.3 + (first*u + repeat*(n-u))/1000
    fixed = 16 + .75*(v-1) + 3
    cpu_only_wall = cpu + fixed  # CPU is exposed in the illustrative DAG
    assert isclose(1000*geom(v,a)/cpu_only_wall, 40.27266148082329)
    u_cap = (1000*(1000*geom(v,a)/40-fixed-1.3)-repeat*n)/(first-repeat)
    assert isclose(u_cap*B4/1e9, 1.9668392641511987)
    print(f"v8_cold_growth={cold_growth(8, .60, .65):.5f}; policy={1000*price:.2f} tok/s")
    print(f"v4_cold_budget_at_40={u_cap*B4/1e9:.3f} GB/round (model only)")
```

## Sources

- 本工作区：[CHARTER.md](../../CHARTER.md)、[SCOREBOARD.md](../../SCOREBOARD.md)、[GRAVEYARD.md](../../GRAVEYARD.md)、[Wave 1](R2-algo-math.md)、[R1 核对源码与工件](R1-web-systems.md)。本轮只读来源另含 `oak-direct` 下三个 `wt` 工作树的目录、L0 NPZ 的特定 shape/小 routing 数组和 CPU cache sysfs。已有 [L0 oracle](../../control/ledger/L0-oracle-and-spec.json)、[L1 放置/总线](../../control/ledger/L1-memory-tier-loader.json)、[L2 单层 kernel](../../control/ledger/L2-core-kernels.json)，没有全模型 decode 或真实 DFly 路由/接受 trace。
- [Tencent INT4 config][hy4cfg]、[SGLang DFly serving 实现（固定提交）][sgcommon]、[AngelSpec 训练/导出配方][angelspec]、[DFly2 论文][dfly2]：槽位、置信度特征、KV/Index Share 的依据；这些来源不证明 Hy4-INT4 在本机的置信校准和接受率。
- [Leviathan et al.][leviathan]：精确拒绝采样；[DISCO][disco]：动态 lookahead 的先例；[SpecFit][specfit]：按专家并集预测 offload 的树选择；[SuffixDecoding][suffix]：复用已有 token 片段作为提案。这里独立推导了 CPU-in-place、已知/未知字节时点与全局提交率的价格规则，未照搬论文吞吐。
- [Fiddler][fiddler]：移动激活/权重两条调度路径；[QMoE][qmoe]：专用极低比特码流的先例；[MoE-Spec][moespec]：专家预算是效果/质量权衡。均不能代替当前 W4 target 的 parity 或 AMD benchmark。

[hy4cfg]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/main/config.json
[sgcommon]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_dfly.py
[angelspec]: https://raw.githubusercontent.com/Tencent/AngelSpec/a82c5bd89cdff9f984692b93e90fb1ebf5777af5/examples/hy-v4-1-flash-dfly21/README.md
[dfly2]: https://arxiv.org/abs/2611.34776
[leviathan]: https://proceedings.mlr.press/v202/leviathan23a.html
[disco]: https://arxiv.org/abs/2405.04304
[specfit]: https://arxiv.org/abs/2610.15417
[suffix]: https://arxiv.org/abs/2411.04975
[fiddler]: https://arxiv.org/abs/2402.07033
[qmoe]: https://arxiv.org/abs/2310.16795
[moespec]: https://arxiv.org/abs/2602.16052
