# R2 Wave 4｜跨层流水、冷专家裁剪、混合位宽的速度前沿

**2026-12-25 CST · Hy4.1-flash-INT4 · oak-direct · 单请求稳态。** [Wave 3](R2-wave3-topology-and-spec.md) 的 A0 主干、B25 对照不变。本轮只用本地 CPU 复算、轻量只读 SSH（已存 oracle 回放及 **2.25 MiB packed + 72 KiB scale** 权重抽样）和公开资料。**没有运行 GPU 命令、完整模型推理或构建。** [Scoreboard](../../SCOREBOARD.md) 只有 L0–L3，没有全模型 decode tok/s；40–50 与 60–100+ 均是设计区间，不是基线或实测结果。

**给前线的结论：**

1. **先优化每提交 token 的冷并集，再藏等待。** 精确路由预测只抢读、不代算。§2 的同工作量双站模型每跨一层最多消掉一次短站气泡；一旦切 tile 重读 panel，收益能反转。试 A0 的短 causal tile，而不是重写成同一行跨层的“并行”。
2. **不把小权重当零。** 5 token × 6 层的真实 L0 路由中，`τ=.20`、固定 129 热 ID 对照可省 **34.15% 唯一冷 panel**，却丢 **17.21% 平均 combine mass**，局部 latent 扰动 p95 **37.44%**。证明了可能省字节，**没有**证明 PPL 近乎不变；2% 逐行 mass cap在此样本省 **0**。
3. **不立项做全量无损 W3。** 36,864 个真实 INT4 g128 组中，连续区间能精确进 3 bit 的是 **0**；抽样的无损快速候选连原大小都没稳定打过。2/3/4 混合或五值非对称确实能在**字节账**上超 1.32×，先看校准后的损失/位宽 Pareto，达标才做 AVX2。

## 1. 60–100+ tok/s 的必要条件

**同机证据。** 41 MoE（第 0 层 dense），12 DSA + 30 SWA；每个 routed expert **3,649,536 B = 3.480 MiB**，含 55,296 个 g128 组的 INT4 与 BF16 scale，不含共享 latent 投影。[L1](../../control/ledger/L1-memory-tier-loader.json) 的 3900X 12 核顺序读 **46.4443 GB/s**；GPU0（9070 XT，X570 Gen4 ×4）与 GPU1（Radeon VII，CPU Gen3 ×16）64 MiB pinned H2D/D2H 分别 **6.506/6.562、14.175/14.276 GB/s**，无 P2P，不能外推小包启动延迟与共享 DDR/X570 的并发吞吐。[L2](../../control/ledger/L2-core-kernels.json) 的冷 W4A8 `K1/U16` 为 **1.353569 ms / 43.14 GB/s**（逻辑字节），合成三站 **0.857235 ms**，不含完整模型的 router、MLA、shared 和等待。[L3](../../control/ledger/L3-kv-engram-dfly.json) Engram 四层 hash→I/O→残差 p50 **1.22757 ms**（64 行 ready **0.488487 ms**）；DFly A8 7-query p50 **10.5938 / 14.0472 ms**（64 / 2048 selected history，真实权重、合成输入）。两者不是已测整轮暴露时间；**3 ms draft 仍是 L6 目标**。

设 $C$ 是**每轮实际提交** token 数（常规推测轮 $C=1+A$，EOS/长度按实计），$V$ 是实际 target 行数（原生 DFly：pending anchor + 7 proposal，$V\le8$）。接受不了的行依然可能读冷权重、写暂态 KV/IndexPool、用 Engram。跨轮主指标 $\widehat R=\sum C/\sum T$，不用 $\operatorname{mean}(C/T)$ 或 `verified rows/s`。冷唯一专家的层均值 $\bar U=\sum_{\ell=1}^{41}U_\ell/41$；无 LLC 复用、无重复读、未压缩时每轮冷字节 $B_c=0.149630976\,\bar U$ GB，少一个**每层平均**冷专家约少 **3.222 ms** DDR 服务（46.4443 GB/s 同机参考）。并发要另计 PCIe host copy、预取废流量、scale/metadata 和 scratch 的实际 DDR 流量。

**前沿算例（不是实测或接受率预测）。** 把 $d$ 设为必须在 target 冷读之前完成、且不与之重叠的 draft 时间，忽略其余开销，用 L1 速率 $\beta$ 作乐观参照。目标 $r$ 要求 $B_c\le\beta(C/r-d)$；若有已证的其他不重叠成本 $s$ 再减 $s$。如果真的跨 draft 与 target 重叠了物理读，改用 §2 的 DAG；无任何串行假设的 DDR 资源预算是 $\beta C/r$。括号是 $\bar U$ 的上限，按原 W4 大小计算。

| 每轮假设 | 60 tok/s：GB（panel/层） | 80 tok/s | 100 tok/s |
|---|---:|---:|---:|
| K1，$C=1$，无 draft | 0.774（5.17） | 0.581（3.88） | 0.464（3.10） |
| $C=3.52$，$d=10.594$ ms | 2.233（14.92） | 1.552（10.37） | 1.143（7.64） |
| $C=6$，$d=10.594$ ms | 4.152（27.75） | 2.991（19.99） | 2.295（15.34） |
| $C=6$，$d=14.047$ ms | 3.992（26.68） | 2.831（18.92） | 2.134（14.26） |
| $C=6$，**目标** $d=3$ ms | 4.505（30.11） | 3.344（22.35） | 2.647（17.69） |
| suffix 命中，$V=8$、每槽条件接受率假设 .95，$C=6.732$，$d=0$ 理想 | 5.211（34.82） | 3.908（26.12） | 3.126（20.89） |

$C=3.52$ 仅取 [SGLang INT4 H200 GSM8K](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash) 的 acceptance length 作灵敏度输入，不移植接受率；$C=6$ 也是假设。若 $C=6,\bar U=24,d=10.5938$ ms，冲 100 tok/s **至少少 36.1% 冷字节**，若 $\bar U=32$ 则至少 **52.1%**，二者都还没给 GPU/iHC/SSD 留预算。把 draft 从 10.5938 降到 3 ms 仅多 **0.353 GB/轮 ≈ 2.36 panel/层**。相反 K1 就算 60% call hit，6.4 冷/层在同一内存模型已耗约 20.62 ms，不能单靠流水跨 60。真正高杠杆是高存活前缀 + 小冷并集；用 [Wave 2](R2-wave2-breakthroughs.md) 的 $R-\lambda T$ 选择 suffix/DFly/宽度并记录两段验证触发，不把预测置信度当条件存活概率。

## 2. 把跨层流水放在正确的因果边上

### 2.1 同一行：可预测选谁，不可提前算真实冷专家

设 `H[l−1,i]` 是上一层完成后的 4×3072 iHC streams。[L0 layer/MoE](../../oracle/text.py#L149) 的依赖为：

```text
H[l−1,i] → 本层 Engram 残差（如有）→ iHC+norm → MLA/SWA/DSA（依赖 ≤i 的 KV）
         → after_attn → iHC+norm → x[l,i]
         → exact router(x), z=down_latent(x), shared(x)
         → hot(z) / cold(z) → 按合同合并 → up_latent + shared → RMSNorm → H[l,i]
```

因此 `cold(l,i) → H[l,i] → MLA(l+1,i) → hot(l+1,i)` 是硬依赖；**同一行节省的跨层 MoE/MLA 重叠为 0**。甚至知道正确 expert ID 也不知道真实 $z$。用 $\hat z$ 算 SwiGLU 再补差，至少要补两个投影对 $\Delta z$ 的乘法和非线性，通常重读同一权重；不算精确免费预计算。真正可抢跑的是权重/scale 的地址解析、预取少量 packed tile，以及假设 token IDs 已知时的 Engram hash、查表 I/O 与仅依赖表行的投影。Engram query gate 仍要等 streams；不能直接把 L3 的 1.23 ms 全扣掉。

**Early-router 设计。** 第一版就测两个时点：① 用上层真实最终 streams 的 3072 维廉价摘要，在本层 attention 前预测；② 用上层 `after_attn`（上一层冷路径还没完成）作为更早、也更不准的对照。按层蒸馏真实 $s+b$ 的 top-16 和本层冷 panel 需求；不把专家整数 ID 当成跨层共享语义。五个实际样本行 L1→L2 直接沿用 ID 的交集均为 **0/16**，只够否决这个 fixture 的朴素 carryover，不够评价探针。可先对照原 router 复用、512 类低秩线性投影、只预测冷 panel 三种。例 $3072\to64\to512$ 约 **0.459 MFLOP/行、0.4375 MiB FP16 因子**，原投影 $512\times3072$ 约 **3.146 MFLOP/行、6 MiB 逻辑 FP32 矩阵**。因子放 owner，不送完整 streams 给 CPU；发送少量预测 ID/偏移也要计 DMA 和启动。增益目标是**命中且留存的唯一冷字节/提前量**，不是 top-16 accuracy。

若可证 $\|x-\hat x\|_2\le\epsilon_x$，复用原 $w_e,b_e$ 的代理有 $|(\sigma(w_e^Tx)+b_e)-(\sigma(w_e^T\hat x)+b_e)|\le\|w_e\|_2\epsilon_x/4$（再加后端舍入界）。最小选中 lower bound 严格高于最大未选中 upper bound 时才认证 ID 集；普通学习探针无这个证书。**即使 ID 有证书，也要真 $z$ 和未加 bias 的真权重**。最先落地只把预测当 hint，不改变正式 router、merge 或采样。外部 [APEX](https://arxiv.org/abs/2608.11688) 同样区分保真预取与允许丢失专家的 stall-free 模式；[MoE-Infinity](https://arxiv.org/abs/2401.14361) 给出 trace-aware 预取对照，二者不是 AMD 实测。

**抢读额度。** 令 $B_p$ 为已发预取、$I$ 为 deadline 前读完且仍可供真路由使用的字节，$B$ 为原需求。在理想无额外写/逐出时，总读从 $B$ 变成 $B+B_p-I$，不是 $B-I$。提前窗口 $W$ 内只有 $\int_0^W\beta_{\rm idle}(t)dt$ 可用；可藏时间不超过 $W$、原 critical stall 和 $I/\beta_c$ 三者最小。错误预取/逐出/探针若挤到关键路径要全额扣回。若只领先 L2 的 GPU0 单 kernel SWA-512 **116.980 µs** 或 DSA-2047 **143.095 µs**，就算 DDR 全空也只可读 **5.43 / 6.65 MB ≈ 1.49 / 1.82 个专家**；不是这些 kernel 都有这么长独占闲带宽。3900X 4 个独立 16 MiB L3 域（[Wave 3](R2-wave3-topology-and-spec.md)），四个完整 panel 已吃 **13.92 MiB/域**，不能靠软件 prefetch 锁住整批；先按 CCX worker 试 0/1/2 panel 等价的 **tile burst**，原地址读，限制后台 DDR duty，优先真实 miss，未知闲带宽就关闭。先对照 oracle-K（真实 routes 向前泄露，只算天花板）、静态热度、probe、无预取；同样 placement/tier 与同一 request，记录错读、晚到、逐出和 p95 wall，净 wall 无改善就撤。

### 2.2 不同行：成立的 prefix wavefront，及精确气泡

令验证块按 causal 顺序分成 $P$ 个连续 row tile。$H[\ell,b]$ 完成后，只要本层 $\ell+1$ 的历史和 tiles $\le b$ 的可见 KV 就绪，即可跑 GPU 的 $\ell+1,b$，而 CPU 还在 $\ell,b+1$。**不跨过任意较早未完行。** DSA 只 rank 已完成的过去组（4 行一组、本组留一个槽再 causal 展开），SWA 只读对应位置过去 512 行；延迟的 tile 不能被后写覆盖。接 [L3 Cache](../../engine/runtime/cache.cpp#L113) 的 per-layer append 和 `view(l,tentative_prefix)`，补 GPU 事件保证 *written* 就绪，而不仅仅是计数器递增。IndexPool 当前组、SWA 环绕、DFly 五个 capture、Engram tentative history 都按原前缀，整轮只 commit 验证通过部分；不能因后 tile 先完成来提高接受数。现 L3 设备 cache 只允许 GPU0；B25 对照须先完成每层 owner 的 cache 分配和 view，不能只搬权重。

**给实现的精确式。** 图里分开 owner pre/attention、router/latent/shared、两卡 hot、D2H/CPU/返回、owner join、跨卡 host bounce、Engram I/O。为给定资源调度在同一不可重叠队列加先后边；每段
$$
F_v=d_v+\max(r_v,\max_{u\to v}F_u),\qquad T=\max_{\rm required\ sinks}F_v.
$$
其中 $r_v$ 是已知外部 ready 时刻，$d_v$ 用**混载**服务时间。某串行站的气泡 $T-\sum_v d_v$（同一轮时间窗）；精确节省 $T_{\rm baseline}-T_{\rm wavefront}$，可为负。owner 与 aux GPU/双向 copy 在共享 DDR 或 X570 上互抢时须同时记录字节/时间，不把空载服务时间直接叠成可用带宽；布置资源边后才可用 max-plus。host 事件不是 DMA payload 时间。A0 两卡热分支与 B25 单层 owner 分别建图，不把 Wave 3 的 DMA legs 当阻塞等候次数。

**可复算的双站极简模型。** $L$ 层、每层 $P$ 个同代价 tile；GPU 串行 stages 需 $g>0$，CPU 完成路径需 $c>0$，假设传输/最后合并已随其计入且不另占 GPU 队列，均按 layer-major tile order，无外部空洞，$J_{0,b}=0$：
$$
G_{\ell,b}=g+\max(G_{\rm prev},J_{\ell-1,b}),\qquad
J_{\ell,b}=c+\max(J_{\rm prev},G_{\ell,b}).
$$
baseline 在每层前再加 $J_{\ell-1,P}\to G_{\ell,1}$。$P\ge2$ 时，若 GPU 较慢，前一层同 tile 至少领先两个 GPU 发车间隔，CPU 可在再次消费前完工；若 CPU 较慢，GPU 同理可在 CPU 要新 tile 前交付（对有序编号归纳）。从而
$$
T_{\rm barrier}=L[P\max(g,c)+\min(g,c)],\quad
T_{\rm wave}=LP\max(g,c)+\min(g,c),\quad
\Delta T=(L-1)\min(g,c).
$$
$P=1$ 两者都是 $L(g+c)$，$\Delta T=0$。瓶颈站的首尾气泡由 $L\min(g,c)$ 降到 $\min(g,c)$；不省任何工作量。这是**相同切分与服务时间下**的精确差，不是全量 wide baseline 的收益。

**碎片成本检验。** 若两 tile 共用 $O=|U_1\cap U_2|$ 个冷 panel，split 的唯一读取数多 $O$，LLC 不留存时多 $3{,}649{,}536O$ B/层。Wave 3 的 L2 合成 W4A8 拟合 $84.5980625U+13.25275(N-U)$ µs 给出约 **71.345 µs/重读 panel** 的服务增量（不是 DRAM 计数）。当可藏短站仅 **0.30 ms/层**，其他成本不变的乐观阈值约 **4.2 个**。实际 `france.npz` 固定 129 热 ID，5 行切 **2+3** 的 6 层冷交集为 **[9, 7, 9, 8, 10, 4]**；不是 DFly 块，但说明切分惩罚不能取零。

算例（合成，不是 L2 端到端）：$L=41,P=2,g=.30$ ms，每 tile $U=20,N=32$，拟合 $c=1.851$ ms。同样两 tile 工作量，**164.082 → 152.082 ms**（省 12 ms）。但若仍用一块 wide、每层暴露的非 CPU 时间设 0.48 ms，$O=4$ 时 wide **159.761 ms**，$O=8$ 时 wide **148.060 ms**：后者比 wavefront 更快。$O=4$ 时，若 wide 的真实暴露非 CPU 时间仅 0.18 ms，则 wide **147.461 ms**，也赢。不能拿串行 wide 作为唯一对照。

**先做的精确版。** 保留现有 AVX2 expert-major/64 输出行 tile 与同 panel 多行，先对比 full-width 与 `2+6 / 4+4`；优先完成小 prefix 的全部 joins，再把未完 CPU jobs 与下一层的 prefix attention 交错；有同域 LLC 把握时复用 resident 的前缀 panel，其余行继续组大 tile。切换代价包含 CPU barrier/线程唤醒、重复 router/MLA 权重、HBM 小 GEMM、所有小 DMA/事件。保住基准累加顺序（L0 按 expert ID；L2 按既定 route 槽）；若要保留跨设备的逐 expert F32 顺序，需传部分输出 **6 KiB/专家/行**，不是只付一个已求和向量。小批次如果改变舍入或路由，不能从“数学等价”直接升级到位一致。对比完整 logits、route IDs/weights、DSA 平分/分组边界、SWA wrap、accept=0/全接收和多轮回滚，再用提交 tok/s/P95 去留。

## 3. 冷专家尾部：分布、真正的读量与误差证书

### 3.1 Bottom-k 无通用分布；已有 30 个真实行可反证

对 $e=1,\ldots,512$：$s_e=\sigma(w_e^Tx)$，以 $s_e+b_e$ 取 top-16 集合 $S$；**合并**用 $a_e=3.998s_e/(\sum_{h\in S}s_h+10^{-20})$，slot 不是从小到大排列。要先按带 bias 分数选集合，**再按 $a$** 排序。若去 bias、假设 $s_e$ i.i.d. 连续 CDF $F$，第 $j$ 个 bottom survivor 是 $s_{(496+j)}$，故 $F(s_{(496+j)})\sim\operatorname{Beta}(496+j,17-j)$。16 个升序 survivor 的联合密度是 $(512!/496!)F(s_1)^{496}\prod_{j=1}^{16} f(s_j)$；把它经 $a_j=3.998s_j/(\sum s+10^{-20})$ 推送才是 bottom-weight 分布，不能把 16 个 $a$ 当独立。例：若 $s$ 均匀，cutoff 均值 $497/513$，权重一般挤在 0.25 左右，不天然有可删长尾。

带不同固定 bias，若各 $s_j$ 独立，给定 $s_e=s$，可用 Poisson-binomial：$p_h=1-F_h(s+b_e-b_h)$，$P(e\in S\mid s)=\sum_{j=0}^{15}[z^j]\prod_{h\ne e}(1-p_h+p_h z)$。即便算出边缘入选率，也**不能**还原联合归一化权重；真实各 $s_h$ 共用 $x$ 并非独立，模型 PPL 不能从 512/16 推出。应按 layer、domain、长度、GPU placement、width、accept/reject 分桶，估计 bottom rank、bias margin、mass 与 panel multiplicity 的联合经验 CDF。

**本轮实读，不是新 forward。** L0 worktree 的 `france.npz` 取零基层 **1/2/11/21/31/41**、5 个 token，各层 5 行视作一块。其 IDs、604,160 个 target logits 与 `build-gold/full.npz` 字节相同，后者的 IDs/logits hash 匹配 `oracle/golden.json` （同一 prompt，不能计两份）；L1 route IDs/L2 weights 也相同。以真实 checkpoint bias + 512 logits 复算，**30/30 集合相同**，权重差最大 **2.25e-7**（F64 对照，不是位级舍入测试），16/17 最窄分差约 **5.79e-6**。以下 $a$ 是原始合并尺度，mass 是占本行 $\sum a$ 百分比。

| 按 $a$ 升序的 rank / bottom mass | 最小 | p50 | 最大 |
|---|---:|---:|---:|
| $a_{(1)}$ | .099205 | .144084 | .220932 |
| $a_{(4)}$ | .124135 | .164590 | .225253 |
| $a_{(8)}$ | .154040 | .198908 | .237310 |
| $a_{(16)}$ | .306165 | .566523 | .963783 |
| bottom 1 mass | 2.481% | 3.604% | 5.526% |
| bottom 4 mass | 11.247% | 15.332% | 22.345% |
| bottom 8 mass | 25.290% | 33.838% | 45.109% |

### 3.2 只跳冷专家；计算次数、panel 读量、质量三条曲线

固定本轮 placement $H_\ell$，所有 GPU-resident 的已选项仍算；RAM 只从原 $S$ 剔除严格 $a_{i,e}<\tau$ 的项，**不 renorm、不补选**。令 $I_e$ 是此块需要该 panel 的行索引。可少读的逻辑冷字节
$$
B_{\rm save}=\sum_{e\notin H_\ell,\ I_e\ne\varnothing}
 b_e\,{\bf1}[\forall i\in I_e:\;a_{i,e}<\tau].
$$
未预读、未驻 LLC 才对应少物理 DDR；丢一次调用不等于少一个 panel。若给定 multiplicity $m$ 且各行同分布独立，panel 可省概率是 $p^m$（每次可丢概率 $p$），例 $p=.4,m=3$ 只 **6.4%**；真实相关性必须按块测。W4A8 的 `m=3→4,5/6/7→8` padded kernel 也不保证按调用线性省计算。**替代策略**：只挑能全块消失的 panel，在每行 impose mass cap $\sum_e a_{i,e}/\sum_{S_i}a_i\le\epsilon_m$ 及误差预算，按 $b_e$ 与所占多个行预算的价格选择（8 行多预算的 0–1 选择）；不先按 token 数清空一半 experts。预取须服从这一方案，否则“剪掉”的 panel 已经读了。

**已存 `expert_out` 的受控回放**：下表只在局部删除真实 expert 输出，没重跑后续层。固定 ID `0..128` 为 GPU（L3 4K 容量的对照，而非 L5 生产热集）；基线 **350 冷 calls / 246 唯一冷 panels**，逻辑字节 **897,785,856 B**。$E_{\rm lat}$ 是不 renorm 删除项之向量和范数 / 原 `merged` 范数。

| $\tau$ | 少冷 calls | 少 panel（少逻辑冷字节 %） | 丢 mass 均值 / 最大 | $E_{\rm lat}$ p95 |
|---:|---:|---:|---:|---:|
| .10 | 1 | 1（0.41%） | 0.08 / 2.48% | 0.00% |
| .12 | 5 | 4（1.63%） | 0.46 / 8.14% | 4.59% |
| .15 | 48 | 29（11.79%） | 5.33 / 21.15% | 16.89% |
| .175 | 79 | 47（19.11%） | 9.55 / 24.00% | 24.91% |
| .20 | 128 | **84（34.15%）** | **17.21 / 37.60%** | **37.44%** |
| .225 | 209 | 141（57.32%） | 31.69 / 60.89% | 41.34% |
| .25 | 246 | 167（67.89%） | 38.97 / 66.55% | 50.79% |

替换固定头为 `0..115`（L3 128K 容量对照），$.20$ 则 **135/360 calls、89/254 panel（35.04%）、18.13% 平均 mass**；都是同 30 行而非独立样本。在 129 对照，84 个 panel 对应 **306,561,024 B**（仅采样 6 层），tail loss 最大 latent 扰动 **40.27%**；加 2% 的逐行 mass cap 使任意 $\tau$ 都 **0 panel**，因为最小任何项已是 2.481%。这不证明测试集 PPL 一定坏，但足以否决“这些字节本来几乎无贡献”的默认假设。生产结论仍缺 L5 切分后的真实 union、长上下文和 rollout。

### 3.3 可证明的误差上限，及其适用域

同一 $x,z,S$ 下，令 $v_e=E_e(z)\in\mathbb R^{1536}$、$D$ 为删集、$d=\sum_D a_e$、$A_0=\sum_S a_e$。实数模型中（执行舍入另记）：
$$
\Delta m=-\sum_{e\in D}a_e v_e,\qquad
\max(0,\,2\max_{e\in D}a_e\|v_e\|-\textstyle\sum_D a_e\|v_e\|)
 \le\|\Delta m\| \le \sum_{e\in D}a_e M_e(z),
$$
其中 $M_e(z)\ge\|v_e\|$，空集误差为零。上界对同向贡献可紧；$a_e<\tau$ 只给 $d<|D|\tau$，没有 $M_e$ 就没有输出界。无需读专家权重的保守证书可用预存的向上舍入算子范数上界：$M_e\le\sigma(10)\,100\sqrt{1536}\,\|W_{\rm expert,down}\|_2$（gate 上截 10、up 截 $\pm10$，负 SiLU 的绝对值也小于 SiLU(10)）。还可取 $\|W_{\rm expert,down}\|_2\,10\,\|W_{\rm gate}\|_2\|z\|_2$ 的较小者；实测分位数不是证书。若把保留项重标到旧总量，且 $0<d<A_0$，误差是 $d(\bar v_{\rm keep}-\bar v_{\rm drop})$，界为 $d(M_{\rm keep}+M_{\rm drop})$，可比不 renorm 更差。零质量不是近零；唯有语义掩码、不需要该 panel 的行或**已证其贡献在目标算术下确实无效**才可进 exact track（含 NaN/signed-zero/累加合同）。

同层 $r=W_\uparrow m+\mathrm{shared}$，$u=\|\Delta r\|_2\le\|W_\uparrow\|_2\|\Delta m\|_2$。L0 `combine_output_norm` 为 $\gamma\odot r/\sqrt{\|r\|^2/3072+10^{-5}}$；Jacobian 的未缩放谱范数不超过 $1/\sqrt{\|r\|^2/3072+10^{-5}}$。沿两输出之间线段，乘 iHC post 系数 $p\in\mathbb R^4$ 得 streams 的 Frobenius 界
$$
\|\Delta H\|_F\le \frac{\|p\|_2\|\gamma\|_\infty\,u}
{\sqrt{([\|r\|_2-u]_+)^2/3072+10^{-5}}}.
$$
这是同一输入的局部界。下游仅在 router/DSA 间隔大于对应扰动界、或显式处理离散变更时才可递推 $E_{\ell+1}\le L_\ell E_\ell+\eta_\ell$。不能假设 RMSNorm 将误差消掉。若最后实际证明 $\|\Delta o\|_\infty\le\epsilon$，greedy top-1 gap $>2\epsilon$ 才保证该行不翻转；任意标签 NLL 的变化有 $|\Delta\mathrm{NLL}|\le\max\Delta o-\min\Delta o\le2\epsilon$，因为 log-sum-exp 的变化在坐标差最小和最大值之间。**从 mass 直接跳到 PPL 没有证书**，更不能自动得到精确抽样；若把有损模型拿来提案，仍须未剪 target 验证并计其原字节。

### 3.4 L0「一分钟」试验：先证未剪路径、再只跑一个候选

1. **计时前准备**：用 L0 已验证 CPU/F32 环境、4 threads、同 checkpoint/commit。锁定 `build-gold/full.npz`，核 `oracle/golden.json` 的 profile/threads/42L、IDs 与未修改 logits hash。本轮已核后两项一致，5 IDS 只有 **4 个有真实下一 token 的位置**；不要用最后 argmax 作伪标签。现 SSH 的 `.venv/bin/python` 缺 NumPy，需前线重选或修复实际登记的 CPU 环境；本轮标准库只读不依赖它。
2. **0–5 s 局部反证**：用缓存 `france.npz` 做上述 $\tau$ / mass cap / prefix 全扫描。若没有候选同时迈过字节门和 mass 门，直接报 fail，不浪费 full oracle。调试 hook：在 [`oracle/text.py`](../../oracle/text.py#L149) 完整 top-16 与原归一化之后，构造 `keep=(hot|a>=tau)` 再按 mass/误差预算收紧删集；对每专家只取 `keep` 的 rows，跳过没有 rows 的 expert，cache/trace 中标识 dropped，禁止未初始化输出。$\tau=0$/空删集先用 2L `--check smoke` 作 hook 回归（L0 旧 ledger **2.857 s**，是 probe parity 不是 NLL）。部署 exact path 才另做全深度空删集 bytes/logits 对拍。
3. **5–55 s 只跑一个全深度有损候选**：在实现了上述 hook 的内部测试入口，用 `oracle/run.py --model … --ids 802 8778 299 12749 341 --layers 42 --threads 4 --trace-layers 0 1 2 --out candidate.npz` 的同合同；hook 的阈值/冷放置显式注入，并标记 metadata。当前 CLI **没有 prune flag**；不把这条原版命令当剪枝结果，不用 `--a8`/`--draft-prev`。比较已有 baseline 则只需跑一次（L0 `full` **34.418 s**，不含 import；两次约 69 s，超预算）。1 分钟是有准备的 warm CI 目标，不是 SSD 或环境保证；计入 import 和 wall；到 60 s 未完记 timeout，不冒充通过。
4. **打分**：用文末的 `parity_metrics` 对两套 [5,120832] logits 逐行做 float64 log-sum-exp，$nll_t=\operatorname{LSE}(o_t)-o_t[\mathrm{ids}_{t+1}]$。报每 token $\Delta$NLL、其均值、$PPL_{\rm cand}/PPL_{\rm base}=e^{\overline{\Delta{\rm NLL}}}$、max-abs/rel-L2、greedy flips、top-1 gap 和最先漂移的 routes / DSA / 部分专家误差；exact 的无剪分支必须维持同 oracle hash。近似初筛建议任何明显 flip 或 $\overline{\Delta{\rm NLL}}>\ln1.01$ 即退回；小于门槛只是“未反证”，**4 个标签不可能确认近零质量差**。
5. **发布门（另测，不在一分钟内）**：固定阈值后，用分请求 holdout 含英文/中文/代码/检索、上下文各档和 I/O 压力；按请求做配对 bootstrap，分桶 $\Delta$NLL 的单侧上界 $\le\ln1.01$，并报 KL、关键任务失败和实际 speculative acceptance/throughput。先要求真实唯一冷 DDR 节省 $\ge25\%$ 且提交 tok/s 上升，任何质量门失败禁用，不因路由偏差低或均值稀释而放行。

## 4. 对真实 INT4 做算术，不把重新量化叫无损

### 4.1 无损：3.595 bit 的零阶熵，简单快码不应上主路径

原 g128 是 **64 B nibble + 2 B BF16 scale = 66 B**；磁盘 offset-binary `q=u−8`，所以零是 nibble `8`，不是 `0`。g128 统一 W3/W2（scale 保留且无额外开销）为 50/34 B，即 **1.320×/1.941×**。无损要求原 nibble 与 scale 字节可逆、仍给同 AVX2 unpack/FMA 次序，和整个模型的 FP32 parity 分开。不能把 BF16 指数可压缩的 [ZipNN](https://arxiv.org/abs/2411.05239) 结果套到已经量化的 nibble。

**本轮抽样合同。** 从 checkpoint index 找专家 tensor safetensors，校验 I32 packed `[512,3072,192] / [512,1536,192]` 和 BF16 scale `[512,3072,12] / [512,1536,12]`。只 seek 抽样段，seed **4807**；按层 `[1,2,5,11,21,31,37,41]`、专家 `[129,213,337,481]`、顺序 gate/up/down（gate/up 各 1536 输出行），在各 192 个不重叠 8 行段用 `random.sample(range(192),4)` 抽 4 段。每行 768 B packed + 24 B scale，384 段共 **2,359,296 + 73,728 B**；**36,864 g128**。这不是全模型或按生产访问加权，固定 129 对照下四个 ID 都是 cold。

- Pooled $H_0(q)$ = **3.59533 bit/weight**；gate/up/down **3.6031/3.6058/3.5755**。零率 **14.16%**，没有全零的对齐 16 nibble 片；0 个组 `max−min≤3`，0 个 `≤7`，仅 **1/36,864** 个不同符号数 $\le8$。每 g128 的 signed-zigzag 四个 plane 均非恒定。缩到 8 nibble tile，能进连续 2-bit **1.41%**、3-bit（含 2-bit）**38.62%**；按本地范围取最小整数宽，去 metadata 都平均 **3.5995 bit**，还未存每 tile base/宽度。
- **固定简单快码估算**：每组选 `RAW4 / min+BASE2/3 / palette / constant-plane / 2-bit+escape / zero-run`，另计 1 B tag 与 2 B 原 scale。BASE 用 tag 同时放 base；palette 另 2/4 B；plane 以两张 4-bit mask 标恒定和携带，非恒 plane 每张 16 B；escape 试 `{-2,-1,0,1}` 的 2-bit + 16 B mask + 例外 high2 bits，也试 `{-1,0,1,ESC}` + 例外原 nibble；zero-run 每段 1 B 头、非零段 nibble 打包。**事后逐组最小**仍 **2,442,445 B**，原 **2,433,024 B**，**膨胀 0.387%**（未计面板对齐）；这只否决这些代码及此 tag 账，不否决其他 codec。抽查 **153 组** min/base bitpack 解包与原 nibble 全同。
- 不做 runtime 建议的压缩对照：按原 8 行段 zlib level 1、保留较小者，原 scale 不压，**2,237,990 B = 1.087×**；384 段解压逐字节对拍。若 i.i.d. 且只用 pooled symbol table，理想去 header 大约 $66/(2+16H_0)=1.109\times$；$H_0$ **不是**有上下文/跨矩阵相关性的普适不可压证明。超过 1.32× 要在 2 B scale *之外*低于 **48 B/组**（含所有 metadata），不是把平均四比特平面转置一下。

**重开无损的证据门。** 只做小规模离线 exact codec Pareto：每层/矩阵/组的条件熵、同 panel 小块、可逆位平面/小字典/打包例外，比较带目录、64B panel 对齐总字节；若没有实质超越 1.32× 的 codec，不做 AVX2 内核。若某些层确实低熵，分块 mode bitmap + raw fallback，逐块校验解码后 packed 和 scale 的原始字节；bitmap、流索引和 palette 布局按 panel，而不是每 g128 补到 64 B。用 `vpshufb`（两半 lane LUT 各一份）、shift/mask 扩回原 nibble，接 [L2 dot](../../engine/kernels/moe_avx2.cpp#L52) 或同顺序的 FMA，不把 FP8 QDQ 输入当 signed INT8。Huffman-free 只是解码形状，不保证压缩率，也不保证更快。

### 4.2 近似：能过 1.32× 的门槛，和 2.5 bit 的真实实现

令各 g128 的格式比例 $f_2,f_3,f_4$，$\bar b=3-f_2+f_4$。每组的 byte 数 $2+16\bar b+h$，$h$ 包含 mode/zero-point/逃逸/对齐的**平均**额外字节；经过 1.32× 需
$$
f_2-f_4>h/16.
$$
例 $h=2$ 时 W2 必须比 W4 多 **12.5 个百分点**才超统一 W3；$f=(.60,.30,.10)$ 刚好 $\bar b=2.5$，组 **44 B = 1.50×**。若存不止一个 scale 或 outlier 索引都进 $h$。所谓 2.5 bit 可以按组混合 W2/W3（或 W4 保敏感组），**不是**对每个数取半 bit；首选同 g128 逻辑维度，避免新的 reduction 边界。

**第二个可测候选：五值非对称。** 用索引 $c=0..4$，放一个偏置 $z$，$\tilde w=s(c-z)$（或仿射 $sc+b$，把 $b$ 元数据算进去）。3 个 code 用 base-5 合成整数 0..124，占 7 bit；128 个 code = $42\times7+5=299$ bit，对齐 **38 B**，加 2 B scale + 1 B mode + 1 B zero-point 是 **42 B = 1.571×**。若每个三元组直接放 1 byte 则是 43 B payload，不是 38 B。比较 AVX2 固定小 LUT、乘高位/shift 的除 5、与 2/3-bit bucket 三条解码；允许一条 RAW4 fallback，不扫长变长码表。非对称 dot 的代数为 $s(\sum_i c_ix_i-z\sum_i x_i)$，$\sum x$ 可在同输入组多个输出行间复用，但不同 FMA/reduction/舍入仍要对拍；小量程组不自动质量安全。

**真实码值上的质量预警（纯离线）。** 按原 BF16 scale 加权，对每组做 ideal min-max affine（两端精确、nearest grid、不计新 scale BF16 舍入、不强制整数 zero-point），全样本相对权重 Frobenius 误差：**4 值 47.05%，5 值 34.76%，8 值 20.71%**。这不是最优量化误差下界，也不是 logits/PPL；足以否定默认全量做低 bit 后无须校准。参考 [SpQR](https://arxiv.org/abs/2306.03078) 是为 outlier 保高精度的先例，其 LLaMA/Falcon 结果不能外推。应直接以 *当前 INT4* 为 teacher（而非假设可拿原始 BF16）。

**分配算法。** 分别对 gate/up/down 的实际输入估 $\operatorname{tr}(\Delta W_g\Sigma_{x,g}\Delta W_g^\top)$，对 gate/up 加上 clamp/SwiGLU 灵敏度，按 route combine 权重、冷 panel 触达频率和层尾影响分桶，不只按 weight variance。试 2/3/4、五值及少数原 W4 outlier（要算位置与原 scale）；用 holdout logits/KL 验分桶，并比较 A8 QDQ 的真实误差。给定可加校准代理 $D_{g,b}$，扫描 $D_{g,b}+\lambda p_g B_{g,b}+\mu t_{g,b}$（$p_g$ 是实际 unique touch 概率，$t_{g,b}$ 是相应路径增加的服务），或带容量/误差约束做 Pareto/knapsack；代理不可加时不宣称全局最优。若要保守界，设 $\tilde v$ 为重定量 SwiGLU 中间向量、$g/u/d$ 为三个投影，则专家输出差不超过
$$
\|\Delta W_d\|_2\|\tilde v\|_2+
\|W_d\|_2\big[10(1+1/e)\|\Delta W_g z\|_2+\mathrm{SiLU}(10)\|\Delta W_u z\|_2\big].
$$
其中 SiLU 的 Lipschitz 上界 $1+1/e$ 来自 $|x|\sigma(x)(1-\sigma(x))\le|x|e^{-|x|}$，clamp 是 1-Lipschitz。质量上界继续经 §3 的 weighted sum / projection / RMSNorm；不同输入与路由的误差另计。

**AVX2 去留线。** 每冷 panel 的 DDR 服务按 L1 参照约 **78.58 µs**，1.32× / 1.50× 压缩最多省约 **19.05 / 26.19 µs** 的纯 DDR 服务（独占连续读、原 panel 不在 LLC）；这是解码、offset 校正和指针访问共同争夺的预算，不是核提速承诺。用 L2 43.14 GB/s 等效模型、若读和解码完全串行，1.50× 时额外解码需要 $D_{\rm out}>43.14/(1-1/1.5)=129.42$ GB/s 的 *aggregate 原字节输出等效* 才有胜算。应 fused 到 dot 或仅 L1/L2 scratch：解成全尺寸 DDR buffer 再读会多一次完整写与读，比原地 W4 还多。以相同 route、$U,N,m$ 对照 K1/K8，计逻辑编码与物理 DDR、CPU cycles/AVX2 spill、跨 CCX 互扰及 P95；对 L2 从 $K8/U16$ 到 $K8/U115$ 不能用同一个 byte speedup 乘整核。若只用于 RAM，释放 RAM **不是** GPU 热集自动增大。可把释放空间用于真实紧缺缓冲或更高 RAM 驻留，不能双记容量与读量收益。

## 5. 前线执行顺序 / 结论的反证条件

| 谁 / 优先级 | 一次实验只改一项 | 数据与 go/no-go |
|---|---|---|
| L4，P0 | A0 宽块 exact baseline；B25 对照；同 placement 加 prefix tile，再加 oracle-hint / probe | 每 tile/queue ready/start/end、真实 DSA/SWA 前缀、逐专家冷读/重复调度、同一 round ID、C 与 wall。tile parity/rollback 先过；与 **最佳 wide** 比，启发式需净 P95 和 tok/s 赢，不能只与同 tile barrier 比。 |
| L5，P0 | 固定 prefix → 真热集；用真实 L4 route 回放比较 $B_c/C$，suffix/DFly 按宽度分桶 | per-layer cold IDs/multiplicity/combine mass，真实 acceptance 及拒绝发生位置、物理 DDR 校准。验证 §1 的 $U,C,d$ 是否同一配置同时成立；否则先调热集/width，不报 60+。 |
| L6，P0 | 已有 [sub-3ms brief](../../control/briefs/L6-dfly-sub3ms.md)：分开测 64/2048 selected history，真实请求接受率 | 用实际 draft p50/p95、复用 tap 和采样合同替换 §1 的假设。suffix 命中绕过 DFly 仍要 exact target；不得复用过滤前的随机 proposal 概率。 |
| L0/L5，P1 | 只开近似分支，固定 GPU 热专家；按 §3 的一分钟快筛，之后成对 holdout | 不 renorm baseline；真实 cold bytes 至少省 25%，质量发布门及接受率共同达标。当前抽样不够接受。 |
| L2，P2 | codec/几何解码 CPU microbench；先实际字节表和质量 Pareto，再实现候选 | 无损 codec 要逐字节 round-trip 且实质超 1.32×；近似须同时过位宽、质量、完整核净 wall。否则保留 W4 原地。 |

**记录约定。** 这些是假设、真实权重/fixture 小样本和 CPU 模型的分离结果，不是新的 lane GPU 里程碑。实测后按 [Charter](../../CHARTER.md) 写 ledger / Scoreboard，反例写 Graveyard。仍缺 L4 整机 wall、L5 期望/尾部 cold union 与 PPL、L6 优化后 latency、同机 DDR+小包 DMA+Engram 混载服务数据。四项不能用最乐观数字相加。

## CPU 复算入口

以下只算固定双站图、资源预算及两组已有 logits 的质量差；不读模型、不导入 GPU 库。`parity_metrics(ids, baseline, candidate)` 的 caller 必须先核两份 IDs 完全相同、logits 均为 [5,120832] 且是原生 F32 42L 输出。原始样本分别来自上文已注明的 L0 NPZ 和 indexed tensor 字节；route/codec 汇总逻辑是先在每个 layer/block 做 set 差/逐组最短，再汇总，不对总调用数套平均 p。

```python
from itertools import chain
from math import exp, fsum, isfinite, log, log1p, sqrt

PANEL, MOE, DDR = 3_649_536, 41, 46.4443e9


def flow(layers, tiles, g, c, barrier):
    gpu = cpu = 0.0
    prev_join = [0.0] * tiles
    for _ in range(layers):
        row_join = []
        if barrier:
            gpu = max(gpu, cpu)
        for b in range(tiles):
            gpu = max(gpu, prev_join[b]) + g
            cpu = max(cpu, gpu) + c
            row_join.append(cpu)
        prev_join = row_join
    return cpu


def cold_budget(committed, target_tps, draft_ms, other_serial_ms=0.0):
    sec = committed / target_tps - (draft_ms + other_serial_ms) / 1000
    if sec <= 0:
        return None  # Target infeasible even with zero cold bytes.
    nbytes = DDR * sec
    return nbytes / 1e9, nbytes / (PANEL * MOE)


def parity_metrics(ids, baseline, candidate):
    """L0 text logits; NLL scores next oracle input ID, never the last row."""
    if not (len(baseline) == len(candidate) == len(ids) >= 2):
        raise ValueError("logit/ID row count mismatch")
    changes, flips, max_abs, err2, ref2 = [], 0, 0.0, 0.0, 0.0
    for t, (a, b) in enumerate(zip(baseline, candidate)):
        a, b = tuple(map(float, a)), tuple(map(float, b))
        if not len(a) == len(b) or not a or not all(map(isfinite, chain(a, b))):
            raise ValueError("shape mismatch or non-finite logit")
        ka, kb = max(range(len(a)), key=a.__getitem__), max(range(len(b)), key=b.__getitem__)
        flips += int(ka != kb)
        d = tuple(y - x for x, y in zip(a, b))
        max_abs = max(max_abs, max(map(abs, d)))
        err2 += fsum(x*x for x in d)
        ref2 += fsum(x*x for x in a)
        if t + 1 < len(ids):
            j = int(ids[t + 1])
            if not 0 <= j < len(a):
                raise ValueError("invalid next-token label")
            nll_a = (a[ka] - a[j]) + log(fsum(exp(x - a[ka]) for x in a))
            nll_b = (b[kb] - b[j]) + log(fsum(exp(x - b[kb]) for x in b))
            changes.append(nll_b - nll_a)
    dnll = fsum(changes) / len(changes)
    return dict(delta_nll_by_token=changes, mean_delta_nll=dnll, ppl_ratio=exp(dnll),
                max_abs=max_abs, relative_l2=sqrt(err2)/max(sqrt(ref2), 1e-30),
                top1_flips=flips)


if __name__ == "__main__":
    g = .30
    c = (84.5980625 * 20 + 13.25275 * 12) / 1000
    c_wide = 2 * c - (84.5980625 - 13.25275) * 4 / 1000
    print("barrier, wavefront, wide(O=4, ms):",
          *(round(flow(MOE, 2, g, c, b), 3) for b in (True, False)),
          round(MOE * (c_wide + .48), 3))
    print("100 tok/s, C=6, current short-history draft:",
          cold_budget(6, 100, 10.5938))
    print("1% relative PPL, delta NLL gate:", log1p(.01))
```

## 公开来源（方法对照，不作本机测量）

- 模型配置与 target 路径：[HF config](https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/main/config.json)、[HF PR #50903 参考实现](https://raw.githubusercontent.com/huggingface/transformers/refs/pull/50903/head/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py)；精确工程合同以 L0/L3 pinned 工件为准。
- 接受长度：[SGLang Hy4.1-flash cookbook](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash)；随机推测抽样：[Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)。
- 预取：[APEX, arXiv:2608.11688](https://arxiv.org/abs/2608.11688)、[MoE-Infinity, arXiv:2401.14361](https://arxiv.org/abs/2401.14361)。
- 低位表示：[ZipNN, arXiv:2411.05239](https://arxiv.org/abs/2411.05239)、[SpQR, arXiv:2306.03078](https://arxiv.org/abs/2306.03078)。
