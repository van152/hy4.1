# R2｜Hy4.1-flash-INT4：用已提交 token 的代价做推理优化

**更新：2026-12-25（CST）｜单请求 steady-state decode；prefill 和并发吞吐单独报告。** 本轮只做本地算术、公开参考代码与 `oak-direct` 只读配置/张量头核对；未读取权重载荷、运行 GPU 或做本机吞吐实测。当前 `SCOREBOARD.md` 是 *Baseline pending*，`GRAVEYARD.md` 无实验记录；本地和 L0/L1/L2 远端工作树中未发现 ledger。下文的速度、命中率、接受率、收益门槛均区分**算例、待检验假设和证据**，不可当作测量。

**先做三件事：** ① 在 9070 XT 保持主计算流程，对 DDR4 冷专家先测 **CPU 原地执行 + 1536 维 latent 往返**，拿量化语义一致的 GPU 搬权重作对照；② DFly 保持原生 8 槽生成，先只扫实际验证宽度，按 **冷专家字节/提交 token** 和墙钟比值选 `K`，不预设 8 最优；③ 静态放置训练于完整验证块、验证于未见请求。只有这些结果确定后，才值得扩大预测预取或做分叉树。

## 1. 实机证据、容量和下界

| 实机对象 | 已核对结果 | 对调度的含义 |
|---|---:|---|
| 路由专家矩阵与 scale | **76,611,059,712 B = 71.349609 GiB**，41 层 × 512 个专家 | 这是可按专家换入/分配的重量。 |
| Routed latent 的两张共享投影 | 41 层，各有 BF16 `[1536,3072]` 与 `[3072,1536]`；合计 **0.720703 GiB** | 不是热度缓存项。加回专家本体恰是 Charter 的 **72.070312 GiB**；应按常驻块预算。 |
| 非 Engram、非专家本体 | **11.053056 GiB**（含 **1.189960 GiB** DFly）；扣除上项投影是 Charter 的 **10.332353 GiB** | 驻留字节不等于每步读取字节；ViT/embedding/DFly 私有权重等按实际路径计。 |
| Engram | 合计 **118.196349 GiB**；四张 embedding 表 **126,721,231,872 B = 118.018344 GiB**，其余 **0.178005 GiB** | 大表留 SSD；lookup map、norm、投影等小状态计入常驻或单独预算。 |
| Backbone / DFly | **12 DSA + 30 SWA**，不是 Charter 的 10+32；DSA 层为 0-based `[0,1,5,9,13,17,21,25,29,33,37,41]`，均有 indexer 张量；5 个 DFly 层共享的 target KV/index 层为 `[25,29,33,37,41]` | 按真实层位实现 KV、带宽、回滚和 oracle，不把旧架构摘要当配置。 |

`oak-direct:/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4` 的解析后配置与 [Tencent INT4 config](https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/main/config.json) 一致。逐 shard 读取 8 B 长度和 JSON 头（132 shards、2,213 张量）；`data_offsets` 汇总 **215,391,551,556 B = 200.599014 GiB**，与本机 index 的 `metadata.total_size` 相同。表中 DSA 数目亦独立由每层的 8 个 `compressed_indexer.*` 张量确认。专家 `gate_up_proj_packed/scale` 形状为 I32 `[512,3072,192]` / BF16 `[512,3072,12]`，`down_proj_packed/scale` 是 I32 `[512,1536,192]` / BF16 `[512,1536,12]`。每专家的 packed+scale 有效载荷（不含传输对齐、重排或临时副本）：

$$
b_e = 3(1536)^2\left(\tfrac{4}{8}+\tfrac{2}{128}\right)
= 3{,}649{,}536\ \mathrm{B} = 3.480469\ \mathrm{MiB};
\qquad B_1 = 41\cdot16\cdot b_e = 2.394096\ \mathrm{GB/target\ row}.
$$

TB/GB/s 使用十进制；内存容量使用 GiB/MiB。Charter 给出的 9070 XT（Wave32）640 GB/s、Radeon VII（Wave64）1024 GB/s 是**显存理论峰值**；40 GB/s DDR4 是本报告扫参点，非本机已测有效值。两卡无直接 P2P（Charter），不把显存峰值相加用于 host offload；Radeon VII 的 PCIe 3.0 ×16 理论约 15.75 GB/s/方向，实际协商宽度、双向与并发下有效速率需 L1 测，9070 XT 也一样。

**硬容量约束。** 令 $V^{\rm exp}_g$ 是卡 $g$ 扣除实际驻留权重、KV/index、workspace、staging 和安全余量后的专家预算；$R^{\rm exp}$ 是扣除系统与引擎、pinned 副本、Engram 行缓存等后的 RAM 专家预算。想不从 SSD 拉**任何**专家，必须覆盖全体唯一专家：

$$
\sum_{g\in\{0,1\}} V^{\rm exp}_g+R^{\rm exp}
\ \ge\ 71.349609\ \mathrm{GiB} + B_{\rm replicas},
$$

其中 $B_{\rm replicas}$ 用同一容量单位，指 CPU/GPU 间或两卡重复驻留的专家字节；预算分别约束于每卡，不用一个“32 GB 大显存”抽象替换。例：卡上只放 16 GiB 专家时 RAM 至少要 **55.35 GiB** 存唯一专家；放 18 GiB 时至少 **53.35 GiB**。若按名义总 VRAM 32 GiB、RAM 给专家 55 GiB、常驻非大表约 11.23 GiB 且均在显存，留给全部 KV、临时缓冲和 GPU 额外副本的上限合计仅 **4.42 GiB**，还未考虑每卡碎片/不平衡。同样按这套布局，1M BF16 latent KV + index 约 **14.27 GiB**（§4），不能沿用短上下文放置；先明示容量可支持的上下文上限，不能悄悄让专家跌入 SSD。未测真实可用量前，L1 记录唯一容量和 staging 各自的峰值。

### 1.1 资源下界与单 token sanity check

对一次验证，设 $M_{\rm DDR}$、$M_{g,\to}$、$M_{g,\gets}$、$M_{\rm VRAM,g}$、$M_{\rm SSD}$ 是逐资源**物理**字节，$O_d$ 是设备 $d$ 的相应格式运算量，$n_{\rm IO}$ 是物理读取请求数。每个资源的速率用相同并发/局部性下测得的可持续上界。设备/链路约束和 DAG 依赖至少给出：

$$
T_{\rm round}\ \ge\ \max\!\left\{
   T_{\rm critical\ path},
   \tfrac{M_{\rm DDR}}{\beta_{\rm DDR}},
   \max_{g,d\in\{\to,\gets\}}\tfrac{M_{g,d}}{\beta_{g,d}},
   \max_g\tfrac{M_{\rm VRAM,g}}{\beta_g},
   \max_d\tfrac{O_d}{\Pi_d},
   \tfrac{n_{\rm IO}}{\mathrm{IOPS}_{\rm eff}},
   \tfrac{M_{\rm SSD}}{\beta_{\rm SSD}}
\right\}.
$$

这里 $T_{\rm critical\ path}$ 只计必须串行的依赖链，含调度、同步、I/O deadline misses。对无跨层预取的阶段，可逐层求 CPU/卡 0/卡 1 并行时间的最大值，再加该层非重叠的 dispatch/reduce，沿层求和；有跨层流水则按真 DAG 重放，**不能**把串行层都取 max，也不能把已经重叠的时段再相加。冷权重 DMA 的 host 读也吃 DDR4；从 pageable 拷入 pinned bounce 再 DMA 的理想主存流量已是读源、写 bounce、DMA 读三份（写分配/缓存使实际不同）；两条 PCIe 和 CPU kernel 不享有各自独立的 40 GB/s。主卡到副卡无 P2P 时算 `D2H → host → H2D`，并测小包/事件固定成本。冷权重驻 GPU 后的 packed 读、scratch 写、激活流量也要入账。

令 $h$ 是 **K=1 时本次需要的路由专家字节中已在可用显存**的比例，不是显存占比。只假定每冷专家 DDR 读一遍，理想上界：

| $h$ | 冷 DDR GB/token | 40 GB/s 下 DDR ms/token | DDR-only tok/s 上界 |
|---:|---:|---:|---:|
| 0% | 2.394 | 59.85 | 16.71 |
| 25% | 1.796 | 44.89 | 22.28 |
| 45% | 1.317 | 32.92 | 30.38 |
| 60% | 0.958 | 23.94 | 41.77 |

例如 $h=25\%$ 时，若所有冷权重都走一条 **实效假设** 12 GB/s 的 H2D，仅传输是 149.6 ms/token（6.68 tok/s 上界）；即使 25 GB/s 也要 71.8 ms（13.92 tok/s）。若 DDR 是串行段，其他不可重叠部分 10 ms，25 tok/s 至少要 $h\ge49.88\%$；40 tok/s 要 $h\ge74.94\%$，因为 $h\ge1-\beta_{\rm DDR}(1/X-T_{\rm other})/B_1$。这解释 brief 中 15–25 tok/s 的量级从何而来，但不是对本机的测速，也不是对重叠实现的预言。

## 2. DFly：把接受前缀和冷专家并集放在同一优化目标里

### 2.1 验证语义及唯一专家的增长

记 $Q$ 为候选新 token 数，$K$ 为 **target 实际前传行数**。用 anchor-lag 记账：target KV 末尾之后有一个已输出但尚未写入 KV 的 anchor；target 输入是 anchor 加 $Q$ 个待验 token，所以 $K=Q+1$。接受前缀长 $A\le Q$ 后，写入 **anchor + 已接受候选**，再发一个 correction 或 bonus（作为下一轮待写 anchor）。正常轮新增 $C=1+A$，anchor 不重复计数；EOS/max tokens 截断用实际新增数。SGLang 文档的 DFly2.1 原生形状是 **$Q=7,K=8$**；checkpoint 固定 7 个 logit-correction slot，有自己的 LM head、confidence head 和 KV/Index Share，不能把它当 7 步独立的小模型，也不能假定改 `dfly_block_size` 等同于截断。HF PR 的模型入口将 `dfly_layers` 当成 serving-only，不提供这些 slot 的 oracle；L0/Draft 需从实际 serving 实现对齐。第一版保持原生 drafter，先裁 verifier，单测所有接受长度；只有前缀 logits、KV/Index Share、slot 对齐均证明后再缩实际 draft 计算。SGLang 当前配方是 greedy，仓库 checkpoint 的默认 generation 却是 sampling（temperature 0.9）；不能把前者的收益报成后者。

给定层 $\ell$，行 $j$ 的真实 top-16 为 $S_{\ell j}$，块开始且能用的显存集合为 $H_\ell$，不会把未来预知当命中。$U_\ell(K)=\bigcup_{j=1}^{K}S_{\ell j}$。静态放置、块内每个冷专家只读一次时：

$$
\begin{aligned}
\mathbb E|U_\ell(K)| &= \sum_{e=1}^{512}\left[1-\Pr(e\notin S_{\ell1},\ldots,e\notin S_{\ell K})\right],\\
\mathbb E D(K) &= b_e\sum_{\ell=1}^{41}\sum_{e\notin H_\ell}\Pr(e\in U_\ell(K)),\\
\mathbb E[D(K)-D(K-1)] &= b_e\sum_{\ell,e\notin H_\ell}\Pr(e\in S_{\ell K},e\notin U_\ell(K-1)).
\end{aligned}
$$

期望式不要求任何独立性；最后一式直接测“第 K 行新引入的冷字节”。$16\le\lvert U_\ell(K)\rvert\le\min(512,16K)$ 只约束总并集，不约束未命中的下界。若行之间独立、同一行是**无放回**的均匀 top-16，则一位专家出现概率 $p=1/32$，$\mathbb E\lvert U\rvert=512[1-(31/32)^K]$。更一般的独立同行分布是 $\sum_e[1-(1-p_e)^K]$，$\sum_e p_e=16$；由凹性，均匀最大化总并集，**不**是存在行间排斥时的总上界。相邻重合率也不足以推断多行并集：计数必须用验证块的所有行，含后来被拒绝的候选。

两个可复算的对照：① 整个 top-16 集合每步以 $\rho$ 复制上一步，否则重新均匀取；即使边际仍均匀，期望并集是 $512[1-(1-p)(1-(1-\rho)p)^{K-1}]$。② 独立行中，128 个 hot 专家分到 55% 路由质量（每个 $p_h=.06875$），其余 384 个 $p_c=.01875$；如果显存恰好覆盖这 128 个/层，冷并集为 $384[1-(1-p_c)^K]$。这是**合成分布**，不代表本 checkpoint 的路由或缓存命中率。

| target 行数 $K$ | 路由调用 $16K$ | 均匀独立 $\mathbb E\lvert U\rvert$ | 均匀 $U/(16K)$ | 复制 $\rho=.5$ 总并集 | 55% hot 例：总 / 冷并集 |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 16.00 | 100.0% | 16.00 | 16.00 / 7.20 |
| 2 | 32 | 31.50 | 98.4% | 23.75 | 31.26 / 14.27 |
| 4 | 64 | 61.06 | 95.4% | 38.89 | 59.73 / 28.00 |
| 6 | 96 | 88.81 | 92.5% | 53.56 | 85.74 / 41.22 |
| 8 | 128 | 114.84 | 89.7% | 67.77 | 109.56 / 53.96 |
| 16 | 256 | 203.92 | 79.7% | 120.36 | 187.38 / 100.33 |
| 32 | 512 | 326.63 | 63.8% | 207.59 | 289.35 / 174.45 |

后两行只展示增长形状，**不是** DFly 可直接运行的宽度。均匀模型 $K=8$ 即使全通过，也只压掉约 10.3% 的单行重复专家字节；真正的潜力是**副本未命中集合的跨行相关性**与共享固定成本，而不是把全部专家读流量除以 8。高频专家进显存后，剩下的 DDR 路由甚至可能比总路由更不相干，所以应单独提取冷并集和重用距离。

### 2.2 何时提速：按提交率而不是验证率选长度

令 $s_i=\Pr(A\ge i)$，$s_0=1$；$a_i=\Pr(A\ge i\mid A\ge i-1)$，则 $s_i=\prod_{j=1}^ia_j$，不要求位置独立。有

$$
\bar C_K=1+\sum_{i=1}^{K-1}s_i,\quad
X_K=\frac{\mathbb E[C]}{\mathbb E[T_K]},
\quad
T_K=T_{\rm draft}+T_{\rm verify}+T_{\rm bookkeep}-T_{\rm measured\ overlap}.
$$

用 `sum(committed) / sum(wall_time)`；不要平均每轮 $C/T$，不要把 $\bar C$ 当接受率。吞吐由相同请求混合物上的比值比较，$C$ 与 $D$ 可以高度相关；分析置信区间按请求重采样，不假定 token 独立。若性能预算可近似为一个**串行暴露**的 DDR 段加其余时长 $\tau_K$，则提速 $S$ 所容许的冷字节是：

$$
\underbrace{D(K)}_{\text{有效冷读，或按实测放大折算}}\le
\beta_{\rm DDR}\left(\frac{\bar C_K T_1}{S}-\tau_K\right).
$$

右边为负则无可行 $D$；真实系统有重叠时，用事件时间线和资源下界，不能把该简式当严格的壁钟预测。一个易误判的临界值：均匀独立 + 静态显存 + 纯 DDR 主导且没有任何其他时间，$D(K)/D(1)=\sum_{i=0}^{K-1}(31/32)^i$；若 $a_i=a$ 恒定，$K>1$ **严格提速当且仅当 $a>31/32=96.875\%$**。55% hot 对照中，单看冷并集，门槛反而是 $a>98.125\%$。所以仅证明“验得更多、唯一专家少了一点”是不够的。

**算例，不是预测。** 取 DDR 40 GB/s、$h=.25$、$T_K=10\mathrm{ms}+D(K)/\beta_{\rm DDR}+\mathbf1_{K>1}3\mathrm{ms}+(K-1)1\mathrm{ms}$。基线 18.22 tok/s。用复制模型且令静态 cache 的专家覆盖均匀，扫 $K=1\ldots8$：

| $\rho$ | 每步条件接受 $a$ | $K=8$ DDR GB/轮 | $K=8$ tok/s | 最优 $K$ / tok/s |
|---:|---:|---:|---:|---:|
| 0 | .80 | 12.888 | 12.16 | 1 / 18.22 |
| .50 | .80 | 7.606 | 19.80 | 3 / 23.68 |
| .65 | .80 | 5.920 | 24.77 | 4 / 27.84 |
| .65 | .90 | 5.920 | 33.90 | 7 / 34.15 |

例如 $a=.80,K=8$ 时 $\bar C=4.161$；在该基线和 $\tau_8=20$ ms 下要 **1.30×**，DDR 必须 **≤6.228 GB/轮**（约 $3.47D(1)$）。`U_hot/U_all`、$a$、桶内请求长度均可改变选择；工程上把测得的 $D(K),s_i,\tau_K$ 填入，而不是沿用算例的 $\rho,a$。

### 2.3 验证器与控制器：先链，再小树

1. **层内 expert-major，不是 token-major。** 先按各行各自的因果掩码推进该层 attention / iHC，算真实路由。用每层 512-bit 位图 + expert→(row, weight, slot) 列表形成并集；按三站划分。一个专家 panel 读取、解包后供请求它的所有行，逐 token 得到自己的 SwiGLU 和权重；不能先合并输入或在层间共享同 ID 专家。对输出按 L0 指定顺序 cast/reduce，最后只物化选中路径的 KV。预取已知 Engram 行可在得到 token ID 时立刻开始；CPU/GPU 子任务尽量与 shared expert 重叠。
2. **控制宽度用剩余收益。** 先离线对同一 anchor 做 $Q=0\ldots7$ 前缀重放；只有提案前缀、mask、采样和状态相同时，较长块的边际奖励才是下一位的 $s_{K}$。在正的 $\Delta T$ 下，从 $K$ 扩到 $K+1$ 只有当 $\Delta\bar C/\Delta T>\bar C_K/T_K$ 才改善比率；这不是全局可贪的证明，因此小宽度直接全扫。线上用决策时可用的 confidence、context 长度、前几轮接受前缀、冷并集估计及 SSD 排队，选择 $\arg\max_K[\widehat C_K-\lambda\widehat T_K]$（$\lambda$ 基于已测 tok/s），受 p95 inter-token gap 上限约束，允许 $K=1$。测 drafter 已付与可避免的成本，不能事后把完整 draft 计为零。若两段提前验证同一条链且不中途重采样，只有 $T_A+s_{Q_A}\mathbb E[T_{\rm tail}\mid\mathrm{reach}]<T_{\rm full}$ 才值得分段；必须把重复同步、固定投影和丢掉的 panel reuse 全计入，尾段从已验证 logits/缓存续跑。
3. **小树只在同等 cold-byte/延迟预算下比较。** 候选集合必须前缀闭合；每节点只见祖先，不见兄弟。给节点 $v$ 一个位点 reach 权重 $w_v$，它是该 token 被提交的概率（greedy 或 target-first 规则下、无截断）。奖励 $1+\sum_{v\in S}w_v$；代价依据块级固定延迟、节点计算和 $D(S)=b_e\sum_\ell| (S_{\ell,\mathrm{anchor}}\cup\bigcup_{v\in S} S_{\ell v})\setminus H_\ell|$。在每节点精确路由不随同批其他分支变化时，冷集合覆盖函数单调次模；共享多的分支较便宜，但最大化“奖励减覆盖代价”没有简单贪心最优保证。离线对十几个节点枚举前缀闭合集，在固定 $K$/p95/字节预算下比较长链和在浅层多一兄弟；在线不能提前知道 target routes，只能用训练期估计，超预算停加分支。不要冒充已有 DFly tree 接口或直接增加预训练 slot。
4. **三种语义不要混报。** Greedy：逐前缀比较 target argmax（tie rule 一致），遇错发 target token；精确 sampling 单链可按 [Leviathan 等](https://proceedings.mlr.press/v202/leviathan23a.html) 对真实 proposal $q_i$ 接受 $\min(1,p_i(y_i)/q_i(y_i))$，首拒时从归一化 $(p_i-q_i)_+$ 采样，全接受再从最后的 $p$ 采样。$q$ 是实际生成策略（含约束/截断）的条件分布；看完 sampled proposals 再按候选内容筛选、却用未筛选 $q$，会产生偏差。作为**精确但接受可能更低**的树 baseline，先正常从每个到达前缀的 target $p$ 采一次，若 token 在树中则使用相应已算子节点继续，否则发它并结束本轮；tree 预先构建，target RNG 不因分支是否存在改变采样分布。greedy 或可追溯 RNG 才要求逐 token 串行对照；p/q 采样要求分布等价，不要求同 seed 的路径相同。处理 EOS、grammar、repetition penalty、stop state 的逐前缀更新；做不到则按模式关闭 spec。
5. **提交与缓存是同一事务。** 未被选中节点的 DSA 压缩组尾、SWA 环、Drafter 共享 KV/index、mRoPE 位置和生成状态不能泄漏到下一轮；对照每个拒绝位置以及接受全块的 logits/状态。被拒分支读过的不可变权重/Engram 行仍可缓存，**不是**有效 target KV。使用每轮实际 emitted 数作分母，含 correction/bonus、不含 padding、rejected 与先前 anchor。

## 3. 三站 expert placement：不把 DDR 专家默认变成 PCIe 权重流

### 3.1 主机运算是低流量切口，按实际块选择

PR #50903 的 [MoE 参考代码，172–286 行](https://raw.githubusercontent.com/huggingface/transformers/refs/pull/50903/head/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py) 佐证结构。记 $x\in\mathbb R^{3072}$，$z=P_\downarrow x\in\mathbb R^{1536}$。**router 与 shared expert 都看 $x$**，而不是 $z$。选择是 sigmoid 后加 correction bias，合并权重取未加 bias 的 sigmoid、归一并乘 routed scale；各 expert 的 clamp/SwiGLU 按参考，$P_\uparrow$ 在路由专家输出合并之后：

$$
y=\mathrm{RMSNorm}\!\left(\mathrm{shared}(x)+
 P_\uparrow\sum_{e\in S(x)} w_e f_e(z)\right).
$$

方案：主卡算 $z$ 和真正的 $S,w$；各站接收需要的行/路由，算独占专家并发回 latent；主卡做全局规约和 $P_\uparrow$。值域上可先站内归约；若 L0 要求参考累加/舍入顺序，先回传按 expert slot 排列的未合并结果并严格重放参考规约，不能以“线性”宣称分布式 BF16 加法位相同。把 shared expert 和 up/down projection 复制到副卡或 CPU **不是必要条件**。

BF16 $z$ 和一份 BF16 latent 小计合计每行每站 **6,144 B**，41 层至多 **251,904 B/target row/站**（不含路由元数据、链路往返启动和 host bounce；FP32 双向为两倍）。即使每路由返回独立 1536 宽 BF16 结果，一个满 CPU 冷层也是至多 16×3,072 B 回传 + 3,072 B 输入，仍远小于同层最多 58.39 MB 的专家权重。不要小看 **41 次同步**：小包和两跳必须在对照中测，GPU1 如果成为尾部关键路径则调小其某层份额或改 pipeline split。

设专家 $e$ 被 $r_e$ 行访问，三张 1536² 矩阵的逻辑工作量每行约 **14.16 Mop**（MAC=2 ops，不含 scale/激活）。一次 packed 读的理想强度 **$3.879r_e$ op/B**；DDR 40 GB/s 的 ridge 要求约 $155r_e$ Gop/s。有足够 $r_e$ 时 CPU 可能先从带宽转成解包、FMA/INT 点积或 SwiGLU 受限。对 `host→CPU`、`host→GPU0`、`host→GPU1` 要分别拟合 $t_{node}(b_e,r_e)$，再把设备队列、DDR DMA 争用及新出现的权重副本加入，选同层完成最晚的任务最早者，而非简单比较 MAC 峰值。对比 `r=1,2,4,8` 及 trace 实际 $r_e$；uniform $K=8$ 时每唯一专家平均约 $128/114.84=1.11$ 次调用（用总量比），不能拿 `r=8` 的满 GEMM 利用率代替。

L2 现有远端草稿 `wt/L2-core-kernels/kernels/bench_moe.cpp:95` 有 CPU/GPU 对照，`moe_avx2.cpp:31` 已在做分组 BF16 scale 解包、FP32 FMA；先测它，再考虑 W4A8。若 L0 确认目标 oracle 的激活量化、nibble 顺序/零点，AVX2 可用小范围 pack 的 `maddubs→madd` 聚合整数块（例如无符号 nibble ≤15，与 s8 两项的绝对和 ≤3840，低于 int16 饱和阈；零点偏移须按真实格式补偿），按 g128 乘 scale 后累加；激活 per-token 与专家内第二次投影的量化范围不得混用。**W4A16/FP32 与 W4A8 不是同一数值路径**：相对哪个 reference 做误差和 logits 比对，必须独立记录。不提前整块 BF16 解包常驻 RAM：它至少四倍于 packed 权重，对这里的预算无解。

### 3.2 静态、动态和预测预取的对照

| 策略 | 优化量与适用条件 | 验证对照 |
|---|---|---|
| Prefix / 静态频率 | L1 草稿的 `tier_loader.hpp:109` 是各卡每层固定专家前缀，作为控制。大小相同、单级、每次读收益相同且不用管链路并行时，按 $\Pr(e\in U_\ell(K))$ 或混合块的频率排序，在专家预算内最优；$K=1$ 就是通常逐 token 频率。 | 比较均匀配额+prefix、逐层按频率、跨层按块级唯一热度。训练用**所有实际拟验证行**，包含拒绝行；prefill 独立。 |
| 静态 co-activation / layer balance | 对 trace 块 $b$、层 $\ell$，目标是缩短 $t_{\mathrm{dispatch}}+\max(t_{0,b\ell},t_{1,b\ell},t_{\mathrm{CPU},b\ell})+t_{\mathrm{reduce}}$ 的段，再评估 p95/吞吐；$t$ 由 measured kernels、链接与 DDR 竞争给出。热且同现的专家根据实测决定**分开降峰**还是**合在一站少一次激活转发**；共现不是同放指令。 | prefix/频率初解 + 保持每站容量的成对交换；重放同一序列、同一 $K$，验证 GPU1 链路因额外并行而变快还是变慢。跨层分配优先级用节省的暴露时间/字节，不平均分 41 份；报告每层尾部。 |
| 动态 LRU / decayed LFU | key=`(layer, expert)`，等大小 LRU 的命中由跨块 stack distance 决定；只在块内首次物理需求入队，不把该块的 $r_e-1$ 次复用伪装成跨块 cache hit。LRU 适合近期复现，LFU 适合稳定热点；用分段 LRU/第二次命中准入抵抗长 blocks 的一次性扫描。 | 固定总预算，动态区从已验证有复制余量的容量开始（例如 0/5/10%），测冷启动、同域、跨域切换、误逐出和总 fill+evict 字节；另用离线未来重用作上界，不加入运行时。 |
| 下一层预测预取 | 当前层路由**不能**决定下一层的真实 top-16。用同请求上一轮的同层路由、当前已知路由摘要/acceptance/上下文类型等预测；为真正冷且可能在 deadline 前抵达的专家预取。排序按期望省下的关键路径时间/物理字节，不按预测 recall 排队。 | 精确已知需求的 layer 内 panel double-buffer、同层上一轮 top-r、廉价上下文预测、离线 future-oracle 四组比较。需求优先、误预测可丢、不得挤走唯一驻留专家；在 DDR/PCIe 已满且无 idle window 时默认关闭。 |

请求级重放的可行解须给每个 $(\ell,e)$ 指定唯一主存储位置，任一副本计两次容量，成本还要包含创建/逐出副本。某些 GPU 独占专家在 RAM **没有**镜像：不可用普通 LRU 淘汰这些主驻留；把 GPU 中静态专家迁出前必须给它分配主机/另一卡位置，并算双向搬迁。若只够装唯一专家而没有复制余量，先做静态和 CPU 路径而不是“顺便”加缓存。LRU/LFU 命中提升但同时延长 wall time 应拒绝；[MoE-Infinity](https://arxiv.org/abs/2401.14361) 与 [Fiddler](https://arxiv.org/abs/2402.07033) 是方法对照，不是 AMD 上的性能证据。

预取规则可从可反驳的单项差值起步。若 $p$ 是**真实冷需求且能及时抵达**的联合概率，$L$ 是该事件可省的暴露延迟，$W$ 是其他事件的额外延迟（误读、污染或迟到排队），$J$ 是预测、同链路机会成本等固定开销，则仅在 $pL-(1-p)W-J>0$ 时获准，等价 $p>(W+J)/(L+W)$；$L=0$ 时不发。每层记录 demand-ready/submit/complete/first-use 的时间，报告 timely recall、额外读字节、Demand QoS 与实际省下的 stall；有足够预测准确率但 deadline 不及，也不应投产。L1 的 Engram 是确定性地址预取，优先级与这个预测性 MoE 路径不同。

## 4. 注意力与 Engram：先做等价改写，精度另设开关

### 4.1 MLA + SWA：吸收时把 sink、门控及精度放回原位

依 [HF PR 的参考实现，618–810 行](https://raw.githubusercontent.com/huggingface/transformers/refs/pull/50903/head/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py)，吸收的是 `kv_b_proj` 的两个线性分块。记 $c_j=\mathrm{RMSNorm}(c_j^{\rm raw})\in\mathbb R^{512}$，$r_j$ 是独立 64 维、已施 mRoPE 的 key 分量，$U_h^K\in\mathbb R^{192\times512},U_h^V\in\mathbb R^{256\times512}$，query 的 NoPE/RoPE 分量为 $q^N_h,q^R_h$。对 **相同掩码/物理 indices**，实数域等价：

$$
\begin{aligned}
\tilde q_h &=(U_h^K)^\top q_h^N,\quad
 z_{hj}=\frac{\tilde q_h^\top c_j+(q_h^R)^\top r_j}{\sqrt{192+64}},\\
 a_{hj}&=\frac{e^{z_{hj}}}{e^{s_h}+\sum_{u\in\mathcal I} e^{z_{hu}}},\quad
 o_h=\sigma(g_h(x))\odot\left[U_h^V\left(\sum_{j\in\mathcal I} a_{hj}c_j\right)\right].
\end{aligned}
$$

$s_h$ 是 learned sink logit，贡献分母但没有 value；在线 softmax 可从 `(max=s_h, sum=1, numerator=0)` 初始化。仍用 **256** 的缩放维度，不能把它换成 576；门控在 $U_h^V$ 后、$W_O$ 前，token 相关逐元素 gate 不能被消进常量 $W_OU_h^V$。q_a / kv_a RMSNorm、mRoPE、sparse indices、attention/post norm 和 iHC 位置保持不变。其他后端若有投影后量化或非线性需重新判定吸收合法性。结合律在 BF16/FP8 有舍入差，先以 FP32 accumulator 实现、验证数值容差和**路由/解码离散轨迹**；不用“代数等价”声称逐位等价。离线吸收 q_b 权重会把每头 NoPE 输出从 192 扩成 512，可能提高权重读流量和丢失原 FP8 block-scale 结构，优先在 query 侧做小 GEMV/GEMM，在输出侧做一次 $U_h^V$。在保持路由误差预算的前提下，读取同一组 latent tile 后给多头/多验证行复用；并集只优化 gather，不允许其他行改变当前行的索引。

BF16 latent KV 是 $2(512+64)=1,152$ B/有效 token/层。DSA group key 假设 BF16、满组 4，额外约 $2\cdot128/4=64$ B/token/DSA 层。下式不含分页元数据、索引暂存、视觉 token 的额外工作缓冲和 DFly tentative 状态，SWA ring 按 512 满额：

$$
B_{\mathrm{KV+idx}}(n)\simeq12\,n(1{,}152+64)+30\cdot512\cdot1{,}152.
$$

8 Ki / 128 Ki / 1 Mi 指 token 数，内存分别约 **0.128 / 1.798 / 14.266 GiB**（结论依赖 BF16 紧凑存储，无重复 KV）。30 层 SWA 用 64 heads，而 DSA 是 32；如果 SWA 展开 K/V 且重复 RoPE key，环占 **960 MiB**；即使共享 RoPE 也约 **842 MiB**；latent 环只占 **16.875 MiB**。展开/吸收核心每 head-key pair 的内积+累积维度由 $256+256$ 变成 $576+512$（约 **2.125×** MAC，不含投影开销）；短 SWA 与长 DSA 可有不同最优 kernel。SWA 保留一条展开-K/V 小对照，按实测 register pressure、KV 读字节及住量二选一，不强制所有层吸收。

SWA 的 `window_size=[511,0]` 表示基准含当前 token 的 512 项（对齐 L0 mask），边界和位置用绝对 token/mRoPE 而非环下标。试探时 committed 环只读，新的分支写 sidecar；验完只推进所选路径，避免连续拒绝擦掉仍在 window 的历史。DSA 的 partial compression tail 同理：按每请求的有效 token 计数和 parent 分叉，提交才 seal 完整组，不能跨兄弟或 packet padding 聚合。用实际 cache rollback 比对下一轮 logits/indices，而不只比较一轮的输出 tensor。

**硬件实现优先级。** 9070 XT Wave32 与 Radeon VII Wave64 用独立的 tiles/reduce 变体（别用 32-lane shuffle 假设跑 gfx906），挑每站小批实效而不是宣称 Wave64 必然更快。gfx906 没原生 FP8，保留紧凑存储，在 tile 内 load→decode→apply scale→accumulate，不在 HBM 展开持久副本；重复使用的 BF16 staging 仅在实测划算时保留。按 block group 常数提取 $s_xs_w$ 有实数等价意义，但累加顺序/舍入及激活量化粒度仍要按 L0 分别过 gate。报告寄存器、occupancy、读字节和误差，不把显存峰值当核带宽。

### 4.2 压缩 indexer：有证书才剪，短序列先跳过不必要的选择

本 checkpoint 是 **4:1 gated pooling**，16 heads、128 维、skip-fine-select。参考 [289–423、533–603 行](https://raw.githubusercontent.com/huggingface/transformers/refs/pull/50903/head/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py)：FP32 池化计算每维 4 项 softmax，含 intra-group position bias；压缩 key 用**组起点**的 position 做 RoPE。参考选 **最多 511 个严格早于 own group 的完整合法组**，给 own group 保留 4 槽并只插入当前可见 token，不足以 `-1` pad；这不同于“选 512 个历史组再附加当前组”。需同 L0 对齐 padding、packed 序列边界、mRoPE、tie 比较及消费顺序。尾数不整除 4、前后 pad、跨 packing boundary 和树内 own group 是必测项目。

第一步**不近似**：若合法先前组数 ≤511，所有组都入选；只有当 attention 与 draft index 消费者对组排列可交换（或能复现指定顺序）时，才跳过排序/评分；否则保留原路径。在长上下文使用 `K rows × group tile` 一次读共享历史 key、融合 weighted-ReLU 得分，tile 内精确 top-k 不 materialize $K\times16\times G$，再合并每 tile top-k；在总排序规则一致时，全局 top-k 不会丢失（落出 tile top-k 的项已被同 tile ≥k 项击败）。128 Ki context 的完整先前组约 32,767；仅索引打分 $2\cdot16\cdot128\cdot32{,}767\cdot12\simeq1.61$ Gop/target row，理想完整 BF16 group-key 一遍读约 **96 MiB/row**（不含池化、排序、KV 和重复 IO）。长 context 或冷专家加速后值得单独计时。

第二步**有界的精确剪枝**：真实分数 $I_g=\sum_h w_h[\langle q_h,k_g\rangle]_+$，把 scale 并入 $w_h$。参考的 head weight 是线性投影，**可为负**。用 prefix dot 或低精度 key 得 $d_{hg}$，并为真实 dot 造未被浮点低估的半径 $\eta_{hg}$。例如 prefix dot 用 $\lVert q_h^{\rm tail}\rVert_2\lVert k_g^{\rm tail}\rVert_2$；量化 summary 用 $\lVert q_h\rVert_2\lVert k_g-\hat k_g\rVert_2$，再加计算/存储的保守误差界。定义 $\ell_h=[d_{hg}-\eta_{hg}]_+,u_h=[d_{hg}+\eta_{hg}]_+$，则

$$
I_g\le U_g=\sum_h\big(\max(w_h,0)u_h+\min(w_h,0)\ell_h\big).
$$

对 block 可用 $d_{hB}=q_h^\top\mu_B$、$\eta_{hB}=\lVert q_h\rVert_2 R_B$ 包住所有 key（$R_B$ 是 block 最大半径，经保守舍入），再进入逐 key 筛。先精确重评分一小批种子（例如前步 top-k 中本步仍合法的组；**不重用旧得分**）。只有已经得到 k 个合法精确分数且 $U_g<\theta$（当前第 k 名的保守下界）才丢弃 g；相等、非有限值、无法保证 rounding envelope 一律走参考精确路径。$k=\min(511,G_{\rm legal})$（$G_{\rm legal}$ 为合法先前组数），own group 不参与剪枝。实际实现要涵盖 reference dot/weight/sum 的浮点舍入，并用约定 tie ordering 比对 indices；只证明实数上界而没有浮点护栏，不能叫 lossless。

测试先比较 fused 全扫描与参考，再加 bound。预测收益需要 $f_{\rm pruned}T_{\rm full,score}>T_{\rm summary}+\Delta T_{\rm merge}$，实际关心**少读的完整 key 字节**、kth gap 与墙钟，而不是只报 pruning rate。若 prefix/summary 实际读遍原 key 或界太松，回到 fused 全扫描。无 K 证书的候选截断、高低精度近似重排或跨 query 共享 indices 是另一个有损开关；不能隐式混入主线。

### 4.3 Engram：先消除物理页重复，再谈压缩；FP8 先验证是否能做到零额外误差

四个 Engram 层是 0-based `[1,11,21,31]`。每位置每层 $2$ 个 n-gram 阶（2/3）× 8 heads，96 个 BF16/行，即 **16 × 192 B/层、64 行及 12,288 B/token**（未去重、位置完全有效）。4 张大表共 660,006,416 行，按每配置 head 词表求和与张量头一致。参考 [813–947 行](https://raw.githubusercontent.com/huggingface/transformers/refs/pull/50903/head/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py) 对 token ID 用 checkpoint 的 lookup map、按层 seed 的乘 XOR 和每 head 模数/偏移；不自行替换 tokenizer 归一化、哈希常量、padding 或 iHC 门。行地址只依赖已有 token history/候选，**在 target hidden 已知前可算**；后续 $\mathrm{RMSNorm}$、key/value 和 query-dependent gate 不能提前用猜的 hidden。

1. **P99 先用 deadline page gather 治。** 草稿 `wt/L1-memory-tier-loader/engine/core/engram.cpp:44` 已做 O_DIRECT AIO 和每行 1/2 页选择；在提交 AIO 前把 $(file,page)$ 取唯一集合，同页散射回原始行序，跨页先取两页再拼；只合并物理相邻且测得省时间的 spans。以 4 KiB 页、最坏近似全不同页且不跨页，64 次随机读就是 **256 KiB / token**，远大于 12 KiB 逻辑数据。记录物理字节、重复页、QD、P50/P95/P99 stall、耗用主存与 DDR 争用。对于确定的 anchor 行优先预取；对 draft 叶子行按候选到达概率/层 deadline 限额预取，需求读保底、不可跳过任何需要行。候选分支污染真正 KV 不允许，但不可变页仍可保留。比较页热缓存和行热缓存；频次以 2/3-gram/层/head/实际页重合度为准，不直接套 Zipf。禁止无界 filesystem cache；L1 要报 direct I/O 队列深度、故障回退与 pinned 缓冲峰值。
2. **剥离纯布局收益。** 在离线副本把 BF16 行做 page-local packing 或用 trace co-access 对最热组合分桶，不动逻辑 ID；4 KiB 可放 21×192 B 且不跨页，padding 约占页 1.56%。保留 head 区间/行 offset 映射，并计副本的磁盘容量、重排 map 的 RAM 和预处理时间。随机一页一行时，行缩为一半并不会把 IOPS 减半，必须以同 trace 下的唯一码页数和 critical stall 比较。若重复完整的 n-gram tuple 极高，可附加 cache 已规范化记忆向量甚至其固定 key/value 投影；这会放大条目（例如 4 个 key 和 1 个 value 各 3072 BF16 共 30,720 B/层/tuple），不是默认路径。
3. **测试“存已做的 FP8”，而不是再量化一次。** 此 PR 中即使表的 on-disk dtype 为 BF16、config `engram_fp8_embedding=false`，lookup 后也调用 `_fp8_round_trip`，随后才做 per-head RMSNorm。若 L0/serving oracle 确认这条路径，在离线生成器保存每行原 reference 的 E4M3 codes（96 B）+ 原 scale（若 BF16 2 B），恢复到 reference 看到的同 dtype。不能假定 $x+(\mathrm{dequant}-x)$ 的 BF16 表达式逐位等于 dequant：同号且相近时可用 Sterbenz 引理解释精确相减，但零、subnormal、scale clamp/round、平台转换都须对拍；用少量 BF16 override/逃逸行（或保留原行）修补，并**全行离线验证**恢复的 reference 值，未验证不称无损。在每行 98 B、无异常和元数据的理想情况下表体积从 118.02 降至 **60.24 GiB**，仍应留 SSD；是否降时延只取决于实际合页/缓存/解码代价。如果实际 oracle 不做该 cast，这就是有损改变：单独比较 direct BF16、参考 round-trip 编码、row Q8，报告 per-row/下游 logit 误差、路由/贪心 token 一致率及请求质量门槛，不允许用 Q8 或 FP8 压缩的“平均误差小”替代质量验收。

## 5. 实验顺序、判据和交接

**R2 CPU 自检通过：** 直接运行下方的 trace fixture，并独立通过小状态并集枚举、投机拒绝采样的概率守恒、180 例带符号权重/含并列值的 indexer 筛选对拍，以及 MLA 展开/吸收含 sink 的玩具对照。它们检验公式，不是完整 checkpoint 的 logits 对拍或性能验收。

以下是**决策阈值而非测量**；比较相同 checkpoint、prompt、上下文和 sampling 策略的 decode。按 P0→P5 排序，但有长 context 或高 SSD stall 时可提前 P3/P4。工程组才运行相应 GPU 实验，遵循 Charter 的资源检查、`gpu_lock.py` 和短时限；R2 只做 CPU 数学和只读证据。先做 3–5 个 sanity requests，候选过关后在未见请求上每桶至少 30 个请求、预热后各取可用的 128–256 个 committed tokens；记录实际样本量，遇短样本不要宣称可靠的尾延迟。至少区分短/中/长上下文、中文/英文/代码、greedy/默认采样和 SSD cold/warm。配对同请求做 A/B，报告请求级 bootstrap 区间和 p95 inter-token gap（含首个分块的停顿，不只报成批吐字时的瞬时 tok/s）。

| 优先 / Owner | 可证伪假设与最小动作 | 提升条件与停止条件 |
|---|---|---|
| **P0 · L1/L2：DDR 原地专家** | 在现有 `bench_moe.cpp` 中固定真实 1536×1536、packed+scale slices，交替测 CPU、已驻 GPU、host-stream 到 GPU0/GPU1。等分已分派的行（同 $r_e$），先 `r=1,2,4,8`，再重放代表性层的 16 top-k；冷工作集明显超出有效 LLC，暖态另报。重复并发 CPU+DMA，记录 DDR、H2D/D2H、页锁/拷贝和同步。 | 语义先过 L0。若冷层 CPU 包括 activations 和规约的 p50 比最佳搬权重短 ≥15%，p95 不退，把该形状放 CPU；否则按 $r_e$ 与当前负载分流。若唯一容量装不下先修 L1，禁止把 SSD spill 隐到基线。 |
| **P1 · Draft/L0 + L2：接受前缀 × 冷并集** | 同 anchor，`Q=0…7`，先 real `dfly_layers` 固定 draft，截断验证；表中填 $s_i,D(K),\Delta D,T_{\rm draft},T_{\rm verify},C/T$。统计全验证行和只提交行两套；只有前者估成本。先用 oracle/CPU list 测 panel-once，再测真实 expert dispatch。 | 在测试桶内用相同质量策略比 $K=1$，候选最好者 ≥1.20×、请求级区间下界 ≥1.05× 且 p95 gap 不恶化 >5% 才默认启用；其余桶退回小块/关闭。小树须在同样 cold-byte budget 下优于最优链、逐分支状态测试通过。 |
| **P2 · L1：块热度、动态缓存、预取增量** | 以 L1 每层 prefix 作 A，静态 block-frequency 作 B，balanced placement 作 C；再加等容量 LRU/decayed LFU、限额预测，预测只能用当时已知信息。至少一次 train/held-out 请求与域切换。 | B/C 若 DDR bytes/commit 降 ≥10% 且 wall time 改善就部署；动态只在增量可复现时保留。如果提前命中没减少 deadline stall 或增加 demand p95 >5%，关闭预测。 |
| **P3 · L0/L1：Engram 页合并与确定性预取** | 用相同真实 n-gram 请求重放现有逐行 AIO、页 dedup、prefetch+cache、紧凑 FP8-codes/BF16 fallback。先证明四层行值/顺序精确，再测短与长 context、QD 1/8/32/64、冷热 cache、拒绝分支。 | 先上不改数值且 P95 Engram stall 下降 ≥20% 的布局/时序；若 Q8/FP8 只省容量、不省实际 pages/延迟，不为速度切换。任何非参考等价有损路径单独开关验收。 |
| **P4 · L0/L2：MLA 与独立的 SWA kernels** | 对同 latent、同 mask/index 跑展开与吸收，含全 mask+sink、511/512/513 边界、左右 padding、mRoPE 和拒绝后的次轮。把 $L=8$ Ki / 128 Ki 的显存驻留与用时分开，双架构分别测 $K=1,4,8$。 | 用 L0 的连续数值误差和离散 parity 约束；短 SWA 若吸收增加端到端时间且容量够用可保留展开版；长 DSA 优先不膨胀 KV。不能在内存不足时悄悄切成精度降低的 KV。 |
| **P5 · L0/L2：有证书的 indexer 剪枝** | 先 fused 全扫描对拍，再叠加 block 球界/partial dot；请求应覆盖 own group 截断、padding、负 head weights、kth 邻近与完全相等分数。记录 FP rounding guard 后的剪枝率、真实 key reads 和筛选+精算+merge 时间。 | 在 ≥32 Ki context、indexer 实测占关键路径且整体 indexer 时间降 ≥15%、indices/约定顺序一致才保留；否则用 fused 全扫。不得以丢 target 专家/top-k recall <100% 换取所谓等价加速。 |

**Trace 最小字段。** 请求 hash 或不可识别的 ID、prompt 桶、seed/策略、context、round、anchor id 与 pending length、$Q,K$、接受位置/EOS、已提交数；`routes[K,41,16]` 含拒绝行，树另带 parent/depth；开始时的实际 placement/cache（含 unique 与 replica），每层每站 `unique, cold, new_cold, multiplicity, panel_loads, physical_bytes, busy/wait timestamps`；Engram 记录页请求、去重、deadline 和实际 stall，DSA 记录合法组数/比较次数/index 一致性。明文请求内容不写 trace。部分采样收集重型位图和逐专家事件，正式打表减掉 instrumentation 确认 watcher 未改变 critical path。对比 `cold_proxy` 与真实负载：若重复 panel 读、staging/对齐、缓存组态或预算导致实际读大于 proxy，应显式归因，而不是只改 $\rho$ 拟合。

以下是可直接 CPU 重放的静态放置逻辑，输入是某轮 **实际 target 行** 和显存可用集合。它不是 PMU 计数器，不把 cache migration、提前预取或 pager 的字节藏在逻辑计数中：

```python
from math import isclose

N_LAYERS, N_EXPERTS, TOP = 41, 512, 16
EXPERT_BYTES = 3 * 1536**2 * (128 // 2 + 2) // 128

def cold_proxy(routes, resident):
    """routes[row][moe_layer] = sixteen expert IDs; resident[layer] = a set."""
    assert routes and len(resident) == N_LAYERS
    seen = [set() for _ in resident]
    marginal_bytes = []
    for row in routes:
        assert len(row) == N_LAYERS
        novel = 0
        for layer, ids in enumerate(row):
            ids = set(ids)
            assert len(ids) == TOP and all(0 <= e < N_EXPERTS for e in ids)
            novel += len(ids - resident[layer] - seen[layer])
            seen[layer].update(ids)
        marginal_bytes.append(novel * EXPERT_BYTES)
    return sum(marginal_bytes), marginal_bytes

def expected_uniform(k):
    return N_EXPERTS * (1 - (1 - TOP / N_EXPERTS)**k)

def mean_emitted(k, conditional_accept):
    return sum(conditional_accept**i for i in range(k))

if __name__ == "__main__":
    fixture = [[range(lo, lo + TOP)] * N_LAYERS for lo in (0, 8, 8, 16)]
    resident = [frozenset(range(4))] * N_LAYERS
    cold, by_row = cold_proxy(fixture, resident)
    assert EXPERT_BYTES == 3_649_536
    assert by_row == [n * N_LAYERS * EXPERT_BYTES for n in (12, 8, 0, 8)]
    assert cold == 28 * N_LAYERS * EXPERT_BYTES
    assert isclose(expected_uniform(8), 114.8416615719907)
    assert isclose(mean_emitted(8, 0.8), 4.1611392)
    print(f"cold={cold} B; uniform_K8={expected_uniform(8):.5f}; C_K8={mean_emitted(8, 0.8):.5f}")
```

**更新本档案时只改被新证据改变的量。** L0 封存 target 与 drafter 语义/容差、真实分组与逐前缀用例；L1 填实际容量、DDR 和 PCIe 同时使用的矩阵、SSD 物理页/分位数；L2 填 `t_node(r, residency, dtype)` 和吞吐指标。新的 ledger 到达后用记录的 SHA、请求集合、格式、是否 warm、样本量区分证据级别；无收益的固定 $K$、预取或 kernel 变体积累到 `GRAVEYARD.md`，不要修改已核对的原始张量分类。当前最大未决量仍是**真实冷并集增长、可隐藏的 DDR/PCIe/SSD stall、以及 DFly 条件接受曲线**。

## Sources

- 本地：[CHARTER.md](../../CHARTER.md)、[SCOREBOARD.md](../../SCOREBOARD.md)、[GRAVEYARD.md](../../GRAVEYARD.md)、[L0 brief](../../control/briefs/L0-oracle-and-spec.md)、[L1 brief](../../control/briefs/L1-memory-tier-loader.md)、[L2 brief](../../control/briefs/L2-core-kernels.md)。实机读证据：`oak-direct` 的模型配置、index 和 132 个 safetensors JSON 头；L1/L2 代码引用是只读远端工作树快照，不代表完成/通过。
- Tencent：[INT4 config](https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/main/config.json)、[INT4 model card](https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/main/README.md)。[SGLang DFly2.1 配方](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash) 核对 Q/V、greedy 与 KV/Index Share，不能外推其 CUDA 测速。
- Hugging Face [PR #50903 元数据](https://api.github.com/repos/huggingface/transformers/pulls/50903) 与 [本轮读取的参考源码](https://raw.githubusercontent.com/huggingface/transformers/refs/pull/50903/head/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py)，当时 PR head `aac86b4686cb8d29465a21ff9fb40c3c08b82098`。参考了 MoE、组打分选择、MLA sink/gate、Engram forward；不能假定 serving 后端逐位一致。
- [Leviathan 等，ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)：精确 speculative sampling；[SpecInfer](https://arxiv.org/abs/2305.09781)：树形验证；[MoE-Spec](https://arxiv.org/abs/2602.16052)：验证专家预算的代价/质量对照，论文的丢专家策略**不**用于本档案的精确路径。
- [Fiddler](https://arxiv.org/abs/2402.07033)、[MoE-Infinity](https://arxiv.org/abs/2401.14361)：异构 CPU/GPU 和 trace-driven expert cache；[DeepSeek-V2](https://arxiv.org/abs/2405.04434)、[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)、[Engram](https://arxiv.org/abs/2601.07372)：潜空间注意力、稀疏索引和确定性 lookup 的背景，Hy4 的算子细节以本机配置和上面的源码为准。
