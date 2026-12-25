# R2 Wave 8｜L7 真实轮校准、按层热专家分配、cold-only AVX2 ABI

**2026-12-26 CST · oak-direct · Hy4.1-flash-INT4 · 单请求贪心。** 本轮仅在 `hy4-infra` 本地 CPU 读取已提交工件、复算与模拟；**零 GPU、零 SSH、零新模型推理**。单位 GB/GB/s 为十进制，显存容量另标 MiB/GiB。性能分母是正常时钟的 decode wall，分子为已提交的输出 token，不含预填充发出的第一个 token。

**结论。** ① L7 确有 94 轮，但来自 **15 次运行、6 个不同提示词**；L6 的 Suffix 规则在其中 **0 次**可跳过草稿。只挪用 L6 的 3.93–4.73 ms 草稿时钟、保留 L7 六项主对照的验证轨迹，**20.44→21.47–21.59 tok/s**（条件重定价）；数学仍落后，math/en 保留原串行。② L5 上 `13+103` 均配只有 **55.6389%**，不是 61.09%；增加 GPU0 206 槽并按 K1 跨层优化为 **57.1461%**。事后神谕也仅 **60.2956%**，不能靠此预算到 65–70%。③ 给出可落地的冷 W2/3/4 ABI，示例 **2,379,008 B/expert（1.534×）**，GPU 驻留 W4 payload/scales 逐字节不变。按 44 B/g128 保守字节价，4,962 槽 K8 布局的六项固定轨迹模型 **23.94 tok/s**；35–50 不是整机已验结果。

## 1. 从 94 条 L7 记录到可上线的宽度决策

### 1.1 原始轨迹、可识别量、反事实边界

[L7 ledger](../../control/ledger/L7-spec-e2e-and-sync-kill.json)，文件 SHA-256 `41ffdf163f16582231b7c429f0407a245cc4141345bc25e8cf017332449d4a50`。以 `speculation.round_columns` 解码各轮，不把 `groups.six` 另加一遍。固定模型 `HOT=1` 是每层 **30 GPU0 + 100 VII + 382 RAM**、L5 **train-only flat130** 排名（[`rank.py`](../../engine/target/rank.py)）；这不是 128 Ki 的 13+103，也不是 L5 的全局 `hot`。三种 build 的启动条件不同，**94 轮不等于 94 个独立请求**；六项可比结果单列，早期重复的 pilot/backoff 不当成样本扩充。

| 记录组 | decode commits | 轮 | 草稿调用 | 已付验证行 | 原 serial tok/s | 原 spec tok/s | 固定轨迹换 L6 草稿 tok/s（3.9307 / 4.72571 ms） |
|---|---:|---:|---:|---:|---:|---:|---:|
| pilot（四 prompt，早期核） | 40 | 20 | 18 | 86 | 12.878 | 10.461 | 10.856 / 10.814 |
| backoff（同四 prompt） | 40 | 22 | 16 | 54 | 16.167 | 17.041 | 18.055 / 17.952 |
| final（code/math/zh/en） | 64 | 39 | 27 | 92 | 17.713 | 17.232 | 18.257 / 18.146 |
| extra（fib/seq） | 40 | 9 | 8 | 44 | 16.999 | 29.124 | 30.497 / 30.350 |
| full（fib，固定宽度对照） | 16 | 4 | 3 | 25 | 17.081 | 21.510 | 22.174 / 22.101 |
| **六项：final + extra** | **104** | **48** | **35** | **136** | **17.432** | **20.443** | **21.590 / 21.466** |
| 全 94（仅归档合计） | 200 | 94 | 72 | 301 | 16.022 | 16.664 | 17.484 / 17.397 |

原宽度 1…8 的计数 **24 / 21 / 12 / 17 / 2 / 9 / 5 / 4**。72 次草稿含 **2 次已付草稿却验证 V=1**；剩余 22 次 V1 才是真的没发草稿。表分母使用每次外层 decode wall；逐轮和与外层的 15 次差为 **0.970–3.520 µs/次**，保留差额。不能额外加已嵌入的 `draft_readback_ms`、`sync_ms`、`cpu_ms`、`aio_ms`。固定轨迹换草稿项是精确的算术替换：在每次实际付过草稿的轮从外层总时间减旧 `draft_ms`、加所选 L6 p50，保留已付 target 验证及 rollback。L6 是 [standalone GPU0 A8 7-query](../../control/ledger/L6-dfly-sub3ms.json)（64/2048 条已选历史，真实权重、合成 hidden），**不是**其并入 L7 后的 wall、提案或置信度。启用 Suffix 的重定价另给每个可查轮 **0.000060 ms**，来自 L6 CPU lookup p95；不是把 warm 查表与初始化混算。

**已验证的贪心反事实。** 令 `i=pos−len(prompt)`，日志的 `tokens[i]` 是已发但未缓存的 anchor，`tokens[i+1:]` 是同模型的 paired serial 后续。对该前缀已有的一条**同一 proposal chain**，在假定换宽不改变该前缀的贪心 target 时，
`C_i(V)=min(V,1+lcp(draft_ids,tokens[i+1:]),remaining)`。
首个拒绝处发 target correction；全部匹配时末发 bonus；**付 V 行**而不是付 C 行。原 `target_argmax` 的提交段和 LCP 均逐轮对上。11 条已起草轮在原 cap 之外还可由 serial continuation 证明至少多提交一行；这证明的是 token 等价候选，不是更宽核的时间。不要用首拒后分歧分支的 argmax 校准；不要读下轮还未算出的路由。改排程后新 anchor 可以没有草稿记录，不能用另一个位置的 `w_conf` 填空。

**Suffix 精确重建。** 从真实 prompt 与已提交 tokens 重放 [L6 SuffixIndex](../../engine/runtime/hybrid.hpp#L20)：pending anchor 只进 key 不进 source；3-gram hash bucket 最多存 4 条，最长扩至 8，先排除保留 token。94 轮 **9 次 order≥3**；在最完整六条输出轨迹的所有 **104** 个 anchor **16 次** order≥3。两组均 **0 次**达到 `order≥6 && shared≥3`（shared 还要求至少两个最长 source）。不能把重复式样的 fib/seq 直接算作 Suffix 命中，也不能从 L7 省掉一次草稿。弱匹配只作**同一链的连续 agreement** 特征；不拼接 suffix 和 LC。真实长会话命中率待录制。

**缺的数据。** L7 只有每轮选定宽度的逻辑 `cold_bytes`（含拒绝行），没有 `(layer,expert)` 或逐前缀 panel 集，不能按新 placement 准确重标每一轮；没有改变宽度后的 target wall、逐位置 serial wall 或 L6 在这些上下文的新 proposal。以下分开列**实测**、**固定轨迹重定价**、**改轨迹的受支持成本模型**。精确 target 的路由、验证及 sampler 不由估计器修改。

### 1.2 Confidence 校准和两阶段 `V_eff`

**标签只取 at-risk slots。** 从已匹配槽之后才可观测下一槽；每轮最多计到首拒（接受了全部已验证候选则右删失）。72 条 draft 记录去重成 **41 个 (prompt, anchor index)**；按 final→extra→full→backoff→pilot 优先选，同键未见 draft ID 向量差异。用配对 serial 后续给已记录的 7 槽 proposal 补充可证的 greedy 标签（仍在首拒/结束截断）；此轨共有 **124 个 at-risk 槽**。训练/打分按**整条提示词留一**，不把较短的同一提示词交叉喂给参数。

| $w_{conf}$ 区间（左闭，最后含 1） | 原验证路径：接受 / at-risk | 去重+serial 补证：接受 / at-risk | $p_{1,无同意}$ | $p_{后续,无同意}$ | $p_{1,同意}$ | $p_{后续,同意}$ |
|---|---:|---:|---:|---:|---:|---:|
| [0,.80) | 4/10 | 3/7 | .4040 | .4336 | .5152 | .4545 |
| [.80,.90) | 13/28 | 11/24 | .4762 | .4890 | .4643 | .3714 |
| [.90,.95) | 19/29 | 16/22 | .5692 | .7875 | .7538 | .6923 |
| [.95,.98) | 15/25 | 18/27 | .6108 | .7097 | .6452 | .5735 |
| [.98,1] | 55/60 | 41/44 | .8467 | .9731 | .9167 | .9167 |

右四列是**六提示全量**的候选发布表，不是回放折内参数。令 bin 的接受/总数为 $S_b,N_b$，细格 $k=$ 首槽/后续、$a=$ 是否至此连续同 Suffix。$p_b=(S_b+2)/(N_b+4)$，$p_{b,k,a}=(S_{b,k,a}+8p_b)/(N_{b,k,a}+8)$。主回放每折重算这些计数；有同意证据只有 **10** 个去重 at-risk 槽，不能据稀疏格宣称同意增益或强制单调。留一 Brier（越小越好）原 confidence→校准：首槽 **.2740→.2214**，全部 **.2294→.2227**。仅看原日志，首槽 $w_{conf}≥.95$ **43 次中 10 次错**；不能用 .95 当实际条件接受率，L6 kernel 更换后的分布尤其未标定。

**前线决策合同（建议从守卫版开始）：**

1. **先做请求级 no-regression 分流。** 对已知 math/en **和未知、未验证 profile** 直接进原 serial kernel、原模型与 placement，**不建 Suffix 状态，不启动 DFly，不探测再回退**。这保证选择同一计算路径，不承诺机器噪声下的绝对 wall；不要靠 prompt 字符串猜类别。启用列表只给已验证 workload 标签（回放 code/zh/fib/seq）。已付探索成本，事后回退无法追回。
2. **先查 Suffix，再决定是否付草稿。** 只看有效预算 $V_{\max}=\min(8,remaining,cache\_budget)$；单槽或非 text anchor 直接 V1。仅强 Suffix 可独立出 proposal，置信先验 .85 只是候选值，本样本 0 次触发。否则令 $m_0=\mu=(S+2)/(N+4)$ 为训练折的 at-risk 均值。用 $q^{\rm pre}_j=m$（保守版）或 $(1+m)/2$（带一次启动探索的实验版），按 **付** $d$ 算所有宽度得分。连全接受都不划算则必跳过；实际用 preflight 先验决定是否发。候选 ID 遇非 text、越界、EOS 或预算截断，绝不跳槽。
3. **草稿返回后再选宽。** 令 logit 输入钳在 [.001,.999]。主 `score` 取
   $$
   q_j=\sigma\left(\operatorname{logit}p_{b,k,a}+\tfrac12[\operatorname{logit}m-\operatorname{logit}\mu]\right).
   $$
   只有实际 target 验出风险槽，才按顺序更新 $m\leftarrow.875m+.125y_j$；V1（含 paid-V1）无标签，不记拒绝。取使 $R(V)-\lambda[T(V)-T(1)]$ 最大的 V，$R(V)=1+\sum_{j=1}^{V-1}\prod_{k=1}^j q_k$，$\lambda=1/T(1)$ 或用历史提交/墙钟；平局取窄。因 $d$ 已付，**post-draft 比较不再加 d**，吞吐账仍付。支付所有验证行，确保原 sampler、纠正 token、KV/IndexPool/SWA/Engram 的 commit/rewind 遵守 [L7](../../engine/target/spec.cpp) anchor 合同。
4. **有预算再试探索，不把启发表当最优。** `score_prior` 用 $q^{\rm pre}=m$；连续两次验出首拒后跳过 4 次合格 DFly 机会（仍允许强 Suffix）。`seed-low/high` 用 $q^{\rm pre}=(1+m)/2$，下式替换 post calibration：
   $$
   q_j=\sigma\left((1-\omega)\operatorname{logit}p_{b,k,a}+\omega\operatorname{logit}w_j+\kappa[\operatorname{logit}m-\operatorname{logit}\mu]\right).
   $$
   低/高分别 $(\omega,\kappa)=(.15,.75)/(.50,1.25)$，同 cooldown；只在首个付费起草轮，将 V 下限抬到 `1+min(3,从首槽起连续 w≥.90 的长度)`（最多探索 4 行、且仅允许 profile）。它们是敏感性实验，不凭六提示确认最优。前线先用原 L7 政策+硬保护作基线，候选需新请求 A/B。

**Wave 7 移植对照。** 原 $p=.50/.60/.70/.80/.85/.90/.95$ 的 $V^*=1/1/2/2/3/5/8$ 是 3 ms、46.4 GB/s、其余为零的静态 `hot` 曲线。实际移植用其连续分界 **.673699/.807624/.861195/.890862/.908512/.919817/.928795**；把前三个有效槽的条件概率取几何均值（少于三则取现有），查宽后按有效前缀截断。“raw” 直接误用 $w$ 做同表对照，“cal” 用 §1.2 校准概率。这是测**曲线迁移**而非重新拟合真实 acceptance。两个对照在可采集处尝试草稿，但执行时用 L6 的时间、独立付了 Suffix 查询。

### 1.3 成本模型、决策对照和不可识别部分

**价格来源。** 以 L5 train flat130 布局在 held-out 的冷 GB 曲线 $g_1…g_8$ = **[.980541, 1.732997, 2.408103, 3.033076, 3.622241, 4.181328, 4.713522, 5.224146]** 作形状参照（L5、非 L7 实测 GB）。$\beta=.04314$ GB/ms 是 L2 W4A8 K1 核的逻辑有效速率**定价代理**，不是所有 L7 shape 的 DDR 或同精度实时速率。令 $s$ 为同 build、其他提示词的逐 run serial ms/token 中位，$h$ 为同训练折每额外行的残余成本中位（截零）。在线价格：
$$
T(V)=s+h(V-1)+(g_V-g_1)/\beta+\eta\,g_V(r_V f-1)/\beta
       +\delta\,r_V g_V10^9/3{,}649{,}536.
$$
其中 $h$ 从 $V>1$ 的 $(T_{\rm verify}-s_{\rm run}-(G_{\rm log}-g_1)/\beta)/(V-1)$ 估，$s_{\rm run}$ 是该训练 run 的 serial 均值。$r_V$ 是布局冷量比、$f$ 是新旧单 panel 字节比、$\eta$ 为这部分差暴露在 wall 的系数、$\delta$ 是新增 decode ms/panel；保护路径不应用替换。默认布局和宽度对照取 $f=1,\eta=1,\delta=0$，也重跑 $\eta=0$；这不是 L7 profile 分桶或实测可叠加收益。

- **给定 61.09% 只作敏感性。** L5 flat130 的 K1 命中 **59.04338%**。将 61.09% 当作 K1 代理，统一乘 $r=(1-.6109)/(1-.590433795)=.950030$，假定八宽冷量同比变化。另用 §2 能得到 61.09377% 的 **5,658 槽**表（$r_V=.94994… .95665$）及确属 4,962 槽的 K1/K8 表。没有 L7 专家 ID，不能把任何一条描述为逐轮真实新热命中。
- **仿真只从当前 prefix 读 feature。** 每 run 从自己的已记录 anchor 找 L7 7 槽 proposal；走到未捕获的 anchor，**因缺日志而串行**，绝不借未来 confidence。它是回放覆盖限制，不是部署的机会预测。相同 anchor、输入前缀及宽度用原验证 wall；换宽用 $G_V=G_{\rm log}g_V/g_{V_{\rm log}}$，同一链上限制每增一行最多增加 656 个 unique panels、且并集不减，用 $h\Delta V+\Delta G/\beta$ 调整 verify。无相同输入参考才用 L5 曲线+模型；直接 V1 用该 run 的 serial **均摊**（逐位置串行时间未记录）。复用原回合的测得残差，不冒充新测。记 greedy LCP 再前移 $C$，**不强迫用原下一轮位置**。
- **上界只在该模型内。** 对每次运行令 $i$ 从 $N$ 向 0，反向 DP $D_i=\min_a[T_i(a)+D_{i+C_i(a)}]$；动作是 V1 与该前缀有存档的有效 DFly/Suffix 前缀，math/en 只有原 serial 路径。这张表知道未来正确 token，不是在线策略，也不是现实墙钟上界。

六次主对照，单位 **提交 tok/s**；下面反事实用较慢的 **4.72571 ms**、61.09% 敏感性，同组按总提交/总 wall。固定 L7 轨迹版在允许域沿用原宽度，math/en 走原串行。

| workload | 实测 serial | 实测 L7 spec | 固定 L7 + L6 + guard | Wave 7 cal | `score_prior` | `seed-low` | `seed-high` | 事后 DP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 18.28 | 18.64 | 20.00 | 19.15 | 20.87 | 20.36 | 19.89 | 23.19 |
| math | 17.73 | 15.55 | 17.73 | 17.73 | 17.73 | 17.73 | 17.73 | 17.73 |
| zh | 17.80 | 19.53 | 21.22 | 19.78 | 20.13 | 21.32 | 19.37 | 26.50 |
| en | 17.09 | 15.88 | 17.09 | 17.09 | 17.09 | 17.09 | 17.09 | 17.09 |
| fib | 16.90 | 27.19 | 29.22 | 24.58 | 23.73 | 25.14 | 26.77 | 30.64 |
| seq | 17.07 | 30.57 | 32.83 | 17.17 | 21.66 | 33.38 | 36.48 | 38.07 |
| **六项合计** | **17.43** | **20.44** | **22.26** | **18.80** | **20.07** | **21.99** | **22.01** | **24.27** |

换成 4,962 槽 K8 的真实 L5 曲线做成本代理，固定/Cal/score-prior/seed-high/DP 合计 **21.65/18.04/19.36/21.32/23.61**；它不是更大的 61.09% placement。61.09% 情景下全 94 的固定有 guard **18.75**、Cal **16.83**、score-prior **18.05**、seed-low **18.82**、seed-high **18.51**、DP **21.06**；早期 build 与重复提示足以反转两种 seed 排序。只用 raw (w) 的六项模型合计 **21.20**，虽有 seq **35.57**，code **17.73** 已低于原 serial。较慢 L6 只替换草稿而不保护时，math3/en3 **16.27/16.89**，仍低于 **17.73/17.09**；加假定 61.09% 冷量价也仅 **16.68/17.37**。只有 guard 能在这里锁住两者，不是置信拟合自动防回退。

**两档 L6 草稿均重放了改宽。** 61.09% 情景下，快/慢 L6 的 Wave 7 cal 分别为六项 **18.852 / 18.798**、全 94 **16.870 / 16.826 tok/s**；seed-high 六项 **22.074 / 22.011**，仍低于固定 L7 + guard 的 **22.342 / 22.262**。用可复算的 5,658 槽曲线，seed-high 为 **22.040 / 21.977**；换为 4,962 槽 K8 曲线则 **21.384 / 21.324**。两档差约 0.8 ms/draft，未改变策略取舍。

**取舍。** 校准降低 Brier 不等于提高 tok/s；保守表把 seq 压过头，而先探索的规则受 41 个已捕获 anchor 和成本估计限制。六项未出现统一赢家超过“原 L7 宽度+硬分流”的条件值；不能拿每列事后冠军拼成一个在线策略。下一次前线录制需带 **每个 anchor 及每个 V 的逐层 prefix union、normal clock 的 verify/rollback、L6 真 proposal 与 Suffix 源/原因**；为缺位置单独做 paired serial replay。用真实每请求到达/终止、各域新 holdout 校准，再在 **训练之外**检查 code/zh/fib/seq 的净收益与 math/en 同路径保护。L6/Suffix 接入是先于换精度的独立 A/B。

## 2. Exact allocator：按真实边际分配，不按 Zipf 直觉分槽

### 2.1 训练目标和最优性

[L5 发布路由](../../tracks/hotset/routes.npz) SHA-256 `62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9`：**2,122,816** 个真实选路 ID、41 MoE 层/层 512 专家/行 top-16。仅用固定 **40 train requests / 2,133 rows** 选表；**20 held-out / 1,103 rows** 打分。K1 按选中次数，K8 用请求内所有 **963** 完整滑窗、每 $(\ell,e)$ 在各窗只计一次，**不跨请求**。分母 **723,568 / 2,683,659**，不拿 Wave 7 晋升回放的 131 个不重叠块作分母。所有 ID/算术基于原 L0 FP32 teacher trace；不是量化、改 placement 后的实际 rollout。

对宽 $K$ 计训练 $c_{\ell,e}(K)$，层内按 $(-c,e)$ 排序，$F_\ell(n)=\sum_{j<n}c_{\ell,(j)}$。求
$$
\max_{\sum_{\ell}n_\ell=B,\;0\le n_\ell\le512}\sum_\ell F_\ell(n_\ell),\qquad
\Delta_\ell(n)=c_{\ell,(n)}.
$$
因同尺寸 **3,649,536 B** 且 $\Delta_\ell$ 非增，每次从 41 个层头取最大下一边际；精确等价于将全部层内 ranks 以**计数降序、层内 rank 升序、层号升序**排序后截取前 $B$。拥有该层第 $j$ 名必拥有更早的项；截取得到了不加前缀约束的 top-B 上界，所以精确。若给某层保底/上限，先放保底，堆只发未顶到上限的边际；有 device/延迟惩罚则另求（例：$D_\ell(b)=\max_n[D_{\ell-1}(b-n)+F_\ell(n)]$，或双设备预算）。这不证明 wall 最优。未以 held-out 调层配额。独立核对：逐请求逐窗 set 去重、20 组完整掩码与堆归并相同、500 个小矩阵与 DP 相同；L5 已发布的 `hot`/`block8` 计数也对上。

### 2.2 留出精确计数与 61.09% 的来源

起点 **41×(13+103)=4,756 slots**；若 Q8_0 节约兑现则 **4,962**（只给 GPU0 加 206）。均配 +206 的规则是 **L1:19+103、L2…L41:18+103**，不丢第 206 槽。冷字节等于 `(denom−hits)×3,649,536/窗数`，非内存计数器。K1/K8 的专用表是两套 ID，不可同时取两套最优。

| 训练目标 | 槽数 | 层分配 | K1 命中数 / % | K1 冷 GB/行 | K8 命中数 / % | K8 冷 GB/窗 |
|---|---:|---|---:|---:|---:|---:|---:|
| K1 | 4,756 | 均配 | 402,585 / 55.6389 | 1.062048 | 1,205,096 / 44.9050 | 5.603394 |
| K1 | 4,756 | 边际最优 | 404,921 / 55.9617 | 1.054319 | 1,209,226 / 45.0589 | 5.587743 |
| K1 | 4,962 | 均配 | 411,759 / 56.9067 | 1.031694 | 1,242,785 / 46.3093 | 5.460562 |
| K1 | 4,962 | 边际最优 | **413,491 / 57.1461** | **1.025963** | 1,245,786 / 46.4212 | 5.449189 |
| K8 | 4,756 | 均配 | 391,285 / 54.0772 | 1.099437 | 1,251,608 / 46.6381 | 5.427125 |
| K8 | 4,756 | 边际最优 | 388,773 / 53.7300 | 1.107748 | 1,272,908 / 47.4318 | 5.346403 |
| K8 | 4,962 | 均配 | 400,266 / 55.3184 | 1.069721 | 1,286,525 / 47.9392 | 5.294798 |
| K8 | 4,962 | 边际最优 | 397,795 / 54.9769 | 1.077897 | **1,308,098 / 48.7431** | **5.213042** |

**有效增量。** K1 从 4,756 均配到等容量不均配 **+0.3228 pp**；加 206 槽并再优化合计 **+1.5073 pp / 冷 panel −3.3977%**。K8 以其专用均配为基线合计 **+2.1050 pp / 冷 panel −3.9447%**。有的窗口或域不升反降（如 K8 表在 K1）。K1 专用 +206 跨层的分域（chat/code/en/math/zh）**62.4176 / 45.3685 / 60.0166 / 57.0586 / 62.6728%**。

- **61.09% 可重现，但预算不同。** 本地 main 有 [L8 brief](../../control/briefs/L8-hotset-and-panel-gemm.md)，未见 L8 结果 ledger。L5 `hot` 的实际预算是 **5,207 槽**，K1 **423,646/723,568=58.54958%**。用 [L4](../../control/ledger/L4-e2e-target-engine.json) 的短上下文 **41×(38+100)=5,658** 槽预算，在 L5 train 做 K1 跨层表，得到 **442,055/723,568=61.09377%**；同预算均配 **60.81847%**。这是本地可复算的**不同预算及算法**，不是 L8 实测。L4 无 ViT/DFly、短 FP32 cache，不能再无条件加 128 Ki BF16→Q8_0 的可释放额。纯算术 5,658+206 达 **62.1324%**，不等于本机能装下该配置。
- **65% 的必要容量。** 直接从 held-out 排序（不可部署），4,756/4,962 槽的 K1 静态上限 **59.0203% / 60.2956%**，K8 滑窗上限 **49.4688% / 50.8647%**。K1 要过 65%/70% 至少需 **5,773 / 6,734** 槽（事后下界），即再多 **811 / 1,772**，还没给泛化留余量。这是否定固定预算内的静态目标，不是否定不同冷 tier 或随时间换位。
- **不按“Zipf 越尖越加槽”写规则。** 4,962 K1 最优槽数与训练 entropy 相关 **+.6513**、与 Zipf 斜率 **−.8990**；例如 L13 $\alpha=.366$ 分 **158**，L22 $\alpha=.649$ 分 **94**。集中层先拿到头部收益后，下一个边际可能已更低。分层允许配额相同，不加“41 层必须各不相同”的人工约束。

4,962 槽时 MoE L1…L41 的总槽数（各目标独立训练）：

```text
K1  124 117 126 118  97  98 105 102 106 136 146 127 158 149 147 127 124 133 127 102 102  94  97 123  99  97 116 131 137  96 115 129 127 144 129 128 113 138 143 115 120
K8  231 184 183 140 120  86  97 105 129 189 175 107 154 165 134  77 113 100 149  94 154 108  80  85  99  98  82  50  88  94 139  99 107 107 123  99 123 120 135 116 124
```

### 2.3 可装卡分法与 Q8_0 风险隔离

**一个固定 VII 的可行构造。** 对同一训练目标取 4,756 的跨层最优 $n^0_\ell$，层内 rank $[0,13)$ 给 G0、$[13,n^0_\ell)$ 给 VII；本样本每层 $n^0_\ell\ge13$。扩容后的 $n^1_\ell\ge n^0_\ell$（同排序的嵌套截断），把 $[n^0_\ell,n^1_\ell)$ 全给 G0，**VII 的 ID 不变**。总量 **G0 533→739、VII 4,223 不变**。扩容后的 K1 专用表在 K1 上 G0/VII/RAM 命中 **128,273 / 285,218 / 310,077**；K8 专用在 K8 上 **302,376 / 1,005,722 / 1,375,561**。只验证容量与 ID 所属，未最小化 $\max(T_{G0},T_{VII},T_{\rm CPU})$；若 VII 是尾部瓶颈，保持总热集合，用 row mask、join deadline 和共激活另优化卡归属，别用总命中率验收端到端。

**Q8 并未实机释放这笔空间。** [R1 Wave 5](R1-wave5-kvquant-and-promotion.md) 的 128 Ki split：12 DSA 层 × 131072 行，归一化 latent512 从 BF16 1024 B→16 个 Q8_0 块 544 B，RoPE64 **仍 BF16 128 B**。节约 **754,974,720 B=720 MiB**，206 份 **751,804,416 B** 后仅余 **3,170,304 B**；整列 loader 只可买 **5×41=205** 槽。512 DSA 行时同格式假设只省 **2,949,120 B**，不足 1 份。不要跨卡转账、重复花 L3 smoke 余量，或当成严格 FP32 cache 的保真替换。Q8 本身有损，保留原 DSA index selection/IndexPool、SWA、RoPE、DFly 私有 cache；先独立验证长上下文 recall/logits/接受率和物理峰值，再纳入 planner。

[`tier_loader`](../../engine/core/tier_loader.cpp#L40) 仍按完整列算容量；放置接口要变为 `owner[layer][e]` 与每个 tensor 的 per-layer local slot/range（packed 与 BF16 scales 一起）。加载前核物理 VRAM、KV、pool/scratch、对齐碎片及 RAM guard；每个 expert 恰属一 tier，无热 panel 重复。4,962 的 W4 冷 payload **58,502,062,080 B = 54.484 GiB**，未计 scratch/Engram buffers；不默认同时装得下晋升镜像或绕过 4 GiB guard。第一回放用固定表，移动执行站可能改浮点归约，payload hash 不是 logits bit parity。

## 3. Cold-only W2/3/4：可直接实现的 C++/AVX2 v1

**隔离精度与放置。** 首轮冻结 `owner[layer][expert]`。RX 9070 XT 与 Radeon VII 的所有常驻专家用原 **INT4-g128 + BF16 scale** 字节和同一个 `ExpertView`，逐 payload hash 核验；新的 `ColdView` 仅在 RAM AVX2 路线使用。原 W4 是量化 teacher，不假定拿得到训练 BF16。冷 W2/W3 是新近似 target，不能用于还原原 W4 做晋升；配置切换需新会话，晋升/DSA Q8_0 分轨。验算时还要把**相同 W4 payload**与**相同算术/归约**分开。

### 3.1 字节 ABI：统一 64 B 对齐、6 个固定 mode bank

原专家 gate/up/down 各 1,536 个输出行，每行 1,536 输入维 = **12 g128**；全体 **55,296 g128**。v1 每个输出行只用一种 width；gate 和 up 的同一逻辑行**共同选 b**、共同成对计算，再进入 SwiGLU，不把中间物化到新的 DDR buffer。down 独立。这个限制使同一 kernel 不必在行内查看 tag；若降低质量选不够 W2，**认字节不达标**，不要暗中改合同。

- **Header，64 B。** 小端，无直接反序列化 C++ struct：0…3 ASCII `HYCB`；+4 u16 version=1，+6 u16 header_len=64，+8 u16 layer=1…41，+10 u16 expert=0…511，+12 u32 expert_bytes（含尾 padding），+16 u16 dim=1536，+18 u16 group=128，+20 u16 bank_count=6，+22 u16 flags=0，+24 u32 dir_off=64，+28…63 全零。
- **Directory，6×32 B。** 固定 GU2/GU3/GU4/D2/D3/D4，+0 u16 逻辑行数、+2 u8 b、+3 u8 projection（0=GU，1=down），+4/+8/+12/+16 四个 u32 为 row-ID/code/scale/ZP stream offset（**相对 panel 起点**），+20…31 全零。空 bank 的四个 offset 全 0；W4 没 ZP stream，offset=0，隐含 z=8。GU 的 checkpoint 行配对是 $r$ 与 $1536+r$；row IDs 小端 u16，bank 内升序、在 GU 和 D 两个分区各覆盖 0…1535 **恰好一次**。
- **Streams。** Panel 的第一个可写数据字节是 256；按目录顺序写各非空 bank，内部顺序 **IDs→code→scale→ZP**，每个存在的 stream 起点向上对齐到 64 B，整个 panel 尾再对齐；padding 写零，校验器重算全部偏移（64-bit 乘加检查）及边界。GU 物理 projection-row = `2*j + is_up`，D = `j`，其中 j 是 **bank 内第 j 个 row ID**。该物理行的组 g 索引 `i=12*prow+g`，code 起点 `code_off+i*(16*b)`、scale `scale_off+2*i`（LE BF16 bits）、低位 ZP `zp_off+i`（u8，$0\le z<2^b$）。不把组填充到 64 B，不依赖下一组存在。
- **Packet。** 每组恰好 16 个连续包, 每包 b 字节：第 t 包 $P=\sum_{j=0}^7 c_{8t+j}2^{bj}$，小端低 b 字节，$c$ 为无符号码。W4 nibble 由原 I32 packed word **按原字节顺序**放入，scale 原字节搬运；允许冷 bank 重排行，不改任一 W4 码值。校验后热循环不解析头、分配或读稀疏 tag。

下例 GU 行对按 2/3/4 位分 **922/461/153**；down **921/460/155**，合计物理输出行 **2,765/1,382/461**，约 60%/30%/10%。不是质量校准后的推荐配额。

| component | B/expert |
|---|---:|
| codes | 2,211,840 |
| BF16 scales | 110,592 |
| low-bit ZPs | 49,764 |
| row-ID maps | 6,144 |
| header + bank directory | 256 |
| 64 B alignment（含尾） | 412 |
| **总计** | **2,379,008** |

即 **43.023148 B/g128，1.53406×** 对原 3,649,536 B；比 Wave 7 的 44 B/g128 预算少 **54,016 B/expert**。一个 [41][512] 的 u64 外层索引另付 **167,936 B**；若 4,962 槽配置全部 16,030 个冷专家都恰用此示例，tiers 外另计的 RAM 冷权重加索引 **38,135,666,176 B（35.5166 GiB）**，不含原 W4 冷备份。不把释放的 RAM 当 VRAM。全 W3 走 **HYCB** 仍要 ZP 与目录，对齐后 **2,826,496 B/expert**；Wave 7 固定 z 的 **2,764,800 B** 是不同的专用 W3 ABI。全 W4 wrapper **3,655,936 B** 可作 identity 测试；生产全 W4 出逃直接借旧 panel。实际与吞吐相关的压缩比按**访问的 unique cold panel**加权，而非用全 RAM 的模式比例代替。

### 3.2 内核：固定长度 load、精确整数展开、保留原 FMA 次序

C++17/AVX2+FMA 核心片段，`b,J` 是编译期常量；已有标量 validator 在进入 kernel 前校验了长度、scale、ZP 和行映射。SSSE3 的 align/shuffle 用在 128-bit lane；绝不为 W3 读第四个向量：

```cpp
#include <cstdint>
#include <cstring>
#include <immintrin.h>

struct Words4x4 { __m128i v[4]; };
inline __m128i load16(const std::uint8_t* p) {
    __m128i x;
    std::memcpy(&x, p, sizeof x);  // 16 bytes, no alias/alignment precondition
    return x;
}
template<int B> inline Words4x4 packets(const std::uint8_t* p) {
    static_assert(B == 2 || B == 3 || B == 4);
    const auto A = load16(p), D = load16(p + 16);
    if constexpr (B == 2) {
        return {{_mm_cvtepu16_epi32(A), _mm_cvtepu16_epi32(_mm_srli_si128(A, 8)),
                 _mm_cvtepu16_epi32(D), _mm_cvtepu16_epi32(_mm_srli_si128(D, 8))}};
    } else if constexpr (B == 3) {
        const auto C = load16(p + 32);
        const auto mask = _mm_setr_epi8(0,1,2,-128, 3,4,5,-128,
                                       6,7,8,-128, 9,10,11,-128);
        return {{_mm_shuffle_epi8(A, mask),
                 _mm_shuffle_epi8(_mm_alignr_epi8(D, A, 12), mask),
                 _mm_shuffle_epi8(_mm_alignr_epi8(C, D, 8), mask),
                 _mm_shuffle_epi8(_mm_srli_si128(C, 4), mask)}};
    } else {
        return {{A, D, load16(p + 32), load16(p + 48)}};
    }
}
template<int B, int J> inline __m256 deq8(__m128i v, __m256 bias) {
    static_assert(0 <= J && J < 4);
    const auto word = _mm256_broadcastd_epi32(_mm_srli_si128(v, 4 * J));
    const auto sh = _mm256_setr_epi32(0,B,2*B,3*B,4*B,5*B,6*B,7*B);
    const auto c = _mm256_and_si256(_mm256_srlv_epi32(word, sh),
                                    _mm256_set1_epi32((1 << B) - 1));
    const auto f = _mm256_castsi256_ps(_mm256_or_si256(c, _mm256_set1_epi32(0x4b000000)));
    return _mm256_sub_ps(f, bias);  // bias = broadcast(float(2^23 + z))
}
```

每组按 `v[0]…v[3]`、各内 `J=0…3` 顺序处理包；`bias` 每组一份，BF16 扩成 F32 用 `u32(s_bits)<<16` bitcast。对每个真实 m 行先 **16 次**同原序 lane `FMA(c−z, x, group)`，组尾 `acc=FMA(group,scale,acc)`，按组号 0…11，最后用 [原 horizontal](../../engine/kernels/moe_avx2.cpp#L49)；**不能**把 scale 并入逐包 FMA 或按 bit bank 再归并 partial sums。相同 W4 码/scale 的原 dot 需 bit-parity。A8（若另测）是 FP8-QDQ float 激活，不是 INT8 点积。原 expert-ID combine、gate/up clip、SwiGLU、激活/归并路径保持相同。

在 expert/tile 外层按 mode 发 `GU<B,M>` / `Down<B,M>`；每个专用 loop 内 b 不变，不因码值、ZP 或 scale 分支。GU 按 row-ID 写回原 `mid`、D 写 `part`，留原 GU→down 屏障。Zen 2 的 16 个 YMM 寄存器很快被 m=8 的 8 累加器+8 组累加器用尽；先测真实 `M=1…8`，比较 m=8 两组 M4（压缩组仍在 L1，可能多解码）与 spills，不读取/计算虚假 padding rows。按 64 行 task/8–16 行 stripe 做 CCX-local worklist，prefetch 压缩连续 banks，量化码只进寄存器，不创建整 panel 解压 buffer。外层有 mode dispatch、循环和 indexes，**无内层数据依赖分支不等于 93% DDR 效率已达到**。

### 3.3 Scale、真实权重敏感度与质量门

**确定性离线写入。** 解码原 W4 为 $w_i=s_4(u_i-8)$。低位组对每个整数 $z=0…(2^b-1)$，试正尺度 $|s_4|\times\{.5,.75,1,1.25,1.5,2,2.5,3,4,6,8\}$，先取 F32 再舍为 BF16 RN-even（正有限输入位型 `(u+0x7fff+((u>>16)&1))>>16`）。用**实际存入**的 BF16 scale 反解后重算 $c_i = \operatorname{clip}(z+\operatorname{RN}_{even}(w_i/s),0,2^b-1)$；**先舍入再加 z**（奇 z 的 ties 不可交换）。参考打包器不依赖编译器 fast-math：计算除法/打分用 binary64，舍入规范 RN-even，超范围在整数转换前裁剪。非零组的低位 scale 必须 BF16 正正常数，否则拒绝候选（FTZ/DAZ 不应将低位非零组变无效）；全零组用 **+0 BF16、z=2^(b−1)、全部 c=z**。非有限权重/校准数据不悄悄产生低位码，记录原因并保留 W4/拒绝坏 checkpoint。按 `(error, scale_bits, z, codes)` tie-break；任何投影组无法用该 b，则整 logical row（GU 为一对）舍弃此 b。W4 原 bits、隐含 z=8，无低位余量借用。

**真实权重评分，不假装已测 PPL。** [Wave 4](R2-wave4-frontier.md#L154) 已有真实 **36,864** 个 g128，4/5/8 值理想 min-max 的相对 Frobenius **47.05% / 34.76% / 20.71%**，连续区间能无损进 3 bit 的组 **0**。这只是此前权重抽样（未计 BF16 舍入、不强制整数 z），不是最佳误差下界。本地可见 `routes.npz` 只有 IDs/split，未找到 checkpoint 切片、统计激活或 L0 logits NPZ，因此本轮没有运行真实权重的新评分。主线 builder 在可访问机器上：

1. 冻结原 W4 teacher 的配置与热表，只从训练请求采原 latent（GU）和原 post-SwiGLU（down），保持原 FP32/A8 激活轨；记录专家 combine gain $a_{t,\ell,e}$。拟合每候选的
   $$
   E_b(\mathrm{row})=\sum_{g,i}d_{g,i}(\widehat w_{g,i}-w_{g,i})^2,\qquad
   d_{g,i}=\sum_{t:\,e\ {\rm selected}} a_{t,\ell,e}^2\,\kappa_t^2\,x_{t,g,i}^2.
   $$
   down 的 $\kappa=1$；GU 用原 clamped-SwiGLU 对相应行的局部导数 × 对应 down 列范数。GU 先用两个投影的代理误差和，再按真 `clip→SwiGLU→down→combine` 重算短名单的 $\|\Delta y\|^2$（含相邻行相关和原 QDQ）。缺统计先 W4，不把低访问量当低敏感度，也不以 top-k router cutoff 代替任务误差。
2. 以训练时专家访问与实际对齐布局的 `Δerror/Δbytes` 做 W4→W3→W2 Pareto；先固定 W3（或 6-bank identity），再开混合。可枚举候选 λ 让每个 row 取 $\min(E_b+\lambda S_b)$，**最终重新按 panel 对齐算字节**，受限 bank/联合误差不声称 greedy 全局最优。超过误差线则回 W4，即使 60% W2 配额失败；根据真实 unique-panel touches 重定价，不能只看格式示例。
3. **L0 60 s reject-only。** 预先做 pack 与 identity（CPU scalar vs banked 全 W4 的 g128/FMA、m=1…8、gate/up pairing 与最终 logits）；准备冻结的原 [L0 `full` golden](../../oracle/golden.json#L121) 和覆盖潜在新路由的 cold manifest。随后只跑 **一次** 42L F32、4 threads、IDs `802 8778 299 12749 341` 的候选，计 import/读 I/O 的 60 s 墙钟；[L0](../../control/ledger/L0-oracle-and-spec.json) 原 full **34.418 s 不含 import**，超时是未验。对 604,160 个 logits 用 [Wave 4 scoring](R2-wave4-frontier.md#L229)，只对 **4 个真实 next-token 标签**做 paired float64 NLL/PPL；非有限、greedy flip 或 mean ΔNLL > ln(1.01) 退回。过筛不是发布：独立长短/多域请求复测 PPL、KL/任务、首路由漂移、实际接受前缀与正常时钟 tok/s。Q8-only、W2/3/4-only、两者组合分三次，别用错因。
4. **核与带宽验收。** 已通过 **6,144 个**软件模型 packet round-trip、BF16 midpoint、截断/错偏移/重复行/非法 ZP/scale 负例；另在本地 Intel x64 用 .NET intrinsics 验证了 **1,024 个 W3 原生 shuffle/shift 码值**，**不是**集成 C++ loader/点积或 Zen 2 带宽测试。前线补 C++ guarded-page 尾、m=1…8 scalar 对拍、跨 15/31 字节边界、FMA/FTZ 的反例；分别量 gate/up 与 down、K1 U16 与 K8 U16/72/115/128（含真实并集和完全 cache miss）、驻留与 AVX2+GPU+Engram 混载；报告 compressed-byte service、物理 DDR counter 和总墙钟。L2 的 **43.14 GB/s (~93%)** 是旧 W4A8 K1/U16 的逻辑速度。只有性能和质量都过线，才允许默认打开。

## 4. 35–50 tok/s 门：哪里还缺时间

**固定原 L7 接受/宽度，仅做 repricing。** 用 §2 的 **4,962 槽 K8 专用** L5 曲线与 flat130 的比；K1 冷读因预算更紧反而 **+9.93%**，K8 **−0.21%**，不会凭空复制 61.09% 命中。模型仍用 §1.3、L6 4.72571 ms、guard math/en 原样，其余请求保持原 L7 提交与验证轨迹。低位按照 **44 B/g128** 预算而非把单一示例的实际比当总体；5 µs/panel 是**额外暴露** decode，不从有效核带宽重复扣。权重与 Q8 均可能改变 E[C]/路由，所以下表是**条件值**。

| workload | 只换 L6 + 布局，W4 | mixed，η=.5 / +5 µs | mixed，η=1 / +5 µs | mixed，η=1 / 不加解码 |
|---|---:|---:|---:|---:|
| code | 18.97 | 20.36 | **22.05** | 22.84 |
| zh | 20.25 | 21.78 | **23.97** | 24.96 |
| fib | 27.97 | 30.15 | **33.63** | 35.16 |
| seq | 31.60 | 33.90 | **37.73** | 39.37 |
| math / en（保护） | 17.73 / 17.09 | 17.73 / 17.09 | 17.73 / 17.09 | 17.73 / 17.09 |
| **六项合计** | **21.65** | **22.62** | **23.94** | **24.50** |

此处的六项 aggregate 是**分开运行**合成的 portfolio，不证明两套 placement/精度能在一台满载机器同时驻留而不重载。若一套新常驻配置同时服务所有域，硬分流只能保证相对于**同配置 serial**不付 speculation 开销；要保住原 L7 的 floor，需保持受保护请求的原实例，或逐项实测新配置的串行并计真实切换/TTFT。

- 用 4,962 槽的 K1 专用表替代 K8 表，同 η=1/+5 µs 合计 **23.85**；若错用 61.09% 短预算表则 **24.45**，仍不是 35。易预测 seq 可在乐观账内超过 35，fib 离 35 仍差 **18.68 ms/完整 decode**（16 commits），二者 50 需分别至少再去 **156.13 / 155.82 ms**。未证新格式能保持这些易样本的长接受。
- 即使让 $\eta=1$，四个启用 profile 合计 **72 commits / 2,505.29 ms = 28.74 tok/s**；到 35/50 还差 **448.15 / 1,065.29 ms**（同提交数），不是再挤几个千分点命中能填。若把 math/en 也保留在这组 aggregate，其 serial 固定 **1,838.95 ms**；六项达 35/50，另外 72 commits 必须分别做到约 **63.58 / 298.70 tok/s**。这是该特定混合下的算术门，不是线上请求分布预言。
- 前线优先顺序：**先** L6 in-engine/真正 Suffix A/B＋guard，记录未删失的候选长度、block union 和各阶段同钟；**再**独立上分层布局，验证 DDR 量是否落在关键路径；**最后**单 lane 冷 W3→混合、过 PPL 后量波形，另开长上下文 Q8。目标仍是被拒行也付费的 **已提交 token / 总墙钟**，不是 K8 positions/s 或 GPU hit。不要借固定热表牺牲原 GPU W4 或偷换 Q8 的质量合同来报告达标。

## 5. CPU 复现

下方是实际用于对账的本地入口。不会读模型或访问 GPU/SSH；L7 原轨迹、L5 route NPZ、布局比与附带 ABI 模型都从仓库根目录复算。native W3 smoke 是独立补验，不是此 Python 模型执行的机器码。

在仓库根目录、已有 NumPy 的 Python 中（PowerShell 或 sh）：

```sh
python -B -c "from pathlib import Path; f=chr(96)*3; d=Path('docs/research/R2-wave8-l7replay-and-allocator.md').read_text(encoding='utf-8'); exec(d.split(f+'python\n# wave8_cpu\n',1)[1].split('\n'+f,1)[0])"
```

<details>
<summary>展开 CPU 复算：94 轮对账、校准/DP、L5 分配、混合位宽 ABI</summary>

```python
# wave8_cpu
import bisect
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

L7_PATH=Path("control/ledger/L7-spec-e2e-and-sync-kill.json")
J=json.loads(L7_PATH.read_text(encoding="utf-8"))
S=J["speculation"]
RUN=S["runs"]
B=3649536
G=["pilot","backoff","final","extra","full"]
H=["final","extra","full","backoff","pilot"]
assert len(RUN)==15 and set().union(*(set(S["groups"][g]) for g in G))==set(RUN)
COL=S["round_columns"]
KEYS={"code","math","zh","en","fib","seq"}
assert set(S["prompts"])==KEYS and all(len(x)==18 for x in [COL])
PROMPT={k:v["ids"] for k,v in S["prompts"].items()}
BE=(0,.80,.90,.95,.98,1.000001)
def bucket(a,b,c):
    return ((((a*31+b)*31+c)*2654435761)&0xffffffff)>>19
def suffix(hist,anchor):
    n=len(hist)
    if n<4 or anchor>=120000:
        return 0,0,0,[]
    first=max(0,n-8192)
    key=bucket(hist[-2],hist[-1],anchor)
    hits=[e for e in range(first+3,n) if hist[e]<120000 and bucket(*hist[e-3:e])==key][-4:]
    order=count=shared=0
    ids=[]
    for e in hits[::-1]:
        k=0
        for i in range(min(8,e-first)):
            v=hist[e-1-i]
            if v>=120000 or v!=(hist[-i] if i else anchor):
                break
            k+=1
        if k<3 or k<order:
            continue
        if k>order:
            order,count=k,1
            ids=[]
            for v in hist[e:min(e+7,n)]:
                if v>=120000:
                    break
                ids.append(v)
            shared=len(ids)
        else:
            count+=1
            shared=leading(ids[:shared],hist[e:])
    return order,count,shared if count>=2 else 0,ids
def leading(a,b):
    d=0
    for x,y in zip(a,b):
        if x!=y:
            break
        d+=1
    return d
def qmatch(c,following):
    return leading(c,following)
def eq(a,b,tol=0.003):
    return abs(a-b)<=tol
def pbin(x):
    return bisect.bisect_right(BE,x)-1
def actual(r):
    return r["full"] if "full" in r else r["adaptive"]

TT={}
overlap=defaultdict(list)
seqs={}
allrounds=Counter()
allrisk=[Counter() for _ in range(2)]
allby=[defaultdict(Counter) for _ in range(2)]
wl=[]
allerrors=[]
admissible=[]
for g in G:
    ac=Counter()
    for rid in S["groups"][g]:
        r=RUN[rid]; d=r["prompt"]; x=r["tokens"]; start=len(PROMPT[d])
        assert d in KEYS and len(x)==r["matched"]==r["serial"]["decoded"]+1
        known=seqs.setdefault(d,[])
        assert known[:min(len(known),len(x))]==x[:min(len(known),len(x))]
        if len(x)>len(known):
            seqs[d]=x
        i=0; rows=[]
        for raw in r["rounds"]:
            a=dict(zip(COL,raw,strict=True)); v=a["width"]; c=a["commit"]; f=x[i+1:]
            assert a["pos"]==start+i and a["anchor"]==x[i] and 1<=c<=v<=min(8,len(f))
            assert len(a["target_argmax"])==v and a["target_argmax"][:c]==f[:c]
            assert a["cold_bytes"]%B==0 and a["cold_bytes"]<=v*41*16*B
            assert 0<=a["draft_readback_ms"]<=a["draft_ms"] and a["cpu_ms"]<=a["verify_ms"]
            assert a["sync_ms"]<=a["verify_ms"] and a["aio_ms"]<=a["verify_ms"]
            assert a["round_ms"]+0.000002>=a["draft_ms"]+a["verify_ms"]
            assert 0<=a["round_ms"]-a["draft_ms"]-a["verify_ms"]+1e-9<.021
            proposed=a["draft_ids"]
            su=suffix(PROMPT[d]+x[:i],x[i])
            k,ns,shared,sids=su
            if k>=3:
                allrounds["suffix_match"]+=1
                admissible.append([rid,i,k,ns,shared,sids,qmatch(sids,f)])
            if k>=6 and shared>=3:
                allrounds["suffix_bypass"]+=1
            if proposed is None:
                assert a["confidence"] is None and a["draft_ms"]==0 and v==c==1
            else:
                assert len(proposed)==len(a["confidence"])==7 and a["draft_ms"]>0
                agree=qmatch(proposed,sids)
                agree_truth=qmatch(proposed,f)
                assert qmatch(proposed[:v-1],a["target_argmax"])==c-1
                assert min(v,1+agree_truth)==c
                allrounds["raw_95_first"]+=a["confidence"][0]>=.95
                allrounds["raw_95_first_fail"]+=a["confidence"][0]>=.95 and proposed[0]!=f[0]
                allrounds["extended_if_full"]+=v<min(8,len(f)) and agree_truth>=v
                allrounds["tiled_v1_paid"]+=v==1
                for mode,cap in enumerate((v-1,min(7,len(f)))):
                    for j in range(min(cap,agree_truth+1)):
                        w=a["confidence"][j]; b=pbin(w); y=int(j<agree_truth)
                        assert 0<=b<5
                        allrisk[mode][(b,j==0,j<agree,y)]+=1
                        allby[mode][d][(b,j==0,j<agree,y)]+=1
                overlap[(d,i)].append((rid, proposed, a["confidence"]))
            i+=c
            a.update(i=i-c,remaining=len(f),suffix=su)
            rows.append(a)
            ac.update(decoded=c,rounds=1,width=v,drafted=proposed is not None,accepted=c-1,cold=a["cold_bytes"])
        assert i==len(x)-1==actual(r)["decoded"] and len(rows)==actual(r)["rounds"]
        for key in ["cold_bytes","wall_us","draft_us","verify_us","sync_us","aio_us","cpu_us"]:
            pair={"wall_us":"round_ms","draft_us":"draft_ms","verify_us":"verify_ms","sync_us":"sync_ms","aio_us":"aio_ms","cpu_us":"cpu_ms"}
            value=sum(a[key] if key=="cold_bytes" else 1000*a[pair[key]] for a in rows)
            ac[key]+=value
            want=actual(r).get(key)
            if want is not None:
                if key=="wall_us":
                    assert 0<=want-value<1500,(key,rid,value,want)
                    allerrors.append([rid,want-value])
                    ac[key]+=want-value
                else:
                    assert eq(value,want,.025),(key,rid,value,want)
        ac["serial_us"]+=r["serial"]["wall_us"]
        ac["serial_cold"]+=r["serial"]["cold_bytes"]
        TT[rid]=rows
    want=S["aggregates"][g]
    for m,n in [("decoded","decoded"),("rounds","rounds"),("width","verified_rows"),("drafted","drafted_rounds"),("accepted","accepted"),("cold","cold_bytes"),("wall_us","wall_us"),("serial_us","serial_us"),("serial_cold","serial_cold_bytes"),("draft_us","draft_us"),("verify_us","verify_us"),("cpu_us","cpu_us"),("aio_us","aio_us"),("sync_us","sync_us")]:
        assert eq(ac[m],want[n],.065),(g,m,ac[m],want[n])
    wl.append([g,*[ac[k] for k in ("decoded","rounds","drafted","width","accepted","serial_us","wall_us","draft_us")]])
assert sum(len(r) for r in TT.values())==94
def summarize(cnt):
    n=[[[0,0] for _ in range(5)] for _ in range(3)]
    for (b,first,agree,y),v in cnt.items():
        n[0][b][y]+=v
        if first:
            n[1][b][y]+=v
        if agree:
            n[2][b][y]+=v
    return n
unique={}
for g in H:
    for rid in S["groups"][g]:
        d=RUN[rid]["prompt"]
        for a in TT[rid]:
            if a["draft_ids"] is not None:
                unique.setdefault((d,a["i"]),(rid,a))
assert len(unique)==len(overlap)
def dedup_stats():
    cnt=Counter()
    for (d,i),(_,a) in unique.items():
        f=seqs[d][i+1:]
        p=a["draft_ids"]; m=qmatch(p,f); agree=qmatch(p,a["suffix"][3])
        for j in range(min(7,len(f),m+1)):
            cnt[pbin(a["confidence"][j]),j==0,j<agree,int(j<m)]+=1
    return summarize(cnt)
support={d:[len(x)-1, sum(k[0]==d for k in unique)] for d,x in seqs.items()}
all_suf=Counter()
for d,x in seqs.items():
    for i in range(len(x)-1):
        a=suffix(PROMPT[d]+x[:i],x[i]); all_suf["keys"]+=1
        if a[0]>=3:
            all_suf["match"]+=1
            all_suf["bypass"]+=a[0]>=6 and a[2]>=3
audit_out=dict(sha=hashlib.sha256(L7_PATH.read_bytes()).hexdigest(),cohorts=wl,
    widths=sorted(Counter(a["width"] for rows in TT.values() for a in rows).items()),
    counts=allrounds, duplicates=[sum(len(x) for x in overlap.values()),len(overlap),sum(len({tuple(v[1]) for v in x})>1 for x in overlap.values())],
    suffix=admissible,suffix_all=all_suf,outer=allerrors, risk=[summarize(x) for x in allrisk], dedup=dedup_stats(), support=support,
    risk_by=[{d:summarize(v) for d,v in x.items()} for x in allby])

import math
import statistics
import sys
from collections import Counter,defaultdict
import numpy as np

sys.path.insert(0,str(Path("tracks/hotset").resolve()))
from analyze import read_trace,windows
NPZ=Path("tracks/hotset/routes.npz")
assert hashlib.sha256(NPZ.read_bytes()).hexdigest()=="62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9"
tr,te,_=read_trace(NPZ)
F,_,_=windows(tr)
Y,WN,_=windows(te)
rk=np.argsort(-F[0],axis=1,kind="stable")
lv=np.arange(41)[:,None]
rank_nr=np.argsort(rk,axis=1)
def cold(mask):
    return list((Y*(~mask)).sum(axis=(1,2))*B/WN/1e9)
B130=np.array(cold(rank_nr<130))
B116=np.array(cold(rank_nr<116))
meet=~(rank_nr<130)
h130=1-int((Y[0]*meet).sum())/int(Y[0].sum())
h116=1-int((Y[0]*(rank_nr>=116)).sum())/int(Y[0].sum())
assert round(h130,6)>round(h116,6)
# Hot ratio transferred from only the L5 K1 anchor, not observed L7 placements.
CLAIM=np.full(8,(1-.6109)/(1-h130))
U116=B116/B130
q0=43.14 # GB/s equals GB per 1000 ms
d6=(3.9307,4.72571)
SFX=0.00006 # ms (historical L6 standalone p95, modeled once per probed round)
FLOORS=(.6736990732965823,.8076242316060157,.8611952982209411,.8908619559509475,.9085116054059343,.9198171211933195,.928794512457791)
ALLOWED={"code","zh","fib","seq"}
def clipv(lo,x,hi):
    return min(max(x,lo),hi)
def logit(p):
    p=clipv(.001,p,.999)
    return math.log(p/(1-p))
def invlogit(x):
    return 1/(1+math.exp(-x))

# Observed same-prompt tails are never calibration train for their replay fold.
bags=defaultdict(list)
for (domain,i),(rid,a) in unique.items():
    f=seqs[domain][i+1:]
    p=a["draft_ids"]; m=leading(p,f); ag=leading(p,a["suffix"][3])
    for j in range(min(7,len(f),m+1)):
        bags[domain].append((pbin(a["confidence"][j]),int(j==0),int(j<ag),int(j<m),a["confidence"][j]))
def fit_cal(excluded):
    cells=defaultdict(Counter); vals=defaultdict(Counter); g=Counter()
    for d,rows in bags.items():
        if d==excluded: continue
        for b,k,ag,y,w in rows:
            cells[b,k,ag][y]+=1
            vals[b][y]+=1
            g[y]+=1
    bst=[(vals[b][1]+2)/(sum(vals[b].values())+4) for b in range(5)]
    tab={(b,k,a):(cells[b,k,a][1]+8*bst[b])/(sum(cells[b,k,a].values())+8)
         for b in range(5) for k in range(2) for a in range(2)}
    return tab,(g[1]+2)/(sum(g.values())+4),[[(cells[b,k,a][0],cells[b,k,a][1]) for b in range(5)] for k,a in [(1,0),(0,0),(1,1),(0,1)]]
FITS={d:fit_cal(d) for d in KEYS}
def brier():
    out=defaultdict(list)
    for d,rows in bags.items():
        tab,_,_=FITS[d]
        for b,k,a,y,w in rows:
            e=[(p-y)**2 for p in (w,tab[b,k,a])]
            out["all"].append(e)
            if k: out["slot1"].append(e)
    return {k:[len(v),*[sum(z)/len(v) for z in zip(*v)]] for k,v in out.items()}
def fold_price(rid):
    r=RUN[rid]
    candidates=[(x,TT[x]) for x,rr in RUN.items() if rr["prompt"]!=r["prompt"] and rr["build"]==r["build"]]
    assert candidates
    serials=[]; slopes=[]
    for n,ar in candidates:
        s=RUN[n]["serial"]; t=s["wall_us"]/1000/s["decoded"]
        serials.append(t)
        for a in ar:
            v=a["width"]
            if v==1:continue
            slopes.append((a["verify_ms"]-t-1000*(a["cold_bytes"]/1e9-B130[0])/q0)/(v-1))
    return statistics.median(serials),max(0.,statistics.median(slopes))
PR={rid:fold_price(rid) for rid in RUN}
def tdelta(g,v,layout,bits,eta,du):
    ratio=float(layout[v-1])
    return eta*(1000*g/q0)*(ratio*bits/66-1)+du/1000*(g*1e9/B)*ratio
def forecast(rid,layout,bits,eta,du):
    ser,slope=PR[rid]
    return [float(ser+slope*j+1000*(g-B130[0])/q0+tdelta(g,j+1,layout,bits,eta,du))
            for j,g in enumerate(B130)]
def scorepick(conditional,T,launch=0):
    reward=life=1.; win=1; best=0.
    inv=1/T[0]
    for j,p in enumerate(conditional,1):
        life*=p
        reward+=life
        g=reward-1-inv*(T[j]-T[0]+launch)
        if g>best+1e-12:
            best,win=g,j+1
    return win
def valid(v,m):
    a=[]
    for i in v[:m]:
        if not 0<=i<120000:break
        a.append(i)
    return a
def inputs_at(rid,i):
    r=RUN[rid]; d=r["prompt"]; x=r["tokens"]; f=x[i+1:]; anchor=x[i]
    return f,anchor,suffix(PROMPT[d]+x[:i],anchor)
RECS={rid:{a["i"]:a for a in ar} for rid,ar in TT.items()}
def use_cost(rid,i,v,source,pr,layout,bits,eta,du,draft,suffix_used=True):
    r=RUN[rid]; x=r["tokens"]; a=RECS[rid].get(i)
    s=r["serial"]; t1=s["wall_us"]/1000/s["decoded"]; b1=s["cold_bytes"]/1e9/s["decoded"]
    q=PR[rid][1]
    same=a is not None and (v==1 or (a["draft_ids"] is not None and pr[:min(v,a["width"])-1]==a["draft_ids"][:min(v,a["width"])-1]))
    v0=a["width"] if same else 1
    obs=bool(same and v==a["width"] and source!="direct")
    d= draft if source=="dfly" else 0
    if source=="direct" or (v==1 and not obs):
        g=b1; vt=t1
    elif same:
        g0=a["cold_bytes"]/1e9
        per=41*16*B/1e9
        low=max(0.,g0-max(v0-v,0)*per)
        hi=g0+max(v-v0,0)*per
        g=float(clipv(low,g0*B130[v-1]/B130[v0-1],hi))
        vt=a["round_ms"]-a["draft_ms"]+q*(v-v0)+1000*(g-g0)/q0
        assert v!=v0 or (abs(g-g0)<1e-12 and abs(vt-a["round_ms"]+a["draft_ms"])<1e-12)
    else:
        g=float(B130[v-1])
        vt=t1+q*(v-1)+1000*(g-B130[0])/q0
    nt=vt+d+(SFX if suffix_used else 0)+tdelta(g,v,layout,bits,eta,du)
    if nt<=0:raise AssertionError((rid,i,v,nt))
    return float(nt),obs

BOOST={"seed_low":(.15,.75,.90),"seed_mid":(.30,1.,.90),"seed_higher":(.50,1.25,.90),"blend_mid":(.30,1.,None)}
def causal(rid,mode,layout,bits=66,eta=1.,du=0.,draft=d6[1],guard=True):
    r=RUN[rid]; d=r["prompt"]; N=len(r["tokens"])-1
    ser=r["serial"]["wall_us"]/1000
    if guard and d not in ALLOWED:
        return dict(ms=ser,c=N,n=N,vr=N,w=[N,0,0,0,0,0,0,0],draft=0,paid1=0,matched=0,no_log=0,sw=0,blocked=0)
    tab,mu,_=FITS[d]; m=mu
    T=forecast(rid,layout,bits,eta,du)
    n=vr=i=drafts=matched=paid1=sw=no_log=blocked=misses=cool=0
    w=[0]*8;t=0.
    while i<N:
        f,a,su=inputs_at(rid,i); maxk=min(8,N-i)
        order,_,shared,sids=su
        orig=RECS[rid].get(i)
        source="direct"; pr=[]; v=1
        if maxk>1 and a<120000:
            if order>=6 and shared>=3:
                pr=valid(sids[:shared],maxk-1)
                v=scorepick([.85]*len(pr),T)
                if v>1:source="suffix"
            if source=="direct":
                if mode in ("score_prior",*BOOST) and cool:
                    cool-=1
                else:
                    p0=[m if mode=="score_prior" else (1+m)/2 if mode in BOOST else 1.0]*(maxk-1)
                    if scorepick(p0,T,draft)>1:
                        if orig is None or orig["draft_ids"] is None:
                            no_log+=1 # availability guard is replay-only
                        else:
                            source="dfly"; drafts+=1
                            pr=valid(orig["draft_ids"],maxk-1); ag=leading(pr,sids)
                            pu=[tab[pbin(orig["confidence"][j]),int(j==0),int(j<ag)] for j in range(len(pr))]
                            pv=[invlogit(logit(p)+0.5*(logit(m)-logit(mu))) for p in pu]
                            if mode=="raw":
                                pv=orig["confidence"][:len(pr)]
                            if mode in ("raw","wave7"):
                                vv=pv[:3]
                                u=math.prod(vv)**(1/len(vv)) if vv else 0
                                v=min(len(pr)+1,1+bisect.bisect_left(FLOORS,u))
                            else:
                                if mode in BOOST:
                                    blend,tilt,floor=BOOST[mode]
                                    pv=[invlogit((1-blend)*logit(p)+blend*logit(orig["confidence"][j])+tilt*(logit(m)-logit(mu))) for j,p in enumerate(pu)]
                                v=scorepick(pv,T)
                                if mode in BOOST and drafts==1 and floor is not None:
                                    seed=next((j for j in range(min(3,len(pr))) if orig["confidence"][j]<floor),min(3,len(pr)))
                                    v=max(v,1+seed)
                    else:
                        blocked+=1
        if source=="dfly" and v==1:paid1+=1
        if source=="suffix": sw+=1
        aa=leading(pr[:v-1],f)
        c=aa+1
        assert 1<=c<=v<=maxk
        # Only at-risk labels that this modeled action actually verifies; no future EMA.
        if source=="dfly" and v>1:
            for j in range(min(v-1,aa+1)):
                m=.875*m+.125*int(j<aa)
            if aa:misses=0
            else:
                misses+=1
                if misses==2:cool,misses=4,0
        dt,recorded=use_cost(rid,i,v,source,pr,layout,bits,eta,du,draft,maxk>1 and a<120000)
        t+=dt; i+=c; n+=1; vr+=v; w[v-1]+=1; matched+=recorded
    assert i==N and sum(w)==n
    return dict(ms=t,c=i,n=n,vr=vr,w=w,draft=drafts,paid1=paid1,matched=matched,no_log=no_log,sw=sw,blocked=blocked)

def dp(rid,layout,bits=66,eta=1.,du=0.,draft=d6[1]):
    r=RUN[rid]; N=len(r["tokens"])-1
    if r["prompt"] not in ALLOWED:
        return r["serial"]["wall_us"]/1000
    D=[0.]*(N+1)
    for i in range(N-1,-1,-1):
        f,a,su=inputs_at(rid,i); k=min(8,N-i)
        z,_=use_cost(rid,i,1,"direct",[],layout,bits,eta,du,draft,k>1 and a<120000)
        best=z+D[i+1]
        old=RECS[rid].get(i)
        src=[]
        if old is not None and old["draft_ids"] is not None:
            src.append(("dfly",old["draft_ids"]))
        if su[0]>=6 and su[2]>=3:
            src.append(("suffix",su[3][:su[2]]))
        for srcname,pr in src if a<120000 else []:
            pr=valid(pr,k-1)
            for v in range(2,len(pr)+2):
                c=1+leading(pr[:v-1],f)
                z,_=use_cost(rid,i,v,srcname,pr,layout,bits,eta,du,draft)
                best=min(best,z+D[i+c])
        D[i]=best
    return D[0]

ONE=np.ones(8)
def fixed(rid,d,layout=ONE,bits=66,eta=1.,du=0.,guard=False,suf=True):
    r=RUN[rid]; ar=TT[rid]; s=actual(r)
    if guard and r["prompt"] not in ALLOWED:
        return r["serial"]["wall_us"]/1000
    return s["wall_us"]/1000+sum(
        (d-a["draft_ms"] if a["draft_ids"] is not None else 0)
        +(SFX if suf and a["remaining"]>1 and a["anchor"]<120000 else 0)
        +tdelta(a["cold_bytes"]/1e9,a["width"],layout,bits,eta,du) for a in ar)
assert all(eq(fixed(i,0,suf=False),actual(RUN[i])["wall_us"]/1000-sum(a["draft_ms"] for a in TT[i]),1e-9) for i in RUN)

def base_and_reprice(layouts):
    main=S["groups"]["final"]+S["groups"]["extra"]
    grd={}
    for key,layout in layouts.items():
        grd[key]=[[
            rid,1000*RUN[rid]["serial"]["decoded"]/fixed(rid,d6[1],layout,guard=True),
            1000*RUN[rid]["serial"]["decoded"]/fixed(rid,d6[1],layout,44,1,0,True),
            1000*RUN[rid]["serial"]["decoded"]/fixed(rid,d6[1],layout,44,0.5,5,True),
            1000*RUN[rid]["serial"]["decoded"]/fixed(rid,d6[1],layout,44,1,5,True),
        ] for rid in main]
        grd[key].append(["six",*[104000/sum(fixed(rid,d6[1],layout,b,eta,dx,True) for rid in main)
            for b,eta,dx in [(66,1,0),(44,1,0),(44,.5,5),(44,1,5)]]])
    return grd
def initial():
    allr={}
    for g in G+["six","all94"]:
        rs=S["groups"].get(g,S["groups"]["final"]+S["groups"]["extra"] if g=="six" else list(RUN))
        total=sum(RUN[r]["serial"]["decoded"] for r in rs)
        agg0=lambda f:total*1000/sum(f(r) for r in rs)
        allr[g]=[total,sum(len(TT[r]) for r in rs),
           agg0(lambda r:RUN[r]["serial"]["wall_us"]/1000),agg0(lambda r:actual(RUN[r])["wall_us"]/1000),
           *[agg0(lambda r:fixed(r,d)) for d in d6],
           *[agg0(lambda r:fixed(r,d,CLAIM)) for d in d6],
           agg0(lambda r:fixed(r,d6[1],CLAIM,guard=True))]
    return allr
def evaluate(layout=CLAIM,bits=66,eta=1.,du=0.,draft=d6[1]):
    out={m:{r:causal(r,m,layout,bits,eta,du,draft) for r in RUN}
         for m in ("raw","wave7","score","score_prior")}
    oracle={r:dp(r,layout,bits,eta,du,draft) for r in RUN}
    assert all(a[r]["ms"]>=oracle[r]-1e-8 for a in out.values() for r in RUN)
    return out,oracle
def summary(ev):
    modes,oracle=ev
    main=S["groups"]["final"]+S["groups"]["extra"]
    counts=lambda dd,rs,i:sum(dd[r][i] for r in rs)
    return {m:{g:[counts(x,r,"c"),counts(x,r,"n"),1000*counts(x,r,"c")/counts(x,r,"ms"),
                  *[counts(x,r,i) for i in ("vr","draft","paid1","matched","no_log")]]
        for g,r in {**{p:[p] for p in main},"six":main,"all94":list(RUN)}.items()} for m,x in modes.items()} | {
        "oracle":{g:1000*sum(RUN[x]["serial"]["decoded"] for x in r)/sum(oracle[x] for x in r)
        for g,r in {**{p:[p] for p in main},"six":main,"all94":list(RUN)}.items()}}

def place_mask(k,limit,uniform=False,c=None):
    cnt=F[k-1] if c is None else c
    rk=np.argsort(-cnt,axis=1,kind="stable")
    heat=cnt[lv,rk]
    quota=(limit//41+(np.arange(41)<limit%41) if uniform else
           np.bincount(np.argsort(-heat.T.ravel(),kind="stable")[:limit]%41,minlength=41))
    assert quota.sum()==limit
    out=np.zeros_like(cnt,dtype=bool)
    out[lv,rk]=np.arange(512)<quota[:,None]
    return out,quota,rk
def alloc():
    ans={}
    for k in (1,8):
        for s in (4756,4962,5207,5330,5658,5864):
            for mode in ("flat","asym"):
                m,n,_=place_mask(k,s,mode=="flat")
                hits=(Y*m).sum(axis=(1,2)).tolist()
                ans[k,s,mode]=dict(hits=hits, pct=[100*h/v for h,v in zip(hits,Y.sum((1,2)))],
                    bytes=cold(m),quota=n.tolist())
    return ans
maps=alloc()
L613=maps[1,5658,"asym"]
assert abs(L613["pct"][0]-61.0937741857)<1e-8
Q1=np.array(maps[1,4962,"asym"]["bytes"])/B130
Q8=np.array(maps[8,4962,"asym"]["bytes"])/B130
SR=np.array(L613["bytes"])/B130
ceilings={k:{s:int(np.sort(Y[k-1].ravel())[-s:].sum()) for s in (4756,4962,5207,5658,5864)} for k in (1,8)}
thr=next(i+1 for i,x in enumerate(np.cumsum(np.sort(Y[0].ravel())[::-1])) if x*100>=int(Y[0].sum())*65)
thr70=next(i+1 for i,x in enumerate(np.cumsum(np.sort(Y[0].ravel())[::-1])) if x*100>=int(Y[0].sum())*70)
def extrap(shape,gross=44,draft=d6[1],eta=1.,du=5.):
    rs=S["groups"]["final"]+S["groups"]["extra"]
    out={}
    for g,rids in list((r,[r]) for r in rs)+[("six",rs),("enabled",[r for r in rs if RUN[r]["prompt"] in ALLOWED])]:
        c=sum(RUN[x]["serial"]["decoded"] for x in rids)
        ms=sum(fixed(x,draft,shape,gross,eta,du,True) for x in rids)
        no_discount=sum(fixed(x,draft,shape,gross,0,du,True) for x in rids)
        spare=[round(ms-1000*c/k,9) for k in (35,50)]
        out[g]=[c,ms,1000*c/ms,spare,(no_discount-ms)]
    return out
def report_extra():
    quick={}
    for d in d6:
        quick[str(d)]=[[r,1000*RUN[r]["serial"]["decoded"]/fixed(r,d),1000*RUN[r]["serial"]["decoded"]/fixed(r,d,CLAIM)]
                      for r in S["groups"]["final"]+S["groups"]["extra"]]
    modes={}
    for name,shape in (("claim",CLAIM),("trace5658",SR),("actual4962k1",Q1),("actual4962k8",Q8),("no_layout",ONE)):
        modes[name]={}
        for v in ("raw","wave7","score","score_prior","seed_low","seed_mid","seed_higher","blend_mid"):
            modes[name][v]={r:causal(r,v,shape,eta=0. if name=="no_layout" else 1.) for r in RUN}
    sums={}
    for name,mod in modes.items():
        sums[name]=summary((mod,{r:dp(r,{"claim":CLAIM,"trace5658":SR,"actual4962k1":Q1,"actual4962k8":Q8,"no_layout":ONE}[name],
                                       eta=0. if name=="no_layout" else 1.) for r in RUN}))
    return dict(retime=quick,S=SR.tolist(),Q1=Q1.tolist(),Q8=Q8.tolist(),A={str(k):v for k,v in maps.items() if k[1] in (4756,4962,5658)},
      ceilings=ceilings,need=(thr,thr70),
      tinyfold={m:{r:[v["n"],v["vr"],v["draft"],v["paid1"],v["matched"],v["no_log"],v["w"]] for r,v in x.items() if r in S["groups"]["final"]+S["groups"]["extra"]} for m,x in modes["claim"].items()},
      tps={n:{m:{g:round(x[2] if isinstance(x,list) else x,8) for g,x in dat.items() if g!="all94"} for m,dat in s.items()} for n,s in sums.items()},
      all94={n:{m:dat["all94"] for m,dat in s.items()} for n,s in sums.items()},
      fixed=base_and_reprice(dict(trace5658=SR,alloc4962k1=Q1,alloc4962k8=Q8)),
      target35=extrap(Q8),target35q1=extrap(Q1),target35sr=extrap(SR),
      fixed_claim_eta0=extrap(CLAIM,eta=0.), d6_faster=extrap(Q8,draft=d6[0]))

import json
import math
import random
import struct
from collections import Counter

DIM=1536
NG=DIM//128
BF=struct.Struct("<H")
HEAD=struct.Struct("<4sHHHHIHHHHI")
BANK=struct.Struct("<HBB7I")
assert HEAD.size==28 and BANK.size==32
ORD=[(p,b) for p in (0,1) for b in (2,3,4)]
PLAN=[[922,461,153],[921,460,155]]
W4=3_649_536

def align(a):
    return (a+63)&-64

def directory(quota):
    off=256
    res=[]
    total_raw=Counter()
    for p,b in ORD:
        n=quota[p][b-2]
        if n==0:
            res.append((n,b,p,0,0,0,0,0,0,0))
            continue
        m=n*(2 if p==0 else 1)*NG
        spans=(2*n,m*16*b,m*2,m if b<4 else 0)
        starts=[]
        for ix,size in enumerate(spans):
            start=align(off) if size else 0
            starts.append(start)
            if size:
                off=start+size
            total_raw[ix]+=size
        res.append((n,b,p,*starts,0,0,0))
    assert all(sum(x)==DIM for x in quota)
    return align(off),res,dict(total_raw)

def pack_bank_spec(quota):
    total,desc,_=directory(quota)
    storage=bytearray(total)
    HEAD.pack_into(storage,0,b"HYCB",1,64,1,511,total,DIM,128,6,0,64)
    part=[0,0]
    for j,row in enumerate(desc):
        BANK.pack_into(storage,64+j*32,*row)
        n,b,p,io,co,so,zo,*_=row
        for i in range(n):
            BF.pack_into(storage,io+2*i,part[p]+i)
        if n:
            pr=n*(2 if p==0 else 1)*NG
            storage[co:co+pr*16*b]=bytes([0xAA])*(pr*16*b)
            storage[so:so+2*pr]=b"\x80\x3f"*pr
            if zo:
                storage[zo:zo+pr]=bytes([1<<(b-1)])*pr
        part[p]+=n
    return storage

def parse_bank_spec(x):
    if len(x)<256:
        raise ValueError("header")
    mg,ver,h,layer,e,total,dim,g,nb,flags,idx=HEAD.unpack_from(x)
    if (mg,ver,h,total,dim,g,nb,flags,idx)!=(b"HYCB",1,64,len(x),DIM,128,6,0,64) or not 1<=layer<=41 or not 0<=e<512 or any(x[28:64]):
        raise ValueError("header")
    parsed=[BANK.unpack_from(x,64+j*32) for j in range(6)]
    quota=[[d[0] for d in parsed[k:k+3]] for k in (0,3)]
    if any(sum(v)!=DIM for v in quota):
        raise ValueError("quota")
    if directory(quota)[:2]!=(len(x),parsed):
        raise ValueError("offset")
    rows=[set(),set()]
    for n,b,p,io,co,so,zo,*_ in parsed:
        if not n: continue
        ix=[BF.unpack_from(x,io+2*i)[0] for i in range(n)]
        if ix!=sorted(set(ix)) or ix[-1]>=DIM or rows[p].intersection(ix):
            raise ValueError("row IDs")
        rows[p].update(ix)
        m=n*(2 if p==0 else 1)*NG
        if zo:
            if any(z>=1<<b for z in x[zo:zo+m]):
                raise ValueError("zero point")
            for j,(s,) in enumerate(struct.iter_unpack("<H",x[so:so+2*m])):
                if s not in (0,) and not 0x0080<=s<=0x7f7f:
                    raise ValueError("scale")
                if s==0 and (x[zo+j]!=1<<(b-1) or any(y!=0 for y in decode(x[co+j*16*b:co+(j+1)*16*b],b,x[zo+j]))):
                    raise ValueError("zero group")
    if any(len(r)!=DIM for r in rows):
        raise ValueError("row coverage")
    return quota

def bf16_rne(x):
    i=struct.unpack("<I",struct.pack("<f",x))[0]
    return (i+0x7fff+((i>>16)&1))>>16

def from_bf16(x):
    return struct.unpack("<f",struct.pack("<I",x<<16))[0]

def wcode(c,b):
    return b"".join(sum(c[j+k]<<(k*b) for k in range(8)).to_bytes(b,"little") for j in range(0,128,8))

def words(x,b):
    if len(x)!=16*b or b not in (2,3,4):raise ValueError("group")
    if b==2:return list(struct.unpack("<16H",x))
    if b==4:return list(struct.unpack("<16I",x))
    a,bv,c=x[:16],x[16:32],x[32:48]
    v=[a,(a+bv)[12:28],(bv+c)[8:24],c[4:]+bytes(4)]
    mask=[0,1,2,128,3,4,5,128,6,7,8,128,9,10,11,128]
    return [k for r in v for k in struct.unpack("<4I",bytes(0 if i&128 else r[i] for i in mask))]

def decode(x,b,z):
    return [struct.unpack("<f",struct.pack("<I",0x4b000000 | ((w>>(b*i))&((1<<b)-1))))[0]-(8388608+z)
            for w in words(x,b) for i in range(8)]

def encode(w,b,z,scale_word):
    if len(w)!=128 or not 0<=z<1<<b:
        raise ValueError("arg")
    s=from_bf16(scale_word)
    if (scale_word and not 0x0080<=scale_word<=0x7f7f) or (not s and (any(w) or z!=1<<(b-1))) or not all(map(math.isfinite,w)):
        raise ValueError("scale or weights")
    hi=(1<<b)-1
    q=[z]*128 if s==0 else [max(0,min(hi,z+round(v/s))) for v in w]
    return wcode(q,b)

def pack_check():
    expected=directory(PLAN)
    blob=pack_bank_spec(PLAN)
    assert parse_bank_spec(blob)==PLAN
    for kwargs in ("trunc","offset","row_dup","zp","header","scale","zero_group"):
        bad=blob.copy()
        if kwargs=="trunc":
            bad=bad[:-1]
        elif kwargs=="offset":
            struct.pack_into("<I",bad,72,len(bad)-5)
        elif kwargs=="row_dup":
            slots=expected[1][0][3]
            BF.pack_into(bad,slots+2,0)
        elif kwargs=="zp":
            bad[expected[1][0][6]]=255
        elif kwargs in ("scale","zero_group"):
            BF.pack_into(bad,expected[1][0][5],1 if kwargs=="scale" else 0)
            if kwargs=="zero_group":bad[expected[1][0][4]]^=1
        else:
            bad[28]=1
        try:
            parse_bank_spec(bad)
        except ValueError as e:
            assert str(e)=={"trunc":"header","offset":"offset","row_dup":"row IDs","zp":"zero point","header":"header","scale":"scale","zero_group":"zero group"}[kwargs]
        else:
            raise AssertionError(kwargs)
    for i in (0x0002,0x0003,0x0080,0x0081,0x3f80,0x3f81,0x7f7e):
        # exact binary midpoint: ties to even, including BF16 subnormal range.
        mid=(from_bf16(i)+from_bf16(i+1))/2
        assert bf16_rne(mid)==i+(i&1)
    rng=random.Random(828)
    n=0
    for b in (2,3,4):
        hi=(1<<b)-1
        cases=[[0]*128,[hi]*128,[i&hi for i in range(128)]]
        cases += [[rng.randint(0,hi) for _ in range(128)] for _ in range(2045)]
        for j,w in enumerate(cases):
            z=j%(hi+1)
            assert decode(wcode(w,b),b,z)==[x-z for x in w]
            assert decode(encode([x-z for x in w],b,z,0x3f80),b,z)==[x-z for x in w]
            n+=1
        try:decode(wcode(w,b)[:-1],b,z)
        except ValueError:pass
        else:raise AssertionError("truncated code")
    assert decode(encode([0.]*128,2,2,0),2,2)==[0.]*128
    assert decode(encode([-.5,.5,-1.5,1.5]*32,3,3,0x3f80),3,3)==[0,0,-2,2]*32
    try:encode([1.]*128,2,2,0)
    except ValueError:pass
    else:raise AssertionError("zero scale nonzero")
    return dict(groups=n,abi=expected,gross=expected[0]/(4608*12),ratio=W4/expected[0],
                all_w3=directory([[0,1536,0],[0,1536,0]])[0],all_w4=directory([[0,0,1536],[0,0,1536]])[0])



import heapq
from analyze import distribution, place

def verify_allocations():
    ref=json.loads(Path("control/ledger/L5-expert-trace-and-hotset.json").read_text(encoding="utf-8"))
    assert ref["profile"]["windows"]==WN.tolist()
    assert [int(Y[0].sum()),int(Y[7].sum())]==[723568,2683659]
    for kk,name in ((1,"hot"),(8,"block8")):
        ids,_=place(F[kk-1])
        m=np.zeros_like(F[0],dtype=bool)
        for l,ix in enumerate(ids):
            m[l,ix]=True
        assert ((Y*(~m)).sum(axis=(1,2))/WN/41).round(4).tolist()==ref["profile"]["cold_U"][name]
    device={}; corr={}
    for k in (1,8):
        C=F[k-1]
        m0,n0,ranking=place_mask(k,4756)
        m1,n1,_=place_mask(k,4962)
        heap=[(-int(C[l,row[0]]),0,l) for l,row in enumerate(ranking)]
        heapq.heapify(heap); quota=np.zeros(41,dtype=int)
        for budget in range(1,4963):
            c,j,l=heapq.heappop(heap)
            quota[l]+=1
            if j+1<512:
                heapq.heappush(heap,(-int(C[l,ranking[l,j+1]]),j+1,l))
            if budget==4756: assert np.array_equal(quota,n0)
        assert np.array_equal(quota,n1) and np.all(n1>=n0) and np.all(n0>=13)
        r=np.argsort(ranking,axis=1)
        dev0=(r<13)|(m1&(~m0))
        dev1=m0&(r>=13)
        assert (int(dev0.sum()),int(dev1.sum()))==(739,4223)
        assert np.array_equal(dev0|dev1,m1) and not np.any(dev0&dev1)
        checks=[int(Y[k-1,z].sum()) for z in (dev0,dev1,~m1)]
        assert checks=={1:[128273,285218,310077],8:[302376,1005722,1375561]}[k]
        device[k]=checks
        d=distribution(C)
        corr[k]=[float(np.corrcoef(n1,d[:,i])[0,1]) for i in (0,1)]
    rng=random.Random(20261226)
    for _ in range(500):
        groups=[sorted([rng.randrange(25) for i in range(rng.randrange(1,6))],reverse=True)
                for l in range(rng.randrange(1,6))]
        flat=sorted(sum(groups,[]),reverse=True)
        K=rng.randrange(len(flat)+1)
        G=[0]+[-10**6]*K
        for v in groups:
            p=[0]
            for f in v:p.append(p[-1]+f)
            G=[max(p[j]+G[i-j] for j in range(min(i,len(v))+1)) for i in range(K+1)]
        assert G[K]==sum(flat[:K])
    out={}
    m,_,_=place_mask(1,4962)
    labels=sorted({p for p,_ in te})
    for lab in labels:
        D,_,_=windows([(p,x) for p,x in te if p==lab])
        out[lab]=float(100*(D[0]*m).sum()/D[0].sum())
    return dict(device_hits=device,corr=corr,k1_domains=out,small_DP=500)

audit_out["identity_asserts"]=True
assert audit_out["sha"]=="41ffdf163f16582231b7c429f0407a245cc4141345bc25e8cf017332449d4a50"
assert audit_out["duplicates"]==[72,41,0] and audit_out["suffix_all"]=={"keys":104,"match":16,"bypass":0}
det=verify_allocations()
ret=report_extra()
abi=pack_check()
assert abi["groups"]==6144 and abi["abi"][0]==2379008
tab,mu,fit_support=fit_cal("")
render=[[tab[b,k,a] for b in range(5)] for k,a in ((1,0),(0,0),(1,1),(0,1))]
def draft_sensitivity():
    groups={"six":S["groups"]["final"]+S["groups"]["extra"],"all94":list(RUN)}
    choices=("wave7","score_prior","seed_higher")
    out={}
    for tag,R in (("claim",CLAIM),("trace5658",SR),("actual4962k8",Q8)):
        out[tag]={}
        for d in d6:
            rr={m:{r:causal(r,m,R,draft=d) for r in RUN} for m in choices}
            out[tag][str(d)]={}
            for g,a in groups.items():
                total=sum(RUN[r]["serial"]["decoded"] for r in a)
                out[tag][str(d)][g] = [1000*total/sum(fixed(r,d,R,guard=True) for r in a)]+[
                    1000*total/sum(rr[m][r]["ms"] for r in a) for m in choices]
    return out

print(json.dumps(dict(audit=audit_out,calibration=[mu,render,fit_support,brier()],
                      draft_sensitivity=draft_sensitivity(),
                      raw_reprice=initial(),replay=ret,allocator_checks=det,pack=abi,
                      flat130=B130.tolist()),separators=(",",":")))
```

</details>
