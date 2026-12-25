# R2 Wave 11｜热专家预验级联与 42 层关键路径

**2026-12-26 CST · Hy4.1-flash-INT4 · RX 9070 XT + Radeon VII + Ryzen 3900X。** 基线是本地 main `f00bdea` 的 [R2 Wave 10](R2-wave10-lc-beam-and-50tps.md)。全程 **零 GPU、零 SSH、零新 checkpoint 推理**。实测指已有台账；CPU 夹具、L5 路由重放、理想带宽价格和事件模拟均单列。吞吐均为 **decode 总提交 token / 总墙钟**，预填充首 token、TTFT、验证 positions/s 各自另记。GB/GB/s 十进制，GiB/MiB 二进制。

**结论。** 可以做“**零冷 MoE 权重读**”的近似 draft，并用原 target 维持精确输出；不能做“在现有双卡 engine 中零 DDR4 事务”的承诺。按相同完整 backbone 和一次新鲜权重流，A0 单 token 热稿的名义峰值读价已约 **15.05/15.28 ms（coding/chat）**，不支持 10 ms 墙钟。即使完美知道在哪一槽剪断、且不另付任何 proxy 算术/通信，按峰值读价，原 W4 normal 在假设 AL8=6 时两域也只到 **30.19/31.50 tok/s**；先把残差降至 1/4、再把冷专家混合压缩的同场景才到 **45.18/47.32**，**不是原 W4 target parity，也不是实测**。工程上先做低价风险信号与原 target 的事件/数据搬运优化；**不要先造完整 42 层热 proxy 来赌 50**。V8 的 `4+4` 若各自读冷 panel，coding 多付 **14.13 ms**（10c mix 条件），已超过四分之一残差预算 **13.19 ms**。四分之一要靠**实际合并/消灭字节与算子**，不是只把 stream 多开几个。

## 1. “热专家”是提案模型，不是对原 target 的快速验真

**版本切面。** 价格继续冻结 Wave 10/L7，不能用后续代码状态重写历史计时。本轮开始时只含 L12 合并；中途 main 合入 **`e76ee8f` L13**（核对时 HEAD `7a3ad37`）。L13 接通 exact-m W4、共享 history、线性 DSA 和 SWA guard ring、chunked prefill 及可选 DSA-only Q8；>4 Ki 默认 BF16/chunk128，SWA 留 640 而不是 L3 规划的 520。109 kernels/arch 及 rollback/测试是**离线**结果，[L13 ledger](../../control/ledger/L13-grand-unification-v1.json) 明列**无** native GPU throughput/parity/peak 或 Q8 质量。它没有把现行 decode 变成 B25 或热预验，也没有启用解码 HYCB。当前活动 [loader](../../engine/core/tier_loader.cpp#L188) 是 L13 的 reader 内同步 HIP copy；[`Budget::host_limit`](../../engine/core/tier_loader.hpp#L104) 默认为 `SIZE_MAX`，live/guard 还在，但不能把 L12 留存报告、测试或文件当成活动的 57 GiB 硬帽/异步 ring。L13 自己在 4,962 槽 + 4 GiB margin 的例子要求 **63,015,174,144 B** MemAvailable，**57 GiB 被拒**。装载审计、恢复显式 host cap 和实际峰值门是前置；本文的 4 Ki 线性/compact caps **仅作 Wave 10 价格对照，不能直接覆盖当前 L13 的内存合同**。

### 1.1 源码决定的运算和两种近似

[`oracle/text.py`](../../oracle/text.py#L149) 每层先算 `p_e=sigmoid(gate_e(x))`；用 `p_e+b_e` 选 exact top‑16 集合 `J`，**只用未加 bias 的 `p_e`** 混合。令 `z=Σ_{e∈J}p_e`，`H=J∩resident_GPU`，`s=Σ_{e∈H}p_e`，`f_e` 是 routed latent 专家。对 proxy 当前自己的 x：

| 策略 | routed latent（忽略原来的 `1e−20` 安全项） |
|---|---|
| 原 target | `3.998 · Σ_{e∈J} p_e f_e(x) / z` |
| 热集保分母 | `3.998 · Σ_{e∈H} p_e f_e(x) / z` |
| 热集重归一 | `3.998 · Σ_{e∈H} p_e f_e(x) / s`，只在 `s>0` |

三者都经过原 routed-up，并**另外**加未经该概率归一化的 shared expert，最后 combine RMSNorm。Shared 不是 router 中可一起 renorm 的候选。先按原规则挑 top‑16 再取交集；“改成从全部热 ID 再选 16”是**另一种**提案模型，不在本表。若无热专家、有非有限值或 `s/z` 太低，第一版将该 probe 标为低信任并退出/回原 exact 路径；**不能**为了让 proxy 声称零冷读却在内部边跑边拉冷 panel。shared-only 可单列作近似策略，未被推荐作高置信过滤信号。

设 `a=s/z`，热、冷的条件均值为 `μ_H/μ_C`。重归一相对原 routed latent 的差是 `3.998·(1−a)·(μ_H−μ_C)`；保分母的差是 `−3.998·(1−a)·μ_C`。因此 **命中 ID 数≠保留的混合权重≠向量误差≠最终 token 命中**。重归一还把热支路增益拉到约 `1/a`，可能修复丢 mass，也可能放大错误。一旦一层输出变了，后面 router、IndexPool/DSA、iHC gate、residual 和 logits 都可能变。即使某条轨迹最后 top‑1 一样，也不能把草稿 KV/hidden 当成原 target 的一部分。

### 1.2 实际 L0 夹具验证到哪一步

本地只有 [`oracle/golden.json`](../../oracle/golden.json) 的校验信息与 [L5 路由 NPZ](../../tracks/hotset/routes.npz) 的 expert ID，未找到 checkpoint 分片或 42 层 golden arrays。L0 [`run.py`](../../oracle/run.py#L82) 需读 checkpoint、导入 PyTorch，默认 2 层输出是 `probe_logits`，不是 42 层完整 logits。没有访问外部模型路径，也没有把 hash 清单当作可重放 logits。

**实际跑了 CPU 代码夹具**：用 NumPy 适配器执行 **未改的** `oracle/text.py` 的 `moe/dense` 和 `oracle/weights.py` 的 norm 函数体；输入、专家输出及两维读出为确定性 toy。然后在其 trace 上复算热掩码。两行都保留 8/16 个 ID，保留质量分别是 **87.5% / 12.5%**。All-hot 的 logits 与 reference 逐字节相同；空交集拒绝归一化。第二行 logits：

| 策略 | 本地 toy 二类 logits | Top‑1 |
|---|---:|---:|
| 原 L0 MoE | .227241, 1.495837 | 1 |
| 热集保分母 | .931070, 1.164460 | 1 |
| 热集重归一 | 1.389213, .364738 | 0 |

这直接驳倒“命中一半就有可外推的 top‑1 准确率”，**不**测真实 proposal filter 的真通过率/误杀率。带完整权重/基线数组时，先用 L0 的固定 token IDs 做同输入 all-hot/原始 trace 对拍，再在**单独**的热策略重放输出与原 target 比对；至少记录逐层 `route_ids/weights/merged`、最终 ordered top‑5/finite、首拒/存活。不能比较改变了 input、dtype 或 capture epoch 的两条路径后把差异算成 hot-only 影响。

### 1.3 零的是冷权重路，不是 host 总流量

- **A0**：GPU0 主干 + 部分热专家，GPU1 其余热专家。如果沿用 [`Routing::apply`](../../engine/target/routing.cpp)，主卡仍需把 router/latent 包读到 pinned host，向 VII 发激活、收结果并返回 GPU0；无直接 P2P，**不存在“两个本地显存带宽无缝相加”**。可以不创建/触碰任何 CPU 冷 MoE jobs、也不从 DDR4 拉冷 panel；不等于没有 pinned 读写、PCIe、队列与 CPU 命令。若改成 GPU resident route、只用 G0 hot，流量合同和热子集一并变，另算质量/成本。
- **B25**：本层专家和主干同 owner，能避免 A0 的多层远端 expert 包；如保留唯一尾 E，仍有 **VII→host→G0 的 embed** 与 **G0→host→VII 的第 25 层边界**。五个 tap 和末端在 VII。当前的 [`Weights::get`](../../engine/target/runtime.hpp#L90) / [DFly `TargetPrefix`](../../engine/runtime/dfly.hip#L314) 不是这个双 owner ABI。
- **Engram**：固定投影在 VRAM ≠ 四张 **126,721,231,872 B** 的 BF16 表在 VRAM。[L1](../../control/ledger/L1-memory-tier-loader.json) 和 [`Memory::add`](../../engine/target/memory.cpp#L155) 显示 SSD direct AIO 到 host、CPU feature(QDQ/norm)，再 H2D。每 token 4 sites×16×192=**12,288 B** 有用 BF16 行，现实现 feature H2D **24,576 B**；对齐 I/O、重复、cache miss、DMA 共用 DDR 控制器均另算。full 和 proxy 可按 token/ngram/epoch 共享预取的**词法特征**，不能共享依赖新 hidden 的注入结果。全设备内 proxy 只能额外采用设备词法行 cache + miss 退避、或在 proxy 中省掉 Engram；两者均是单独的近似与覆盖率问题，不能算成现有零-SSD 实测。Pinned 中转并不意味着每个 byte 都必然到 DRAM 芯片；应量 IMC、PCIe 和 AIO 分账。

**事务合同。** 只读原 target 已提交的 prefix KV，可给 hot probe 私有 COW delta/selection、独立 scratch 和非提交 cache epoch；或者维护独立热模型 KV（占用更高，AL 另校准）。一次 V8 的 FP32 tentative MLA rows 本身 **774,144 B**，再加 index keys **49,152 B**、partial groups/selection/head/logit/workspace；不是第二份完整 KV，也不是零 scratch。现有 append 原地写回的 ABI 不能直接共用同一个对象分支。Proxy 拒绝/取消就退还私有事件和槽，原 target 只接收 **IDs 和 width**，不接收 proxy 的 KV、logits、router、hidden、随机数进度。

## 2. 热预验的显存账：10 ms 不适合做完整前向的输入常数

[Wave 10 头部/显存账](R2-wave10-lc-beam-and-50tps.md) 的 text+draft fixed **11,126,001,252 B**，去私有 DFly **1,277,709,840 B** 与无需全表读的 embedding **742,391,808 B**，每次全 target 主要固定逻辑权重流的记账量为 **9,105,899,604 B**。Embedding 局部 gather、少量随 context 有条件读取的权重、KV/激活、HBM cache/带宽放大、host 事务都不是这个数的实测部分。当前完整热 proxy **保留 full head**，否则“只取 DFly 候选的 logit”的 classifier 价格不同，不能当作热模型 argmax。

- A0 的固定权重流全在 G0，独立于 GPU1 的并发：只算其本身、每次各读一遍及 640 GB/s，已是 **14.228 ms**。只取单个 head logit 即使省下几乎一整次 742 MB 读，固定项也仍约 **13.07 ms**；它亦失去评判完整 argmax 的语义。
- B25 的固定账按 owner 为 **5,124,006,312 / 3,981,893,292 B**，单行或不切 query tile 的整块按层串行，标称 640/1024 GB/s 的两段固定项 **8.006 + 3.889 = 11.895 ms**。未来多 tile 的 B25 可在不同 owner 重叠不同 tile，须另证因果、读放大和新增往返，不能用两卡带宽和估同一行的两层先后。
- 本地量出的是 L5 真路由（40 训练 / 20 留出，coding、chat 各 4 个留出请求），**非 proxy 改变后的实际轨迹**。A0 按 Wave 10 的 4 Ki 线性 FP32 保守 cap **1011/4016** 规划 CC1 均衡表；G0 取其中训练分更高的一段，G1 取剩余、无重复。B25 是另一条拟议 compact BF16 cap **2773/2351**，按层 owner 重训同一目标。每窗每层只数一次 hot panel，原专家 **3,649,536 B** 逐字节不变。以下是拿**原路由当影子**的容量/流量敏感性，热路径自己的 union 可能变大或变小。

| 拓扑 | V | code hot GB G0 / VII | chat hot GB G0 / VII | 只按峰值流，ms code / chat | 按峰值 70% 的读项，ms code / chat |
|---|---:|---:|---:|---:|---:|
| A0 | 1 | .527 / .898 | .674 / .795 | **15.052 / 15.282** | 21.502 / 21.831 |
| A0 | 3 | .974 / 1.968 | 1.164 / 1.741 | 15.750 / 16.047 | 22.501 / 22.924 |
| A0 | 8 | 1.514 / 3.720 | 1.759 / 3.388 | **16.594 / 16.977** | 23.706 / 24.253 |
| B25 | 1 | .778 / .654 | .889 / .597 | **13.750 / 13.866** | 19.643 / 19.808 |
| B25 | 3 | 1.624 / 1.336 | 1.749 / 1.191 | 15.736 / 15.790 | 22.480 / 22.557 |
| B25 | 8 | 2.905 / 2.363 | 3.114 / 2.100 | **18.742 / 18.812** | 26.774 / 26.875 |

A0 的峰值项甚至允许所有 VII 流与 G0 并行：`max((F0+hot0)/640, hot1/1024)`。B25 表按 owner 串行相加。两者都**不**计 KV、RoPE、IndexPool、Engram/PCIe、打包、调用/dequant 和算术排队；70% 是敏感性，不是延时上界。DSA 超过 2048 现实现逐行 selection/MLA，可能重读 KV_B；whole-width 一次流的估算此时越发乐观。**不能给出新实测 wall**。用历史 L7 的 `wall−CPU` 当实测 hot wall 也不行：原来已经躲在 CPU 后面的 shared/local/remote 服务，在 no-cold proxy 下会重新暴露。

纯 VRAM **自回归 draft** 要依次采样自己的每个 proposal，不能像 L6 用一次 7-slot backbone 付一个约 4 ms。V8 需先付 **7×15.052/15.282 ≈105.36/106.97 ms** 的 A0 热读项，再付原 target verify；即使全收，这种自稿也不是免费替代。按后文同价严格 normal，光这个峰值读项 + exact verifier，V8 上界约 **24.36/25.09 tok/s**，且尚无实测 AL。DFly 提案已知时，hot **teacher-forced** forward 可以整块跑一次，这是后文最有利的级联模型，不是一次热前向就能生成七个自己的 token。

## 3. DFly → 热预验 → 原 target：精确保真成立，速度有价格

### 3.1 可以跳过哪些行，不能跳过哪个 step

设 DFly 提议 `d₁…d_{V−1}`，anchor 已 emitted 但未入 KV。热 proxy 对原提议 **teacher-force**，给出对 proposal 的热模型 top‑1 一致性、margin 等。只保留从第一个开始的 **连续** k 项；不允许越过 proxy 拒绝位置拼接后缀。第 k 项真不真由原 target 决定，不能用热 proxy 的“通过”直接提交。示例合同：

```text
epoch = exact_target.sealed_prefix()
draft = DFly(epoch, pending_anchor)                   # 一次 7-slot，B/Waves 另计
proposal = clip_valid_and_capacity(draft, max_V-1)
k = cheap_filter_or_hot_proxy(epoch, anchor, proposal)# 只缩 draft；do not commit
ids = [anchor] + proposal[:k]
run full exact target(ids)                           # 每行都全 attention、全 routed expert
commit exact longest match + correction/bonus
discard tentative exact suffix & all proxy state; advance accepted epoch
```

原 target 一定跑**至少 anchor 那一行**。全宽 `V` 时令 `L` 为真 LCP（匹配的 proposal 数）；原一轮 `C=1+L`，缩后 **`C'=1+min(L,k)`**，EOS/输出剩余另裁。完美知道 `L` 时，用 **`V_surv=1+L`** 行就能保住原轮所有提交：第一个错 proposal 是**下一输入**，其纠正 logits 来自它之前的最后正确行，无需把错输入送进去。若 `k<L`，这不是把正确输出弄丢——最后一个经过 exact 的行仍会发原 target 的下一 token——但会少提交 `L−k` 个，改变后续 anchors 和额外 DFly 轮数。若 `k>L`，虽仍输出正确，已多送的冷 union 照付。

**保真证明**（当前 greedy 和未来采样分开）：归纳每个可见前缀，发出的下一 token 均来自同配置原 target 在该前缀的 argmax；proposal 只决定可以复用多少**已验证**的下一行。截断不改变这条归纳。采样若实现，`target-first` 用独立于 draft/proxy 的原 RNG 流，在访问的前缀只按原 sampler 抽一次；相等才继续，否则发 correction 停。不得以筛过的 q 替代原 proposal q 做 p/q 接受。前提是不同 V、顺序/切块、owner、early stop 的 exact kernel 在该配置下仍给同一有序 logits/argmax，且只发布已提交 epoch；L0 toy/证明不能宣称新 GPU 实现已过 **100%** parity。用 **冷 W2/W3** 或 **DSA Q8** 的 target 则只是对**那个近似 target**精确验证，不能借本归纳称原 W4/FP32 分布不变。

### 3.2 上线只看“省了多少墙钟、牺牲多少提交”

令 `T_v` 为全精度指定 verifier 在 v 行的价格（不含 draft），`d` 为已收费 DFly，`h` 为热预验及其新增调度、readback；比较同 anchors、同 offer V。条件量为：

```text
C0 = E[1+L]
loss = E[(L-k)_+]
saved = T_V − E[T_(1+k)]
base  = C0 / (d+T_V)                         # tok/ms
cascade wins iff h < saved − loss/base
```

若缩宽后的核时间与 anchors 相关，就把 `T_V−T_(1+k)` 当作逐 anchor 的**联合**随机变量；不是按 AL 的某个比例直接乘 DDR。一张 profile 中的实际 DDR 节约也只是 `U_V−U_(1+k)` 乘每 panel 字节，重合专家早已在前缀里，不能按“丢掉的行×K1 冷字节”算。工程上应对比**最佳无热预验宽度**，不只对比被强迫跑满 V8 的旧策略。

- 把 `q_i` 视为 target 前缀仍匹配时的条件命中；在 joint live 下设 `α_i=P(hot继续|真命中)`，`β_i=P(hot继续|真不命中)`，已经真失配时 proxy 的继续概率为 `γ_i`。递推 `G_i=G_{i−1} q_i α_i`，`B_i=B_{i−1} γ_i+G_{i−1}(1−q_i)β_i`，`G₀=1,B₀=0`。于是 `P(V_surv≥1+i)=G_i+B_i`，`E[C']=1+ΣG_i`。不能用一个总体“过率”替代误杀、误放与错误后缀相依。截断未观察的槽是删失；用固定串行 anchors 做完整 exact replay 或随机探索有限宽度取数据。
- **完美保提交**：取 `k=L`，这是研究用的 genie，非 hot draft 的已知准确率。更宽松的 **理想截断上限** 允 genie 看见 L 后自由取 `w≤1+L`，甚至放弃正确提案以换墙钟。要达到 r tok/s，给它的**最高 pre-verify ms**可精确枚举：
  `h_max(V,r)=E[max_{1≤w≤1+L}(1000w/r−T_w)]−d`。对 V=2..8 取最大；负值表示即使免费也不够。该上限只在固定提议、这一组 verifier 成本和 L 的分布内成立；不是对所有新 proposal 或真实路由相关性的物理上限。CPU 附录用分式迭代也校验最大吞吐。
- 数表沿用 Wave 10 的 **A0 线性 FP32、CC1、10c 40 GB/s、V1 不先付草稿**（但有 pre-verify 的所有轮即使缩成 V1 都付 `d+h`）。`d=4.72571 ms` 是 L6 h2048 独立 fixture；3.93070 的快档只多给预算 **0.79501 ms**，不是新端到端。`AL8` 用几何条件 q 反推、**不是修后实测**。`T_v` 用原 W4 或有损 HYCB 的冷读/活行及残差 `ρS_v`；普通 `ρ=1`、拉伸 `ρ=.25`。窗口均价与前缀接受按独立场景处理；L5 没有真实分支/accept 标签。新合入 [L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json) 的 **1.534× 是示例字节比**；Windows synthetic 在 U115/U128 反而变慢，主线 target 仍是 stock W4，不能把 mix 的 5 µs/冷 panel 和 Zen 2 健康/带宽说成已验。

### 3.3 CPU 重放得出的 40/50 闸门

表中 “peak” 只付 `2 A0 名义 HBM 流价，**不计任何额外 proxy 延迟**；“强但不完美”用 `(α,β,γ)=(.99,.10,.50)` 做反例。每格 coding/chat tok/s；无 precheck 枚举 V=1..8，有 precheck 枚举 offer 2..8。这些行的 genie 最优都选 offer **8**。这不是在真序列上强行观测到 AL。

| Verifier / 残差 / AL8 | 原 DFly 最优 | 完美过滤、假设 h=10 ms | 完美过滤、peak | 强但不完美、peak |
|---|---:|---:|---:|---:|
| **严格 W4** / 1 / 3.8 | 20.57 / 21.48 | 26.91 / 28.04 | 25.71 / 26.66 | 24.86 / 25.79 |
| **严格 W4** / 1 / 6.0 | 26.44 / 27.82 | 31.23 / 32.69 | 30.19 / 31.50 | 29.62 / 30.90 |
| 严格 W4 / .25 / 6.0 | 32.47 / 34.56 | 38.08 / 40.28 | 36.55 / 38.48 | 35.89 / 37.78 |
| 有损 mix / 1 / 3.8 | 24.44 / 25.38 | 31.67 / 32.82 | 30.02 / 30.95 | 29.05 / 29.97 |
| 有损 mix / 1 / 6.0 | 32.08 / 33.58 | 37.32 / 38.87 | 35.85 / 37.19 | 35.16 / 36.46 |
| **有损 mix / .25 / 3.8** | 35.13 / 36.38 | 41.79 / 43.82 | **38.96 / 40.56** | 37.66 / 39.21 |
| **有损 mix / .25 / 6.0** | 41.27 / 43.77 | 47.54 / 50.08 | **45.18 / 47.32** | 44.35 / 46.45 |
| **有损 mix / .25 / 7.5** | **50.75 / 53.77** | 50.02 / 52.78 | **47.92 / 50.31** | 47.41 / 49.77 |

三个直接能用的价格：

1. **AL8=3.8，已有 .25 residual 和 mix**，两域都过 40，完美截断都只给 coding **14.066 ms**（chat 18.278），小于 A0 offer8 的 **16.594 ms** 峰值流价。只把 DFly 换快档也只放宽到 **14.861 ms**。若真有 10 ms 的另一款廉价分类器，完美 proxy 的反事实确实过 40，但不是完整热 forward 的证据。
2. **AL8=6、.25 + mix**，到 50 可付 **3.789 / 10.189 ms**（两域门），到 60 两域都为负；10 ms 也只够 chat。按 70% HBM 读价连同完美截断，coding 只约 **42.88**，不能把峰值表当预期。
3. **AL8=7.5、.25 + mix** 时，不加级联已经过 50。与最佳原宽度比，完美保提交的额外预算仅 **7.866 / 7.395 ms**；10 ms 已净慢。即使目标只要 50，coding 最多付 **10.075 ms**，峰值流价也超。获准的 cheap gate 应在达到该 profile 后**自动关闭**，不是强制三级。没有任何新增层既能知道真 LCP、又不先付原 target 的工作；genie 只是评价候选门的上限。

**冷读不确定性。** 固定 V8 anchors 的 210/231 个 code/chat 窗，枚举其真实前缀每多一行的冷 panel 增量。在完美剪断下，假设接受和增量独立时，AL8=3.8 / 6 / 7.5 的 coding 理想省 **2.605 / 1.225 / .305 GB W4/轮**。让「此槽以后的尾巴被裁」与其冷增量任意相关，逐槽取相应分位上下包络（各槽可能不能同时取极，因此是**松界**）：**[2.305,2.908] / [.950,1.508] / [.193,.423] GB**。chat 对应独立 **2.439/1.150/.286**、松界 **[1.962,2.897]/[.727,1.578]/[.136,.473]**。数据无 proxy logits，也不含 DFly proposal 分支真实冷路由；这说明既不能承诺节约逐行线性，也不能把 **40/50 的条件反例**升级为对所有未来热集、接受形状或联合分布的不可能性。

**更便宜的下一步。** 先用已付费的 LC margin/`w_conf`、短 Suffix 一致、近邻冷并集价格做**不读额外 42 层权重**的 width gate；按 `E[C]−λE[T]` 对付费 V1 也记墙钟。若 cheap gate 尚有较大 truth-positive 误杀，再用 W11 的 `h_max` 指定 < 数 ms 的预算做很小的专用分类器或前段特征 pilot（不假装它能严格认错）。不试图用 hot-only 代理修改真实 router、挪丢冷专家，或把近似 KV 并到 exact 状态。

## 4. 可实现的重叠调度：先画单请求真实依赖

### 4.1 现在就有的重叠，不可再记收益

[`target.cpp`](../../engine/target/target.cpp#L194) 和 [`routing.cpp`](../../engine/target/routing.cpp#L130) 的 **已实现** normal 单层流程：

1. GPU0 Engram 注入 → iHC-pre/norm → MLA + index/selection → iHC-post → FFN iHC-pre/norm → router logits 与 routed-down latent。一次 pinned D2H **`V×(512+1536)×4 = 8192V B/层`**，host 等就绪后选 top‑16，建 G0/VII/CPU 三份计划。该等待也回收上一份 local/peer packet。
2. 发 G0 hot、shared，再给 VII 发 `[x|gains|jobs]` 与回传，之后 CPU 跑冷 panel；**shared 和两卡 expert 服务已有跨 CPU 重叠**。VII 返回就绪后 host 合成 `peer+=CPU`、H2D，再与 G0 partial 相加，做 routed-up/shared norm 和 iHC-post。`profile` 有额外 fences；`Run::wait`、`nested_moe_us` 都不是独占的芯片纯服务时间。
3. 四个 Engram AIO worker **已经在 embedding 之前**收到整个已知块的词法请求（[target forward](../../engine/target/target.cpp#L250)、[Engram tickets](../../engine/runtime/engram.cpp#L125)）。现在每站仍要等 raw rows、用 CPU 做 feature、H2D，再和当层的 streams 结合；不能把四项都算成新可隐藏时间。

[L7 `mspeed` normal](../../control/ledger/L7-spec-e2e-and-sync-kill.json#L739) 无 DFly，flat138 的 K1/K8 **59.7915 / 197.1777 ms**，扣同趟 CPU wall **30.3790 / 144.4269**，暴露残差 **29.4125 / 52.7509 ms**。这是 **wall minus nested CPU**，不是把所有“非冷 MoE stage duration”相加，也不是换布局后的固定常量。Normal 中约 **81.9 / 83.0 次**依赖等待每 K1/K8 块（含尾部）。另一趟 **unranked fenced** 的 PCIe/sync **3.535918 / 4.249557 ms**，已经有 sync-kill；既不能再抵扣一遍 3.54，更不能再加两卡 nested GPU event 当 wall。以**同布局、同宽、同精度、同压力**的 normal wall 打消融。

独立字节对拍：按本路径，每 append K 行的固定 host copy 量为 `41(8192+6144)K + 4·6144K + 483328K = 1,095,680K B`，分别是 router+latent / 合成分片、Engram feature 和全 logits。额外每 local 活跃层 `64K+40U₀`、每 VII 活跃层 `12,352K+40U₁`，U 为实际 unique jobs。历史 normal `42+#VII active` 等待公式用 1,966/24 calls 解出 VII 活跃 **958/984**，结合 job 总数与局部活跃 **965/984** 的字节重建得 **38,500,856 B**，与 L7 对上。旧 fenced sync-kill 的字节量仅少约 **0.67%**，不是带宽变快 5.35×。

### 4.2 最小事件图及工程落点

以**尝试行**组成连续 query tile j；`s[l,j]` 是该 tile 完成第 l 层的四路 iHC streams，`prefixKV[l,j]` 是该层所有更早 tile 对它可见的 KV/DSA 选择与封组状态。以下是**依赖合同**，不是假定各节点都已有独立 stream。

```text
[sealed prefix, anchor, known proposal IDs] -> lexical AIO ticket per site/tile
P(l,j): s[l-1,j] + prefixKV[l,j] + needed lexical ticket
    -> exact Engram injection -> HC/Attention/index -> HC/router/down
    -> event R0[l,j]: ready descriptor + latent + visible KV for later tiles
R0[l,j] forks:
  GPU owner: shared (input after FFN norm), local hot, preserve lane events
  pinned D2H packet -> HOST_PLANS[l,j]
      -> CPU_PANEL[l,j] (ordered jobs; output stripes, all m rows per panel)
      -> VII if A0 away: pinned H2D -> GPU hot -> pinned D2H
J(l,j): local/shared ready + CPU and peer results fully returned to owner
    -> original (peer+CPU)+local combine -> routed-up / shared norm / HC-post
    -> event s[l,j]
FINAL(j): s[41,j] -> collapse + post model.norm -> original head -> device argmax
COMMIT: inspect results in causal order -> attach accepted cache/selection/hidden
    -> next anchor & accepted epoch -> next DFly
```

**可重叠的边**：

- **G0**：让 router+latent 从 compute event 发到独立 copy stream；保留 host `choose` 的稳定平分/归约；packet copy 在途时即可排共享 MLP（只依赖 FFN input，不依赖专家选择）。等 dispatch 再排 local expert。相比现状，新增候选收益是 **shared 与 packet/dispatch 的重叠那一段**，不是整个 shared 阶段。从 source event 到 destination 建立 release/acquire；无 P2P 的 VII bounce 用 pinned 双槽及 host completion 交接，不拿跨设备同步当免费。
- **CPU 9/10c 与 VII**：host plan 发布时 CPU 与 VII 分别拿只读 packet，CPU 不 spin 等 remote；CPU partial 写独立 pinned result。先用 **9c 0..8、3+3+3** 正确性基线，10c 只在健康实验后加历史 10 为 **3+3+3+1**；避开 9、11、21、23，核对实际 SMT/L3/cpuset。[L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json) 有 affinity guard 和 synthetic checks，非 oak 健康证书。可切输出条带，不能把 m 或 input-K 跨 CCX 拆开重读同权重；GU→mid/QDQ→down→合并顺序不变。调度/IO helper 不暗算成第 11 个 AVX2 worker。
- **跨行前推**：CPU 算 `(l,j)` 时，G0 可准备**同一层较晚 tile** 的 pre-route，或在较早 tile 的 J 已完成后准备其下一层；必须已有该 tile 的前一层 streams 和同层较早 KV/封组。线程不得提前封组让前 tile 误读。首版最多两份 staging credit；每个 `(epoch,l,j)` 私有 norm/HC/plan/packet/output 缓冲，提交或取消后等待最后消费者、copy 也 retire 才返还，不用原单份 arena 赌生命周期。多线程仍先 `peer+CPU` 再与 local 合并，完成先后不参与归约。
- **Engram**：anchor 已知时提早发它的词法 chunk；其余 IDs 不知道时不能提前猜读还报免费。以正确 ngram/epoch 复用热代理和 exact 的词法行/特征；多发一定计入 DDR/AIO。GPU 的注入矩阵依赖正确 streams，不等于 raw rows 一就绪就可随便加。
- **head/DFly**：普通 greedy 做末端 on-device argmax、最小 ID tie 与非有限检查；全 logits trace/审计保留旁路。对拍后，每 V8 可把 **3,866,624 B** FP32 logits D2H 换成 8 个 ID 和小型状态。按 L1 的 6.5624 GB/s，只省约 **.589 ms 的纯带宽项**，实际还会改变 wait/host scan，也要计新 argmax。**head 权重流不消失**。早 tile 完成最后一层，可把它的 head 与晚 tile 的冷任务重叠；但本轮最后被接受的 hidden 与下一 anchor 必须先由 exact 决定。缩短提交后的 host handoff 不是把 **4–5 ms DFly** 藏在生产其输入的 CPU 后面。串行 V1 无跨行流水。
- **B25**：l<25/G0、l≥25/VII，CPU 冷回传跟 owner。边界保留整个四路 streams（FP32 V8 **393,216 B**）及位置信息，不复制历史 KV；单尾 E 的 BF16 输入另走 host（V8 **49,152 B**）。G0 可准备晚 tile、VII 跑早 tile，但同一 tile 的 l=25 要等 l=24。尾卡 DFly、layer-split KV、scratch 和实际小包时钟均未验证；L6 VII h2048 **9.86832 ms** 不按 G0 **4.72571** 定价。G0 Gen4×4、VII Gen3×16/无 P2P；PCIe、DDR 和 Engram 会争资源，别用大包单流的和给小包混载保底。

**绝不能重叠** `P(l+1,j)` 与本行未归并的 `CPU(l,j)`：缺的是输入，不是知道 token ID 就够。准备权重、持久化 graph 与算子执行完成是不同事件。多请求流水可提高 aggregate throughput，但不是本题的单请求延时；若提前为猜中的下一轮跑 DFly，错分支、额外 scratch 和失败回收须单独付费。

## 5. 把残差压到 1/4：必要条件、反例和可测路线

### 5.1 单行反例与实际可付价

沿用短窗基线，目标余量是 **K1 7.353 / V3 9.020 / V5 10.687 / V6 11.521 / V8 13.188 ms**。在**现行按层整块、每次新鲜权重流、未预留跨层 weight prefetch/cache**的 A0 价格下，不能光靠排队达到 K1 的目标。用 [模型维度和 dtype](../model_spec.md#mla-and-selection) 从主要 attention 矩阵逐层计字节（BF16 `2ab`，FP8 `ab+2·(a/128)·(b/128)`，层 0 的 Q_b/gate/O 为 BF16；42 层为 12 DSA/30 SWA）：

```text
per layer: Q_a[1024,3072], Q_b[256H,1024], KV_a[576,3072],
           KV_b[448H,512], linear_gate[256H,3072], O[3072,256H]
sum = 5,756,929,024 B -> 8.995 ms @640 GB/s
+ BF16 full head 742,391,808 B
+ layer 0 dense 254,803,968 B
+ 41 × (router + latent down + latent up) 902,823,936 B
= 7,656,948,736 B -> 11.964 ms @640 GB/s
```

这里未计 iHC、norm/activation、IndexPool、Engram、PCIe、同步、共享专家；先行 attention 与本层 CPU 的**因果运算**不可重叠。只算 attention 就比 **K1 7.353 ms** 更长；B25 按该项的 **3,460,995,072/2,295,933,952 B** 串行也要 **7.650 ms**。V8 若仍全块逐层运行，**11.964** 相比 **13.188** 只给其它暴露阶段约 **1.224 ms**；仅这些主要矩阵就需约 **580.6 GB/s** 的鲜读流速。它们是**指定调度和鲜读假设下的字节下界**，不是对任意 caching、融合、精度改变或跨行 pipeline 的绝对物理下界。另一个历史负对照：冻结 L7 HOT K1 的 CPU 工作（**30.379 ms**），残差归零也仅 **32.92 tok/s**，保留四分之一残差只有 **26.50**。只削 GPU 尾巴不足以把旧工作负荷送到 40。

对上一波线性 FP32 + mix 的价格，要用整轮而不是死追 `ρ=.25`：AL8=6、code V5，40 目标容许 **S≤13.932 ms**；AL8=7.5、code V8 的 50 目标容许 **15.396 ms**，均已在轮预算中扣 draft 和 CPU。相同 7.5、40 GB/s 下的 60，**就算 S 归零也还差 9.604 ms/轮**；至少还要减少真实读/CPU 服务或提高该宽度 commits。过线条件是 `T_new≤1000 E[C]/rate`，残差系数只是一个方案的工程报价。

### 5.2 切块是否毁掉 DDR 摊销：固定 V8 anchors 精确配对

`ΔU=Σ U(tile)−U(V8)≥0`，并逐层复核 **`ΣM(tile)=M(V8)`**（不把旧 padding 当新增工作）。寒冷权重不复用且每 tile 各读一次时，新增 CPU read/解包为 **`ΔU·(1000·bytes/10⁹/β + δ/1000)` ms**。下表是线性 FP32 CC1、同 code/chat 210/231 个 V8 anchor 的真路由，不当独立生成样本。

| V8 切分 | 多读 W4 GB code / chat | 多付 ms 10c mix code / chat | 多付 ms 9c mix code / chat | 多付 ms 10c 原 W4 code / chat |
|---|---:|---:|---:|---:|
| 1×8 | 2.254927 / 2.306349 | 39.837 / 40.746 | 41.771 / 42.724 | 56.373 / 57.659 |
| 2+2+2+2 | 1.544953 / 1.471964 | 27.294 / 26.005 | 28.619 / 27.267 | 38.624 / 36.799 |
| **4+4** | **.799891 / .711770** | **14.131 / 12.575** | **14.818 / 13.185** | **19.997 / 17.794** |
| 1+7 | .429707 / .386961 | 7.591 / 6.836 | 7.960 / 7.168 | 10.743 / 9.674 |
| 7+1 | .421017 / .407990 | 7.438 / 7.208 | 7.799 / 7.558 | 10.525 / 10.200 |

要保住 Wave 10 的 **`CPU_full + S/4`**，**不是**只要求新定义的非 CPU 残差小于 1/4，而是 **`ΔCPU_reread + R_exposed_new ≤ S/4`**。所以 `4+4` 在 coding 上即使 100% GPU/I/O 藏掉，仍不可能按此收费达到 13.188；chat 10c 只余 **.613 ms**，9c 只余约 **.003 ms**。枚举 **127** 种非整块划分，10c mix 中只按重复冷读筛，coding **4** 种、chat **7** 种幸存；同一两域划分的最小最坏价是 **7.438 ms（7+1）**。还未收费 GPU 固定矩阵的多次流和 DMA。

首选消融是**整块真实 m + 同层事件**，再尝试保 panel 重用的流水。给每个 (layer,expert) 就绪表，两 tile 的确切 latent 若在 dispatch 前都已就绪，让同一 worker job 合并 m，读/解包一次、分别写输出。晚 tile 未就绪时，必须在**阻塞早 tile**与**承认重复读**之间择一，不能既提前完成又免费复用。固定矩阵同理：只有一个 tiled matmul 多行复用或证实缓存驻留，才可记一次权重流。否则多开 stream/独立 GEMV 只是改变排队。按 `q=full/7+1/4+4` 同步记真实冷字节、DDR counter、暴露服务、wall 和 p95；净负就撤回。

### 5.3 离散事件对照：合法并行不等于可信省时

CPU 附录构造 42 层的 front/local/VII/D2H/CPU/H2D/join/head DAG，资源为 G0、VII、两 copy lanes、一个 9/10 worker pool、一个词法 I/O lane；逐节点验前驱 event 和两个 tile slot 生命周期。为看清作用，把**量纲为 L7 残差**的一个合成串行服务总额分作：front .50、本地 .14、VII .10、G0 copy .09、VII copy .04、join .065、I/O .035、head .03；CPU 价来自 L5 逐层 U/M。**不是**从 L7 normal 反推出真实 stage，也没有实际带宽争用/launch 时钟。比较 `T_sim−CPU_full`，全 V8 CPU 模型 code/chat **129.878/121.575 ms（10c）**、**138.225/129.430 ms（9c）**，1/4 门同为 **13.188 ms**：

| 合成 V8 排程（不含 DFly） | 10c 额外 ms code / chat | 9c 额外 ms code / chat |
|---|---:|---:|
| 整块，只做层内 fork/join | 37.158 / 37.158 | 37.158 / 37.158 |
| 4+4，**假定**所有权重完美共享且可独立提前交付 | 2.126 / 2.126 | 2.126 / 2.126 |
| 4+4，冷重读、GPU 权重仍理想共享 | 16.257 / 14.700 | 16.943 / 15.311 |
| 4+4，CPU 与 GPU 都重读必要权重 | 18.154 / 16.437 | 18.746 / 17.047 |
| 1+7，两边都重读 | 24.435 / 26.047 | 23.511 / 24.289 |

第二行是极乐观的**权重共享对照**：证明在该 DAG 中存在可重叠跨度，**不**证明缓存、tile arrival 或 GPU 算子合同允许这一价。旧主线已有层内并行，第一行也不是“比 L7 实测省 15 ms”。实验真正要证明 **fresh DDR bytes、HBM streams、同钟 critical path** 三项一起吻合；否则不能用乐观行承诺 1/4。

## 6. 前线顺序与放行条件

1. **正确性和同钟基线先于速度。** A0 同配置原 W4 greedy 跑 serial、固定 V、旧 DFly。验 post-norm accepted handoff、tap selection、有序 logits/finite、511/512、2047/2048/2049、首拒/部分/全收/EOS、两次 rewind、异常与取消。L12 Windows canary 不证明 9/10c 在 oak 稳定。新 GPU argmax、归约 owner 或 tile 改动先逐层对拍，任意 strict 输出偏差停止测吞吐。
2. **先做最少的 overlap 变更。** 优先 greedy 紧凑 head 回包；再提前词法 ticket（复用已有，不新买一次），落实 R0/J 事件和双份 pinned/device buffer 账。保留 host `choose` 和原 combine，固定同一批 true/attempted IDs，整块与切块单变量对照。记录每个 epoch/层/tile 的 release/complete、U/M、同 panel 重读、copy bytes（按方向）、AIO/pinned 高水、DRAM read、CPU 核占用和 G0/VII 队列空白。normal 和 fenced 双版只作定位，不把已有 shared/sync-kill 抵两次。
3. **先 shadow，后给热 proxy 放行。** 在同一 anchor 比 DFly LCP、原 proxy top‑1、保分母/重归一策略、前缀实际 cold union/verify wall；用原 exact verifier 的每槽 logits 标注真假继续。记录真通过、误放、误杀、fallback 与 paid-V1；同时量 H2D/D2H/SSD 和总 wall。事后最有利截断都不够付实际 h，直接取消完整热预验。math/en/未知 profile 继续原同配置串行，不先试热级联。近似 verifier 独立过 [Wave 10](R2-wave10-lc-beam-and-50tps.md) 的质量闸，不与原 W4 合并口径。
4. **完整生成才报 E2E。** 改变 C 会改变下一轮 anchors，shadow/paired anchors 只给局部收益。用普通 coding/chat 新盲样本，中位/尾延时、每域提交/墙钟和请求级 CI 分开出，TTFT 单列；不选 fib/count 或把 replay positions/s 当达标。正式工位有新实测再进 `control/ledger/`、[SCOREBOARD](../../SCOREBOARD.md)，实际负例进 [GRAVEYARD](../../GRAVEYARD.md)。本轮未改 worker、未做 GPU/SSH、未更新性能榜。

## 7. 本地复算入口

在仓库根运行，需已有 Python + NumPy。第一个代码块沿用已提交 Wave 10 的 CPU 读取/定价函数，对 L5 原 NPZ 和 L7 端点复算；第二个代码块抽取**原 L0 函数体**加 CPU toy adapter。两者不读取 checkpoint、不开设备、不写生成文件。第三方库 API 适配只用于第二个合成夹具，不等于跑过 L0 的原生 42 层 PyTorch CLI。

```powershell
python -B -c "from pathlib import Path; f=chr(96)*3; s=Path('docs/research/R2-wave11-vram-cascade-and-overlap.md').read_text(encoding='utf-8'); [exec(s.split(f+'python\n# '+k+'\n',1)[1].split('\n'+f,1)[0],{'__name__':'__main__'}) for k in ('wave11_cpu','wave11_l0_toy')]"
```

```python
# wave11_cpu
from pathlib import Path
from collections import defaultdict
from itertools import product
import contextlib,io
from functools import lru_cache
import numpy as np

p10=Path("docs/research/R2-wave10-lc-beam-and-50tps.md")
pcode=p10.read_text(encoding="utf-8").split(chr(96)*3+"python\n# wave10_cpu\n",1)[1]
W={}
exec(pcode.split("\nfrom fractions import Fraction as Fq\n",1)[0],W)
R=W["records"]
B=W["B"]; L=W["L"]; TRAIN=W["tr"]; TEST=W["te"]
S=W["S"]; A=W["A"]; NAMES=("code","chat")
lin="LIN_cc1_k1"; cmp="CPL_cc1_k1"; bow="B25_cc1_k1"
N8=range(1,9)
CAP0=W["linear"]["slots"]; CAP1=W["rows"][2]["slots"]
score=W["cf"][0]*W["hn"][0]+W["hf"][0]*W["cn"][0]
opt=W["opt_mask"]
maskA=opt(score,sum(CAP0),list(range(L)))
ia=np.flatnonzero(maskA.ravel())
pid=ia[np.argsort(-score.ravel()[ia],kind="stable")[:CAP0[0]]]
g0A=np.zeros((41,512),bool); g0A.flat[pid]=True
masks={"A0":(g0A,maskA&~g0A),
       "B25":(opt(score,CAP1[0],list(range(24))),opt(score,CAP1[1],list(range(24,41))))}
assert {k:tuple(int(x.sum()) for x in v) for k,v in masks.items()}=={"A0":tuple(CAP0),"B25":tuple(CAP1)}
assert all(not (m0&m1).any() for m0,m1 in masks.values())
FIX=(W["BASE25_0"],W["BASE25_1"]-W["DRAFT"]-W["EMBED"])
assert sum(FIX)==W["TEXT"]-W["DRAFT"]-W["EMBED"]==9105899604
gbps=(640.,1024.)
D=.00472571*1000
X=W["X"]
ENTRY=defaultdict(list)
for d,route in TEST:
    if d not in NAMES: continue
    x=W["indicators"](route).astype(np.uint8)
    mult=x.copy()
    by={}
    for v in N8:
        if v>1: mult=mult[:-1]+x[v-1:]
        pres=mult>0
        for top,(m0,m1) in masks.items():
            z0=np.sum(pres&m0,axis=2,dtype=np.int32)
            z1=np.sum(pres&m1,axis=2,dtype=np.int32)
            zc=np.sum(pres&~(m0|m1),axis=2,dtype=np.int32)
            live=np.sum(mult*~(m0|m1),axis=2,dtype=np.int32)
            ul=np.sum(z0+z1+zc,axis=1)
            assert ul.min()>0
            by[top,v]=(z0,z1,zc,live)
    ENTRY[d].append((len(x),by))

@lru_cache(None)
def layer(top,dom,outer,w,offs=0):
    assert 0<=offs<=outer-w
    st=[by[top,w] for n,by in ENTRY[dom] if n>=outer]
    num=sum(n-outer+1 for n,_ in ENTRY[dom] if n>=outer)
    ans=[]
    for i in range(4):
        acc=sum(by[top,w][i][offs:offs+n-outer+1].sum(axis=0)
                for n,by in ENTRY[dom] if n>=outer)
        ans.append(acc/num)
    assert len(st)==4
    return tuple(ans)
HOT={}
for top,key in (("A0",lin),("B25",bow)):
    HOT[top]={}
    for d in NAMES:
        HOT[top][d]={}
        for v in N8:
            u0,u1,uc,mc=layer(top,d,v,v)
            N,U,M,P=R[key]["d"][d][v-1]
            assert np.isclose(uc.sum()*N,U) and np.isclose(mc.sum()*N,M)
            h0,h1=float(u0.sum()*B/1e9),float(u1.sum()*B/1e9)
            fixed=np.array((sum(FIX),0) if top=="A0" else FIX)/1e9
            lat=1000*(fixed+np.array([h0,h1]))/gbps
            roof=float(max(lat) if top=="A0" else sum(lat))
            HOT[top][d][v]=[h0,h1,float(uc.sum()*B/1e9),float(mc.sum()),roof,roof/.70,float((u1>0).sum())]

def pi(al):
    return W["reward"](al)[1]-1

def weights(p,v):
    q=np.array([p**i for i in range(v)])
    return q-np.r_[q[1:],0]

@lru_cache(None)
def costs(dom,mix=True,n=10,rho=1,layout=lin):
    return np.array([rho*z[0]+z[1]+z[2] for z in W["pieces"](layout,dom,mix,n)])

@lru_cache(None)
def bbase(dom,al,mix=True,n=10,rho=1,layout=lin):
    c=np.array(W["reward"](al))
    t=costs(dom,mix,n,rho,layout)+np.r_[0,[D]*7]
    i=int(np.argmax(c/t))
    return [i+1,float(1000*c[i]/t[i]),float(c[i]),float(t[i])]

def gate(p,v,alpha,beta,gamma):
    good=[1.]; bad=[0.]
    for _ in range(1,v):
        good.append(good[-1]*p*alpha)
        bad.append(bad[-1]*gamma+good[-2]*(1-p)*beta)
    alive=np.array(good)+bad
    pr=alive-np.r_[alive[1:],0]
    assert np.min(pr)>-1e-14 and abs(pr.sum()-1)<1e-12
    return pr,float(sum(good))

def hprice(dom,v,h,layout):
    if isinstance(h,(int,float)): return h
    top="B25" if layout==bow else "A0"
    return HOT[top][dom][v][4]*(1 if h=="peak" else 1/.7)

def cascade(dom,al,mode,h,mix=True,n=10,rho=1,layout=lin):
    p=pi(al); t=costs(dom,mix,n,rho,layout)
    g=np.array([x[1]*B/x[0]/1e9 for x in R[layout]["d"][dom]])
    cand=[]
    for v in range(2,9):
        hv=hprice(dom,v,h,layout); tc=D+hv
        a=weights(p,v)
        if mode=="opt":
            lam=0.
            for k in range(100):
                ws=np.array([np.argmax(np.arange(1,l+1)-lam*t[:l]) for l in range(1,v+1)])
                c=np.dot(a,1+ws)
                full=np.dot(a,t[ws]); tw=full+tc
                ny=c/tw
                if abs(lam-ny)<1e-14:break
                lam=ny
            else: raise AssertionError("convergence")
            pr=np.bincount(ws,weights=a,minlength=v)
        else:
            params={"perfect":(1.,0.,0.),"strong":(.99,.1,.5),"rough":(.95,.25,.5)}[mode]
            pr,c=gate(p,v,*params)
            full=pr@t[:v];tw=full+tc
        cold=float(g[v-1]-pr@g[:v])
        cand.append([v,float(1000*c/tw),float(c),float(tw),float(pr@np.arange(1,v+1)),hv,cold])
    best=max(cand,key=lambda x:x[1])
    return best,cand[-1]

def max_price(dom,al,tps,mix=True,n=10,rho=1,layout=lin):
    p=pi(al); t=costs(dom,mix,n,rho,layout)
    out=[]
    for v in range(2,9):
        a=weights(p,v)
        x=np.arange(1,v+1)*1000/tps-t[:v]
        w=np.maximum.accumulate(x)
        out.append((v,float(a@w-D),float(t[v-1]-a@t[:v])))
    return max(out,key=lambda x:x[1]),out[-1]

def allq(V):
    for cut in product((0,1),repeat=V-1):
        now=1; part=[]
        for c in cut:
            if c: part.append(now);now=1
            else: now+=1
        yield tuple(part+[now])

@lru_cache(None)
def tile_delta(dom,part,n=10,mix=True,top="A0"):
    V=sum(part)
    _,_,u,m=layer(top,dom,V,V)
    du=0.;dm=0.;offs=0
    for q in part:
        _,_,uq,mq=layer(top,dom,V,q,offs)
        du+=float(uq.sum());dm+=float(mq.sum());offs+=q
    du-=float(u.sum());dm-=float(m.sum())
    assert abs(dm)<1e-7 and du>=-1e-8
    speed={10:40.,9:38.}[n]; wprice=1000*(X if mix else B)/1e9/speed+(0.005 if mix else 0)
    return du,du*B/1e9,du*wprice

DELTAS={}
for d in NAMES:
    allp=[p for p in allq(8) if len(p)>1]
    desc=[((1,)*8),((2,)*4),((4,4)),((1,7)),((7,1))]
    optm=sorted([(p,tile_delta(d,p)) for p in allp],key=lambda x:x[1][2])
    DELTAS[d]=dict(rows=[(p,tile_delta(d,p),tile_delta(d,p,9),tile_delta(d,p,10,False)) for p in desc],
        best=optm[:5],count=sum(x[1][2]<=S[-1]/4 for x in optm),total=len(allp))
    glued=min(max(tile_delta(dd,p)[2] for dd in NAMES) for p in allp)
    DELTAS[d]["joint_min"]=glued

def relaxed_tail(dom,al):
    p=pi(al); g=[]
    for j in range(1,8):
        per=[]
        for N,by in ENTRY[dom]:
            b=by["A0",j+1][2][:N-7].sum(axis=1)
            a=by["A0",j][2][:N-7].sum(axis=1)
            per += (b-a).tolist()
        g.append(np.sort(per))
    def top_integ(vals,s):
        if s<=0:return 0.
        if s>=1:return float(vals.mean())
        a=s*len(vals);n=int(a)
        return float((vals[:n].sum()+(a-n)*vals[n])/len(vals))
    lo,est,hi=0.,0.,0.
    for i,vals in enumerate(g,1):
        chance=1-p**i
        lo+=top_integ(vals,chance)
        hi+=top_integ(vals[::-1],chance)
        est+=chance*vals.mean()
    assert lo<=est+1e-10<=hi+1e-9
    return [float(a)*B/1e9 for a in (lo,est,hi)]

def outcome():
    Aout={}
    for rho in (1,.25):
        for mix in (False,True):
            for al in (3.8,6.,7.5,8.):
                for d in NAMES:
                    key=f"{rho},{int(mix)},{al},{d}"
                    cfg=dict(mix=mix,rho=rho)
                    Aout[key]=dict(base=bbase(d,al,**cfg),
                        cases={m+str(h):cascade(d,al,m,h,**cfg) for m,h in (
                             ("perfect",10),("strong",10),("rough",10),("opt",10),
                             ("perfect","peak"),("strong","peak"),("opt","peak"),("opt","seventy"))},
                        budget={str(t):max_price(d,al,t,**cfg) for t in (40,50,60,bbase(d,al,**cfg)[1])})
    return dict(hot=HOT,cases=Aout,split=DELTAS,tail={d:{a:relaxed_tail(d,a) for a in (3.8,6.,7.5)}
        for d in NAMES},s=[float(S[0]+(S[-1]-S[0])*(v-1)/7) for v in N8])
# Synthetic list scheduling: residual composition is an explicit hypothesis, not an L7 capture.
# Run times include each attempted tile, and the REF uses no speculative-DFly phase.
def dag(dom,part,n=10,mix=True,dup_c=1.,dup_g=1.,policy="pipeline"):
    V=sum(part)
    Rv=S[0]+(S[-1]-S[0])*(V-1)/7
    av=A[0]+(A[-1]-A[0])*(V-1)/7
    bw={9:38.,10:40.}[n]
    k_read=1000*(X if mix else B)/1e9/bw+(0.005 if mix else 0.)
    k_m=12/n*av/1000
    _,_,u,m=layer("A0",dom,V,V)
    C0=k_read*float(u.sum())+k_m*float(m.sum())
    tiles=[]; off=0
    for q in part:
        a,b,c,x=layer("A0",dom,V,q,off)
        tiles.append((a,b,c,x));off+=q
    Ksum=sum(x[2] for x in tiles)
    capcoalesce=np.divide(u,Ksum,out=np.ones_like(u),where=Ksum!=0)
    cold_reduction=dup_c+(1-dup_c)*capcoalesce
    # Shares of an illustrative *non-overlapped* service sum, plus resident CPU.
    # Distinct copy lanes are optimistic (DDR/PCIe root contention not simulated).
    sf={"front":.50,"h0":.14,"h1":.10,"d0":.045,"r0":.045,
        "d1":.02,"r1":.02,"join":.065,"rowio":.035,"head":.03}
    assert abs(sum(sf.values())-1)<1e-12
    nodes={}
    serial_tail=None
    for t,q in enumerate(part):
        h0,h1,utc,mt=tiles[t]
        Pfrac=(q/V)+(1-q/V)*dup_g
        Rfrac=q/V
        # Launch the isolated I/O ticket, but applying it is in the GPU front.
        rid=(t,0,"rowio")
        nodes[rid]=("IO",Rv*sf["rowio"]*Rfrac,[])
        def key(l,s,j=t): return (j,l,s)
        def add(l,s,d,res,deps):
            nonlocal serial_tail
            live=[x for x in deps if x is not None]
            if policy=="serial" and serial_tail is not None: live.append(serial_tail)
            nm=key(l,s)
            assert nm not in nodes
            nodes[nm]=(res,max(0.,d),list(set(live)))
            serial_tail=nm
            return nm
        for l in range(42):
            z=Rv/42
            need=[key(l-1,"join") if l else None,
                 key(l,"front",t-1) if t else None, # visible same-layer causal KV
                 key(l,"join",t-2) if t>=2 else None, # two per-layer slots
                 rid if l in (1,11,21,31) else None]
            f=add(l,"front",z*sf["front"]*Pfrac,"G0",need)
            h=add(l,"h0",z*sf["h0"]*Pfrac,"G0",[f])
            d0=add(l,"d0",z*sf["d0"]*Rfrac,"X0",[f])
            d1=add(l,"d1",z*sf["d1"]*Rfrac,"X1",[d0])
            g=add(l,"h1",z*sf["h1"]*Pfrac,"G1",[d1])
            c=add(l,"cold",(utc[l-1]*cold_reduction[l-1]*k_read+mt[l-1]*k_m) if l else 0.,"CPU",[d0])
            r1=add(l,"r1",z*sf["r1"]*Rfrac,"X1",[g])
            rr=add(l,"r0",z*sf["r0"]*Rfrac,"X0",[c,r1])
            add(l,"join",z*sf["join"]*Pfrac,"G0",[h,rr])
        j=add(41,"head",Rv*sf["head"]*Pfrac,"G0",[key(41,"join")])
    from collections import deque
    rem={k:len(ns[2]) for k,ns in nodes.items()}; child=defaultdict(list)
    for k,ns in nodes.items():
        for d in ns[2]: child[d].append(k)
    ready=[k for k,v in rem.items() if v==0]
    Sg={};Eg={}; busy=defaultdict(float); clocks=defaultdict(float)
    rank={"head":0,"join":1,"cold":2,"r0":3,"r1":4,"front":5,"d0":6,"d1":7,"h1":8,"h0":9,"rowio":10}
    def release(k):
        lane,dt,deps=nodes[k]
        return max(clocks[lane],max((Eg[d] for d in deps),default=0.))
    while ready:
        task=min(ready,key=lambda x:(release(x),x[0],rank[x[2]],x[1]))
        ready.remove(task);lane,dt,_=nodes[task]
        Sg[task]=release(task);Eg[task]=Sg[task]+dt
        clocks[lane]=Eg[task];busy[lane]+=dt
        for u2 in child[task]:
            rem[u2]-=1
            if rem[u2]==0:ready.append(u2)
    assert len(Eg)==len(nodes)
    assert all(Sg[x]+1e-10>=max((Eg[y] for y in z[2]),default=0.) for x,z in nodes.items())
    bound=max(busy.values());tw=max(Eg.values());cx=busy["CPU"]
    assert tw+1e-9>=bound and abs(cx-C0-dup_c*tile_delta(dom,part,n,mix)[2])<1e-10
    if policy=="serial" and len(part)==1:
        # I/O ticket alone may overlap in this negative control.
        assert C0+Rv*(1-sf["rowio"])-1e-8<=tw<=C0+Rv+1e-8
    return dict(wall=tw,extra=tw-C0,cpu=cx,base_c=C0,abs_floor=bound,
                charge=Rv/4,demands=dict(busy))

def simulate():
    ans={}
    variants=[("serial",(8,),1.,1.,"serial"),("intralayer",(8,),1.,1.,"pipeline"),
              ("optimistic",(4,4),0.,0.,"pipeline"),("cold_reread",(4,4),1.,0.,"pipeline"),
              ("both_reread",(4,4),1.,1.,"pipeline"),("narrow_good",(1,7),0.,0.,"pipeline"),
              ("narrow_repeat",(1,7),1.,1.,"pipeline"),("full_coalesce",(2,2,2,2),0.,0.,"pipeline"),
              ("reread4",(2,2,2,2),1.,1.,"pipeline"),("V1",(1,),1.,1.,"pipeline")]
    for n in (9,10):
        for dom in NAMES:
            ans[f"{n},{dom}"]={name:dag(dom,parts,n,True,dc,dg,mode)
                    for name,parts,dc,dg,mode in variants}
    return ans

from fractions import Fraction as Z

def enumerate_cut(p,a,b,g,steps,live=True,keep=0,match=0,prob=Z(1)):
    if not steps:
        yield keep+1,match+1,prob
    elif live:
        yield from enumerate_cut(p,a,b,g,steps-1,True,keep+1,match+1,prob*p*a)
        yield from enumerate_cut(p,a,b,g,steps-1,False,keep+1,match,prob*(1-p)*b)
        yield keep+1,match+1,prob*(p*(1-a)+(1-p)*(1-b))
    else:
        yield from enumerate_cut(p,a,b,g,steps-1,False,keep+1,match,prob*g)
        yield keep+1,match+1,prob*(1-g)

p,a,b,g=map(Z,(".65",".97",".13",".4"))
trial=list(enumerate_cut(p,a,b,g,7))
pr=[sum(o for w,c,o in trial if w==v) for v in N8]
assert sum(pr)==1
dist,commits=gate(float(p),8,float(a),float(b),float(g))
assert np.allclose([float(x) for x in pr],dist,atol=1e-14) and np.isclose(sum(float(o)*c for w,c,o in trial),commits)

def law(seq):
    if (sum(seq)+len(seq))%2: return (Z("0.2"),Z("0.3"),Z("0.5"))
    return (Z("0.5"),Z("0.15"),Z("0.35"))

def serial(seq=(),prob=Z(1),n=4):
    if len(seq)==n:
        yield seq,prob
    else:
        for y,q in enumerate(law(seq)):
            yield from serial(seq+(y,),prob*q,n)

def verify_prefix(proposals,seq=(),prob=Z(1),n=4):
    if len(seq)==n:
        yield seq,prob
        return
    for y,q in enumerate(law(seq)):
        x=seq+(y,)
        if proposals and y==proposals[0]:
            yield from verify_prefix(proposals[1:],x,prob*q,n)
        else:
            yield from serial(x,prob*q,n)

serial_dist=dict(serial())
assert len(serial_dist)==3**4 and sum(serial_dist.values())==1
for k in range(4):
    assert dict(verify_prefix((1,2,0)[:k]))==serial_dist

def bf(x,y):return 2*x*y
def f8(x,y): return x*y+2*(x//128)*(y//128)
dsa={0,1,5,9,13,17,21,25,29,33,37,41}
def attention_stream(i):
    d=3072; h=32 if i in dsa else 64
    b=bf if i==0 else f8
    return bf(1024,d)+bf(576,d)+bf(448*h,512)+b(256*h,1024)+b(256*h,d)+b(d,256*h)
ab=[attention_stream(i) for i in range(42)]
att=sum(ab)
head=bf(120832,3072)
dense=3*bf(13824,3072)
router=41*(bf(512,3072)+2*bf(1536,3072))
assert (att,head,dense,router)==(5756929024,742391808,254803968,902823936)
assert round((att+head+dense+router)/640e6,3)==11.964
assert round(sum(ab[:25])/640e6+sum(ab[25:])/1024e6,3)==7.650
assert round(att/640e6,3)==8.995>round(S[0]/4,3)
assert 41*(8192+6144)+4*6144+483328==1095680
assert 24*42+958==1966
assert 24*1095680+965*64+958*12352+40*(24*41*16-8005)==38500856
assert 8*120832*4==3866624

O=outcome()
SIM=simulate()
assert round(HOT["A0"]["code"][1][4],3)==15.052
assert round(HOT["B25"]["chat"][8][4],3)==18.812
assert round(DELTAS["code"]["rows"][2][1][2],3)==14.131>S[-1]/4
assert DELTAS["code"]["count"]==4 and DELTAS["chat"]["count"]==7
assert round(SIM["10,code"]["both_reread"]["extra"],3)==18.154
assert round(SIM["10,chat"]["optimistic"]["extra"],3)==2.126
for label,want in {
    "1,0,6.0,code":30.19, "1,0,6.0,chat":31.50,
    "0.25,1,3.8,code":38.96, "0.25,1,6.0,code":45.18,
    "0.25,1,6.0,chat":47.32, "0.25,1,7.5,chat":50.31,
}.items():
    assert round(O["cases"][label]["cases"]["perfectpeak"][0][1],2)==want
A6=O["cases"]["0.25,1,6.0,code"]
assert round(A6["budget"]["50"][0][1],3)==3.789
assert round(O["cases"]["0.25,1,7.5,code"]["budget"]["50"][0][1],3)==10.075
k6,r6,c6,t6=A6["base"]
assert round(1000*c6/40-t6+O["s"][k6-1]/4,3)==13.932
k7,r7,c7,t7=O["cases"]["0.25,1,7.5,code"]["base"]
assert round(1000*c7/50-t7+O["s"][k7-1]/4,3)==15.396
assert round(t7-O["s"][k7-1]/4-1000*c7/60,3)==9.604

print("Wave 11 CPU PASS: routes, bytes, 81 target-first outputs, seven-slot hazards, schedule and regression gates")
print("A0 peak-ms K1/V8:",[(d,HOT["A0"][d][1][4],HOT["A0"][d][8][4]) for d in NAMES])
print("split 4+4 extra:",[(d,DELTAS[d]["rows"][2],SIM["10,"+d]["both_reread"]["extra"]) for d in NAMES])
print("code ideal hmax at 50, AL8=6, rho=.25:",A6["budget"]["50"][0])

```

```python
# wave11_l0_toy
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np

np.seterr(divide="raise", invalid="raise")
A, f = np.asarray, np.float32

class T(np.ndarray):
    topk = lambda a,k,sorted=False: NS(indices=V(np.argpartition(A(a),-k,axis=-1)[...,-k:]))
    sigmoid = lambda a: V(1/(1+np.exp(-A(a))))
    gather = lambda a,d,i: V(np.take_along_axis(A(a),A(i),axis=d))
    sum = lambda a,d,k=False: V(A(a).sum(axis=d,keepdims=k))
    mean = lambda a,d,keepdim=False: V(A(a).mean(axis=d,keepdims=keepdim))
    square = lambda a: V(np.square(A(a)))
    unique = lambda a,sorted=True: V(np.unique(A(a)))
    new_empty = lambda a,*s: V(np.empty(s,dtype=a.dtype))
    chunk = lambda a,k,d: tuple(map(V,np.split(A(a),k,axis=d)))
    clamp_max = lambda a,h: V(np.minimum(A(a),h))
    clamp = lambda a,l,h: V(np.clip(A(a),l,h))
    index_add_ = lambda a,d,i,v: np.add.at(A(a),i,A(v)) if d==0 else None

def V(a):
    return A(a).view(T)

silu = lambda a: a*a.sigmoid()
env = dict(F=NS(silu=silu), torch=NS(where=np.where, zeros_like=np.zeros_like,
                                    rsqrt=lambda a: V(1/np.sqrt(A(a)))))

def defs(path, *names):
    for n in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        pool = n.body if isinstance(n, ast.ClassDef) else [n]
        yield from (m for m in pool if isinstance(m, ast.FunctionDef) and m.name in names)

for file, names in [("oracle/text.py", ("dense","moe")), ("oracle/weights.py", ("norm",))]:
    exec(compile(ast.Module(body=list(defs(file,*names)), type_ignores=[]),file,"exec"),env)

hi,lo = [np.arange(i,i-8,-1,dtype="f")/100 for i in (91,16)]
scores = np.stack([np.r_[hi,lo,f(.98),f(.97)], np.r_[lo,hi,f(.98),f(.97)]])
G = np.log(scores/(1-scores))
s = silu(V(np.ones(1,dtype="f")))[0]
x = V(np.eye(2,dtype="f"))

class Toy:
    norm = env["norm"]
    def __call__(self,k):
        b = [.02]+[0]*7+[.03]+[0]*7+[-1,-1]
        return V(A(b,dtype="f")) if k.endswith("bias") else V(np.ones(2,dtype="f"))
    def linear(self,k,a):
        a = A(a)
        if k=="m.gate": return V(a@G)
        if k=="m.routed_expert_down_proj":
            z=np.zeros((len(a),1536),dtype="f"); z[:,0]=a.sum(1); return V(z)
        if k=="m.routed_expert_up_proj": return V(a[:,:2])
        if k.endswith("down_proj"): return V(a*f(1/s)*A([[.2,.8]],dtype="f"))
        return V(a.sum(1,keepdims=True))
    def expert(self,k,e,a):
        if k.endswith("gate_up_proj"):
            z=np.zeros((len(a),3072),dtype="f"); z[:,0]=z[:,1536]=a[:,0]; return V(z)
        z=np.zeros((len(a),1536),dtype="f"); z[:,int(e>=8)]=a[:,0]*f(1/s); return V(z)

w,t = Toy(),{}
y = env["moe"](w,"m.",x,t)
ids,alpha,expert = map(A,(t["route_ids"],t["route_weights"],t["expert_out"]))
p = A(t["router"].sigmoid().gather(1,t["route_ids"]))
probe = lambda y: A(y)+f(.1)*A(x)
full = probe(y)

def replay(hot, renorm):
    hit = np.isin(ids,hot)
    h = np.where(hit,p,f(0)); d = h.sum(1); ok = d>0
    a = alpha.copy()  # Ineligible rows fall back to the full weights.
    a[ok] = h[ok]/(d[ok,None]+f(1e-20))*f(3.998) if renorm else np.where(hit[ok],alpha[ok],f(0))
    z = np.zeros_like(A(t["merged"]))
    for e in np.unique(ids):
        r,j = np.where(ids==e); np.add.at(z,r,expert[r,j]*a[r,j,None])
    y = w.norm("m.combine_output_norm",w.linear("m.routed_expert_up_proj",z)+t["shared"])
    return hit.sum(1), d/p.sum(1), ok, probe(y)

print("full", full.tolist())
for hot in [list(range(16)), [], [16,17], list(range(8))]:
    for renorm in [False,True]:
        hits,mass,ok,L = replay(hot,renorm)
        if hot != list(range(8)):
            assert L.tobytes()==full.tobytes()
        print(hits.tolist(),mass.tolist(),ok.tolist(),renorm,L.tolist(),L.argmax(1).tolist())
hr,mass,ok,preserve=replay(list(range(8)),False)
_,_,_,renorm=replay(list(range(8)),True)
assert hr.tolist()==[8,8] and np.allclose(mass,[.875,.125],atol=1e-7)
assert full.argmax(1).tolist()==preserve.argmax(1).tolist()==[0,1]
assert renorm.argmax(1).tolist()==[0,0]
print("L0 adapter PASS: actual MoE source, all-hot byte parity, no-hot guard and renorm flip")
```



