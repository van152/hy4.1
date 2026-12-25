# R2 Wave 5｜L4 精确账本、在线专家晋升、冷并集感知验证树

**2026-12-26 CST · oak-direct · Hy4.1-flash-INT4 · 单请求。** 基准为 [L4 ledger](../../control/ledger/L4-e2e-target-engine.json) 的 `d1bea62`，台账提交 `389a435`。本轮只读源码、主机少量既有回放和公开资料，本地 CPU 复算与模拟；**零 GPU 命令、零新模型推理、零构建**。延续 [Wave 4](R2-wave4-frontier.md)：严格保真轨不动权重、top-16 或 target 分布。GB/s、GB 用十进制，容量用 GiB/MiB。

**给前线的结论。** ① **42.33/18.95/27.4 ms 不是普通时钟的三个实测桶。** 优先做 L5 固定真热集、L7 分设备 packet/event，再给 K8 的 MLA 做多行复用。② 晋升买的是未来多轮的关键路径收益，不是这次 miss；守住稳定热核、少量租约槽与 DDR slack。③ 先上 cold-union-priced prefix/suffix，再试单分叉树；树用 **target-first + ancestor-only state**，预测错了只损速度。30/60 tok/s 仍是验收目标，不是已实现性能。

## 1. L4：能精确对账的每一毫秒，与不能归因的普通时钟

### 1.1 同一个请求口径，两个不同计时实验

| 计时 / 单位 | K1：ms / token | K8：ms / 8 positions | 相应速率 |
|---|---:|---:|---|
| **normal**，24 次 K1 / 3 次 K8 | **88.762799** | **301.833558** | **11.265981 tok/s** / **26.504674 pos/s** |
| **profiled**，同样样本数，逐段 fence | **119.323410** | **355.474056** | 8.380585 tok/s / 22.505159 pos/s |
| 两次运行的均值差 | 30.560611 | 53.640498 | 不单归因于 profiler；还有运行间差异 |
| normal 中位数 | 87.032394 | 295.135218 | 均值仍含所有观测，未删 K1 的 122.658 ms 值 |

[L4 `Measurement/exercise`](../../engine/target/main.cpp#L84) 先做 5 token prefill，每块实跑 8 次逐 token greedy，rewind 后再用这 8 个**已经知道正确**的 ID 做 causal replay。计时含 `append`、全 logits 返 host、argmax，不含载入、prefill、replay 比较/rewind、drafter。profile 阶段边界是 [`Run::timed/transfer`](../../engine/target/runtime.hpp#L57) 的 host clock + stream fence。K8 不是有 drafter 的生成结果，更不是实测 AL=8；短样本没覆盖 SWA 逐出或 >2048 的 DSA 实排名。L4 对短 L0 K1/prefill 的 max abs **2.05e−5**，8 行 suffix **2.31e−5**；本引擎 K8/串行回放 24/24 top-1 且最大差 0（所测 fixture），不是普适位级或采样等价证明。

**独占 profile 分解**（原 µs 除以 24 或 3，每列未舍入值全部加总到 profile wall）：

| 独占 stage | K1 ms | K8 ms | 源码含义 |
|---|---:|---:|---|
| embed | 0.230 | 0.060 | token row lookup，非整表 |
| Engram I/O | 1.802 | 4.347 | `gather` 阻塞，K8 每站 128 rows 分 64+64 |
| Engram compute | 1.353 | 1.787 | host hash/feature/QDQ + device 残差 |
| iHC | 9.335 | 9.673 | 42 层 attn/MLP pre/post + 尾部 collapse/norm |
| SWA projections | 15.796 | 53.225 | Q/KV/gate/out + norm/RoPE |
| SWA MLA | 4.217 | 27.187 | 逐行 absorb → splits → merge → expand |
| DSA projections | 4.524 | 11.593 | 同 SWA，不同 head 数 |
| DSA index | 0.945 | 1.239 | 此短请求主要更新 group；不是长历史的 rank 成本 |
| DSA MLA | 1.409 | 9.903 | 逐行 causal |
| dense/shared | 5.802 | 8.200 | 第 0 层 dense + 41 层 shared |
| router/latent | 7.534 | 9.812 | router 投影、latent 进出/合并 norm；不含 host top-k |
| dispatch | 2.659 | 4.633 | host sigmoid/choice/Plan、host shard sum、device add |
| parallel MoE 外框 | 43.283 | 182.692 | 两卡 launch + CPU compute + 两个 join |
| PCIe/sync | 18.951 | 26.758 | 显式搬运与 queue 等待，不是纯 wire time |
| LM head | 1.244 | 1.916 | projection；logits 出站记在 PCIe |
| other | 0.242 | 2.449 | wall 减已列项目；含未单列 host 工作 |
| **profile wall** | **119.323** | **355.474** | 不是 normal |

parallel MoE **内部且重叠**（不能加到上表）：GPU0 **1.826 / 5.253**、GPU1 **2.432 / 17.779**、CPU **42.328 / 180.240** ms（K1/K8）。框减 CPU 是 **0.955 / 2.452 ms**，不是全体 GPU 和等待消失。profile 减 CPU 减 PCIe 的同钟残差是 **58.045 / 148.476 ms**。拿 normal 减两项 profile 得 **27.484 / 94.835 ms**，只是混钟差值，不能预算为“可省的 GPU/other”。Scoreboard 的 **72.85% 指 K1 CPU expert jobs 占比**（11470/15744），不是时间占比；CPU 计时占同次 profile wall **35.47%**，K8 为 **50.70%**。**没有原始 normal 分段区间，无法精确归因普通 88.763/301.834 ms 的每一毫秒。** 下文用普通时钟作交付验收、profile/source 作优先级和约束，二者不相减冒充收益。

### 1.2 PCIe：原始计数全对上，wire 与 wait 差两个量级

[`Routing::apply`](../../engine/target/routing.cpp#L117) 每 MoE 层：G0→host router 2 KiB/行、latent 6 KiB/行；两卡分别上传 Job 与 gains（Job **40 B**；gain **64 B/行/卡**）；host→VII latent 6 KiB/行、VII→host 部分和 6 KiB/行、host→G0 合并 6 KiB/行。另有 4 次 Engram features 6 KiB/行、一次 head logits **483,328 B/行**。有长度的 `transfer` 都立即 sync，部分 host buffer 是 pageable（Job vector/head vector），`Async` 名字不等于 overlap。

| 每轮字节（含实际平均 Job 个数） | K1 B | K8 B |
|---|---:|---:|
| G0 D2H | 819,200 | 6,553,600 |
| G0 H2D | 281,292.33 | 2,240,138.67 |
| VII D2H | 251,904 | 2,015,232 |
| VII H2D | 259,463 | 2,054,477.33 |
| **总和** | **1,611,859.33** | **12,863,448** |
| L1 64 MiB pinned 速率，逐段串行纯 payload 外推 | **0.204 ms** | **1.629 ms** |
| profile `pcie_sync` | **18.951 ms** | **26.758 ms** |

总量乘回 24/3，**恰好**是 ledger 的 38,684,624/38,590,344 B。无空 Job 是 **9 transfer calls/MoE**，最多 $9\times41+5=374$/轮，另外 **82** 个 `first/second.wait` 在 MoE 外框内；空计划只省相应零字节 Job transfer，不能由总 bytes 推出确切 fence 数。大包外推仅说明量级，不是 **18.747/25.129 ms 必可砍**：小包发起、pageable staging、queue drain、GPU 前置工作、host 唤醒与冲突均未拆开。9070 XT 经 X570 Gen4 ×4，VII CPU 直连 Gen3 ×16；无 P2P（[Wave 3](R2-wave3-topology-and-spec.md)、[L1](../../control/ledger/L1-memory-tier-loader.json)）。

**最小可验证改造。** Router 与 latent 先合成 pinned packet，仍由原 CPU router 选专家；分设备打包 Jobs/gains（VII 带 latent），哪卡 ready 先发哪卡；VII return D2H 在本卡计算后排队、CPU 与之并行；CPU/VII 两份部分和都 ready 才 host sum，G0 回传和 merge 留本地 stream 依赖。由 9 到 **最多 5 个 transfer packets/MoE（205 + 5 /轮）**的路径，仍有 host bounce、不承诺只剩 5 次 host stall。每个 pinned slot 带 generation 及消费事件，保留真正可见性 barrier。先保当前 `G0 + (VII + CPU)` 归约顺序和 CPU expert ID tie-break；device router 与 device greedy 小回执独立对拍（普通 greedy 可不回全 logits，但 vocab projection 仍在；parity 保留全量）。Graph 只先装单卡稳定段，跨卡/AIO 留图外（[R1 Wave 4](R1-wave4-prefill-and-hipgraph.md)）。

### 1.3 DDR 与 GPU：去同步后仍要支付的工作

| 同一 profile fixture 的冷资源 | K1 / token | K8 / block |
|---|---:|---:|
| `unique_jobs` CPU per round | 477.917 | 1,743.333 |
| 平均每 MoE 层冷 panels | 11.657 | 42.520 |
| 原 W4 g128 逻辑读，3,649,536 B/panel | 1.744174 GB | 6.362358 GB |
| 按 L1 独占 46.4443 GB/s 一次读 | 37.554 ms | 136.989 ms |
| 逻辑 bytes / L4 CPU service | 41.206 GB/s | 35.299 GB/s |

这是校准线，不是直接实测物理 DDR 或理论硬上限：假设这些 panel 读自 DDR，无跨块 LLC reuse 或 tile 重读。空载带宽不能同时发给 PCIe/AIO/CPU staging。K8 的重复调用还要算 FP32 MLP；L2 W4A8 拟合不直接套 L4 的 W4/FP32。

**K8 MLA 重读的代码级线索。** [`Target::attention`](../../engine/target/target.cpp#L123) 每 row 调 [`mla`](../../engine/kernels/mla.hip#L120) 四个 launches；普通 [BF16 projection](../../engine/target/ops.hip#L13) 已跨 K 复用。`kv_b` 是 BF16 `[heads,448,512]`；30×64头+12×32头，每次全层逻辑 **1.056965 GB**。K8 单行调用八遍；同 tile 共享时理论少 **7.398752 GB 逻辑 loads**（**11.56 ms** 的 640 GB/s 峰值等效，不是实测 HBM 读或省时；行间可能已命中 cache）。K8 MLA 桶 **37.090 ms**，projection 桶 **64.818 ms**；分别做 batch absorb/expand 的 2/4/8 行 FMA 重用与投影/kernel 融合，保持逐行数值合同，勿把整 attention 桶记两次。独立 shared 可在真 $x$ 就绪后与 router/cold 并跑；已知 IDs 的 Engram [同步 gather](../../engine/target/memory.cpp#L68) 可以移到 layer 之前，query gate 残差仍等本行。幅度只用已优化前序版本的新增 wall 差。

### 1.4 可验收的 11.27 → 30 → 60+ 瀑布（条件，不是承诺）

$V$ 是实际 target 行数，$C$ 是提交 token 数（pending anchor + matched proposals，EOS/长度按实际；不重复计下一 anchor）。用 $\sum C/\sum T$，K1 $C=1$。令 $d$ 为串行 draft，$s$ 为未来实证**不与冷 DDR 重叠**的其他 target 临界成本。在 L1 校准速率下的必要预算：
$$
T_{\rm target}\le1000C/r-d\ ({\rm ms}),\qquad
B_{\rm cold}\le 0.0464443\, [1000C/r-d-s]\ \mathrm{GB}.
$$
重叠时不能随意扣 $s$；CPU FLOPs、GPU、链路、每站依赖另用 DAG。负预算不可能；正预算不充分。与相应 L4 profile 逻辑冷字节比较，下表不假设加上 DFly 仍能保持 layout。

| 目标（$C,d,s$） | target wall 上限 ms | 对 normal 的最少 wall 切除 ms | DDR 预算 GB；相对原逻辑冷字节至少少 |
|---|---:|---:|---:|
| **K1 30 tok/s** (1,0,0) | 33.333 | **55.429** | 1.548；11.24% |
| K1 30 留 15 ms 其他 (1,0,15) | 33.333 | 55.429 | 0.851；**51.18%**（5.69 冷/层） |
| K1 60 留 8 ms 其他 (1,0,8) | 16.667 | **72.096** | 0.403；**76.92%**（2.69 冷/层） |
| **K8 30 pos/s**，仅 replay (8,0,0) | 266.667 | **35.167** | 12.385；DDR 此理想账不构成约束 |
| **K8 30 tok/s** (5,3,20) | 163.667 | **138.167** | 6.672；原字节过此 DDR 账，但原 CPU service 已 180.240 ms |
| **K8 60 tok/s** (6,3,0) | **97.000** | **204.834** | 4.505；**29.19%**（未给其他阶段留时间） |
| K8 60 留 20 ms 其他 (6,3,20) | **97.000** | 204.834 | **3.576；43.79%**（23.90 冷/层） |
| K8 60，只有 3.52 commit (3.52,3,20) | 55.667 | **246.167** | 1.657；**73.96%** |
| K8 80 (6,3,20) | 72.000 | **229.834** | 2.415；62.04% |

$d=3$ ms、$C=5/6$ 是目标，不是 L4/L6 数据；L3 A8 7-query **10.594/14.047 ms**，用 10.594 替代 3，在 $C=6,r=60$ 时 target 上限 **89.406 ms**。原 K8 神谕 $C=8,d=0$ 也仅 **26.50**；**当前 target 上纯加 drafter 不到 30**。原 K1 冷需求若仍从 DDR 来，37.554 ms 已超 30 的全部 33.333 ms，即使 GPU 等待消失也不够。所以同步要杀，静态热集也必须拿到真减量；**60 优先走高 $C$/冷字节比的 prefix，不是逼 K1 在 16.67 ms 内包住全图。**

**按可消融交付排序的门槛。** 用 paired normal 后继版本的 wall 增量 $\Delta_i=T_{i-1}-T_i$；同收益只记一次。下表是凑到端点的**规划分摊**，不是经 profile 证实的改动收益。某步少省可在别处补，不许降精度/缩输入/把 pos/s 写成 tok/s。

| 次序 / 更改 | K1 普通时钟验收分摊 | K8 target 普通时钟验收分摊 | 检查/停止条件 |
|---|---:|---:|---|
| 0 固定 L4 | 88.763 | 301.834 | 冻结所有样本与 baseline |
| 1 L7 数据就绪，而非逐包 fence | −12.000 → **76.763** | −15.000 → **286.834** | pack/send/return 事件，核实际 bytes 与 wait；head 回执单独消融 |
| 2 L5 静态 per-layer/per-width placement | −24.000 → **52.763** | −62.000 → **224.834** | CPU 是最大 profile 桶；若完全靠暴露 DDR 服务，24/62 ms 需少约 **305/789** panels/轮；GPU 新负载和 CPU compute 需实测；不拿 hit rate 代替 wall |
| 3 L7 批 MLA/投影 + 真实可藏的 shared/AIO | −19.429 → **33.333** | −61.167 → **163.667** | K8 此缺口大于整个 MLA 桶，必须有 projection 等净收益或上一步超额；K8 达 30 前提是实测 $C\ge5,d\le3$ |
| 4 低 union/adaptive width + 真实接受 | K1 不作 60 默认路径 | 再 −66.667 → **97.000**，同时 $C\ge6,d\le3$ | bytes、CPU 调用、stall 同时过线；更短宽度重算 $C$ 和预算 |

L4 layout **38/100/374 experts/层**，省掉 ViT+DFly **2,210,968,560 B**；仅把 DFly **1,277,709,840 B** 权重放到一张同预算卡，就相当于至少 **351** 个 resident slots（均分约 8.56/层），另有 workspace/KV。E2E 先重新装箱，保持 768 MiB/device 和 2 GiB host 守卫并核物理占用。静态 placement 按层优化真 union hit 与三站 max-plus，而不是先把 100 个热专家都塞 VII 再无视其 HBM 负载。

**将规划换成实测。** AB/BA 同输入/宽度/输出/布局预算/CPU affinity；粗粒度 host timestamp 加同设备 event，不能跨 GPU 时钟相减。始终保留无附加 fence 的 normal clock；逐轮记 exact rows、placement version、CPU $U,N,m$、两向 transfers/bytes、ready/wait、Engram hash→ready、parity、commit 和 p95。无 DDR counters 就报逻辑字节及校准线，不改名物理。profile wall 容易拆项但不能替代最终时钟。

## 2. 在线热专家：租约、搬运账与低后悔的适用域

**单 panel 的实际预算。** $b=3{,}649{,}536$ B。VII Gen3×16 的 128b/130b 线码上限约 15.754 GB/s，纯 payload 约 **232 µs**。L1 64 MiB pinned **14.1751 H2D / 14.2759 D2H GB/s** 对应 **257.46 / 255.64 µs**；245 µs 要约 14.90 GB/s，只是乐观 copy-only 目标。无旧 RAM 镜像时需将 victim 原字节退回，不能把它改成未来 SSD 同步 miss；顺序双向 copy 约 **513 µs** 外推。四段 pack/scale、pageable staging、目录更新和混载另测。H2D 读 $b$ host bytes、D2H 写 $b$；同时传也争 DDR，不能把空载带宽分别满额发放。

**给 L5 的操作规约。**

1. 冻结 G0 和 VII 的稳定热核，先给 VII 每层 **2–4 个租约槽**，全机同时最多 **一 panel copy**。旧 epoch 中 victim 仍可用；D2H 到 spare host backing（已有镜像可免），candidate H2D 到 spare VII。两份都 ready 才能在 target transaction 边界换 host map、device ExpertView table 与 generation，旧引用全部退休后释放原槽。失败/迟到保旧 epoch，**不阻塞 target 等晋升**。L4 [`PlacementFn/RouteFn`](../../engine/target/target.hpp#L11)、[routing 构造](../../engine/target/routing.cpp#L89) 是构造时布局、借用的 trace 指针，不是安全在线换表。
2. 发起时不仅 DDR token bucket 有额度，还需已校准安全空窗 $W$：$B_{\rm prom}^{DDR}+B_{\rm stage}+B_{\rm guard}\le\int_W\beta_{\rm idle}(t)dt$，且空窗超过不可抢占 DMA 的 p99 加发布 guard。目标队列涨、Engram deadline 临近、短窗口就停；无空窗**零晋升**，低优先级 stream 不是实时隔离。全 41 层各换一个已需 **149.631 MB** H2D（大包约 **10.56 ms**，不含退场）；不能许诺十来 token 内换全库且不争。配对关闭/开搬运，确认 CPU cold service、实测物理 traffic 与 p95 ITL。
3. 买的是未来**唯一 panel 复用**，不是现在 miss。先用完全暴露的单 panel DDR 参考 **78.58 µs**：支付 0.257/0.513 ms 至少需 **4/7 次净 reuse**；若真实临界节省 40 µs 则 **7/13 次**。净值需扣 victim 回冷、GPU hot 增负载及 staging；一个 K8 block 中 expert 被 6 行选中也只少一次 cold read，计算次数另记。[L2 已否决逐 miss H2D](../../GRAVEYARD.md)，不是对后台迁移的否定。
4. **原始权重无损不等于输出位一致。** Placement 会改变不同设备 FMA 和部分和成员；即使保持 `G0+(VII+CPU)` 相加式也会 regroup。严格采样要执行同目标算术和规范归约，或证明分布完全不变；若需要逐 expert 回传以保顺序，要重算字节。只能做到固定 fixture greedy/误差阈值时明确标注，不把它叫抽样等价。

**EWMA 提名、留出确认、带成本滞回。** 41×512 个 FP32 分数仅 **82 KiB**，直接用 exact counters；Count-Min 至多服务多租户提名，有碰撞就用原真数确认。取 $X_{t,e}\in\{0,1\}$ 为专家在该层本轮真实验证 union 是否出现（**含 hot**，以便估 victim），按 domain/phase/width 冻结观测口径；另记 committed/rejected、$m_e$、物理重复读。同轮 sibling 不是独立样本。短 EWMA $\hat p_t=\gamma\hat p_{t-1}+(1-\gamma)X_t,\gamma=2^{-1/4}$，10/20 次观测后旧水平残留 **17.68%/3.125%**，仅作提名。近/远窗口差可唤醒确认，不 reset 全热核。估计稳定期至少再有 $H$ 轮，仅当 $H\,g_{\rm lo}(e,f)>K_{\rm move}+\mathrm{margin}$ 才换（$g_{\rm lo}$ 是扣 victim 的净临界收益或同单位字节代理，不能混用）。加最短 lease、反向冷却和独立确认；搬运不可得时沿用旧表。

**可证明的条件性低后悔。** 给定可动区 $M$ 个专家、$m$ 个 slots，固定观测策略的一个阶段里 $X_{t,e}\in[0,1]$ 的条件期望恒为 $\mu_e$；i.i.d. 足够，同轮跨 expert 不必独立。收益代理是 $b\sum_{e\in H_t}X_{t,e}$。用确认段样本均值而不是 EWMA 建证书；若检查到第 $N$ 轮，
$$
u_n=\sqrt{\log(2MN/\delta)/(2n)},\qquad
|\hat\mu_{e,n}-\mu_e|\le u_n\quad(\forall e,\ n\le N)
$$
以概率至少 $1-\delta$ 同时成立（Hoeffding+union bound）。只换 $\hat\mu_e-\hat\mu_f>2u_n+\theta$，其中 $\theta$ 以相同单位覆盖搬运成本（例 $K_{\rm move}^{\rm byte}/(bH)$）。好事件上真增益严格超过 $\theta$，稳定期反向 swap 不会通过。若 top-$m$ 边界差 $\Delta>\theta$，$4u_n+\theta<\Delta$ 后，经验 top-$m$ 正确，任一漏掉的真 hot 对错占的 victim 都达标（提名保底全表比较）。足够样本 $n_0>8\log(2MN/\delta)/(\Delta-\theta)^2$。若有 phase reset/已证检测延迟 $d_{\rm det}$，此后**至少**每轮 $\nu$ 次可准入搬运且发布滞后 $d_{\rm pub}$，则至多再用 $\lceil m/\nu\rceil+d_{\rm pub}$ 轮清错槽。与同区段静态最优字节收益比，若单轮最大差 $B_{\max}\le bm$，期望后悔上界
$$
B_{\max}\min(T,n_0+d_{\rm det}+\lceil m/\nu\rceil+d_{\rm pub})
+\mathbb E[\textstyle\sum_{\rm swaps} K_{\rm move}^{\rm byte}]+\delta B_{\max}T.
$$
对有限稳定阶段分配各自 $\delta$ 并相加；固定正间隔、$\delta$ 随 $T$ 递减时学习项对数增长。它约束**重配代理**而非实测 wall，不是对任意切换的动态后悔。两专家、一槽、下一 token 独立均匀，在线对免费预知换入的 oracle 平均仍错一半；若无 DDR 空窗，$\nu=0$ 根本无适应保证。

**10–20 token 快道。** 对先提名的少量配对，用之后的 $Y_t=X_{t,e}-X_{t,f}\in[-1,1]$，检验 $H_0:\mathbb E[Y_t|\mathcal F_{t-1}]\le\theta$。预先选 $0\le\eta\le1/(1+\theta)$ 后，$Z_n=\prod_{t\le n}(1+\eta(Y_t-\theta))$ 在零假设下是非负超鞅：乘子非负且条件均值 $\le1$。用 [Ville 界](https://arxiv.org/abs/1808.03204)，同时 $J$ 个确认的门为 $J/\delta$；反复提名要分配 alpha budget，不复用该次提名样本。例 $\theta=.10,\eta=1/1.10,\delta=.01$ 且连续 $Y_t=1$，$J=2/64/512$ 需 **9/15/19** 个观测；弱信号慢很多。这既不是未来 phase 长度保证，也不能把 K8 的 8 行当 8 个独立观测。**强信号、剩余 $H$、copy 空窗、发布全部满足**才可能在 10–20 token 内换少数槽。L5 先冻结 width/同 rows、录 EN→C++→math/中文、静态与短突发 control，比较 static/LRU/EWMA/确认+quota 的换入废弃率、净 bytes 与 p95；放开自适应 width 后 union 分布会随策略改变，不能无条件套证明。本机未测到该适应时限。

## 3. 验证优化“概率质量/新增冷字节”，不只优化深度

### 3.1 Observable vs oracle：给枝定价，不假装事前知道真 routes

节点 $v=(\mathrm{parent},\mathrm{token})$，根是 pending anchor。选集 $S$ 必须祖先闭包，$|S|\le8$ 是现行数预算，K8 本身不支持树。令 $C_{\ell v}$ 为此层真实命中的 RAM experts，固定当轮 placement epoch。同层一次 panel batch 的成本：
$$
U_\ell(S)=\bigcup_{v\in S}C_{\ell v},\quad
B(S)=b\sum_\ell |U_\ell(S)|,\quad
\Delta B(v\mid S)=b\sum_\ell |C_{\ell v}\setminus U_\ell(S)|.
$$
不同层同 ID 不是同一 panel。新增 12 冷 panel 若是**全模型合计**，即 **43.794 MB ≈0.943 ms** DDR 参考；若是**每层**加 12，则全模型 **1.796 GB / 38.66 ms**。零新增不免费：命中 expert 仍算每行 activation，attention/iHC/Engram/head、GPU hot 也要跑，现核 `m=3→4/5…7→8` 有 padding。分波次若有重读，按各波实际 union/reloads 计，不把全树 union 当准确物理字节。

**真实后缀对照。** L4 `golden.T2kJaA/extended.npz` 是 L0 13-token teacher 回放，logits hash 与 ledger 一致；只带 **L41** routes。后 8 个正解 ID 在 L4 `0..137` hot 下，冷 calls **[11,10,12,9,8,12,12,10]**，边际新冷 **[11,7,8,6,2,8,6,3]**，union 前缀 **[11,18,26,32,34,42,48,51]**；84 次调用覆盖 51 panels，34 个仅出现一次。这不是全模型树、生产 hit 或 AL。L4 原始 L1/L2 route bin 只有 **5 行 prefill**。让 L5 用 `RouteFn` 收真全层 verify trace（落盘在计时外），再采 sibling counterfactual。

**在线信息边界。** 真 $C_{\ell v}$ 取决于前层 residual + 本层 attention/router，选枝时还不可知。用真 routes 是离线 oracle；线上用 cheap probe/短期 phase/提案特征构造联合场景 $(\hat C,\hat\rho)$，校准 union 误差与尾部。$E[|U|]=\sum_e(1-P(e\text{ 从未被触达}))$；共享 prefix 的 siblings 不默认独立。误差只影响**付多少时间**，不替换真实 top-16。若看到真实某层 route 才砍枝，要移除 descendants，前几层和 I/O 是 sunk cost，重算剩余 DAG，不跳过 target 回退。

### 3.2 精确验证与随机采样：树可以偏，目标抽样不可以

**Target-first 树。** 在抽本位置的 target 随机数前选定树，来源不限（suffix、DFly、路由预测）。只从当前真实 prefix 的准确 logits 按生产 sampler 采样（同温度/top-p/约束/历史惩罚，greedy 用原 tie-break）。抽到已验证 child 就沿该 child 继续并复用 state；抽不到也**照常发出真实 token**作为下一 pending，停止本树；到叶同理用叶 logits 出下一 pending。EOS/长度按原契约，不把概率 renorm 到候选集合。持久化 pending anchor + matched nodes 的缓存，未 materialize 的新 pending 留下一轮，勿重复计 token。**证明**：条件在已生成历史、已选树、已耗 RNG，每步发出的 token 都按原 $p(\cdot\mid prefix)$；命中只改变缓存与停止时机，逐步归纳得到原分布。同 RNG 消费、同数值实现可对拍 seed；不同精确采样算法未必逐 seed 一致。

令 $\rho_{\rm root}=1$、$\rho_v=\rho_{\rm parent}\,p(\mathrm{token}_v\mid\mathrm{parent\ prefix})$。固定树中，在未碰 EOS/长度边界时到达 $v$ 的概率为 $\rho_v$，故 $R(S)=1+\sum_{v\ne root}\rho_v$（EOS/长度按实际指示量修正）。同父兄弟互斥，祖孙不是独立。Greedy 表里该值为 0/1，真正决策时还看不到 target，需用校准生存率，不拿 DFly `p_conf` 当条件接受概率。

**与拒绝采样的分界。** 单链确实从已知 $q$ 采样时，标准 $\min(1,p/q)$ 与拒绝后归一 $(p-q)_+$ 的 [精确算法](https://proceedings.mlr.press/v202/leviathan23a.html) 仍有效。先确定允许集 $A$ 再从 $q_A=q(\cdot\mid\cdot\in A)$ 抽，可以用实际 $q_A$；**先抽再按预测 union 丢枝、或在 sampled tree 里重挑 winner，不能再用旧 $q$**。多个 siblings 也不是独立拒绝试验。用 target-first 回避联合 proposal law；单 draw 匹配率 $\sum p q$ 可能低于最大耦合的 $\sum\min(p,q)$，不是胜过拒绝法的接受率保证。先 verified-prefix/greedy，再测 target-first sampling 与标准单链，勿混搭分布。[SpecInfer](https://arxiv.org/abs/2305.09781)、[Sequoia](https://arxiv.org/abs/2402.12374) 提供树和硬件代价的机制对照，其接受/墙钟不外推。

### 3.3 可解的小最优问题：闭包 + union bitmask + 参数价格

$T(S)$ 计 draft/scheduler、per-node 固定算子、CPU $f_\ell(U_\ell,N_\ell,\mathrm{hist}(m))$、两卡 hot/搬运及 join 的真实 DAG。$B(S)$ 是加权覆盖的**单调次模**函数（边际随集合增大下降），$T(S)$ 未必是：瓶颈换站、分波重读、padding、缓存峰值都可变。比较 $\mathbb E[R]/\mathbb E[T]$，不是平均每轮比值。在有限候选 bank 上解
$$
\Phi(\lambda)=\max_{S:\ \mathrm{closed},\ |S|\le V_{\max}}\mathbb E[R(S)-\lambda T(S)].
$$
$T>0$ 时最优比值是 $\Phi=0$ 的根，由 $\mathbb E[R]-\lambda\mathbb E[T]=\mathbb E[T](\mathbb E[R]/\mathbb E[T]-\lambda)$。41×512 bitset（编号编码层）、≤15 个候选含根时最多 **16,384** 个 subset；枚举加闭包/row/cache/DMA 限制。实际线上给明确 scheduler 时间预算，增量 OR+popcount 或有上界分支定界，先扫嵌套 prefixes + 少量 single fork，超时退已打分最佳链。只在 bank 与代价/概率完整准确且枚举完成时宣称有限问题最优；预测耗时错不会改变精确 target。

追加叶 $\Delta R>\lambda\Delta T$；在 **60 tok/s**（`.060 token/ms`），期望多 **0.25 token** 的枝只值 **4.17 ms**。贪心反例：根 $R=1,T=10$ ms，余两槽；A 的质量 .22、新增 1 ms；B/C 各 .39、各自新增 4 ms，共享 panel，两者一起仅增 5 ms。先选 A 再停是 **110.91 tok/s**，B+C 为 **118.67 tok/s**。因此既不是逐枝最大深度，也不是逐枝局部最便宜就能取到最优。

**实现顺序与保真门。**

- 首版仅 exact chain 扫 `V=1/2/4/6/8`，suffix 优先查，只用已提交历史、精确比对。已付 draft 再做二段，只给尚未发生的工作定价。DFly 若到 **2–3 ms** 再尝试单 sibling，优先 union 重合。DFly2.1 LC 后续槽依赖 previous token；换 sibling 后，原链的 LC logits/置信度不能直接当新枝条件值；在 [L6](../../control/briefs/L6-dfly-sub3ms.md) 与 [Wave 3](R2-wave3-topology-and-spec.md) 合同下另计 sibling descendants 的实际 draft 工作。suffix+DFly 可按完整 prefix 合 trie，不按相同 token 跨 parent 复用状态。
- **树不等于 DFS flatten 后调 `append`**。[L4 缓存与 index](../../engine/target/target.cpp#L24) 线性追加并按四行 pool；flatten 会让兄弟偷看 KV/IndexPool 或污染 RoPE、SWA 和 hash。pos=committed length+depth（按 anchor 约定），KV 可见集=committed+ancestry；RoPE 用逻辑 pos，SWA 以该行位置裁窗，DSA 的每个已完成组都是**同路径**的 4 个位置（含跨 committed/tentative 的组），当前组只展开该 query 允许的祖先行。Engram bigram/trigram 按该路径读之前 IDs；canonical 物理槽、DSA group 和 selected IDs、DFly taps/capture 都按 lineage 隔离。
- 先用串行精确 reference 对拍每个 root→leaf，再做 physical scratch slots/ancestry gather 与真实 row mask。同层 MoE 仅共享 weights，按每个 node 真实 $z$ 计算，不串 activation/sum/cache。发布仅持久化命中路径，未命中 pending 无 cache；拒绝枝的 Engram/IndexPool/SWA/DFly 状态不能泄漏。验每 node logits/routes/KV 与独立 prefix，跨 DSA 真 rank >2048、4 行组/SWA wrap、accept=0/满接收、EOS、多轮 rollback，再比 fixed-seed sampler。短 K8 replay 不是树验收。
- 用同 prompt/seed 测 $C,T$、真 union/reloads、hot 拥塞、CPU $N$、拒绝枝 bytes 与 p95。若不胜**已经做 union pricing 的最佳 prefix**或抬高长尾，默认保留 prefix；不因树看起来能多提案就给它抢当前 L5/L7 的 30 tok/s 路线。

## 4. CPU 复算入口与交接

这是有限小 bank 的确定性参考，只用给定 branching probabilities 和理想 panel 代价，不模拟 L4 tree forward。`base_ms` 不含行，`row_ms` 含根，价格单位 tokens/ms；panel mask bit 为 `512*layer+expert`。

```python
from math import ceil, log

PANEL = 3_649_536


def best_tree(nodes, cap, price, base_ms, row_ms, panel_ms):
    # Topological entries: (parent_index, conditional p, cold panel mask).
    assert 1 <= cap <= 8 and 1 <= len(nodes) <= 15
    assert nodes[0][0] == -1 and nodes[0][1] == 1
    masses, child_p = [1.0], [0.0] * len(nodes)
    for i, (parent, p, mask) in enumerate(nodes[1:], 1):
        assert 0 <= parent < i and 0 <= p <= 1 and mask >= 0
        masses.append(masses[parent] * p)
        child_p[parent] += p
    assert max(child_p) <= 1 + 1e-12
    assert nodes[0][2] >= 0 and base_ms + row_ms > 0
    assert min(price, row_ms, panel_ms) >= 0

    # (score, selected-node bitset, expected committed tokens, time)
    best = (-float("inf"), 0, 0.0, 0.0)

    def subsets(i, selected, union, reward, count):
        nonlocal best
        if i == len(nodes) or count == cap:
            time = base_ms + row_ms * count + panel_ms * union.bit_count()
            cur = (reward - price * time, selected, reward, time)
            if cur[0] > best[0]:
                best = cur
            return
        subsets(i + 1, selected, union, reward, count)
        parent, _, mask = nodes[i]
        if selected & (1 << parent):
            subsets(i + 1, selected | (1 << i), union | mask,
                    reward + masses[i], count + 1)

    subsets(1, 1, nodes[0][2], 1.0, 1)
    return best


def confirmation_rounds(j, delta=.01, theta=.10):
    return ceil(log(j / delta) / log(2 / (1 + theta)))


if __name__ == "__main__":
    bank = [(-1, 1, 0), (0, .22, 0), (0, .39, 7), (0, .39, 7)]
    print("Union choice (score/mask/C/T):", best_tree(bank, 3, .114, 9., 1., 1.))
    print("Strong paired shifts (observations):",
          [confirmation_rounds(j) for j in (2, 64, 512)])
    print("H2D VII L1-equivalent (us):", PANEL / 14_175.1)
```

**本轮复核。** 16 个独占时钟桶、两种 PCIe 字节总量、9 行预算均由原 JSON/原口径交叉核对；L41 八行 union 由已存 NPZ 复算。文中 Python 已执行，384 组候选 bank 对独立枚举及最优比值根，48 组树对 81 条精确有理数采样路径；强配对阈值、把候选集合误作采样支持和 flatten sibling 的负例均核过。未执行任何真实 GPU tree 或在线晋升。

**交付门。** [L5](../../control/briefs/L5-expert-trace-and-hotset.md) 给真实 domain/width route、冷 union 与混载 DMA；[L7](../../control/briefs/L7-spec-e2e-and-sync-kill.md) 先同钟 normal 消融与 greedy/spec state；[L6](../../control/briefs/L6-dfly-sub3ms.md) 换入实际 64/2048 history 分桶 draft p50/p95 和 rollout 接受率。实测/失败按 [Charter](../../CHARTER.md) 记录 ledger/Scoreboard/Graveyard。仍缺 normal 事件分解、真实域/宽度 routes、DDR/PCIe 混载 p99、DFly-ready 装箱、tree kernel 的 parity/acceptance。本次算式与小回放不填成 GPU 实测里程碑。

## 公开来源

- [SpecInfer：token tree verification](https://arxiv.org/abs/2305.09781) · [Sequoia：hardware-aware tree optimization](https://arxiv.org/abs/2402.12374) · [Leviathan 等：精确 speculative sampling](https://proceedings.mlr.press/v202/leviathan23a.html)。
- [Howard 等：Time-uniform Chernoff bounds via nonnegative supermartingales](https://arxiv.org/abs/1808.03204)。来源用于方法和置信界，不作同机测量。
