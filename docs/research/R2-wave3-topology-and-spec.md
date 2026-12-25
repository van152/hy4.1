# R2 Wave 3｜三站拓扑、Zen 2 多行 panel、Suffix + DFly

**2026-12-25 CST｜Hy4.1-flash-INT4，oak-direct，单请求 steady-state。** [Wave 2](R2-wave2-breakthroughs.md) 已在 main；本轮只读 132 个 safetensors 的头、源码和 ledger，本地运行 CPU 算术/对照。没有在 oak-direct 跑模型、GPU 命令或构建。L0/L1/L2 有 oracle、装载和 kernel 实测；**没有已核验的全模型 decode tok/s 或生产 suffix 接受率**。下文的「最优」指给定布局、路由和事件成本时可证明的最优，不是假定某张卡永远最快。

**给 Wave 3/4 的建议：** 先用 **A0（9070 XT 主干、VII 热专家、CPU 冷专家）** 接通完整引擎；把 **B25（在第 25 层前切开，embedding 只放尾卡）** 做成必须测的对照，而不是因为「跨一次」就直接替换。CPU 保持现有 expert-major，再针对真实 `m=3/5/6/7` 和低冷并集做精确行数及 CCX 调度。Suffix 首版走**先查、命中则可绕过 DFly，但必须经原 target 验证**；先用 ≤8 行、可回退的链，拿到实际冷字节和提交率才延长。

## 1. 拓扑：把“跨卡次数”和“卡在哪条依赖链”分开

### 1.1 边界和显存账

[实机 L1 ledger](../../control/ledger/L1-memory-tier-loader.json)：pinned 64 MiB 单流测到 GPU0 H2D/D2H **6.5056/6.5624**、GPU1 **14.1751/14.2759 GB/s**，DDR 顺序读 **46.4443 GB/s**，单向 memcpy 20.2017 GB/s。这不是小包速率、全双工或可同时获得的吞吐。GDDR6/HBM2 **640/1024 GB/s** 是显存标称峰值；两 GPU 无直连 P2P，跨卡走 pinned host。L2 的 FP8、MLA 和热 MoE 不按峰值排序（§1.4）。

[R1 的同机只读父链审计](R1-wave3-pcie-and-serving.md)进一步定位：9070 XT 的 CPU 路径最窄是 **X570 Gen4 ×4**（不是卡内显示的 Gen5 ×16），VII 是 CPU 直连 **Gen3 ×16**。每向线码上限约 **7.877 / 15.754 GB/s**，所以 24 KiB 状态的两跳纯线码下限约 **4.68 µs/行**；下表的 5.479 µs 是由 L1 实效速率外推的带宽项。RAID 的一条 NVMe 与 9070 共 X570 上行，读盘与 G0 D2H 会争同一方向的 uplink；将同向字节放进同一资源约束，不能把它们的空载带宽相加。**不以换槽或驱动改动为本轮方案**；换位会让 VII 丢宽链路，需另行停机和复测。

逐 shard 只读头，按每 tensor 的 `data_offsets` 对上 index：共 **2,213 张量、215,391,551,556 B**，其中原 INT4+scale expert **76,611,059,712 B**（每个 **3,649,536 B = 3.480 MiB**），四张 SSD Engram 表 **126,721,231,872 B**。其余 **12,059,259,972 B = 11.231 GiB** 分成下列互斥驻留项；Engram 小投影算在对应层。**42 层实际是 12 DSA + 30 SWA，层 0 dense，41 MoE。**

| 张量组 | 实际 GiB | 建议归属 |
|---|---:|---|
| 42 层的固定权重（含 iHC、shared、routed latent 进出投影、Engram 小权重） | 7.788935 | 按 layer owner，router 和 shared 跟主干 |
| target embedding `[120832,3072]` BF16 | 0.691406 | A 在 owner；B 可单份或双份 |
| target lm_head + 主干末尾张量 | 0.691595 | 放尾卡；与 embedding **不**绑权，采样/greedy 尽量就近 |
| ViT | 0.869165 | 固定预算保留；B 按 GPU0，文本 worker 若确实不加载则另报 |
| DFly 私有权重 | 1.189960 | 5 个 dense block 各 168,204,480 B，余 436,687,440 B 含 LC/私有 head 等；**没有额外的 target embedding 权重** |

A0/A1：全部 attention/KV/IndexPool/iHC/DFly 留在 owner（A0=9070 XT，A1=VII），另一卡只跑以 resident experts 为主的工作；照样有跨卡 **MoE** 桥。B(M)：GPU0 拥有层 `[0,M)`，GPU1 拥有 `[M,42)`，每层 GPU 专家**只在本层 owner**。允许远端借专家是 B+borrow，计数与 B 不同。B 的 page allocator、SWA ring、IndexPool-owned groups 跟层走，**不迁移历史 KV**。

[model spec](../model_spec.md#dfly21-conditional-block) 和 [固定版 vLLM DFly][vdfly] 给出五个 reuse tap `[25,29,33,37,41]`，末尾 capture、私有 head 与逐槽 LC 有位序约束。对 B，设全 drafter 在 GPU1，**M≤25 时五个 tap 和最终 capture 都在本地**。LC 每槽读 target `E(previous)`，所以推荐 B25 **将唯一一份 E 放 GPU1**：target 入口多转发一次 *embed 后、展开 iHC 前* 的 3072 宽向量，但 draft LC 不必逐槽跨卡找 embedding，也不复制 0.691 GiB。对照是两卡各留一份 E，少前向一次小 hop，多占显存。若保持 E 独占 GPU0 而每槽远程查，必须逐次计入 LC 的串行往返；不作默认。ViT / media 改动独立对拍。若 worker 明确永久不跑 DFly，B 可把唯一 E 放入口并省这一跳；不能用它的启动时间代表 DFly-ready 的同一放置。

当 M>25 且 draft 不拆时，远端 tap 数为 `count(t<M)`。若每 tap 复制选中的 2,048 项，BF16 latent+RoPE 约 **2.25 MiB/tap**（ID/页/掩码等另算），按 L1 速率 GPU0→host→GPU1 单向服务约 **0.526 ms/tap**。只复制真选中行，且是**每次 draft**而非每个 verifier row。另一选项是 draft 按 tap owner 分两段：KV 留原地，需反向传 target capture，再正向传一次 7×3072 的 BF16 draft hidden（约 **9.59 µs** 的带宽项），另处理 E(a/mask)、LC 所在卡以及两端事件/缓冲。capture 是前轮已提交状态的快照，不能读 tentative suffix。是否值得拆 draft 取决于实测小包与 capture parity。

**精算容量。** 从 L1 每卡物理总量扣该次 `sampled_peak−payload`，得到名义可安排 payload **15.624/14.878 GiB**；这是快照估计，不是当前可用量。再分别保留 **0.75 GiB/卡** 给新 workspace/安全带（与实际 `min(sysfs, HIP)` 重核）。用 BF16 紧凑 KV；DSA 每层 $1152n+256\lceil n/4\rceil$ B，SWA $1152\min(n,512)$ B，index tails、页与 graph 工作区从 reserve 支付，实测超则提高。若 host 能给 **56.00 GiB 纯唯一专家**，则
$$
Q_g=\min\!\left(L_g\,512,
  \left\lfloor\frac{V_g^{\rm payload}-F_g-KV_g-S_g}{b_e}\right\rfloor\right),
\qquad (41\cdot512-Q_0-Q_1)b_e\le R_{\rm unique}.
$$
$L_g$ 是可放 experts 的 MoE 层数（A 两卡均可为所有层放；B 是 $M-1$ / $42-M$）；有负剩余直接判 infeasible。算例不含额外完整副本、不能拿总显存掩盖单卡或空层分配。GPU 独占的专家若要换出需真实主存空间，不能隐式留镜像。

| 拓扑 / E 策略 | 8 Ki context：GPU0/GPU1 专家数 | 8 Ki：GPU 专家 / RAM 专家 GiB | 128 Ki：GPU 专家 / RAM 专家 GiB |
|---|---:|---:|---:|
| A0（9070 主干） | 1,034 / 4,156 | 17.640 / 53.709 | 15.968 / 55.382 |
| A1（VII 主干） | 4,376 / 814 | 17.640 / 53.709 | 15.971 / 55.378 |
| B25 两份 E | 2,490 / 2,496 | 16.947 / 54.403 | 15.278 / **56.072，超 56** |
| B25 单份 E（尾） | 2,694 / 2,496 | 17.640 / 53.709 | 15.968 / 55.382 |
| B33 单份 E（尾） | 2,256 / 2,934 | 17.640 / 53.709 | 15.971 / 55.378 |

B25 单份的固定块 GPU0/GPU1 **5.641/5.590 GiB**，128 Ki KV **1.049/0.749 GiB**。枚举 $1\le M\le41$，同预算下 B-tail-only 可行 cut 在 **8 Ki 为 7–37，128 Ki 为 8–36，1 Mi 无解**；B25 到 1 Mi 需约 **67.849 GiB** RAM 专家，A 的单 owner 放不下固定块加 KV。这是**重新分配 expert 的预算模型**，不是 L1 原有 26/101/385 每层 prefix 已跑 128 Ki；后者装载后物理剩余只有 **0.769/0.803 GiB**（无 KV）。单份 E 的 B 在总容量上几乎不亏，但专家必须在本层 owner，能达到的命中率仍可能不同。8 Ki 的 B25 单份 vs 双份多 204 个 slot；若均匀 K1 且 CPU 首次 panel 完全暴露，期望少读 $204/32=6.375$ 个 panel，按 L2 拟合约省 **0.539 ms/行**。这是额外 embedding hop 的比较预算：新 slot 没命中或 CPU 藏在别的分支后，其节省可以是零。

### 1.2 精确计数：分 DMA legs、主机等待和跨卡张量依赖

记 $K$ 是**一次实际 verifier 的 target 行数**，不等于最终提交数；anchor 约定见 Wave 2。每层 $c_\ell$ 表示 CPU 有任务，$r_\ell$ 表示非 owner GPU 有任务，$u_\ell=c_\ell\lor r_\ell$。取可直接实现的 batching：同层非本地输入共用一次 owner D2H；remote 从 pinned 区收 H2D，CPU 同时开始；remote 返回 pinned，再同 CPU 结果一并 H2D 回 owner。只在数据依赖上等，**不为每个 expert 发一套 HIP sync**。

- **A：** 每 MoE 层 D2H、H2D 各 $u_\ell+r_\ell$ 次。总 legs $2\sum_\ell(u_\ell+r_\ell)$；host 必须看到的 ready 转折是输入一次、remote 返回一次（若有），owner combine 再等回程和 local。两站都活跃的极端是 **164 legs/round、41 层 MoE 依赖 barrier**，无跨卡 KV/主干 state；仅 CPU 时为 82 legs。当前 [L2 bench](../../engine/kernels/bench_hybrid.cpp) 第 81–99 行每个这样的样本是 **4 copies、3 次 `hipStreamSynchronize`**；实际引擎可以换成 events/stream 依赖，不能删除真实数据依赖。严格 parity 时回传按 slot 的 FP32/BF16 结果，在 owner 依 oracle 次序 combine；L2 的 host 部分和不能保证逐位一致。仍可一包，但回传 payload 变大。
- **B（CPU + owner local experts）：** $2\sum c_\ell$ legs，加 cut 的 **2 legs**（GPU0 D2H → GPU1 H2D）。CPU 全触达时为 **84 legs/round**，其中真正跨卡的 backbone state **仅一次**；不是全图只等一次。单份 E 在尾卡再加 **2 legs**、一次 GPU1→GPU0 小 embedding hop，得到 **86**。尾端采样后向宿主回少量 IDs，下一轮向入口/embedding 卡发 IDs（**不是**返整个 logits/KV）。这个反馈最小 1 回 1 发，若与提交/输入上传共用不重复算；DFly 选中 KV/capture、Engram 送达、初始化另外入账。
- **不要把 $h$ 当成省了同样比例的事件。** 当前 VII 每层持有 101 专家，独立均匀 top-16 时，整轮 GPU1 不受调概率 $\left[\binom{411}{16}/\binom{512}{16}\right]^K$。A0 期望远端 expert 活跃层数 $K=1$ 已 **39.85/41**，$K\ge4$ 近乎 41。L5 直接数 $r_\ell,c_\ell$、有用行与显存集合；命中率高也可能触发几乎每层消息。

取整行 BF16 latent（每站每行 **3,072 B** 输入 / 输出，另计 IDs、gains、slot 元数据），cut 用四流 iHC hidden **24,576 B/行**，单份 E 入口 **6,144 B/行**。若 oracle transport 要 FP32，这些 payload 均加倍。定义 $\tau_{0\to1}(B)=a_{0,D}+B/\beta_{0,D}+a_{\rm bounce}+a_{1,H}+B/\beta_{1,H}$，$a$ 为小包/事件固定成本，要用真实 stream/CPU 并发做 3/6/24/48/96/192 KiB 的两向 ping-pong。下表是 L1 大包速率代入的 **payload 服务项**，各 DMA 相加的列**不是**实际 wall 或绝对物理下界；GPU1 回传可和 CPU 重叠。

| $K$ | CPU 往返从 G0 / G1，每层 µs | cut G0→G1 µs | A 全触达 legs / BF16 总 MiB / 服务 µs | B25 双 E 全触达 legs / 总 MiB / 服务 µs |
|---:|---:|---:|---:|---:|
| 1 | 0.940 / 0.432 | 5.479 | 164 / 0.480 / 56.26 | 84 / 0.287 / 35.39 |
| 4 | 3.761 / 1.728 | 21.915 | 164 / 1.922 / 225.05 | 84 / 1.148 / 141.56 |
| 8 | 7.523 / 3.455 | 43.830 | 164 / 3.844 / 450.09 | 84 / 2.297 / 283.11 |

B25 的 CPU 来回是 **24 层 G0、17 层 G1**；单份 E 每轮再加 $2\times6144K$ B 的总服务和 **$1.375K$ µs** 带宽项。往返都走共享 DDR，不能把该表两卡速率相加当作 host 专家上传预算。表的 legs 是**每包一轮**；每实际 target 行摊销除 $K$，每**提交** token 摊销除实测 $C$（随机轮用 $\sum N_{\rm legs}/\sum C$，不可除固定 8）。

### 1.3 全层时间下界与最优性证书

设 $P_\ell^g(K)$ 是 owner 直到 FFN 输入（含未隐藏的 Engram、MLA/SWA/DSA、iHC），然后 router 与 latent 输入投影。以 dispatch ready 为零点，$G_\ell$ 为 local routed 完成时刻，$C_\ell$ 为 CPU 计算，$H_\ell$ 为 remote GPU 计算，$Q_\ell$ 为 shared FFN 完成相对时刻。一种逐层 barrier、共用 pinned 包的乐观式（无资源争用）是
$$
B^A_\ell=t_{\rm in,owner}+
 \max(C_\ell,\ t_{\rm H2D,worker}+H_\ell+t_{\rm D2H,worker})
 +t_{\rm out,owner},\qquad
B^B_\ell=t_{\rm in,owner}+C_\ell+t_{\rm out,owner}.
$$
空分支置零；没有非本地需求时 $B_\ell=0$；另加 host merge/strict-slot gather 串行项。若 routed reduce+latent up 耗时 $R_\ell$，shared 与 routed 只在最终合并相依，则
$$
T_{\rm round}\ge T_{\rm embed}+T_{\rm draft}+T_{\rm cut}+T_{\rm extra}
 +\sum_{\ell=0}^{41}\!\left[P_\ell^g+
 T_{\ell,\rm dispatch}+\max\{Q_\ell,\ \max(G_\ell,B_\ell)+R_\ell\}+T_{\ell,\rm post}\right]
 +T_{\rm head+commit}.
$$
这是单轮**逐层 barrier** 的依赖下界；draft 仅在已证明可重叠时才能移项，dense 层用自身 FFN 而非 routed 公式；shared 若先于 dispatch 发车，$Q_\ell$ 要用相对 finish 修正。标注 resource edges 的 max-plus 回放 $F_j=d_j+\max_{i\in \mathrm{deps}(j)}F_i$ 给出已知时长/队列下的精确 wall；同 GPU stream/CU 不能双跑、或 CPU 和 DMA/SSD 争 DDR 时，需要实测时长或加资源序。早行波前可越过部分 barrier，但需真 prefix KV/index 已就绪，见 Wave 2；不用 $\max_g\sum_\ell T_g$ 取代 $\sum_\ell\max_g T_g$。每资源 $\mathrm{bytes}/\beta$、$\mathrm{ops}/\Pi$（同混载条件下的上界）是独立下界，不能先加 bytes/compute 又重复计 max。

**在可复算模型内做全局最优，而不是按 GPU 名称选拓扑。**
1. 枚举 A0、A1、所有合法 M、单/双 E、tap gather/分段 draft 和 workspace；先用容量淘汰。L5 给每层 placement 菜单 $j$（频率/共激活、不同两卡 slot），记录逐请求 $U_{\ell,g},N_{\ell,g},c_\ell,r_\ell$ 及 $K$/长度。L4 用实际小包时序和单层 kernel 拟合各路径，不能先把多样本的分支各自平均，再取 max。
2. 固定宽度、同一 trace、逐层 barrier 且无跨层资源污染时，期望墙钟可加。容量 DP：$D_\ell(i,j)=\min_{q\in{\cal Q}_\ell}\{D_{\ell-1}(i-n_{0,q},j-n_{1,q})+\bar t_{\ell,q}\}$，slot 为整数，终点再约束 RAM 可容的唯一数。给定前缀用槽，换成更快的同用槽前缀不影响后缀，所以可对**给定菜单和切点集合证明最优**。Pareto 前沿删除占用更大且更慢的状态，B 各段是只占一张 GPU 的一维 DP。要称原问题全局最优，必须覆盖所有可行 placement 或给最优间隙；动态迁移、p95、跨层重叠时不用这条简单证书，回完整 trace DAG/分支限界。
3. 宽度改变提交数时按 Wave 2 的 $C-\lambda T$，上下文/域混合按请求加权；多请求 pipeline 填满后的 stage rate 是不同目标，不混入单请求 token 间隔。

### 1.4 有数的淘汰线：为什么 B25 值得测，但不应取代 A0 baseline

[L2 ledger](../../control/ledger/L2-core-kernels.json) 的 resident W4A8，$K=1,U=16$ GPU0/GPU1 **124.685/152.520 µs**；$K=8,U=16$ 为 **338.025/1223.939 µs**。单独计时的 q_b + MLA + o_proj，$K=1$ 代表性 DSA **248.485/413.200 µs**、SWA **278.205/457.320 µs**。按这些原型串行、同一 owner 运行的 42 层时长是 **11.328 ms A0 / 18.678 ms A1 / 14.301 ms B25**，**只**含这三项，排除 gate/index/iHC 等，不是融合内核的普适下界。B25 比 A0 多 **2.973 ms** 的这段原型链，K=1 线速服务差仅约 **0.021 ms**（remote 可隐藏在 CPU 时更少）。B 要翻盘须省相当的实际暴露事件或冷工作：约 **35 个** W4A8 首次冷 panel/行（约 **5.4 pp** 路由命中）或平均每个 MoE 层约 **73 µs** 的远端尾部与调度成本；两者组合时不重复归因。A1 的快 CPU 连接只省 **20.85 µs/row** 的线速项，不够覆盖这组 kernel 差距；若新 kernel 缩差或实测固定成本翻转，再回放选型。

**M 窄扫先 25、29、33（容量允许再 37）。** B33 让 tap 25、29 变远；K=1 原型链为 **12.897 ms**，较 B25 少约 1.404 ms；若每次 DFly 串行拉两个 2,048 项 selected KV 缓冲，线速就用约 1.052 ms，留约 **0.352 ms** 给额外固定成本，未计实际 $K$ 与 overlap。应测 compact gather 和分段 draft 后再选。**K=4..8 的 DSA/SWA/o_proj multi-row 证据缺口**不能用 K=1×K 补：L2 的 DSA q_b 例如从 34.57/39.66 µs（K1）变成 **115.93/117.22 µs**（K8），其它批量核与队列也会改变。保留 $P_\ell^g(K)$ 的形状参数待 L4 测。

以下把 §2 的 W4A8 cold-fit、同一 cold trace 和最小 BF16 payload 代入，只列**已知支路的条件耗时**，假设 CPU 为最长支路，未计 α、Engram、shared/head、固定 attention。$K=1$ 第一行再加 q_b/MLA/o 原型链，A0/B25（双 E）为 **52.99/55.96 ms 的部分路径**，不是 TPOT。若真实远端返回晚于 CPU，用 §1.3 重算。

| 合成 $h,\rho$（热命中 / 复制） | K | 冷 panel / 调用（41 层） | CPU-fit ms/轮 | CPU+link 项 A0 / B25 双 E ms/轮 |
|---|---:|---:|---:|---:|
| .25 / 0 | 1 | 492.00 / 492.00 | 41.622 | 41.661 / 41.658 |
| .60 / .65 | 1 | 262.40 / 262.40 | 22.199 | 22.237 / 22.234 |
| .60 / .65 | 4 | 531.75 / 1,049.60 | 51.848 | 52.002 / 51.990 |
| .60 / 0 | 8 | 1,980.74 / 2,099.20 | 169.137 | 169.445 / 169.420 |
| .60 / .65 | 8 | 883.61 / 2,099.20 | 90.862 | 91.170 / 91.145 |

若 A0 的 peer 路径完全隐藏在 CPU，B 主要赢在容量/更合理的冷放置或更早就绪，**不是**因为一条隐藏的桥被删掉。热点很强、CPU 尾部短时，A0 的桥才会暴露，正是 B 要去赢的桶。先做 frozen 路由、匹配 $D_{\rm cold}$ 的公平测试，再做各自最优 placement 的端到端比较。

## 2. Zen 2：一份 3.48 MiB 权重，多行计算，不把 DDR 换成 spill

### 2.1 现有内核与可证明的上限

[当前 AVX2 实现](../../engine/kernels/moe_avx2.cpp) 已是 expert-major：`dot<B>`（52–67 行）每 UINT32 解 8 权重后给 B 行 FMA，scale 每 128 权重一次；`chunk`/`project`（70–107 行）按 64 输出行分块，运行 B=1/2/4/8。**3→4、5/6/7→8 现在会实际计算填充行**（指针回用第 0 行，丢弃其结果）。`cpu_moe`（111–139 行）是 gate/up→全队 barrier→按 route 的中间 E4M3 QDQ→down→归约；partial plan 还可能对空 route 置零并走 QDQ。新增最小收益点是精确 m、局部任务队列和更少的 barrier，不是再写一套全量 unpack。

每个 expert 的 3 个 $1536^2$ 矩阵，packed code **3,538,944 B** + BF16 group scale **110,592 B**；每矩阵 1536 输出行、12 个输入组。FP32 计算的逻辑主工作 $O=14{,}155{,}776$ op/route（2 op/FMA），同一个 expert 的 $m$ 行总强度 $mO/b_e=3.879m$ op/B。一轮对冷 expert $e$ 的 multiplicity $m_e$，$U_c=\sum_e\mathbf1[m_e>0]$，$N_c=\sum_e m_e$。无重复 panel、无预取浪费时 **$B_{\rm once}=b_eU_c$**；真正重复从 DDR 读的逐行路径是 $b_eN_c$。所以**精确字节比为 $N_c/U_c$，单 expert 理想为 $m$**，不是必然墙钟比。若逐行路径命中 LLC，实际 DDR 放大更小；L2 的 GB/s 是逻辑字节 / wall，不是 uncore 计数。

条件 roofline：给定混载下实际可持续上界 $\beta_{\rm DDR},\Pi_{\rm CPU}$，$t(m)\ge\max(b_e/\beta_{\rm DDR},mO/\Pi_{\rm CPU})$，队列、dequant、scale、激活和归约另有限制。46.444 GB/s 独立顺序读折合 **78.58 µs/panel**，继续吃满该带宽需要 **$180.15m$ Gop/s**（以逻辑 routed op 计）；若用 43.14 GB/s 的 L2 m=1 payload 口径，ridge 约 **$167.33m$ Gop/s**。不能从这两数倒推 Zen 2 指令峰值，m 大时 FMA、载入和固定 dequant 占比不同。参考每次都 cold 读、时长 $t_1$，则相对该参考
$$
S(m)=\frac{m\,t_1}{t(m)}
 \le \min\!\left(\frac{m\,t_1\beta_{\rm DDR}}{b_e},
                 \frac{t_1\Pi_{\rm CPU}}{O}\right).
$$
$m$ 倍是把权重重复读变一次的**字节上限**。即使完美 DDR，也会撞寄存器、AVX2 或 CCX 队列。

### 2.2 同口径 L2 W4A8 拟合，m=1..8

用 [L2 ledger](../../control/ledger/L2-core-kernels.json) 的 **W4A8**（软件 E4M3FN QDQ、FP32 accumulate），不是 Wave 2 的 W4A32 两点。m=1 的 K1/U16 **1,353.569 µs**（43.14 GB/s），每 expert **84.5981 µs**；m=8 的 K8/U16 **2,837.877 µs**，每 expert **177.3673 µs**。两端解出
$$
t_{\rm fit}(m)=84.5980625+13.25275(m-1)\ \mathrm{\mu s},\qquad
T_{\rm fit}(U,N)=84.5980625\,U+13.25275(N-U)\ \mathrm{\mu s}.
$$
这是同一 bench 的 12 核折算系数，不是单核 expert 时间；首项含第一次读和首次计算，不能与 $b_e/\beta$ 再相加。真实工作集的 CPU 利用率、线程散布与 DDR contention 会改变系数。

| m（同 expert 行数） | 拟合 µs / panel | 拟合 µs / row | 相对 m 次冷 GEMV 的算例倍数 | 字节理想比 |
|---:|---:|---:|---:|---:|
| 1 | 84.60 | 84.60 | 1.000× | 1× |
| 2 | 97.85 | 48.93 | 1.729× | 2× |
| 3 | 111.10 | 37.03 | 2.284× | 3× |
| 4 | 124.36 | 31.09 | 2.721× | 4× |
| 5 | 137.61 | 27.52 | 3.074× | 5× |
| 6 | 150.86 | 25.14 | 3.365× | 6× |
| 7 | 164.11 | 23.44 | 3.608× | 7× |
| 8 | 177.37 | 22.17 | 3.816× | 8× |

第 2–7 行是插值（旧 kernel 的 padding 会破坏线性）。同 bench 的 **K8/U72、115、128**，预测 **6.833/9.901/10.829 ms**，实测 **6.781/9.804/10.718 ms**（高估约 0.77–1.03%）。K8/U16 的 **3.816×** 是相对「8 次 L2 的 K1 冷行参考」的比值；**K8/U115 仅 1.104×**。真实 route bucket 若平均 m≈1.1，再精妙的 m=8 tile 也无法给整轮 3×。K1 现有 **43.14/46.44≈92.9%**（两种 benchmark 的有效速率之比，不是物理利用计数），等字节重排也不应宣称能再凭空 2×。

### 2.3 可落地的 cache blocking：先卡容量，再择测最快的 tile

Zen 2 实机：每物理核 **32 KiB L1D / 512 KiB L2**，四 CCX 各 **16 MiB L3**，每 CCX 3 物理核、两 SMT 共享核 cache；不是 64 MiB 统一 LLC。[R1 Wave 2](R1-wave2-systems.md) 已核对 offset-binary `q=u−8`、BF16 g128 scale 和 CCX affinity。保留 L2 的现有数值次序，除非明确切到独立精度模式。

设 $b$ 为同一 tile 的 128-wide 组数、$T$ 为 gate/up 的输出行、$m_r$ 为内核同时处理的行。每输出/组每个矩阵 **64 B packed + 2 B scale**，gate+up 为 **132 B**。保守 L1 工作集（权重/输入双缓冲、FP32 gate+up 累加、4 KiB 给栈和额外线）：
$$
W_1=2(132 b T+512 b m_r)+8Tm_r+4096\ {\rm B}.
$$
这不保证 cache associativity；128 FP32 元素每行 512 B，scale 与 packed 储存独立，要计 cache-line/fetch 放大。L2 单核 T 行的完整宽度 pair：每输出行 $2(768+24)=1,584$ B，双缓冲 $3168T$。若保留 max m=8 的 x/mid/partial 三组 FP32 向量，再加 **144 KiB**，另留元数据。

| 候选 | footprint | 建议 |
|---|---:|---|
| L1 $b=1,T=16,m_r=8$ | 17.125 KiB | 放得下，但寄存器压力可能先于 L1 成为限制 |
| L1 $b=1,T=32,m_r=8$ | 22.250 KiB | 对齐后的双缓冲对照；不把满 L1 当预算 |
| L1 $b=2,T=16,m_r=4$ | 20.750 KiB | **首测起点**（或 $b=1,T=16$），一板两组 ≤4 行 |
| L1 $b=2,T=32,m_r=8$ | 38.500 KiB | 保守模型已超 L1，淘汰 |
| L2 $T=64$ / $T=128$、m=8 | **342 / 540 KiB**（暂不计额外元数据） | 首测 32/64 行核级块；双缓冲 128 不作默认 |

- **寄存器上限。** AVX2 有 16 个 YMM；`dot<B>` 同时维护 `group[B]` 与 `acc[B]`，朴素 m=8 就占 16 个，还需 weight/scale/activation 等。**检查汇编或 spill**，不能从源码宣称编译器必然如何分配。若临时预算 6 个，$2m_r+6\le16$，4 行有余量。实现精确 m=3；5–8 首试 **同一个 packed/decoded 小 tile 内两组 ≤4 行**。每组保留独立 group/outer 累加和参考 merge 次序；若把累加状态暂存 L1，计 load/store。packed stripe 或 FP32 decode stripe 留 L1/L2 即可让第二组不再访问 DDR；若「整 expert 做前 4 行，再重扫整 expert 做后 4 行」，3.48 MiB 放不进单核 L2，又可能争掉 LLC，不能声称 panel-once。
- **保持原量化和运算。** R1 的可逆 8×4 nibble 重排可作 load-time 布局，只搬码值；整 expert 长期展开 BF16/FP32 会增 DDR/RAM。W4A8 的 E4M3FN QDQ 在输入以及每个 expert 的 down 输入；不能换成 Q8 整数 dot 并仍叫同一路径。只对真正参与的 route 做中间 QDQ；同一输入对 CPU 路径的一次 QDQ 可共享，验证 max/round/ties/NaN 约定。若研究 INT8 动态量化或改 FP32 scale 后的累加次序，单独作 L0/L2 数值及 logits/route 检查。跨行共享权重不共享 activation、gate 或 combine。
- **线程分工用 $U_c,m_e$ 和实际 DDR，而非平均发 12 个 worklist。** $U_c\ge12$ 或工作充足：每 expert 优先一个 CCX 领任务，按拟合成本降序分队/偷整 expert，板留一个 L3 域。$4\le U_c<12$：CCX 内至多 3 核分 **不重叠的输出行**（确保结果不 false share），共享 x、中间量与 scale；每 expert 的 gate/up→mid 量化→down 用局部依赖。$U_c<4$ 且某 expert 主导 wall 时可跨 CCX 分输出块，比较额外读取与局部 barrier；**不要把同一 expert 的 m 组到不同 CCX 去各读一遍权重**，也不按输入列切成改变 dot reduction 次序的路径。16 MiB L3 字节上限是 4 个完整 packed expert；只给 12 MiB 实际预算时先按 **3 个/CCX**。SMT 默认不开作对照，测有益才开。
- **在可行 tile 集内选择。** 枚举 $T=16,32,64$、$b=1,2$、$m_r=1..4$ 与等宽 B=5–8 对照，先按 cache/YMM 不等式淘汰，再按 $U_c\in\{1,2,4,8,16,72,115\}$、真实 $m_e$ 直方图、warm/冷轮转和 CPU+SSD/PCIe 混载实测。排程下界为 $\max(\sum W/\beta_{\rm DDR},\sum J/12,\max J_{\rm indiv})$（$J$ 用实测核心时间，不拿 12 核总体 fit 去除以 12）。记录反汇编栈 traffic、pack 比特往返、真实 panel loads；cold 条件 **≥10%** 且无 parity 退步才进整机。小 $U$ 低于 L2 验证范围，尤其不能套 84.6 µs 线性扩展。

## 3. Suffix + DFly：可以省 draft，不豁免 target 的冷字节

[SuffixDecoding][suffix] 用已知 token 后缀找历史续文；[DFly2][dfly2] 用目标的稀疏 KV 和选中位置降低 draft 工作；[SpecFit][specfit] 用专家并集评估候选树的 H2D 代价。这里借提案与代价思想，**不外推**论文在别的模型/设备/任务的接受率与吞吐。目标是代码编辑、重复工具输出/模板、长上下文回引；新代码、重排、重命名/截断和解释文本可能不命中。即使能从 prompt 原样拷贝，也不代表 target 每步必定选择该续文。[SGLang 发布配方][sglang] 中 Q=7、greedy 的 INT4 平均接受长度报 **3.52（H200 GSM8K）/ 2.85（B300 技术提示）**，非本机或纯代码的条件接受率；不把这两个均值换算成已测的逐槽概率。95–100% 只作为短、可预测桶的待验假设。

### 3.1 有界 lookup 和三个可回退动作

**首版 n-gram、后续 frozen SAM。** 请求私有索引：初始 prompt 和已提交生成文本作历史，按 token IDs 建最近 $n=3,4,6,8$ 的固定 key；每 key 保存 2–4 个过去的结束位置。查询从当前最长 suffix 开始，校验 token 逐项相同（包括 hash 碰撞后的全 key 比较），只取 $j<L$ 且历史中已有的 $x[j:j+q]$，其中 $j$ 是来源 suffix 的**结束边界**、$L$ 是 committed length；长度不足就缩短，绝不读未来、pad/media sentinel 或正在验证的 sidecar。可以使用重叠但**已经提交**的历史片段，不能把正在生成的 proposal 当 history。候选来源按匹配长度、近邻重复/多来源一致、出现次数及距离分桶校准条件生存率；只用最长/最近不是可靠置信度。

初建 $O(W\lvert\mathcal N\rvert)$，在线按本轮实际提交 token 增量更新；以 $\lvert\mathcal N\rvert$、每 key 的 occurrence 数和 $q$ 限制查询成本。首版给 **8–32 Ki token 窗、固定 descriptor 数、每次最多探查 4 个历史位置**，初建时间另计 TTFT 或后台分块。若对 128 Ki+ 的远端重复匹配，先在冻结 prompt/chunk 上做静态 suffix automaton，给状态预存合法 end-position 样本，或以 n-gram 找 seed 再扩展；不要为每个新 token 沿所有 suffix links 更新所有 occurrence（重复串会膨胀），也不把 automaton 自动叫微秒级。发布 **host p50/p95 lookup、增量更新和内存**（steady lookup p95 目标 ≤10 µs，不含初建）；达不到就早退出。索引仅限当前请求，不能跨请求找别人的文本。Engram 只为少数有 deadline 的高概率候选预取，不把整段 suffix 一次灌入 SSD。

从有成本的三个动作选：

1. **S-only**：suffix 可靠时跳过尚未启动的 DFly，直接 target 验证。省原 7-slot draft 成本，不省目标专家/attention；原 target-only 是 $K=1$ 的回退。
2. **D-only**：lookup 不足、冲突或域未知，走原 DFly，保留 slot 规范并按 Wave 2 自适应 $K$。若 DFly 已付费，裁 verifier 不能回收 draft 时间。
3. **D+S**：根据 DFly **实际提出的前缀**在已提交历史找匹配续文，验证一致交叠后才接 suffix；或只以双方一致作 confidence 特征，选两条中的便宜一条。若保留备用分支，节点计入真实行数、须前缀闭合，按两个分支的**并集**付 panel，不能用分支命中率折算已经执行的 DDR 工作。若改掉早期 DFly token，旧 LC logits、后槽 confidence 与 $q_i$ 都不再对应新条件，不能直接拼接。

`engine/kernels/moe.hpp:9,33` 当前最多 **8 行**；stock DFly 固定 **7 个提案**、LC 逐槽依赖前一 token。更长的 suffix 可先在 CPU 准备，但必须分窗验证或等待新 kernel：先用已得的边界 logits 做免费检测，bonus 恰好等于下一候选才启动尾窗（Wave 2 §1.3），期望尾窗成本乘**到边界且命中的概率**，仍计重新读 panel、跨卡队列与 inter-token gap。L1 `EngramReader::max_batch=64` 是一批 **row** 数，每层每位置最多 16 行，K=8 最坏 128 行，须分批/去重并正确散列。只提交已接受前缀的 KV/IndexPool/SWA ring/Engram history；分支失败立即回退。

### 3.2 精确性、最优价格和试用条件

**greedy**：逐位置由真实 target argmax 决定，suffix/DFly 只影响预计算，可切宽度、修正或发 bonus。**采样稳妥版本**：对每个到达前缀用原 target 分布抽一次（target-first），恰好落在算好的下一节点则继续，否则发该 token 停止，命中也不得二次抽样。由逐前缀条件分布不变可归纳得与串行采样同分布；接受率可能比标准拒绝法低。采用 [Leviathan p/q][leviathan] 时必须用**真实逐前缀 proposal**，含过滤与 LC；看过随机 proposal/后续置信度后再筛选，不能用未筛选 $q$。若先决定用确定性 suffix $y$，其 $q$ 是该点质量，或直接 target-first；不能挪用 DFly logits。精确采样未完成时仅开放 greedy，grammar、EOS、prompt masks 与回滚另测。

对 draft 前特征 $x$，$s_{i,a}(x)$ 是动作 $a$ 在该桶的连续 survival，$R_{a,K}=1+\sum_{i=1}^{K-1}s_{i,a}$ 未截断时成立。$T_{a,K}$ 含有用 lookup、draft、整 verifier 字节、CPU $U,N$ 和 wall/gap；若 lookup 三者都已付，动作打分可抵消，但**请求分母**保留。扫描最多 $3\times8$ 个 $\widehat R-\lambda\widehat T$（先去掉 p95 gap/容量不可行的动作），价格按 Wave 2；不用未来真实 routes 做线上特征，不把置信头当校准概率。D+S 的前置/后置决策时间分开计。

与总走 DFly 在冻结状态分布下比较：令 $\lambda_D=\mathbb E R_D/\mathbb E T_D$，有利条件是
$$
\Pr(\mathrm{eligible})\,
 \mathbb E[R_S-R_D-\lambda_D(T_S-T_D)\mid\mathrm{eligible}]
 > \lambda_D\,\mathbb E[T_{\rm lookup}],
$$
其中 $T_S,T_D$ 不含新 lookup，未覆盖仍走 D。同宽度同提交收益时，若 S 多付的验证超过省下的 draft，光「命中」也不该切。采集同 anchor 对照：后缀正确、首槽拒绝、无命中、双方一致/不一致；提前停导致的 censoring 用独立探针补，不能把未验证尾槽当全错。最终用端到端 A/B 检查状态分布变化，按请求重采样、分桶报提交数和 gap。

### 3.3 为什么 95% 不一定越过 DDR4，以及最有希望的桶

冷权重的节省用 $\bar C_K/D_K$。独立平冷尾、热命中 $h$ 时，$p_c=(1-h)/24$，$D_K/D_1=G_K(1-p_c)$，$G_K(x)=\sum_{j=0}^{K-1}x^j$。恒定逐槽条件接受 $a$ 时，纯 DDR 提速当且仅当 $a>1-p_c$。取 $h=.60$，门槛 **98.333%**；重复片段让输出可预测，**不保证**该段 hidden 路由也高复用。分开估计 survival、$U_c,N_c$，拒绝行照付。

| 假设 $K=8$ 的逐槽条件接受 $a$ | 期望提交 $\bar C_8$ | 相对 K1 的 DDR-only 效率（独立，h=.60） | 冷集合复制 $\rho=.65$（同 h） |
|---:|---:|---:|---:|
| .95 | 6.732 | 0.892× | 1.999× |
| .98 | 7.462 | 0.989× | 2.216× |
| .99 | 7.726 | 1.023× | 2.294× |
| 1.00 | 8.000 | 1.060× | 2.376× |

可复算的条件：§1 的 A0 合成 $h=.60,\rho=.65,K=4$，$a=.95$ 时 **1.941 GB/轮 / 3.710 提交 =0.523 GB/提交**，比同放置 K1 的 0.958 GB 少 **1.83×**。若同一命中率但冷路由独立，则 **3.736 GB/轮**，每提交约 1.007 GB，**反而**高于 K1；仍可能省 draft 或摊 attention，不等于打破 DDR 墙。

用 §2 拟合和 §1.4 CPU+payload，假设固定 16 ms + 每多一行 0.75 ms、DFly 3 ms、suffix lookup 5 µs（**都不是实测**）。同一 $K=4$，eligible suffix 若达 $.95$、D-only 为 $.80$，该**合成桶**给 S-only **52.81 tok/s**（lookup 单计）、D-only **40.30 tok/s**；若 eligible 仅占 **20% 轮次**、其余走 D，总提交数 / 总时间是 **42.72 tok/s**，不能平均两个速率。真实 routing、未重叠时间、有用重复率或小包固定开销任一不达条件，选回保守宽度。不能把 52.81 写到 scoreboard，也不能先锁定 K=8。

## 4. 前线验收：先收窄未知量，再换默认

| 阶段 / owner | 最小实验 | 通过 / 否决线 |
|---|---|---|
| **P0 · L4/L1：A0 跑完整** | 在 `engine/target/` 把 A0 + L1 prefix 的 K1 oracle 串通；保留 L2 bridge 的路由版，按活跃站聚合 DMA。测 3/6/24/48/96/192 KiB 的 pinned 事件，比较独占、CPU 活跃、Engram 随机读及三者同开。 | L0 route/index/stop/KV 次轮 parity 先过；报告两卡物理余量与 RAM 唯一容量。K1 baseline 必须完整 42 层+head、含等待，不能以 64 MiB PCIe 速率代替桥接墙钟。 |
| **P1 · L4/L5/L3：B25 反证** | 8 Ki context 先测 A0/A1/B25 单份 E/B25 双 E，K=1 及 4…8。冻结路由且匹配 cold bytes，比 bridge/compute；再在同一容量下比各自最优热集。B 接近赢则加 B29/B33、compact tap vs split draft、短/长上下文。 | parity 过关、容量有余、配对提交吞吐 ≥1.08× 且 p95 间隔退化 ≤5% 才换默认；容量不足先试单 E，不偷偷 spill expert。 |
| **P2 · L2：m 专化与 CCX** | 用 `engine/kernels/bench_moe.cpp` W4A8 / 旋转 cold 参考，补 m=2..7 和低 U 的真实混合。比较 B=1/2/4/8 padding、精确 m、同 tile 2×4、expert 局部 barrier、绑物理核/SMT、混载。 | 输出/参考 tol 不退；真实 trace 加权 cold 时间改善 ≥10%，不只赢 m=8。若 stack spill 或 cache/DDR 重读抵消速度，回对应 m 的原核。 |
| **P3 · L3/Draft：suffix-only / DFly** | 同请求/seed 比 target-only、最佳固定/自适应 DFly、S-only、D+S；K≤8，含重复与改一个 token 的负例、失败/全过/EOS、长 suffix 分段。 | greedy token + 次轮状态一致；采样有证书或禁用。较最佳 DFly 提交吞吐建议 ≥1.10×（配对区间下界 >1），p95 gap 不退 >5%；单次 host lookup p95 ≤10 µs、初建另报。未知桶回退。 |

**采集合同。** 每轮记不含文本的 request ID、模式/seed、上下文桶、$K$、接受位置、真实提交数、suffix 阶/长度/候选数、draft 是否付费、shadow censor、Engram 页和晚到、尾卡确认到入口的反馈。逐层记 owner/residency、$c_\ell,r_\ell$、各站 $U_c,N_c$ 与 $m_e$ 直方图、全 verifier 行路由、payload 与重复读。记录节点的 ready/submit/start/finish/waited-by。报总提交/总 wall、p50/p95 间隔、DDR 字节/提交（无硬件计数注明 proxy）、DMA leg 与真实同步数；不以 slot padding 作收益。记录在 L3/L4/L5 ledger；R2 不跑 GPU 或重启设备。

### CPU-only 快速复算

**本轮 CPU 自检已通过。** 已对源检查 25 行数表；256 种 DMA 激活组合、128 组容量 DP 对穷举、复制模型小状态枚举、264 例历史后缀与错误采样负例均过。代码输出 128 Ki B25 RAM 专家 **55.382 GiB**、合成 suffix **0.523 GB/提交**。验证的是数学和字节账，不代替整机 parity 或性能实测。

常数来自 ledger/header，route 与接受例是合成。覆盖容量、DMA 计数、panel 拟合与冷字节条件，不代替模型 parity。

```python
from math import ceil, isclose

GIB, EXPERT, L, NEXP = 2**30, 3_649_536, 41, 512
H, D = (6.5056, 14.1751), (6.5624, 14.2759)
P0, P1 = 16_775_750_724, 15_975_391_232  # L1 total - (peak - payload)
RES = 768 * 2**20

def b25_slots(n, copies=1):
    # B25 block bytes from headers. With two copies, one more E on GPU0.
    f0, f1 = 6_057_265_032 + (copies-1)*742_391_808, 6_001_994_940
    per_dsa = 1152*n + 256*ceil(n/4)
    per_swa = 1152*min(n,512)
    kv0, kv1 = 7*per_dsa+18*per_swa, 5*per_dsa+12*per_swa
    q0 = min(24*NEXP, (P0-f0-kv0-RES)//EXPERT)
    q1 = min(17*NEXP, (P1-f1-kv1-RES)//EXPERT)
    if min(q0,q1) < 0:
        raise ValueError("fixed tensors plus KV exceed per-card budget")
    return (q0,q1), (L*NEXP-q0-q1)*EXPERT/GIB

def legs(cold, remote, cut=False, tail_embed=False):
    assert len(cold) == len(remote) == L
    per_direction = sum(int(c or r) + int(r) for c,r in zip(cold,remote))
    return 2*(per_direction + int(cut) + int(tail_embed))

def geom(k, a):
    return sum(a**j for j in range(k))

def cold_shape(k, h, rho):
    p = (1-h)/24
    unique = L*384*(p+(1-p)*(1-(1-(1-rho)*p)**(k-1)))
    return unique, L*16*(1-h)*k

def panel_us(u, n):
    first = 1353.569/16
    more = (2837.877-1353.569)/112
    return first*u + more*(n-u)

def bridge_us(src, dst, b):
    return (b/D[src] + b/H[dst])/1000

def suffix(history, n, q):
    # Test-only scan; a production index must respect the same fence.
    if n < 1 or len(history) <= n:
        return []
    key = history[-n:]
    for end in range(len(history)-1,n-1,-1):
        if history[end-n:end] == key:
            return history[end:min(end+q,len(history))]
    return []

if __name__ == "__main__":
    assert b25_slots(8192)[0] == (2694,2496)
    assert b25_slots(131072)[1] < 56 < b25_slots(131072,2)[1]
    live, dead = [True]*L, [False]*L
    assert legs(live,live) == 164 and legs(live,dead,True) == 84
    assert legs(live,dead,True,True) == 86
    assert isclose(bridge_us(0,1,24576),5.478715734700088)
    assert isclose(8*1353.569/panel_us(16,128),3.815722809691893)
    u,n = cold_shape(4,.60,.65)
    cp = u*EXPERT/1e9/geom(4,.95)
    assert isclose(cp,.523102038632535)
    assert geom(8,.95) < cold_shape(8,.60,0)[0]/cold_shape(1,.60,0)[0]
    assert suffix([1,2,3,4,1,2],2,4) == [3,4,1,2]
    assert suffix([1,2,3],2,7) == []
    print(f"B25_128Ki_cold={b25_slots(131072)[1]:.3f} GiB; suffix_bytes={cp:.3f} GB/commit")
```

## Sources

- 本工作区：[CHARTER.md](../../CHARTER.md)、[SCOREBOARD.md](../../SCOREBOARD.md)、[GRAVEYARD.md](../../GRAVEYARD.md)、[Wave 2](R2-wave2-breakthroughs.md)、[model spec](../model_spec.md)、[L0](../../control/ledger/L0-oracle-and-spec.json)、[L1](../../control/ledger/L1-memory-tier-loader.json)、[L2](../../control/ledger/L2-core-kernels.json)、[R1 Wave 2](R1-wave2-systems.md)、[R1 Wave 3](R1-wave3-pcie-and-serving.md)。独立头部分类来自 oak-direct 的 132 shard metadata，未读权重载荷。
- [固定版 vLLM DFly][vdfly] · [DFly2 论文][dfly2] · [SGLang 发布配方][sglang]：共享 E、slot 与 KV/index 口径。发布 GPU 矩阵不代替本机接受率。
- [SuffixDecoding][suffix] · [SpecFit][specfit] · [Leviathan 等的精确采样][leviathan]：候选复用、并集成本和概率等价。

[vdfly]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4/common/dfly_speculator.py
[dfly2]: https://arxiv.org/abs/2611.34776
[sglang]: https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash
[suffix]: https://arxiv.org/abs/2411.04975
[specfit]: https://arxiv.org/abs/2610.15417
[leviathan]: https://proceedings.mlr.press/v202/leviathan23a.html
