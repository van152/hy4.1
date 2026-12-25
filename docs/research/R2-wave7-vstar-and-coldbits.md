# R2 Wave 7｜L5 的精确 V* 曲线、冷专家低位宽、异步晋升的空窗上限

**2026-12-26 CST · Hy4.1-flash-INT4 · oak-direct · 单请求。** [Wave 6](R2-wave6-verify97-and-prefill.md) 之后，以 main 中的 [L5](../../control/ledger/L5-expert-trace-and-hotset.json) `87581b0` 归档作为路线数据；收尾时也核对了随后合入的 L6/L7 台账。本轮只在本地 CPU 读已提交 route NPZ、算式和 replay 模拟；**零 GPU 命令、零新推理/构建**。GB/GB/s 为十进制，容量用 GiB/MiB。实际 41 MoE、512→16，每个原 INT4-g128 routed expert **3,649,536 B**（4-bit code 与 BF16 scale，未加共享 latent 投影）。

**决策。** ① L5 K1 优化的固定 `hot`，真实滑窗 K8 冷逻辑读 **5.28675 GB/block**，并非 4.785 GB；在 $p=.95$、3 ms draft、46.4 GB/s 且其它成本为零的模型中最优 **V=8，57.57 tok/s**。② 冷专用 W3/2-3-4 可把该读量降为 **4.005/3.525 GB**，但这是有损重定量；不能承诺约 93% 效率、质量或 97 ms。③ 待晋升采用旧热槽的租约，不增加 VRAM 常驻槽：因果 replay 即使假定每个可用 K1 gap 都能放两次 copy，**58.55%→60.96%**（8 槽），没到 65%；常有空窗的硬件证据仍缺。

## 1. 从原始 L5 held-out 窗口计算冷字节

### 1.1 Exact counts；hot、block8 和事后神谕必须分开

[原 NPZ](../../tracks/hotset/routes.npz) SHA-256 `62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9`；2,122,816 route IDs。40 train requests、2,133 rows 只用来拟合布局；20 held-out requests、1,103 rows 用来量结果（含 chat/code/en/math/zh）。这是 L0 FP32 **teacher-forced**，不是 DFly 提案联合分布；L5 的 DFly capture 被内存 guard 中止。按 [L5 训练 recipe](../../tracks/hotset/analyze.py#L95) 重建 `hot`（训练时按 K1 热度）、`block8`（训练时按 K8 窗内出现概率）的固定 G0/VII slots **1066/4141**；每条曲线在全部 V 使用同一个布局。两种不同目标的训练配置对照，不在 held-out 上重选专家。

对请求 $r$ 的起点 $i$、层 $\ell$，$S_{r,i,\ell}$ 是该行实际 16 个专家，$H_\ell$ 是两张卡上驻留集合。令
$$
U_{r,i}(V)=\sum_{\ell=1}^{41}\left|\left(\bigcup_{j=0}^{V-1}S_{r,i+j,\ell}\right)\setminus H_\ell\right|,
\quad N_V=\sum_r (\mathrm{len}(r)-V+1)_+.
$$
精确累计 $P_V=\sum_{r,i}U_{r,i}(V)$，$\bar U=P_V/N_V$，$\overline{B}=3{,}649{,}536\,P_V/N_V$。每层的 ID 独立，跨请求不合并，同一 panel 在块中多次选中只算一次。单位“总字节”是这些重叠窗口的**逻辑**账，非真实运行中 DMA 流量或物理 DDR read counter；cache reuse、重读、metadata/写回另测。

| V | 有效滑窗 $N_V$ | `hot` 累计冷 panels $P_V$ | `hot` 累计 B（精确整数） | `hot` 平均 U/块 | `hot` 平均 GB/块 | `block8` 平均 GB/块 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1103 | 299,922 | 1,094,576,136,192 | 271.91478 | 0.992363 | 1.044108 |
| 2 | 1083 | 520,706 | 1,900,335,292,416 | 480.79963 | 1.754696 | 1.784906 |
| 3 | 1063 | 710,140 | 2,591,681,495,040 | 668.05268 | 2.438082 | 2.430924 |
| 4 | 1043 | 877,523 | 3,202,551,779,328 | 841.34516 | 3.070519 | 3.021301 |
| 5 | 1023 | 1,027,787 | 3,750,945,656,832 | 1004.67937 | 3.666614 | 3.573042 |
| 6 | 1003 | 1,163,126 | 4,244,870,209,536 | 1159.64706 | 4.232174 | 4.093033 |
| 7 | 983 | 1,284,918 | 4,689,354,498,048 | 1307.13937 | 4.770452 | 4.585410 |
| 8 | 963 | 1,395,011 | 5,091,142,864,896 | 1448.60955 | **5.286753** | **5.056207** |

平均每层再除以 41，如 `hot` K8 = **35.33194**、`block8` = **33.79118**。两布局均复算匹配 L5 账本 8 点四舍五入；固定仅 963 个能容纳 8 行的起点重新检查，各 V 的 `hot` 平均 GB 为 **[0.994648, 1.753892, 2.435468, 3.067676, 3.664866, 4.231900, 4.771221, 5.286753]**，排除了短尾改变样本组成导致的明显偏移。Wave 6 的 **4.784928 GB / 31.97819 U/层** 是 **5,279 slots + 用 held-out 真窗统计事后选的神谕**，不是 L5 可部署 `hot` 或 `block8`。在本轮按用户指定 **46.4** GB/s，它是 **103.123 ms**（用 L1 的 46.4443 则 103.025 ms）；相同速率的真实 `hot`/`block8` K8 DDR 账 **113.939/108.970 ms**。

### 1.2 Exact $V^*(p)$：给定模型的分界与上限，不是新实测

正常 DFly 约定是 pending anchor 加至多七个提案，target 真的付全部 $V$ 行的成本。若每槽**条件**接受率都是 $p$，失败后该轮不再查更远的候选，忽略 EOS/长度截断，则 $\mathbb E[C_V]=1+p+\cdots+p^{V-1}$。用同一个已测 trace cohort 的平均逻辑读量、按题设 46.4 GB/s：
$$
T_V=d_V+\bar B(V)/(46.4\cdot10^9)+S_V,\qquad
R_V(p)=\frac{\sum_{j=0}^{V-1}p^j}{T_V},\quad V^*(p)=\arg\max_{1\le V\le8}R_V(p).
$$
单位 $T$ 为 s；主表 **所有 V 都付 3 ms draft**、$S_V=0$；旁列对照实际可做的 V1 直接 target（0 ms draft），不免费给 V≥2。$E[C]/E[T]$，不是对窗口 $C/T$ 取均值。3 ms 是题设与 L6 目标，不是实测；新合入的 [L6](../../control/ledger/L6-dfly-sub3ms.json) 独立 GPU0 A8 七 query 实测 p50 **3.9307 / 4.72571 ms**（64/2048 条选定历史、合成 hidden；配对旧核 **10.6069/14.0077 ms**），未破 3 ms。下表是假定所有 verify 行被真正执行、冷读一次且可用完独占 DDR 的吞吐上沿；不含 CPU 独立 compute bound、GPU、PCIe、Engram、发射、拒绝回滚等，不能宣传为实测 achievable serving。

| $p$ | `hot` V1 | V2 | V3 | V4 | V5 | V6 | V7 | V8 | `hot` $V^*$ / tok/s | `hot` 允许无 draft V1 | `block8` 3 ms 模型 $V^*$ / tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| .50 | 41.01 | 36.75 | 31.51 | 27.11 | 23.62 | 20.90 | 18.75 | 17.04 | **1 / 41.01** | 1 / 46.76 | 1 / 39.21 |
| .60 | 41.01 | 39.20 | 35.29 | 31.46 | 28.11 | 25.30 | 22.97 | 21.02 | **1 / 41.01** | 1 / 46.76 | 1 / 39.21 |
| .70 | 41.01 | 41.65 | 39.43 | 36.62 | 33.81 | 31.22 | 28.91 | 26.86 | **2 / 41.65** | 1 / 46.76 | 2 / 41.00 |
| .80 | 41.01 | 44.10 | 43.93 | 42.67 | 40.98 | 39.16 | 37.34 | 35.58 | **2 / 44.10** | 1 / 46.76 | 3 / 44.05 |
| .85 | 41.01 | 45.32 | 46.31 | 46.07 | 45.22 | 44.08 | 42.81 | 41.48 | **3 / 46.31** | 1 / 46.76 | 4 / 46.78 |
| .90 | 41.01 | 46.55 | 48.79 | 49.71 | 49.93 | 49.74 | 49.30 | 48.70 | **5 / 49.93** | 5 / 49.93 | 6 / 51.37 |
| .95 | 41.01 | 47.77 | 51.35 | 53.63 | 55.16 | 56.24 | 57.02 | 57.57 | **8 / 57.57** | 8 / 57.57 | 8 / 60.12 |

`hot` 的**连续** 3 ms 曲线随 $p$ 从 0→1 跨界依次为 **.673699 / .807624 / .861195 / .890862 / .908512 / .919817 / .928795**（从左侧 V=1 开始，逐一上升；边界平局取窄）。允许免费 V1 后直接 **.859087 时 1→3**，后续从 .861195 恢复，V2 全程不赢。验证方法：对 $V_j>V_i$，$d\log(\sum p^k)/d\log p$ 是相应幂指数的加权均值，更大的 V 加入更大指数，所以 $R_j/R_i$ 严格递增（$0<p\le1$），每对最多一根；用精确窗均值与有理数算离散表，对所有 pair bisection 后取包络而非只比相邻宽度。不同 draft、$S_V$ 或 joint acceptance 会移动分界。例如 `hot` 另加恒定串行 20 ms、V1 免费，$p=.85/.90/.95$ 分别最佳 **6/8/8**、仅 **36.36/41.59/49.16 tok/s**（固定费用改变摊销，不能只减最终表的比例）。

**工程门：** 在 $p=.95,V=8$ 期望提交 **6.73159**，目标 60 的总轮窗 **112.193 ms**。连只挑 K8 更好的 `block8`，3 ms draft + DDR 预算已 **111.970 ms**，只剩 **0.223 ms** 给一切其它工作；不是有效的 60 tok/s 路线。若只把同一模型的 draft 换为 L6 的两种 p50，`hot`/`block8` 在 $p=.95$ 仍最优 V8，分别 **57.11/59.62** 和 **56.73/59.21 tok/s**（按 64/2048 历史分对），全都未到 60。

**最新前线对照，不混模型。** [L7](../../control/ledger/L7-spec-e2e-and-sync-kill.json) normal-clock HOT=1 是 L5 的均额 `flat` 频率排名而非本报告 `hot`；K1 实测 **16.72 tok/s**，K8 **40.57 positions/s ≈197.18 ms/block**，不是已提交速率。四项短 greedy 的主配对是 **64 commits / 39 rounds（AL 1.641）**，**17.232 vs 串行 17.713 tok/s**，用的是 L3 draft 路径；少量易样本的更高 AL 不代表本报告的 $p=.95$。它证明已能跑端到端短 greedy，不提供 L5 同布局/同请求的各槽条件接受与冷 union/空窗联合样本。线上不能读出尚未算出的真路由，应该用按预估 union、域、真条件存活（非 p_conf）校准的 $R-\lambda T$，对 suffix/DFly/V1 选择，实际 exact target 保持不动。按请求做 holdout 与长尾，不能拿滑窗均值拆成独立观测置信率。

## 2. Cold-only W3 / W2-3-4：SIMD 稳态无数据分支，不冒充保真或带宽测试

### 2.1 格式与内核合同

**只改检查点的 RAM cold view。** GPU0/VII 的全部 resident experts 都保留**原 INT4-g128 payload + 原 BF16 scales 字节**，包括原 ID、路由与权重访问语义；任何热权重不重新量化。W4 fallback 的冷组也保留原 offset-binary nibble（$u-8$）和 scale。W2/W3 是把当前 W4 reference 重新量化，不靠另取原 BF16 teacher，不是无损 codec。[Wave 4](R2-wave4-frontier.md) 的 36,864 个真实 g128 样本中 **0** 个 min/max span 能精确进连续 3-bit，该抽样的理想 min-max affine 8 值离线重定量（不计 BF16 舍入、不强制整数 ZP）的相对权重 Frobenius 误差为 **20.71%**。它不是最优误差下界或 PPL，不能默认全冷组都“几乎无损”。启用压缩时，整套 target 是**明确的新近似配置**；在这个配置下推测仍必须对新 target 精确审核，绝不声称等价未压缩 model。

每 expert **55,296 g128**，对 gate/up/down 与输出行布局按 [L2 AVX2 kernel](../../engine/kernels/moe_avx2.cpp#L52) 的逻辑输入顺序。对每组编码 $c_i\in[0,2^b-1]$、BF16 scale $s>0$、整数 zero-point $z$，解码 $w_i=s(c_i-z)$。优先 W3 用固定 $z=4$；敏感或不对称组可在 2/3/4 选择后显式存 $z$（用实际 BF16 舍入过的 $s$ 评估误差）。不变邻居保留 W4。同组 16 个 8-code packet，little-endian 依次写 $P_j=\sum_{i=0}^{7}c_{8j+i}2^{bi}$，每包 **2/3/4 B**。不在每个 g128 边界填充到 64 B；按 projection/输出 stripe 做少量对齐，格式、zero-point、偏移、尾部 guard 进实际账。

| 均匀或计划的混合 payload | code B/g128 | scale + extra B/g128 | 总 B/g128 | B/expert（无 panel padding） | 纯尺寸比 |
|---|---:|---:|---:|---:|---:|
| 原 W4 | 64 | 2 + 0 | 66 | 3,649,536 | 1.000× |
| 固定 W3，固定 ZP | 48 | 2 + 0 | 50 | 2,764,800 | 1.320× |
| 60% W2 / 30% W3 / 10% W4 | 40（平均） | 2 + 2（预算） | 44 | 2,433,024（平均） | 1.500× |

任意混合 $\bar b=3-f_2+f_4$，总字节 $2+16\bar b+h$；要赢带原 scale 的 50 B W3 须 $f_2-f_4>h/16$，$h=2$ 即净多 **12.5 pp** 的 W2。44 B 的 $h=2$ 是**总预算**，不是忽略索引/对齐后再捎上多字节；实际超过则重新定价。吞吐以**被访问的** panel 字节加权：把 L5 各窗计到的冷 $(\ell,e)$ 频次乘其实际格式大小后再除窗数。只有每个 panel 都接近 44 B/g128 或访问加权后等于 44 B，才可套 44/66；全 RAM 的容量比例不等于 trace 的耗时比例。L5 原 RAM experts 15,785 个，若全为这种存储且无其它副本/缓冲，原 **53.652 GiB**，固定 W3 **40.645 GiB**、44 B mix **35.768 GiB**，是容量推算；释放 RAM 不能计成自动释放 VRAM 或提速。

### 2.2 AVX2 固定路径：无每码值/每 lane 分支

- **主候选：固定 W3 kernel。** g128 只加载 3 个 16 B vectors $A,B,C$；用原 $A$、`PALIGNR(B,A,12)`、`PALIGNR(C,B,8)`、`PSRLDQ(C,4)` 得四个 12 B payload 前缀。每个 `PSHUFB` mask `[0,1,2,0x80,3,4,5,0x80,6,7,8,0x80,9,10,11,0x80]` 把四个 3 B 包展到四个 32-bit words，**只读边界内恰好 48 B**。取 word broadcast 到 YMM，用 `VPSRLVD` 的固定 shifts `[0,3,6,9,12,15,18,21]`，mask 7；得到八个 u32 codes。W2 的 32 B 只加载两段 16 B，按 8 B 切成四组、每组将四个 u16 扩为 u32；W4 的 64 B 是四组现成的四个 u32。两者各用 `[0,b,…,7b]` 的固定移位和 `(1<<b)-1` mask，不沿用 W3 的载入或 shuffle。原 AVX2 技巧 `bitcast(0x4b000000 | c) − (2^23+z)` 在该小整数域给出确切 FP32 $(c-z)$。先对 16 包与原 $x$ lane 顺序做原 FMA 累积，g128 结束后再乘 BF16→F32 scale；和现 `dot<B>` 同顺序，避免先逐个扩大/写回权重、或把 A8 FP8-QDQ 当整型 INT8。一个展开的 8 值向量复用真实 $m$ 行；按 [Wave 6](R2-wave6-verify97-and-prefill.md) 的 exact m=1…8 去 padding/CCX placement 评估 YMM 压力。
- **混合 mode：预分银行，dispatch 在外。** 每 expert、projection、g128 输入段的输出 stripe 分出 W2/W3/W4 三组，固定宽度的 payload/scales/ZP streams 与预生成的 row-offset 列表。以原 g-index 为外层，调用三段专用 loop，任一 loop 的全部 lanes/组同 b，空段直接无工作；**没有每码值的数据依赖分支或每 lane 宽度**，但有三个外层 worklists/循环控制。每个原输出 row 的 accumulator 按原 g 顺序 fma，最后才 horizontal；不能把各 mode 算出一个 partial sum 后按 mode 累加冒充相同舍入。粗粒度首版按整个输出行或 8/16 输出 row stripe 固定 b，银行内按原顺序排 code/scale/ZP，保留物理行→原输出行的映射（gate/up 按原行配对再做 SwiGLU），优先留 in-register 累加；进阶任意 g 混合把未缩放组状态/acc 暂存 L1 的小 tile，不落 DDR。$m=8$ 若每 g 都读写 8×8 FP32 acc，每输出行可多 **6,144 B** 片内访问；这可能吃掉 W3 优势。粗粒度格式没过时不承诺更细更快。
- **不新增 DRAM expansion。** weights 到寄存器、结果走原 partial slot；若整 expert 解压再写一个 F32/W4 host buffer 后重新读，把额外写/读也算进去，极可能更慢。保留 L2 64 输出行工作块，内部 8/16-row stripe 与 CCX pinned workers；格式银行固定对齐与预取距离，按实际 layout 测 resident $U,N,H_m$、L1/L2 spills、cycles/真实 DDR bytes。在纯 bitpack 之外单量 g128 规模下每 packet 的 shuffle/broadcast 端口压力和局部 accumulator 写回。

### 2.3 带宽与精确的条件化速度账

[L2](../../control/ledger/L2-core-kernels.json) 的 **43.14 GB/s** 是 W4A8 K1/U16 的**逻辑字节/核 wall**，约为 [L1](../../control/ledger/L1-memory-tier-loader.json) 46.4443 GB/s 的 **92.9%**；同 L2 W4/FP32 K1 为 44.132，W4A8 K8/U16 仅 20.576（复用后的计算 / 总 kernel），不是 K8 所有 shape 的物理 DDR 保证。要求在相同 cold 条件、同 $U,N,m$、同运算精度下测 **压缩 stream 的 bytes/核 wall**（含目录/scale/对齐）、物理 bus、热点/温度与 P95；分开报 K1、K8/U16/72/115/128 与实际 L5 replay。目标保持约 **43.14 GB/s** 的有效 compressed-byte service；**本轮没有证据新核达到 93%**，也不能仅以无分支推出该吞吐。

令 $f_b=$ 新/旧冷实际 bytes，$\beta_b$ 是可独占的 compressed-byte 读速率，$\delta$ 是未藏的附加 decode/目录服务。串行模型 $T_b=d+S+B_4 f_b/\beta_b+\delta$；若 $\beta_b$ **已按完整新 kernel time** 计则别再加 $\delta$。重叠时用 DAG，不无条件相加。假设原/新均能作 **43.14 GB/s**，每真正 cold expert 中 W3/44 B 最多节省 **20.51/28.20 µs** 的等效 DDR service；decode 若占满这些就无改进。格式业务包括额外写/activation 访问、对齐/逃逸、K8 compute-bound 的服务变化，配对试验中控制机温与 CPU affinity，先对固定 W3 的 packed kernel 给出 P95，再比较任意 mixed 格式。

同一 `hot` K8 冷量 **5.286753 GB、1448.610 panels/块**，$p=.95$、**6.73159 commit/轮**，$d=3$、$S=20$ ms，假设 route 与接受率不因重定量改变。以下是精确代公式的条件值，**不是拿 L4 301.834 ms 乘压缩率**：

| 情景 | 压缩后冷 GB | round ms | 提交 tok/s | 对同模型 W4 |
|---|---:|---:|---:|---:|
| W4 @43.14 | 5.286753 | 145.549 | 46.25 | 1.000× |
| W3、无额外暴露 decode | 4.005116 | 115.840 | 58.11 | 1.256× |
| 44 B mixed、无额外暴露 decode | 3.524502 | 104.699 | 64.29 | 1.390× |
| W3、额外 5 µs/冷 panel | 4.005116 | 123.083 | 54.69 | 1.183× |
| 44 B mixed、额外 5 µs/冷 panel | 3.524502 | 111.942 | 60.13 | 1.300× |

44 B mix 在这一 $p$ 下要到 60，排除额外 decode 的最低速率约 **39.52 GB/s**；再露 5 µs/panel 则要 **43.01 GB/s**。在 43.14 情景只剩 **7.494 ms/轮** 额外 decode 余量（约 5.17 µs/panel）。p=.90 时，同模型即使用 mix 且无额外 decode，扫所有 widths 最优 **54.40 tok/s**（V8），不可把 p=.95 的数拿去配低接受率。

**注意 Wave 6 的 97 ms 是 target，而上表是含 draft 的 round，也采用更高的 $C$。** 若仍按 $C=6$、97 ms target、$S=20$、43.14 GB/s，冷读上界 **3.322 GB**；固定 `hot` 下 W3/mix target 约 **112.840/101.699 ms**，连固定 `block8` 的 44 B mix 也 **98.136 ms**。只有把事后神谕 4.785 GB 用作 read input，44 B 才给 **93.944 ms** 的条件值。要在实际 `hot` 通过相同 gate，若 h=2，则 $\bar b$ 至多 **2.342 bits**（还没给额外 decode 余量），或需更低冷并集/更少暴露 $S$/更高 $C$；**不要以压缩率 1.5× 直接宣布 97 ms**。

### 2.4 校准与 60 s L0 快筛（未运行低位模型）

按 expert/matrix 及 input/output stripes 校准，从 W4 的解码矩阵拟合 $s,z$ 和 2/3/4 候选；用原 latent/中间 SwiGLU 输入统计给误差加权（低 scale 或低方差不等于无损），敏感组保留原 q4/scale，做 bit/质量预算而非硬塞 60% W2。固定 $x$ 时用 $\|\Delta W x\|$、受限 gate/up 的局部 Lipschitz 约束估误差；下一层 route/DSA 是离散的，不能靠本层 Frobenius 界或低 PPL 证明全前向不漂。KV 精度、routing、activation A8/FP32 和权重**各自**锁合同，不能一次把多项近似改在同一个对照里。

**提前准备（不占 60 s）**：冻结 checkpoint、候选格式与热表，离线写好需要的 cold payload，不能把全模型重定量算到 1 分钟里。用 [L0 golden](../../control/ledger/L0-oracle-and-spec.json) 已存 42L FP32 `full.npz`，IDs `802 8778 299 12749 341`、604,160 个 logits，未压缩 FP32 logits 原始字节 hash `9c5a3dc606f71f2842796ae6b97c75b3854f3698d05061dd275f2e0f936d9e89`（见 [`golden.json`](../../oracle/golden.json#L156)）。检查 metadata/threads/checkpoint；candidate 可能选新路由，不能只为 golden 已命中的专家准备格式、遇到新 expert 就静默退回 W4。仅在 [`Weights.expert`](../../oracle/weights.py#L60) 接 trait 读候选 cold unpack，热/冷 q4 fallback 原字节 hash；不动 [`oracle/text.py`](../../oracle/text.py#L149) 的选择与归一化。预先用 identity q4 path 在 smoke 验证 group/code/scale/ID，另对实际 output/路由位置对拍；当前 [`run.py`](../../oracle/run.py) 没有 mixed CLI，这是一项前线 hook 设计。

**一次 CPU 轮**：只跑一个挂了上述 hook 的 42L、同 4 threads、同 IDs 的 F32 candidate，计时含启动/加载所需数据；L0 原 full **34.418 s 不含 import**，两遍 full 通常已经超 60 s，复用 golden，不用 2L probe 冒充 PPL。60 s 到期记 blocked/timeout。复用 [Wave 4 的 `parity_metrics`](R2-wave4-frontier.md#L229)，对 logits 做 paired float64 logsumexp 和下一个真实 ID 的 NLL；这里只有 **4 个标签**，最后一行无 label，不能用自己预测补。报 $\Delta$NLL 序列、$e^{\mathrm{mean}\Delta NLL}$、max/rel-L2、KL、top1 flips/margins、第一层 route 漂移，identity 分支必须对回原 hash。快筛可设非有限 logits、平均 $\Delta NLL>\ln1.01$ 或明显 greedy flip 即退回审查；过关只表示没在这个小 fixture 反证。发布另按请求配对 holdout（代码/数学/双语/长上下文、真实 proposals、同 p sampling）给 PPL/NLL 置信区间、KL/关键任务和**接受率/实际 tok/s**，不把 4 标签或较小误差作生产可开证据。

## 3. Radeon VII 异步晋升：有空窗才发，65%+ 未复现

### 3.1 Replay 合同：固定显存预算、只看已经发生的选路

- **样本。** 同 L5 的 20 个 held-out 请求，含 4 个四轮聊天记录，按 fixture 原顺序保留多轮因果路由。K1 用全部 **1,103 轮 / 723,568 个 selects**；K8 用请求内 **131 个不重叠完整 8 行块 / 368,418 个唯一 panel dispatches**，短尾不入账。K8 统计不是 §1 的 963 个重叠窗口。转请求默认保留热槽和历史状态，不在请求末轮发填充；另对照只重置历史。没有生产到达时间、用户回合间 think time 或真实提案/拒绝。因此这是顺序重放的 pooled hit rate，不是已测生产稳态。
- **容量。** 从 §1 的同一个 L5 `hot` 起步：**G0 1,066、VII 4,141** 常驻。每层仅将 VII 的**末端已有 8 或 16 个初始热槽**设为可替换，未增设 328/656 个新显存槽，也没从空 cache 起跑。固定 G0/其余 VII，不换出主要热专家。每个可换者必须保有原 INT4-g128 的 host backing；晋升时 H2D 一份 **3,649,536 B**，驱逐只改 owner，不做同步 D2H，也无 future token preload。
- **因果事件。** 先按该轮开始时的 owner 计 hits，再更新最近 8 轮各层实际出现次数。每层只考虑**本轮冷 miss、出现 ≥4/8** 的最高计数候选，平分取原 demand 顺序。victim 是本层可替换槽中最小 (recent count, last seen)，count 必须严格小于候选。跨层按 **count 差降序、候选 count 降序、layer 升序**，全机发上限 **1/2**，不是各层 1/2。只在假定空窗内完整发、完成、并在下一轮可见；本轮不会追着 miss 等 DMA。lease 对照中同槽至少隔 8 轮才可重换。
- **时钟模型。** [L1](../../control/ledger/L1-memory-tier-loader.json) VII pinned H2D 的 **14.1751 GB/s** 是 64 MiB 独占读写的 bulk 大样本；只按 payload 外推 **257.461 µs/份**，不是这份大小的并发 p99。模拟用串行 **300 µs/份**（或 **600 µs** 给两份），每份余 **42.539 µs** 作为合成 enqueue/event/guard margin；只在非尾轮、全局一基轮号 $t$ 满足 $(t+\mathrm{phase})\bmod q=0$ 时开放，其他轮无窗，未借下一轮。文件只有逻辑路由，没有 owner 退休、DDR 空闲或 DMA deadline。以下“无等待”由合成门定义，不证明有此空窗、不卡 CPU/Engram，或可安全超时撤销 DMA。

### 3.2 按空窗频度的 hit-rate 与搬运账

基线（不发拷贝）复现 L5：K1 **423,646 / 723,568 = 58.54958%**；K8 **175,136 / 368,418 = 47.53731%**。主表 phase=0、无额外 lease；单元格为 **两卡合计命中率 / 实发 H2D fills**。

| K | VII 可换槽/层 | 每 4 轮 300 µs，≤1 | 每 2 轮 600 µs，≤2 | 每轮 300 µs，≤1 | 每轮 600 µs，≤2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 58.82557% / 266 | 59.84538% / 1,061 | 59.83805% / 1,067 | **60.95571% / 2,098** |
| 1 | 16 | 58.78563% / 266 | 59.57049% / 1,066 | 59.59550% / 1,068 | 60.65346% / 2,102 |
| 8 | 8 | 47.53812% / 28 | 47.51885% / 104 | 47.53649% / 108 | 47.53677% / 216 |
| 8 | 16 | 47.53568% / 28 | 47.50881% / 104 | 47.54057% / 108 | 47.52618% / 216 |

K1 每轮可开放的 **1,083** 个假定空窗中，8 槽最密方案在 **1,061** 个窗内有 copy，平均 **1.90 fills/所有轮**；即使这么乐观也只多 **2.40613 个百分点**。每四轮才有空窗时 8 槽扫描四个 phase 仅 **58.82557–58.85376%**（约 **+0.28–0.30 pp**）。8-round lease 的最密对照 **60.95751%**，请求边界只清观察历史的最密对照 **60.84197%**；两者均不改变结论。原顺序前 551 轮是 **55.47563→58.19602%**，后 552 轮是 **61.61795→63.71040%**，有域与热集漂移，不能拿后一段直接当稳定运行点。

同一最密 K1 8 槽方案（全机调度后按域记数，**非单域重训**）：

| 域 | selects | static hits | async hits | static → async |
|---|---:|---:|---:|---:|
| chat | 169,904 | 108,429 | 111,313 | 63.81780% → **65.51523%** |
| code | 156,128 | 73,371 | 80,365 | 46.99413% → 51.47379% |
| en | 135,136 | 82,879 | 85,168 | 61.33007% → 63.02392% |
| math | 159,408 | 93,172 | 97,267 | 58.44876% → 61.01764% |
| zh | 102,992 | 65,795 | 66,943 | 63.88360% → 64.99825% |
| 合计 | 723,568 | 423,646 | 441,056 | 58.54958% → 60.95571% |

**65% 只在这里的聊天子集越过**，起点也是 63.82%，不能和全体 58.55% 拼接。K8 最好的一个格仅多 **12** hits（**+0.00326 pp**），少 **43.8 MB** 逻辑冷读却发 **394.1 MB** H2D；连静态 `block8` 在同样不重叠 K8 块上的 **49.71038%** 都没追上。原 L5 的 per-layer probation 对照（特意解除全机 cap，仍不过早计 hit）精确复现 K1 **63.96676% / 8,594 fills**、K8 **49.34965% / 4,888 fills**，峰值各 **29/41 fills/轮**；既不是同一预算，也不是零 stall。前线 [L5](../../control/ledger/L5-expert-trace-and-hotset.json) 的同步 K1 probation 实测 **839.271 vs 785.465 µs/层**，说明不能按 hit-rate 决定启用。

**DDR 与 65% 的量级。** 最密 K1 8 槽：**+17,410** 净 hits / **2,098** fills（**8.298** 净 hits/fill，已计被驱逐后的 miss）；H2D **7.656727 GB**，少逻辑 DDR 读 **63.538422 GB**。若原 backing 能直接作 pinned DMA 源，按每份 1× DDR 读的有效载荷账，净少 **55.881695 GB**；经 pageable→pinned bounce 若按 1× 源读 + 1× staging 写 + 1× DMA 读，则净少 **40.568242 GB**。这两种是逻辑交通模型，非 IMC counter 或墙钟；cache line、写分配、临界路径和 VII 计算/通信可能翻转收益。达到全体 65% 须比固定表多 **46,674** hits；即使用足 **1,083 / 2,166** 份，也须 **43.10 / 21.55** 净 hits/fill。再给一个**不限制时序、victim、容量**的松上界：全程能多命中的只能是原表冷专家，顶多对每次 fill 选一个其最热 expert-layer，允许从第一个 token 起占据整个归档。将这类 expert-layer 的 held-out 出现次数从高到低加和，在 **270 / 542 / 1,083 / 2,166** 份预算上也仅 **18,633 / 33,029 / 57,696 / 99,498** 潜在增量。前两种**份数预算**即使这种神谕也过不了 65%；密空窗下则是**当前规则不行**，不是证明任何因果策略皆不可能。

### 3.3 前线零 stall 验收与装箱

1. **先测安全窗，不把 GPU busy 当作 DDR idle。** 给每个 round/layer 记录 owner 最后 consumer/退休、正常 PCIe packet 与 deadline、AVX2/Engram 活动、VII queue/event/commit，对照 normal clock；不为打点插入同步。仅在有保证的空窗、原始 payload 已 ready 且 DDR/I/O 有剩余 credits 时给低优先级 copy stream 发。串行 admission 需 $L_{\mathrm{safe}}\ge t_{\mathrm{src,exposed}}+t_{\mathrm{enqueue+H2D,p99}}+t_{\mathrm{publish,guard}}$，两份均独立通过且总预算不超窗；不能用 64 MiB ping 或空闲 GPU 指示灯代替。若每份从 pageable 串行 bounce，按 L1 单向 20.2017 GB/s 再参考 **180.655 µs**，两段已约 **438.116 µs/份**（未加 event），不满足 300 µs。因此用可核算的 pinned 源/小 staging 在安全时预准备，或者不发。不要 pin 全量 53.65 GiB 给单 PC 的异步实验，也不要假定排队后的 PCIe DMA 可抢占。
2. **两阶段 publication，任何 miss 走常态。** 首试一个/两个已预算的 VII 临时目的 slot（**3,649,536/7,299,072 B** payload 另计），老 epoch 继续用原 owner；copy 完成以 event 查询（不在 target 队列等），仅在下一次计划取表之前原子发布一对 promote/demote 和新 generation，再等旧 reader 退休回收 slot。若不允许增加临时 slot，则只能在无 reader 时先令 victim 回到有效 host backing，再同址覆盖；超期不能悄悄读旧设备内容，原/W4 CPU 路径保底。未拿到完整 copy 和显存余量不发布，不把一次传输失败/拥塞变成等待。精准调度仍不保证 CPU→VII 数值逐位相同：[L5](../../control/ledger/L5-expert-trace-and-hotset.json) 比到的是局部 rel-L2。保持每 expert 的校验、同 owner 归并合同与分支状态，然后重跑严格要求的 logits/路由/已提交 token 对照。
3. **装箱优先。** 在原 W4 RAM **57,607,925,760 B = 53.652 GiB** 外，原 VII 可换槽的固定镜像为 **1,197,047,808 / 2,394,095,616 B**（8/16），总 **54.7664 / 55.8812 GiB**，未含 staging、KV、运行时、临时目的显存。以 57 GiB 可用减 2 GiB 守卫计，8 槽只余 **250,826,752 B**，16 槽**已缺 946,221,056 B**；实际 `MemAvailable` 与采样物理 VRAM 在入场再核；2 GiB 是这里的装箱假设，不放宽 L0/L5 原有 4 GiB guard。不以 “RAM 已压缩” 自动抵扣：W2/W3 不能恢复原 W4 bytes；若 CPU 时算 W3、上 VII 改算 W4，同一会话的质量/验收 target 会随命中变。首轮应为两个独立实验（固定冷位宽，或原 W4 晋升）；若合并，将可换候选限制到有 W4 backing 且 CPU/GPU 使用同一量化规格的专家，重新计算热表/收益和 parity。
4. **只以实际收益开门。** 先无搬运录制混载可用 slack 的分位数与分布，离线替换本节假定窗口；没有测到可用窗时生产默认 **cap=0（58.55% 的 K1 对照）**。有余量才由前线在同 placement 同请求下轮换 `cap=0 / ≤1 / ≤2`：报告 a) mixed 3.65 MB H2D p50/p95/p99、窗口覆盖与 deadline misses，b) DMA 引起的 CPU/Engram/常规传输 stall、VII queue 和实际 DDR bytes，c) normal-clock **总提交 token / 总墙钟**、每轮与请求 p95/p99、精度负例。只有对照未观察到晋升导致的等待/超期，且正常时钟的吞吐与尾延迟都不回归，才开启进一步灰度；p99 不是严格的零停顿保证。先在已合入的 L7 异步路径取轨迹，再用 K1 小规模试证。L7 的 **3.536 ms** 是 fenced host PCIe/sync 桶，不是可发 H2D 的空窗；当前不做 K8 动态晋升或 16 槽全 W4 默认配置。

## 4. 复现与交付界限

前线应先用 §1 曲线给自适应宽度定价，保留可直接走的 V1；cold-only 首做固定 W3 的精度与带宽对照，44 B mix 只有通过快筛、完整 holdout 和同钟吞吐后再考虑。§3 的安全窗口没量到前保留固定热表。下面是已提交匿名 trace 上的 CPU 核算入口；不读 checkpoint、不编译内核、不运行模型或访问 GPU。复现代码与 L5 的静态和旧 probation 计数交叉核对；另有 **6,144 个 g128** 在软件解释下测试 packet/lane 还原，含错位和截断负例，不是 AVX2 机器码或带宽验证。

在仓库根目录、已有 NumPy 的 Python 中（PowerShell 或 sh）：

```sh
python -B -c "from pathlib import Path; f=chr(96)*3; d=Path('docs/research/R2-wave7-vstar-and-coldbits.md').read_text(encoding='utf-8'); exec(d.split(f+'python\n# wave7_cpu\n',1)[1].split('\n'+f,1)[0])"
```

<details>
<summary>展开 CPU 复算：精确窗数、宽度包络、严格全机晋升 cap、bitpack 字节模型</summary>

```python
# wave7_cpu
from collections import deque
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import random
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path("tracks/hotset").resolve()))
from analyze import BYTES as B, LAYERS as L, indicators, place, read_trace, windows

trace = Path("tracks/hotset/routes.npz")
ledger = json.loads(Path("control/ledger/L5-expert-trace-and-hotset.json").read_text(encoding="utf-8"))
assert sha256(trace.read_bytes()).hexdigest() == ledger["capture"]["NPZ_sha256"] == (
    "62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9")
train, test, _ = read_trace(trace)
assert [len(train), sum(len(x) for _, x in train), len(test),
        sum(len(x) for _, x in test)] == [40, 2133, 20, 1103]
train_count, _, _ = windows(train)
test_count, n, _ = windows(test)
n = n.tolist()
assert n == ledger["profile"]["windows"]
layouts = {s: place(train_count[j]) for s, j in (("hot", 0), ("block8", 7))}
owners, curve = {}, {}
for tag, (ids, cuts) in layouts.items():
    owner = np.full((L, 513), 2, np.int8)  # sentinel 512 for short layer unions
    for l, (a, cut) in enumerate(zip(ids, cuts)):
        owner[l, a[:cut]], owner[l, a[cut:]] = 0, 1
    assert np.bincount(owner[:, :512].ravel()).tolist() == [1066, 4141, 15785]
    owners[tag] = owner
    cold = owner[:, :512] == 2
    panels = (test_count * cold).sum((1, 2)).tolist()
    assert [round(P / (q * L), 4) for q, P in zip(n, panels)] == ledger["profile"]["cold_U"][tag]
    common = [0] * 8
    for _, rows in test:
        v = indicators(rows)
        u = v[:len(rows)-7].copy()
        for lag in range(8):
            u |= v[lag:len(rows)-7+lag]
            common[lag] += int(np.count_nonzero(u & cold))
    curve[tag] = [[q, P, B * P, P/q, B * P/q/1e9, c] for q, P, c in zip(n, panels, common)]

def times(tag, free=False, gross=66, bw=46_400_000_000, extra=0, per_panel_us=0):
    return [F(B*P*gross, q*bw*66) + F(extra + (0 if free and i == 0 else 3), 1000)
            + F(per_panel_us*P, q*10**6) for i, (q, P, *_) in enumerate(curve[tag])]

def rates(T, p):
    return [sum(p**j for j in range(i+1)) / t for i, t in enumerate(T)]

def best(rs):
    return max(range(len(rs)), key=rs.__getitem__)  # first/tighter width on ties

def envelope(T):
    cuts = {F(0), F(1)}
    for i in range(8):
        for j in range(i+1, 8):
            if rates(T, F(1))[j] <= rates(T, F(1))[i]:
                continue
            a, b = F(0), F(1)
            for _ in range(55):
                p = (a + b) / 2
                r = rates(T, p)
                if r[j] > r[i]:
                    b = p
                else:
                    a = p
            cuts.add((a + b) / 2)
    points, out = sorted(cuts), []
    for a, b in zip(points, points[1:]):
        v = best(rates(T, (a+b)/2)) + 1
        if not out or out[-1][1] != v:
            out.append([float(a), v])
    return out

draft, hot_free, block8 = times("hot"), times("hot", free=True), times("block8")
rate_grid = {}
for p0 in (".5", ".6", ".7", ".8", ".85", ".90", ".95"):
    p = F(p0)
    a, b, c = [rates(T, p) for T in (draft, hot_free, block8)]
    rate_grid[p0] = [list(map(float, a)), [[best(x)+1, float(max(x))] for x in (a, b, c)]]
format_grid = []
for gross, us in ((66, 0), (50, 0), (44, 0), (50, 5), (44, 5)):
    T = times("hot", gross=gross, bw=43_140_000_000, extra=20, per_panel_us=us)
    format_grid.append([gross, us, 1000*float(T[-1]), float(rates(T, F(".95"))[-1])])

def demand(k):
    for label, rows in test:
        for i in range(0, len(rows)-k+1, k):
            if k == 1:
                block = rows[i]
            else:
                # Stable first occurrence per layer, the order in L5's replay.
                x = [list(dict.fromkeys(map(int, rows[i:i+k, l].ravel()))) for l in range(L)]
                block = np.full((L, max(map(len, x))), 512, np.uint16)
                for l, v in enumerate(x):
                    block[l, :len(v)] = v
            layers, cols = np.nonzero(block != 512)
            yield label, block, layers, block[layers, cols], i+2*k > len(rows)

streams = {k: list(demand(k)) for k in (1, 8)}
assert [sum(not x[-1] for x in streams[k]) for k in (1, 8)] == [1083, 111]
rows_l = np.arange(L)
rows_g = rows_l[:, None]
copy_us = F(B*10**6, 14_175_100_000)
def replay(k, ways, cap, period, gap, phase=0, lease=0, reset=False, legacy=False, tag="hot"):
    stream = streams[k]
    owner = owners[tag].copy()
    slots = np.array([x[-ways:] for x in layouts[tag][0]], dtype=int)
    assert np.all(owner[rows_g, slots] == 1)
    recent = deque()
    hist = np.zeros_like(owner, dtype=np.int16)
    last = np.zeros_like(owner, dtype=np.int32)
    eligible = np.zeros_like(slots)
    stats = np.zeros(3, dtype=np.int64)
    by = {}
    windows_open = fills = used = peak = early = 0
    prev_end = True
    for t, (label, block, ls, es, end) in enumerate(stream, 1):
        if reset and prev_end:
            hist.fill(0)
            last.fill(0)
            recent.clear()
        counts = np.bincount(owner[ls, es], minlength=3)
        stats += counts
        hit = int(counts[:2].sum())
        if t <= len(stream)//2:
            early += hit
        d = by.setdefault(label, [0, 0, 0])
        d[0] += hit
        d[1] += len(es)
        if len(recent) == 8:
            hist[recent.popleft()] -= 1
        recent.append((ls, es))
        hist[ls, es] += 1
        last[ls, es] = t
        prev_end = end
        budget_us = gap if not end and (t+phase) % period == 0 else 0
        limit = L if legacy else min(cap, budget_us//300)
        windows_open += int(not legacy and limit > 0)
        if not limit:
            continue
        h = hist[rows_g, block]
        scores = np.where((block != 512) & (owner[rows_g, block] == 2) & (h >= 4), h, -1)
        j = scores.argmax(1)
        cand, score = block[rows_l, j], scores[rows_l, j]
        old = np.where(eligible <= t, hist[rows_g, slots]*(len(stream)+1)+last[rows_g, slots], 2**30)
        v = old.argmin(1)
        evict = slots[rows_l, v]
        gain = score - hist[rows_l, evict]
        can = np.flatnonzero((gain > 0) & (eligible[rows_l, v] <= t)).tolist()
        if not legacy:
            can.sort(key=lambda l: (-int(gain[l]), -int(score[l]), l))
            can = can[:limit]
            assert len(can) <= cap and 300*len(can) <= budget_us and copy_us*len(can) <= budget_us
        fills += len(can)
        used += int(bool(can))
        peak = max(peak, len(can))
        d[2] += len(can)
        for l in can:
            e, f = cand[l], evict[l]
            assert owner[l, e] == 2 and owner[l, f] == 1
            owner[l, e], owner[l, f] = 1, 2
            slots[l, v[l]], eligible[l, v[l]] = e, t + lease
            assert len(set(slots[l])) == ways and np.all(owner[l, slots[l]] == 1)
    assert np.array_equal(np.bincount(owner[:, :512].ravel()), [1066, 4141, 15785])
    total, hits = int(stats.sum()), int(stats[:2].sum())
    assert sum(z[0] for z in by.values()) == hits and sum(z[2] for z in by.values()) == fills
    return dict(k=k, ways=ways, cap=cap, gap=gap, period=period, phase=phase, lease=lease,
                reset=reset, legacy=legacy, tag=tag, total=total, stats=stats.tolist(),
                hits=hits, pct=100*hits/total, fills=fills, peak=peak, windows=windows_open,
                used=used, by=by, early=early, late=hits-early)

def control(name, k, **kw):
    a = replay(k, 8, 0, 1, 0, **kw)
    want = ledger["replay"]["dispatch"][f"{name}_{k}"]
    assert a["stats"] == want[:3] and a["fills"] == want[4]
    return a

records = []
for k in (1, 8):
    records += [control("hot", k), control("probation", k, legacy=True),
                control("block8", k, tag="block8")]
    for ways in (8, 16):
        for cap, period, us in ((1, 4, 300), (2, 2, 600), (1, 1, 300), (2, 1, 600)):
            records += [replay(k, ways, cap, period, us, phase=a) for a in range(period)]
        if k == 1:
            records += [replay(k, ways, 2, 1, 600, lease=8), replay(k, ways, 2, 1, 600, reset=True)]

top = np.sort(test_count[0][owners["hot"][:, :512] == 2])[::-1]
oracle = [[m, int(top[:m].sum())] for m in (270, 542, 1083, 2166)]
base, dense = records[0], next(r for r in records if
    r["k"] == 1 and r["ways"] == 8 and r["period"] == 1 and r["gap"] == 600)
g, f = dense["hits"] - base["hits"], dense["fills"]
bytes_account = [B*f, B*g, B*(g-f), B*(g-3*f)]

def decode_model(blob, b, offset=12):
    # Software interpretation of the proposed 128-bit load / shuffle / shift recipe.
    if b not in (2, 3, 4) or len(blob) != 16*b:
        raise ValueError("not one code group")
    if b == 3:
        A, B_, C = blob[:16], blob[16:32], blob[32:]
        s = [A, (A+B_)[offset:offset+16], (B_+C)[8:24], C[4:]+bytes(4)]
        mask = (0, 1, 2, 128, 3, 4, 5, 128, 6, 7, 8, 128, 9, 10, 11, 128)
        tiles = [bytes(0 if i & 128 else x[i] for i in mask) for x in s]
        words = [w for t in tiles for w in struct.unpack("<4I", t)]
    else:
        words = struct.unpack("<16H" if b == 2 else "<16I", blob)
    return [(w >> (b*i)) & ((1<<b)-1) for w in words for i in range(8)]

def packet_check():
    rng = random.Random(708)
    tested = 0
    for b in (2, 3, 4):
        hi = (1 << b) - 1
        cases = [[0]*128, [hi]*128, [i & hi for i in range(128)]]
        cases += [[rng.randrange(1<<b) for _ in range(128)] for _ in range(2045)]
        for c in cases:
            wire = b"".join(sum(c[j+i] << (b*i) for i in range(8)).to_bytes(b, "little")
                            for j in range(0, 128, 8))
            assert decode_model(wire, b) == c
            tested += 1
        if b == 3:
            assert decode_model(wire, b, offset=13) != c  # misaligned PALIGNR negative
        try:
            decode_model(wire[:-1], b)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a truncated group")
    for c in range(16):
        u = struct.unpack("<f", struct.pack("<I", 0x4b000000 | c))[0]
        assert all(u - (2**23 + z) == c - z for z in range(16))
    return tested

print(json.dumps(dict(curve=curve, rate_grid=rate_grid, format_grid=format_grid,
                      hot_envelope=[envelope(draft), envelope(hot_free)],
                      promotions=records, oracle=oracle, bytes_account=bytes_account,
                      packet_groups=packet_check()), separators=(",", ":")))
```

</details>
