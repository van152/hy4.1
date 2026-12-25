# R2 Wave 16 — 层与投影自适应的冷专家位宽

**结论：1.70× 的字节目标可达，但目前不能判定它能同时降低 PPL 误差和 decode 墙钟。** 这轮对 HYCB v1 做精确字节核算，并在冻结的 L5 请求上回放。不打开 checkpoint，不执行 GPU、SSH、恢复、量化或推理。基线为已含 Wave 15 的 `main@8665ee9`，封稿核对至 `65ea833`（L25 工单和 R1 审计为文档推进，所查主线引擎未改）；硬件为 RX 9070 XT、Radeon VII、Ryzen 3900X / 60 GiB RAM。项目的历史硬件数据沿用 [Charter](../../CHARTER.md)、[Scoreboard](../../SCOREBOARD.md) 和 [Graveyard](../../GRAVEYARD.md)，与本轮 CPU 计数分开。

- **必要代价：** 全模型的 cold down 坚持 W3 或更高，即使 GU 全 W2，也至多 **1.631681×**。全保早/晚十层 W4 的上界更低；1.70× 要把一部分 down 行也降为 W2，而不是只压中层 GU。
- **可行候选：** 用高位宽保护 E 层的 down，优先降 M 层的 GU 与低风险 down。A70R 对 L5 训练未见的专家保留 W4 identity，六种固定摆位的冷驻留比为 **1.700808–1.702934×**。代表性 coding 上，访问加权只有约 **1.698×（V1）/ 1.691×（V8）**；不能把驻留比当 DDR 比或吞吐倍数。
- **工程优先级：** 先让 [L24](../../control/briefs/L24-cold-mixedbit-e2e.md) 的固定 1.534× 建立正确性及容量对照；随后试保守 A65，再争取 1.70×。固定样例已覆盖 [Wave 15](R2-wave15-memory-envelope.md) 的 64/64 个预算场景，暂不为多省 3–4 GiB 推迟该集成。1.75× 是压力点，不做默认。

## 1. 先算实际格式，而不是平均 bit 数

对象为 checkpoint 层 **1–41** 的专家；层 0 是 dense。每层 512 选 16。每个专家的 gate、up 和 down 都是 **1,536×1,536**；GU 两块合存，按相同输出 ID 成对分 bank，不能给同一对的 gate 和 up 分配不同位宽。HYCB v1 的分配单位是 GU 行对或 down 输出行，每行的 12 个 g128 组同位宽；**不是** down 的输入列，也不是给每组单独选宽。W4 参考是原 checkpoint INT4-g128 + BF16 scales，不是重新量化的 FP16 教师。[几何](../../engine/kernels/moe.hpp#L9) · [ABI](../../engine/kernels/cold_mixedbit.hpp#L8) · [packer](../../engine/kernels/cold_mixedbit.pack.cc#L138)。

原 W4 panel：`3 × 1,536 × 12 × (64+2) = 3,649,536 B`。HYCB 头/目录 64 + 6×32 = 256 B。对 bank `(n,b,q)`，`q=2`（GU）或 1（D），`g=12*q*n`，`A64(x)=64*ceil(x/64)`：

```text
P(n,b,q) = A64(2*n) + A64(16*b*g) + A64(2*g) + [b<4]*A64(g)
encoded_size = 256 + sum(P)
```

四项分别是 u16 行 ID、packed codes、BF16 scales 和 W2/3 的 u8 zero points。**W2/3/4 是 35/51/66 B/g128**，不是 34/50/66。W4 bank 保留原 nibble 和 scale；全 W4 包反而比原件多 6,400 B。arena 账另采用 `A256(size)` 的保守步长与 Wave 15 的目录/页表规则；DIO/磁盘 I/O padding 不等于 CPU 每次执行全读。

| 对照 | HYCB v1 bytes/panel | 原 W4 / HYCB |
|---|---:|---:|
| L12 example | 2,379,008 | 1.534058 |
| 全 W4 identity | 3,655,936 | 0.998249 |
| 全 W3 | 2,826,496 | 1.291187 |
| 全 W2 | 1,941,760 | 1.879499 |
| GU2 + D3 | 2,236,672 | 1.631681 |
| GU3 + D4 | 3,102,976 | 1.176141 |

[L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json) 的 example 不是“每个权重都同 bit”；它让**每个冷面板使用相同的配额** `GU=(922,461,153); D=(921,460,155)`（每列为 W2/W3/W4）。实际 ID 按 W3 误差优先保高位，再按 W2−W3 代价选择低位。现有 [calibrated 路径](../../engine/kernels/cold_mixedbit.py#L119) 已支持按专家的 F32 激活重要度和全局价格，但不保证精确总字节，未见样本时可回到 W4；本报告的模板不是其现成 mode。

### 两条边界

**D 全 W3 的上界。** GU2/D3 是这种规则的最小包，`3,649,536/2,236,672 = 1.631681…`。若 GU 都 W2，D 的 W3→W2 每行理想净省 **192 B**，真实 bank 对齐还会取整。下表先给忽略 bank padding 的必要下界，再枚举 0…1,536 个 D2 行所得的**单 panel**精确可行起点（D其余 W3，无 W4）。异质 panel 的约束是总账，不能把单 panel 起点强套在每层；提高 GU、保护 D4 或回退 W4 都额外占预算。

| 目标比 | 每 panel 目标上限 (B) | D2 行下界 | 编码最少 D2 行 | 编码 B | 256 B 步长最少 D2 行 | 步长 B |
|---:|---:|---:|---:|---:|---:|---:|
| 1.65× | 2,211,840 | 130 | 131 | 2,211,712 | 131 | 2,211,840 |
| 1.70× | 2,146,785 | 469 | 470 | 2,146,624 | 471 | 2,146,560 |
| 1.75× | 2,085,449 | 788 | 789 | 2,085,376 | 789 | 2,085,376 |

**不能“整层保位”后仍要 1.70×。** 设 E 层 cold 比例为 (f_E)，其最小尺寸 (b_E)，其余全 W2，最大压缩比为 `B/(f_E*b_E + (1−f_E)*1,941,760)`。用原 W4 裸 panel 作为 E 层的乐观下界（identity wrapper 只会更大），六种摆位均不超过 **1.554×**；即使 E 只固定 GU3+D4，仍不超过 **1.645×**。需保护**被测敏感的行或专家**，不是十层一刀切。反之，完全不保护可到约 1.88×，只是一条容量极限，未给质量证书。

## 2. 冻结模板：做到 1.65–1.75× 需要哪些行

E 为层 1–5、37–41（10 层），M 为 10–32（23 层），S 为其余 8 层。**这些是先验分组，不是 Hy4 的实测敏感度排序。** 行数配额先固定；哪个 row ID 去哪档由 §3 的校准决定。E 的 D 不用 W2，保少数 D4/GU4；中间层也允许保留例外。所有候选仅改变 cold，hot GPU 四块 W4/scale 原样，router、gain、合并及提交语义不改。改 owner 会影响 FP32 分组归约，另验 parity。

| 模板 | E：GU / D | S：GU / D | M：GU / D |
|---|---|---|---|
| A65（首个自适应候选） | 960,384,192 / 0,1152,384 | 1408,128,0 / 512,1024,0 | 1472,64,0 / 1088,448,0 |
| A70 | 1152,288,96 / 0,1344,192 | 1440,96,0 / 768,768,0 | 1472,64,0 / 1248,288,0 |
| A70R（预留冷专家 W4 回退） | 1152,288,96 / 0,1344,192 | 1440,96,0 / 768,768,0 | 1472,64,0 / 1376,160,0 |
| A75（压力点） | 1344,160,32 / 0,1440,96 | 1472,64,0 / 1024,512,0 | 1536,0,0 / 1312,224,0 |

行序 `(W2,W3,W4)`；A70R 另把 `train_count(l,e)=0` 的 cold panel **整包**替换成 W4 identity，而非零填充或在启动时临时回退。为此 M 的 D3 配额比 A70 少 128 行，每个未回退的 M panel 省 24,576 B；**这是加重已见 M 层的量化，不能说 A70R 质量必优于 A70**。A75 的多数 M-D 行用 W2；比率跨 1.75 边缘不构成部署优势。

| 模板 | E 编码 / arena 步长 (B) | S 编码 / 步长 (B) | M 编码 / 步长 (B) |
|---|---:|---:|---:|
| A65 | 2,596,096 | 2,187,520 | 2,052,352 |
| A70 | 2,453,248 | 2,126,080 | 2,021,632 |
| A70R | 2,453,248 | 2,126,080 | 1,997,056 |
| A75 | 2,339,200 → 2,339,328 | 2,064,640 | 1,984,768 |

未标箭头的列编码长度=步长；identity 是 3,655,936 B。用 [Wave 14 order](R2-wave14-domain-matrix-and-morph.md) 的 K1 train-only 排名：A0 前缀再分逐层 owner，B25 先过滤本卡层。两种表各覆盖三档容量。A0 L5 是历史锚，不作启动证明；A0 W15 为 4K FP32 常驻 DFly 的历史显存余量模型；B25 W15 为 128K Q8_0 CLI。两种 W15 原 W4 行都是 host cap 负例；并未将原 W4 成功 load 视为先决。下表为 **cold slab**，不含页表、目录、staging；分子恒为 `cold 数×3,649,536`。模板名是目标近似：例如 A65 在非 coding 的 A0 两行略低于 1.650000；A70R 才是在下列六行都过 1.700000 的带回退例。

| 冻结布置 | G0/VII 热槽 | cold E/S/M | A65 比率 | A70 比率 | A70R 比率 | A75 比率 | A70R cold slab (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 L5 global | 1,066/4,141 | 3,859/3,116/8,810 | 1.649907× | 1.699222× | 1.700853× | 1.748519× | 33,870,019,328 |
| A0 L5 code | 1,066/4,141 | 3,766/3,124/8,895 | 1.652248× | 1.701194× | 1.702934× | 1.750237× | 33,828,625,664 |
| A0 W15 global | 1,225/4,090 | 3,832/3,094/8,751 | 1.649927× | 1.699239× | 1.700808× | 1.748534× | 33,639,181,568 |
| A0 W15 code | 1,225/4,090 | 3,751/3,096/8,830 | 1.652012× | 1.700994× | 1.702665× | 1.750061× | 33,602,488,064 |
| B25 W15 global | 2,597/2,226 | 3,930/3,174/9,065 | 1.650592× | 1.699796× | 1.701697× | 1.749013× | 34,676,761,856 |
| B25 W15 code | 2,597/2,226 | 3,872/3,188/9,109 | 1.651962× | 1.700951× | 1.702908× | 1.750022× | 34,652,109,056 |

### 稀有专家的反例：触达次数不是校准样本

[冻结 L5 捕获](../../tracks/hotset/routes.npz) 共有 40 train / 20 test 请求；2,133 / 1,103 行，每行 656 路由。用训练请求统计 coverage，只能知道 ID 被选过，**没有**专家输入、gain、logits、L0 全金标或真实误差。在这些摆位上，五域训练合并有 **115** 个未见 cold ID；单 coding 校准若只有同等路由覆盖面，未见者远更多。下表同时给从所有观察不足者回退到 W4 identity、其余冷 panel 即使全 W2 的乐观压缩极限。

| 摆位 | cold 总数 | 五域 train 零次 | <4 次 | <8 次 | 仅 code train 零次 | <8 次全回退的上限 | E 全原 W4 上限 | E 全 GU3/D4 上限 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 L5 code | 15,785 | 115 | 687 | 1,641 | 2,852 | 1.721508× | 1.553521× | 1.644821× |
| A0 W15 global | 15,677 | 115 | 687 | 1,641 | 2,276 | 1.720511× | 1.546938× | 1.639798× |
| B25 W15 global | 16,169 | 115 | 687 | 1,641 | 2,309 | 1.724951× | 1.548482× | 1.640977× |

例如 A0 L5/code 有 **2,852** 个仅 code 未见 cold ID；1.65× 目标在其余全 W2 的最乐观界内，也只容 **2,487** 个 W4 identity 回退，因而已经不可能。五域覆盖好也不代表每个专家分布稳定：同机真实激活样本不足时优先补独立校准、减保护以外的非敏感位宽，或放宽压缩目标；不能把未见样本全记零风险，也不把这四个留出请求拿回去选位宽。

## 3. 如何识别敏感行，而不是把层号当标签

Xie 等（[ACL Findings 2025，§3–5](https://aclanthology.org/2025.findings-acl.1386.pdf)）在 Mixtral 等模型报告下投影有较多 outlier，且投影消融支持多给 D 比特；不能外推到 Hy4 的每层、每专家。两处又不同于那些模型：这里 D 输入是有裁幅的 SiLU×up，且 GU 共用行 ID bank。MoEQuant（[ICML 2025](https://proceedings.mlr.press/v267/chen25aa.html)）指出专家之间的校准覆盖、专家内部的路由亲和度都不均；与用真实 combine gain 的做法一致。HAWQ-V2（[NeurIPS 2020](https://papers.nips.cc/paper/2020/file/d77c703536718b95308130ff2e5cf9ee-Paper.pdf)）支持以曲率和误差预算作混合精度分配；其通用方法不是 Hy4 的校准结果。NatScale（[2026-10 预印本](https://arxiv.org/abs/2610.20353)）联合评估三投影，并区分原模型保真与 PPL；这里同样不拿局部 MSE 直接代替 PPL。**没有找到能给本 checkpoint 的 1–5/37–41 相对 10–32 签固定倍数的直接数据。**

### 一条敏感度公式，两级成本

对 W4 教师的 token (t) 和已选专家 (e)，记专家输入为 `x_t`、真实 combine gain 为 `a_te`，输出是 `f_e(x)=D h(Gx,Ux)`，`h(g,u)=SiLU(min(g,10))*clip(u,-10,10)`，按元素作用。(R_l) 是共享的 routed-up。对一组候选 bank，在**同一教师输入**上可直接重算：

```text
h0 = h(G x, U x),  h1 = h(G_b x, U_b x)
delta_f = D_b h1 − D h0
        = D (h1−h0) + (D_b−D) h0 + (D_b−D) (h1−h0)
delta_r = a_te R_l delta_f
```

这保留 GU 的乘积、截断和 D×GU 交叉项，不假设两投影相互独立。推荐的**精度升级收益 / 实际字节**：

```text
S(l,e,b) = 1/(2 Σ_t w_t) · Σ_{t:e∈route_l(t)} w_t · v_tᵀ F_t v_t
v_t = J_{l,t} delta_r ,  F_t = diag(p_t) − p_t p_tᵀ
priority(b→b') = [ S(l,e,b) − S(l,e,b') ] / [ bytes(b') − bytes(b) ].
```

`p_t` 为原 W4 teacher 的 softmax；`J` 将 routed 残差传播到所评分 logits，含 combine RMSNorm、iHC/后续层与 head，在冻结离散选择的局部可微分支上近似。二次式是 teacher KL 的局部 Gauss–Newton 代理，不是标注 NLL，也不包含跨专家/层相消；序列上的扰动若传播到后续位置，要么把这些位置也纳入输出向量和加权 KL，要么明确只算同位代理。没有后段 Jacobian 时先用 `a_te² ||R_l delta_f||²`（或 `||a_te delta_f||²`）和分层短 probe 的**实测**放大系数筛少数候选；把频率与幅度分开报告。若对所有训练 token 求和，访问频率已在出现次数里，不再乘一遍；仅在按每专家的条件均值时才乘目标域的曝光权重。(w_t) 用预先冻结的请求/域配比，不能凭测试结果调。

**快筛每一行**可复用 [L12 sensitivity](../../engine/kernels/cold_mixedbit.py#L109) 的对角统计：在 clip 区间内求 `h_g,h_u`，GU 行对 r 的扰动是 `D[:,r]*(h_g[r] Δg[r] + h_u[r] Δu[r])`；D 输出行 j 的扰动是单位方向 `e_j*(ΔD[j,:]·h0)`。暂忽略协方差时，GU 的每项输入权重可用 `||D[:,r]||² Σ_t w_t a_te² h_g[r]² x_t[i]²`，up 换其导数；D 则用 `Σ_t w_t a_te² h0[i]²`。门限附近用上面的 exact local 重算，不用导数定安全；例如 D 的激活或输出方向被下游抑制时，D 反而可以较不敏感。对角分数负责**提名**，少量真实局部重放和整网 loss 负责否决。

### 分配、再校准与共赢的充分代理条件

1. **分开训练、调参和验收请求。** 用原 W4 的独立真实 F32 trace 捕获 `route_ids, route_weights, latent, expert_gate_up, expert_out`，至少覆盖 coding、math、zh、en、chat；长窗与普通短窗再分层。逐层/逐专家限制采样规模、增加长尾覆盖；相同请求不切进多个集合。起步用 E/S/M 为 prior，做 GU-only、D-only、联合三种单层扰动来检验先验。报告按真实样本覆盖的分位数和每域最坏值，不强行证明“早晚总是更敏感”。L5 的 routing count 只用于估计 exposure 与冷读。
2. **固定原 W4 分组/码本搜索，比较 2/3/4 的边际。** 先对每个 `(l,e,GU 行对或 D 行)` 求候选扰动；W4 直接拷贝原值与 scale。保留高风险、近路由边界、高 gain 或样本覆盖不足者；不足时先退 W3/W4 或补采。按 `argmin_b [score_b + λ bytes_b]` 取候选，用 (λ) 搜字节价；对每个固定模板的 bank 数量可用行→位宽桶的带容量最小费用分配。边际排序只是启发式，全局预算若要最优须以按 panel 算出对齐后的候选为离散选项解约束选择。最终以实际 `Σ align256(P_i)`、目录和可行性检查为准，不能从受 `--price` 影响的非对齐名义字节宣布达标。
3. **允许损益都为正，但要求证据。** 示例：把 32 个 E-D 行从 W2 升 W3 成本 **6,144 B**，换掉 32 个低风险 M-GU 行对的 W3→W2 放出 **12,288 B**（整 bank 32 行对齐前提）。若实测代理改善 `S_E2−S_E3` 大于 `S_M2−S_M3`，则该交换同时省 **6,144 B** 并降低此代理。若反过来就不能赢；跨专家/层和夹逼非线性还可能翻盘。将这个条件扩到实际整表，并用 **固定 1.534× example** 和一个**同字节、无层敏感先验**的对照；分辨是层分配、GU/D 分配还是只因另一种低位码本。保守顺序 A65→A70（或 A70R）；A75 只有两次独立验收均足够后才做压力试。质量差就停在 1.534× 或更保守，而不是改验收阈值。
4. **复查实际 target。** 冻结 same placement、FP32 KV/激活基线，再另开 native activation QDQ、Q8_0 KV、DFly 的单变量。短时同 teacher forcing 看 top-16 边界与增益、路由变化、KL 和 logit margin（同前缀下 `top1_margin > 2*max_abs(delta_logits)` 足以保 top-1，不保之后不同历史）。长时 greedy 自由生成与验收墙钟重测 AL/回退；同一个近似 target 内的 C++/串行/spec parity 只是提交正确，不等于原 W4/FP32 质量。

## 4. 读得少多少：路由复算与速度门

对真实 L5 **同请求**滑窗，逐层取 (V) 个已送验行的 cold ID 并集。**每个不同 panel 计一次**，不按被接受行数删账。V8 是教师轨迹的滑窗，不是修后 DFly 的 proposal；它没有实际错误分支，也没有 acceptance。下表编码字节按冷访问权重，A75 不计 arena 尾对齐到实际可访问 payload；它仍是逻辑读量，非 DDR 控制器或 CPU 解包实测。

| 拓扑/表 · 留出 | V | 窗数 | U 累加 E/S/M | W4 GB/窗 | 固定例 GB/窗 | A65 GB/窗 | A70 GB/窗 | A70R GB/窗 | A75 GB/窗 | A70R 访问比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 L5/global · coding | 1 | 238 | 21,291/17,308/44,158 | 1.269011 | 0.827225 | 0.772113 | 0.749166 | 0.745008 | 0.727656 | 1.70335 |
| A0 L5/global · coding | 8 | 210 | 106,365/74,171/194,318 | 6.514491 | 4.246575 | 3.986634 | 3.864156 | 3.844057 | 3.750579 | 1.69469 |
| A0 L5/code · coding | 1 | 238 | 12,341/10,585/23,824 | 0.716873 | 0.467305 | 0.437347 | 0.424132 | 0.422074 | 0.411796 | 1.69845 |
| A0 L5/code · coding | 8 | 210 | 71,469/53,863/124,492 | 4.341627 | 2.830159 | 2.661277 | 2.578692 | 2.566764 | 2.502265 | 1.69148 |
| B25 W15/global · 五域 | 1 | 1103 | 79,304/62,321/175,058 | 1.047820 | 0.683038 | 0.635984 | 0.617366 | 0.613691 | 0.599844 | 1.70741 |
| B25 W15/global · 五域 | 8 | 963 | 407,519/282,288/778,687 | 5.565235 | 3.627787 | 3.399386 | 3.296086 | 3.277634 | 3.200005 | 1.69794 |
| B25 W15/code · coding | 1 | 238 | 13,261/11,135/25,459 | 0.764486 | 0.498342 | 0.466537 | 0.452417 | 0.450190 | 0.439244 | 1.69814 |
| B25 W15/code · coding | 8 | 210 | 76,661/56,217/132,999 | 4.620608 | 3.012017 | 2.833123 | 2.745073 | 2.732150 | 2.663645 | 1.69120 |

A0 L5/code 的 R 版条件收益最容易解释：

| V | 未见 W4 fallback 的累计触达 | A70R 逻辑 GB/窗 | 较 1.534× 的读量降幅 | 38 GB/s DDR 差价 (ms/窗) | 40 GB/s 差价 (ms/窗) | 40 GB/s 多付的每 unique panel 上限 (µs) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60 | 0.422074 | 9.68% | 1.190 | 1.131 | 5.757 |
| 8 | 348 | 2.566764 | 9.31% | 6.931 | 6.585 | 5.535 |

速度充分门（其余路径同，固定宽度/工作）：新增或省掉的 AVX2 拆码、分 bank、调度和**暴露**的等待净差，须小于 `(D_example − D_adaptive)/β`。V1 的差价只是约 **1.13 ms**（40 GB/s），不是 10% 全机加速；热命中高使可节省的总 DDR 更少。混位不会自动少做 MAC；2-bit、3-bit 的 shuffle/灌码和多 bank 访问费用不同，(m) 重用改变摊销。先同批次同 U、m、原始路由 replay，分别报各 bank 和 (m=1,2,3…8) 的冷核 wall/counters，再同 owner、上下文与输入做无草稿 K1 A/B；之后才联动 spec。拿 [L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json) 的合成 U115/U128 反慢（351.776→414.505 / 821.258→984.291 ms）和 L18 `7225fe4:control/ledger/L18-device-greedy-and-overlap.json` 的 N54 低 m（U128 new/W4 **1.0167**，区间跨 1）作负对照，不拿 Windows unpack 当 3900X 的测量。

测全栈时比 **总提交 / 外层 normal decode wall**，同精度、拓扑、实际 slot、预填充策略、核心及温度，TTFT/prefill/load 单列；先比较同 offer、再允许运行时改变选宽。按实际 `E[C(V)]` 分配已付的所有送验行与 paid‑V1，不填常数 AL8；混位可能改变目标分布及 AL，即使同 V 少读也不保证吞吐上升。也不再扣已经存在的 GPU hot/shared overlap 或 L19 Engram AIO。

### 带回 Wave 15 的两笔主存账

同一实际槽位，W4/固定例来自原 [Wave 15 求解器](R2-wave15-memory-envelope.md)。A65/A70/A70R/A75 保留相同 8 pin credits、worker、metadata、service/reserve 与 16 B/冷 ID 目录费，只用逐 panel 256 B 计价重算 slab 的 4 KiB 对齐/页表。GPU hot 和 KV **完全相同**；不包含未实现的 loader 新开销。以下精算两行，不是说已经复测所有 64 行的 adaptive 版本。

| Wave 15 参考配置 | W4 总 charge (B) | 1.534× (B) | A65 (B) | A70 (B) | A70R (B) | A75 (B) | A70R 再省 (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 4K FP32 / D1 HTTP | 61,992,799,936 | 42,036,006,592 | 39,411,736,256 | 38,403,448,512 | 38,372,327,104 | 37,452,353,216 | 3.412 |
| B25 128K Q8_0 CLI | 62,181,013,184 | 41,597,912,768 | 38,876,837,568 | 37,839,926,976 | 37,801,080,512 | 36,861,126,336 | 3.536 |

**L24 兼容条款。** 在所查的主线引擎中 `HY4_COLD_FORMAT=mixedbit` 尚不是可用入口；L24 工单目标先是固定 2,379,008 B，不能假设其活工作树已经实现 variable stride。HYCB v1 bank/行语法允许不同合法 `byte_length`，但只要 loader 坚持常量 stride，就**不能**装进比固定例大的 E/identity panel，也拿不到较小 M panel 的 RAM 余量。向 L24 推荐在固定例验收之后加**预检确定偏移与长度**的 sidecar：
- manifest 绑定 checkpoint revision、topology、实际 owner hash、原 W4 hot 四块指纹、每 `(layer,id)` 的片段 `offset,length,sha256` 和 ABI/校准记录。严格匹配 cold ID 集；GPU ID 不接受 HYCB。页/流对齐、重叠或溢出、错误 ID、异常 bank、校验失败全部拒绝。容量用 **实际尺寸之和**、逐卡较紧余量、live MemAvailable/cgroup 和 57 GiB 硬闸，不用标称压缩比。
- 预打包，或只在 bounded scratch 流式形成 cold 格式，**不允许先驻全量 W4 再加新 slab**；混位保留到 CPU `m=1…8` GEMM，不在常驻 RAM 上展开整模型。身份提升必须拿 checkpoint 的原 W4；线上 profile morph 与混位转换先禁组合。L21 的原 W4 两面板 swap 不能用 W2/W3 反解原件，换表使 manifest owner 失效。原 W4 默认保持，坏包 fail closed，不能静默改目标或丢失本已付读。
- 先 fixture 核对 `size()+align`、断点/尾坏件/1 B cap/host alive credit、再以真实 sidecar 验每卡、祖先 cgroup、load 后/READY/长 prefill 峰值；模型真实身份、动态预算、调度 parity、质量、速度是五张独立验收单。

## 5. oak-direct 的 60 秒 CPU 拒绝性筛查

这是 **获得独立授权后的操作卡**，本轮不执行。沿 [Wave 15 首小时](R2-wave15-memory-envelope.md#L175)，安排在 **49–56 min**，已结束 GPU 窗口、AIO/DMA/锁与进程树均排空。选择**一个**预先入围的 adaptive 候选；参考 W4 full 和固定例的同输入 JSON 在此前独立准备，不要求一分钟串跑三个 full forwards。

| 截止 | 实施与判据 |
|---|---|
| **准备（不计 60 s，缺件则 BLOCKED）** | 本 boot 的 RAS/CPU/cgroup 门通过，无残留 GPU owner；预置匹配 ABI 的 CPU-only HYCB 库/解释器、冻结 L0 `full.npz`、候选有效 sidecar 或逐 panel 文件、同配置固定 example 的 baseline。离线完成 pack，验证所有长度、owner/hot hash 和冷包完整性，运行 `identity` 对拍原 W4 logits 并冻结 stamp。不能只带 [golden.json](../../oracle/golden.json) 的 SHA 或把 pack/identity 夹进探针。 |
| **0–60 s，单候选** | CPU only，按本次验证后的物理核选择四个单核，线程 4、interop 1。走同脚本 `screen` / _candidate，真实 42 层 F32、5 个金标 ID `802 8778 299 12749 341`，读触达的 cold panels。内层 60 s 含 imports/I/O/forward/scoring；另用外部绝对截止包含进程启动。 |
| **截止必须有可验证结果** | 5×120,832 = **604,160 logits** 都 finite、cold path 确实触达、**5 行 top‑1 无翻转**、4 个 next-token 标签的平均 ΔNLL **≤ ln(1.01) ≈ 0.00995033 nats/token**。形状、gold、hash/manifest/identity 或 cold touches 不符立即拒绝；超时/无结果或未能 drain 为未验证，退出 124 不是通过。 |

旧脚本只懂按层固定 quota 的 `ranks+gpu` owner。以下命令**只适用于它能确切表示的同一 owner 的 manifest**，不把非均匀 B25 或任意 Wave 14 order 伪装成它。对实际 L24/W16 布置必须先接入/验证读取明确 owner 的 screen adapter，保留上述检查；没有 adapter 就记 BLOCKED。命令形状（在**已通过现场安全核核验**且加入有效 57 GiB 无 swap scope 后；0–3 只是历史映射示例）：

```bash
timeout --kill-after=2s 58s taskset -c 0-3 \
  env OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B engine/kernels/cold_mixedbit.py screen "$CANDIDATE" \
  --teacher "$FULL_NPZ" --model "$MODEL" --lib "$HYCB_CPU_LIB"
```

只把退出码 0 且有完整 JSON 作为**不拒绝**：[脚本](../../engine/kernels/cold_mixedbit.py#L202) 计算 `PPL_q/PPL_W4=exp(mean ΔNLL)`，日志同时留逐 token NLL、max_abs、rel_L2、cold taps/touches；其内部超时从启动子进程算，外层截止后还要确认任何子进程或 I/O 已退休。历史 L0 full **34.418 s** 不含 imports，也不是候选耗时，不能保证当场完成。旧脚本只给候选对原 W4 的 4 标签 gate；这不可能证明总体 PPL 优于 1.534×。

**从不拒绝到共赢的正式门：** 把 W4、例包和 adaptive 在字节/格式固定且独立的长文本与领域 held-out 上配对。主要量为 `D = mean(NLL_adaptive−NLL_example)`，按相同 token 与上下文对齐并用 **请求级**分域配对 bootstrap（不把相邻 token 当独立重复）；预先冻结候选主比较与家族，要求总体 (D) 的单侧 95% 上界 <0，且各关键域在事前确定的容忍量内，不用均值遮住 coding 或中文回归。另报相对 W4 的签名 ΔNLL、PPL 比、teacher KL、greedy 一致性和分组尾风险；若声称“更接近 W4 的 PPL”，还要比较相对 W4 ΔNLL 的**绝对偏离**，负 ΔNLL 改善数据拟合不自动等于恢复原 target。实际速度要求 native 同钟按请求配对贡献的总吞吐提升、p95 不退，32K→128K 逐步重新验容纳/回滚/needle，不在短筛报 128K 生效。**本轮尚无任何候选或固定例的真实 PPL/速度对照。**

## 6. 离线复算

从仓库根目录执行下面的入口。需要当前仓库的 NumPy、只读 L5 工件和已提交的 Wave 15 求解器，不需模型、外部网络或 GPU。输出 panel 大小、D2 边界、逐层分区的 cold 集、六组驻留和五域/总体的 V1/V8 unique 计数、以及两行替换内存账。这里执行字节/路由模型，**不是**执行 C++ pack 或 PPL 计分。

```powershell
python -B -c "from pathlib import Path; f=chr(96)*3; s=Path('docs/research/R2-wave16-layer-adaptive-bits.md').read_text(encoding='utf-8'); exec(s.split(f+'python\n# wave16_bytes\n',1)[1].split('\n'+f,1)[0])"
```

```python
# wave16_bytes
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("tracks/hotset").resolve()))
import domain_profiles as dp

DIM, GROUP, B, X = 1536, 12, 3649536, 2379008
EX = (922, 461, 153, 921, 460, 155)
P = list(range(1, 6)) + list(range(37, 42))
M = list(range(10, 33))
LAYER = np.array([0 if l in P else 2 if l in M else 1 for l in range(1, 42)])
SHAPES = {
    "A65": [(960,384,192,0,1152,384),(1408,128,0,512,1024,0),(1472,64,0,1088,448,0)],
    "A70": [(1152,288,96,0,1344,192),(1440,96,0,768,768,0),(1472,64,0,1248,288,0)],
    "A70R": [(1152,288,96,0,1344,192),(1440,96,0,768,768,0),(1472,64,0,1376,160,0)],
    "A75": [(1344,160,32,0,1440,96),(1472,64,0,1024,512,0),(1536,0,0,1312,224,0)],
}
CASE = {
    "A0-L5-global": ("A0", "global", (1066,4141)),
    "A0-L5-code": ("A0", "code", (1066,4141)),
    "A0-4K-global": ("A0", "global", (1225,4090)),
    "A0-4K-code": ("A0", "code", (1225,4090)),
    "B25-128K-global": ("B25", "global", (2597,2226)),
    "B25-128K-code": ("B25", "code", (2597,2226)),
}

def up(x, a):
    return ((x+a-1)//a)*a

def size(counts):
    assert len(counts) == 6 and min(counts) >= 0
    assert sum(counts[:3]) == sum(counts[3:]) == DIM
    ans = 256
    for i, n in enumerate(counts):
        bits = i%3+2
        g = n*(2-i//3)*GROUP
        ans += sum(up(x,64) for x in (2*n,16*bits*g,2*g,(bits!=4)*g))
    return ans

def hist(requests, v):
    out = np.zeros((41,512), dtype=np.int64)
    n = 0
    for label, routes in requests:
        l = np.arange(41, dtype=np.int32)[None,:,None]*512
        z = (l+routes).reshape(len(routes),656)
        for i in range(len(z)-v+1):
            out += np.bincount(np.unique(z[i:i+v]), minlength=41*512).reshape(41,512)
            n += 1
    return n, out

def by_tier(count):
    return [int(count[LAYER==i].sum()) for i in range(3)]

def pages(a):
    result = 0
    for _ in range(4):
        a = 4096*(1+a//(512*4096))
        result += a
    return result

def reprice(n, charge, new_payload):
    pin = 33591296
    old = up(n*X,4096)
    new = up(new_payload,4096)
    return charge-old-pages(old+pin)+new+pages(new+pin)

def calc():
    base, two = EX, (DIM,0,0,DIM,0,0)
    id4, w3, d3 = (0,0,DIM,0,0,DIM), (0,DIM,0,0,DIM,0), (DIM,0,0,0,DIM,0)
    rim = (0,DIM,0,0,0,DIM)
    assert [size(f) for f in (base,id4,w3,two,d3,rim)] == [X,3655936,2826496,1941760,2236672,3102976]
    caps = [F(33,20), F(17,10), F(7,4)]
    floors = []
    for r in caps:
        budget = B*r.denominator//r.numerator
        lin = (size(d3)-budget+191)//192
        feasible = [(k,size((DIM,0,0,k,DIM-k,0))) for k in range(DIM+1)
                    if size((DIM,0,0,k,DIM-k,0)) <= budget]
        k, v = min(feasible)
        assert k>=lin and k>0 and F(B,v)>=r
        aligned = min((i,up(size((DIM,0,0,i,DIM-i,0)),256)) for i in range(DIM+1)
                      if up(size((DIM,0,0,i,DIM-i,0)),256)<=budget)
        floors.append([float(r),budget,lin,k,v,*aligned])
    pp = {k:[size(t) for t in ts] for k,ts in SHAPES.items()}
    pad = {k:[up(b,256) for b in bs] for k,bs in pp.items()}
    assert all(0<=q-p<256 for k in pp for p,q in zip(pp[k],pad[k]))

    tr,te = dp.dataset()
    scores,train_rows = dp.train_profiles(tr)
    orders,_ = dp.profiles(scores,False)
    visits = dp.route_counts(tr)
    obs = [(k,dp.route_counts([(label,z) for label,z in tr if label==k])) for k in dp.DOMAINS]
    windows = {k:[hist([z for z in te if k=="all" or z[0]==k],v) for v in (1,8)]
               for k in (*dp.DOMAINS,"all")}
    assert [a[0] for a in windows["code"]]==[238,210]
    assert [a[0] for a in windows["all"]]==[1103,963]
    layouts, replay = {},{}
    for name,(top,profile,slots) in CASE.items():
        o = (dp.owner_a0 if top=="A0" else dp.owner_b25)(orders[profile],slots)
        c = o < 0
        cs = by_tier(c)
        nc = sum(cs)
        assert nc == 20992-sum(slots)
        payload = {k:np.broadcast_to(np.asarray(bs)[LAYER,None], c.shape)
                   for k,bs in pp.items()}
        payload["A70R"] = np.where(visits==0,size(id4),payload["A70R"])
        sizes = {k:int((((a+255)//256)*256)[c].sum()) for k,a in payload.items()}
        rare = [int(np.count_nonzero(c & (visits<t))) for t in (1,2,4,8)]
        low1,low8 = [F(nc*B,nc*size(two)+k*(size(id4)-size(two))) for k in (rare[0],rare[-1])]
        miss = {k:int(np.count_nonzero(c & (seen==0))) for k,seen in obs}
        counts = [int((z & c).sum()) for z in [LAYER[:,None]==i for i in range(3)]]
        assert counts==cs
        layouts[name] = dict(cold=cs, fixed=nc*X, raw=nc*B,
            seen=[nc-k for k in rare],miss=miss,
            packs={k:[v,float(F(nc*B,v))] for k,v in sizes.items()},
            guard=[nc*size(id4)//1, float(low1),float(low8),
                   float(F(nc*B,cs[0]*B+(nc-cs[0])*size(two))),
                   float(F(nc*B,cs[0]*size(rim)+(nc-cs[0])*size(two)))],
            guard_q=[max(0,(int(F(nc*B,1)/r)-nc*size(two))//(size(id4)-size(two))) for r in caps])
        replay[name] = {}
        for d, records in windows.items():
            replay[name][d] = rows = []
            for v,(n,f) in zip((1,8),records):
                u = by_tier(np.where(c,f,0))
                modes = {}
                for k,a in payload.items():
                    traffic = int((a*f)[c].sum())
                    assert traffic>0
                    gap = sum(u)*X-traffic
                    modes[k] = [traffic,float(F(sum(u)*B,traffic)),gap]
                rows.append(dict(v=v,n=n,u=u,total=sum(u),fallback_hits=int(f[c & (visits==0)].sum()),packs=modes))
    g = replay["A0-L5-global"]["code"]
    q = replay["A0-L5-code"]["code"]
    assert [r["total"] for r in g]==[82757,374854] and [r["total"] for r in q]==[46750,249824]

    # Reuse the exact non-arena terms from the previously verified Wave 15 solver.
    book = Path("docs/research/R2-wave15-memory-envelope.md").read_text(encoding="utf-8")
    fence = chr(96)*3
    code = book.split(fence+"python\n# wave15_solver\n",1)[1].split("\n"+fence,1)[0]
    ns = {"__name__":"wave15"}
    exec(code,ns)
    targets = {"A0-4K-global": (4096,"fp32","A0",True,61992799936,42036006592),
               "B25-128K-global":(131072,"q8_0","B25",False,62181013184,41597912768)}
    anchors = {}
    for key,(n,k,top,http,w,h) in targets.items():
        z=ns["solve"](n,k,top,order=ns["read_order"]("global"),http=http)
        s=layouts[key]; m=sum(s["cold"])
        assert m==z["cold"] and (w,h)==(z["raw"]["charge"],z["mix"]["charge"])
        assert reprice(m,h,s["fixed"])==h
        anchors[key] = [w,h,{p:reprice(m,h,v[0]) for p,v in s["packs"].items()}]
    return dict(abi=[size(y) for y in (base,id4,w3,two,d3,rim)],floor=floors,
                panels=pp,align=pad,layouts=layouts,replay=replay,anchors=anchors,train=train_rows)

if __name__ == "__main__":
    print(json.dumps(calc(),separators=(",",":")))
```

**Sources（公开原文）**：[Automated Fine-Grained MoE Quantization](https://aclanthology.org/2025.findings-acl.1386/) · [MoEQuant](https://proceedings.mlr.press/v267/chen25aa.html) · [HAWQ-V2](https://papers.nips.cc/paper/2020/file/d77c703536718b95308130ff2e5cf9ee-Paper.pdf) · [NatScale](https://arxiv.org/abs/2610.20353)。项目技术证据：[L5](../../control/ledger/L5-expert-trace-and-hotset.json) · [L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json) · [W15](R2-wave15-memory-envelope.md) · [总览](R2-master-synthesis.md)。
