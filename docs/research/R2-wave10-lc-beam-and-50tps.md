# R2 Wave 10｜同宽 LC 前瞻、等预算换叶，以及 40/50 tok/s 的账

**2026-12-26 CST · Hy4.1-flash-INT4 · RX 9070 XT + Radeon VII + Ryzen 3900X。** 本轮只读本地源码、Git 归档、台账及 L5 路由，执行 CPU 复算；**零 GPU、零 SSH、零新模型推理**。历史实测、整数容量规划、吞吐条件模型分开标注。吞吐一律是 **总提交 token / 总 decode 墙钟**；预填充产出的首 token 和 TTFT 另记。GB/GB/s 为十进制，GiB/MiB 为二进制。

**结论先行。** 先在 A0 上测 **固定 V=3、B=2、只多看一槽**，保留同宽 B=1 对照。五层 drafter 和 LC 矩阵权重流可共享，**同宽不保证 target 冷读不增**；不能先按这条假设报加速。4 Ki BF16 的保守规划是 **A0 1,108/4,016 槽，B25 2,773/2,351 槽**；后者同样 5,124 槽，却必须重选 expert ID，且目前未接通尾卡 worker。128 Ki 的 720 MiB Q8 节约不能转借给 GPU0，保守规划下 Q8 后原 W4 主存仍超账。两域等权热表在固定容量下把 coding 的 V8 冷读从 6.58 降到 5.44 GB/窗；但其 10c mix normal 在假设 AL8=3.8 时也仅 **24.63 / 25.59 tok/s**。保留线性 FP32 KV 的受控路线需实降残差至 1/4，且 AL8 分别超过 **5.6975 / 7.3896**；60 仍缺少一段真实关键路径收益。没有修后实机 AL、beam wall 或过线成绩。

## 1. LC：共享的是 draft 投影，不是 target 验证

### 1.1 已有接口与语义

[主线 L10 ledger](../../control/ledger/L10-dfly-al-audit-and-server.json) 和 [DFly bridge](../../engine/runtime/dfly.hip#L298) 已把 L6 快 drafter 接进 L7 验证循环，默认取最后一个**已提交输入**的 post-`model.norm` 行；`HY4_PRE_NORM=1` 只作旧接线对照。保留 drafter 自己的 `hnorm`。下一枚 pending anchor 在 `end`，可见 hidden 在 `end−1`。五个 tap 随 **accepted epoch/selection**；旧 FP32 路径只 gather 所选 KV 到 BF16 scratch，不复制整个历史。当前 `propose(TargetPrefix)` 只接 GPU0。L10 有 Windows 测试和 LLVM IR，没有 ROCm 10.2 最终链接、实机 parity、修后 AL 或吞吐。L7 的 **64/39 = 1.641** 是旧 pre-norm 路径；公开 **2.85 / 3.52** 是不同硬件、精度和提示的 [SGLang 场景](R2-wave9-postbugfix-and-10core.md)，不是修后本机输入分布。

每轮固定 anchor、绝对位置和已提交的 KV 视图。现有 [`DFly::Impl::run`](../../engine/runtime/dfly.hip#L239) 一次执行 fusion、五个 MLA block、final norm、private head，输出 **7×3072** hidden 和 **7×120832** BF16 base logits；分支 ID 不进入这五层。然后按槽执行 LC。槽 0 用 anchor embedding，槽 s>0 用该路径的上槽 **LC 修正后**候选 ID。`w_conf` 用 **final-norm hidden**（不是另做 LC hidden norm 的行）和 slot-scaled rank-128 low；对同一父状态下所有 sibling token 是同一个值。

严格保留 [LC rounding 契约](../../engine/runtime/draft_lc.hpp#L29)：每个状态独立地对 `[norm(h_s), norm(E(prev))]` 做拼接后 amax 的 A8 QDQ；再用原 gate/up、SwiGLU、mid QDQ、down、slot_scale、low QDQ、out 与 confidence。不能把量化过的 hidden 半边投影先算一次再与各 embedding 半边相加：拼接的 scale 会变。例：隐藏值 1 在拼接 peak=1/3 的 FP8 QDQ 中还原成 **1 / 0.9642857**。保持原累加/归约顺序、`BF16(base + BF16(delta))` 的**两次**舍入及最小 ID 打破平分；`base=1, delta=.00391` 去掉内层舍入会把结果由 **1.0** 改成 **1.0078125**。这不是“模型误差允许”的改动。

### 1.2 B=2/4 搜索与内核合同

验证宽度 V 包含 pending anchor；proposal 数 m=V−1。先固定 V（首试 V=3），受剩余输出/KV/位置上限约束；V=1 直接原串行，不查 Suffix、不付 DFly。首试对 B=1/2/4 **固定有效宽度、相同 7-query backbone、相同 LC 槽数**；现有 [adaptive policy](../../engine/runtime/hybrid.hpp#L184) 草稿之后才缩宽，而且默认做完 7 槽 LC。不能仅给 beam 抵扣没有执行的五个槽，也不能把 paid-V1 当免 draft。

```text
H, base = shared backbones on the sealed anchor epoch        # base immutable
frontier = [(tokens=[], prev=anchor, joint=0, ...)]
for s = 0 .. m-1:
    ids = distinct parents' prev IDs
    tables = lc_batched(H[s], base[s], ids, slot=s)           # never rerun MLA
    # each table: stable eligible top K, full logZ, confidence, finite flag
    children = extend every prefix with its own parent table # prefixes stay distinct
    frontier = stable top B(children, additive proposal score)
    if thin window closes:
        frontier = [best feasible prefix by calibrated reward/cost if available]
        B_eff = 1                                             # new greedy tail from this parent
choose one length-m chain; pass only [anchor] + chain into linear target verifier
```

- 初版在槽 0 分支，槽 1 批量向前看一格，选一条后从**新父链**续写；`r=2` 再多保留一格；全 beam 一直保留 B 直到 m。缓存 key 为 `(anchor_epoch, slot, prev_id)`。路径碰巧同末 token 时可共用 LC 表，**不能**合并 target 历史、KV、概率或把旧链 suffix 接到新父。对 B=2/4，完整 additive 打分每父只需 top B 个合法 token（父项对其子相同）；目标感知分改变 sibling 排序时这只是候选召回，不能称全词表最优。合并全局 B 用确定性的分数和 ancestry/ID 平分规则；需要保障旧 greedy 时把它放入这 B 个名额或为额外评估单独付价。
- 给父 p、候选 j 的首版次序分可取 `J=Σ[(ℓ(s,p,j)−logZ(s,p)) + α·log(clamp(w_conf(s,p),ε,1))]`。用 **修正并舍入后的** logits；按原定义在全词表算 logZ，再过滤 EOS/非文本/无效 ID（若改成条件于合法词表，另记策略）。同父只比 raw logits 可以，**跨父不行**：`[10,10]` 与 `[0,−4]` 的头项概率是 **.5000 / .9820**，raw 最大值反排。top-K 内 softmax 也不等于全词表。`w_conf` 只是特征，不能充当 p、q 或 target 接受率。一个可分辨的例子：条件命中 `(.8,.2)` vs `(.2,.9)`，全深度生存 **.16 < .18**，期望提交却 **1.96 > 1.38**。
- 实现以**输出 tile** 为 CTA 归属，把 packed INT4 load、BF16 group scales、解包放到 B 路 accumulators 的循环外；保持每条路径的原加法序。按 `B_eff=1/2/4` 特化（gfx1201 Wave32、gfx906 Wave64 分别验 LDS/VGPR/溢出）；不要把 B 放 grid 维变成 B 次 GEMV。分槽执行 `pack → gate/up → mid pack → down/scale → low pack → out/conf → merge`，下一槽必须等 head/frontier，不能把槽间依赖合并成一次 GEMM。所有 frontier 状态、归约、去重、top-B 在 device；正常只有最终一次 collect。旧 `lc_out` 会原地改 base，新的 out 要融合 `base + delta`、finite、局部 topK 和 log-sum-exp，保留原只读 BF16 base 行；诊断时才另存所选 logits。
- 每 32 个词一个 tile（3,776 个），对每父输出稳定 topK 与 `(max,sum_exp_shifted)`，用 `m=max(m_a,m_b)`、`s=s_a·exp(m_a−m)+s_b·exp(m_b−m)` 归并。可用 BF16 分值 + **tile 内** 5-bit ID 的 32-bit key，跨 tile 用完整 ID（不能把 17-bit 全域 ID 与 16-bit BF16 塞成 32 bit）。未对齐 partials 每状态 **60,416 B (K=2) / 90,624 B (K=4)**。用 32 B/record 对齐的 B4 partials **483,328 B**，另给 4×2×(6144+3072+128) 向量 **74,752 B**，合 **558,080 B**，还需 scale/merge/父链和双缓冲。以 **8 MiB 增量预算**封顶，不是测得的 high-water。B=1 要在旧/新 kernel 对拍 logits/IDs/confidence 与 invalid handling；不能只比 top-1。首版 invalid 或不满 m 回走同配置基线，计已花搜索时间并记真实 V；不丢弃这些轮以美化结果。

### 1.3 精确工作量与条件延迟

来自 [L6 ledger](../../control/ledger/L6-dfly-sub3ms.json) 的矩阵尺寸。一个 LC 状态的 **有用 MAC** 与 INT4-g128 payload（含 BF16 scales）：

| 矩阵 | 形状 | MAC/state | B/权重流 |
|---|---:|---:|---:|
| gate、up，各一 | 3072×6144 | 18,874,368 | 9,732,096 |
| down | 128×3072 | 393,216 | 202,752 |
| out | 120832×128 | 15,466,496 | 7,974,912 |
| **合计（四矩阵）** | | **53,608,448** | **27,641,856** |

每状态另外有 3,200 confidence MAC（6,402 B 参数含 bias）、3,072 SwiGLU 元素、三个 QDQ 向量和 120,832 个 logit 的修正/选择；每个打分父状态的全词表 logZ 另付指数与归约。每槽 BF16 base 行 **241,664 B** 可在输出 tile 共享。设每槽不同 `prev_id` 数为 `n_s`，准确状态数是 `Σn_s`。若 r 槽都达到 B 个不同父，则为 `m+E, E=(B−1)r`，全 beam 最坏 `r=m−1`。理想 tiled 矩阵**唯一权重字节流**仍是 `m×27,641,856`，V8 为 **193,492,992 B**；未批处理 B 次 GEMV 则另需 `E×27,641,856`。这不是物理 HBM counter；cache、激活、partial、溢出、重复 load、执行单元占用率都可能变。

[L6/R1 timing](R1-wave7-dfly2ms-and-agent-ux.md)：GPU0 h64 的七槽 event **404.306 + 127.065 + 310.511 = 841.882 µs**，h2048 合 **831.613 µs**；含 pack/hidden norm（进第一段）、confidence/reduction，不是纯矩阵时钟。GPU1 对应 **1.045679 / 1.057159 ms**。独立正常全稿 p50：GPU0 **3.93070 / 4.72571 ms**、VII **8.49886 / 9.86832 ms**；不同仪器，不能用 event 均值从墙钟 p50 相减推主干。

| V/r | B2/B4 总状态 | B2/B4 投影 MAC | 不共享时新增矩阵 MB，B2/B4 | GPU0 h64 条件 ΔLC ms，B2；B4 |
|---|---:|---:|---:|---:|
| 3/1 | 3 / 5 | 160,825,344 / 268,042,240 | 27.642 / 82.926 | .060/.120；.180/.361 |
| 8/1 | 8 / 10 | 428,867,584 / 536,084,480 | 27.642 / 82.926 | .060/.120；.180/.361 |
| 8/2 | 9 / 13 | 482,476,032 / 696,909,824 | 55.284 / 165.851 | .120/.241；.361/.722 |
| 8/6（全） | 13 / 25 | 696,909,824 / 1,340,211,200 | 165.851 / 497.553 | .361/.722；1.082/2.165 |

表的两个值是**假设**每多一个状态的暴露服务为旧平均槽时的半次/一次：`ΔLC = κ·E·(0.841882/7)+δ_new`，`κ=.5/1`，表置 `δ_new=0`。不是测量区间或上下界。`δ_new` 单列 top-K/logZ、merge、launch/readback 的净差及 spills；以 B1 同 kernel/旧 kernel 做双对照。GPU0 h2048 改用 **.118802 ms**/槽，VII reference 为 **.149383 / .151023**；即使矩阵带宽增量完全隐藏，AL 延伸链也不免费。未来同钟报告 `T_draft(B)−T_draft(1)`，再加**另一项** `T_verify(chain_B)−T_verify(chain_1)`；不要从 D2H bucket 再扣一遍已在 draft wall 内的等流时间。

### 1.4 提交收益门、冷并集及等预算换叶

令 `C(V,x)=1+Σ_{i=1}^{V−1} Π_{j=1}^{i} q_j(x)`（在 EOS/输出上限前）。`q_j` 是在前 j−1 槽都匹配且送了该槽时的条件命中；只对有风险集的样本拟合，未送验是删失。校准特征含 domain、rank/margin、`logZ`、confidence、上下文、prefix agreement，并按 prompt/request 分割、保存旧 greedy。优化 `E[C]−λ E[T]`，λ 用提交/墙钟（tok/ms）；比较等宽旧链与新链的充要赢速条件是：

```text
Δ E[C]  >  (E[C_old] / E[T_old]) × (Δ T_draft + Δ T_verify)
Δ cold_bytes  =  Σ_{e∈new\old} bytes(e) − Σ_{e∈old\new} bytes(e)
```

第二行按层、真实 owner 和冷 panel 跨尝试行的并集算，**已验后丢弃的行照付**。同样 V 只限制行数；不同 token 会换真路由、`m` histogram、KV 页、PCIe/owner 尾巴。有相同并集也未必有相同 `m`。仅换一条输入行、其余有效前缀共享时，W4 的粗最坏差上界是 **41×16×3,649,536=2,394,095,616 B**，不是实际差值；预测热度只可用于选择候选，不得改原 router 或跳专家。没有分支真 target 路由，L5 不能给同宽换链的 `Δ bytes` 或 `Δ Verify`。

具体门槛（不是修后预测）：

- V3、q=(.74,.74) 给 **2.2876** commits；换链若实际 q=(.72,.87)，则 **2.3464**，增 **.0588**。在 30/40/50/60 tok/s 基线上只买得 **1.960/1.470/1.176/.980 ms** 的**总**增量。50 时，B2 半次/一次模型仅 LC 就需 **.00301/.00601** commits；B4 **.00902/.01804**。若 B2 一次模型之外还增加 1.0 ms verify，无其它开销时门就升到 **.05601**；.0588 例子只余 **.05573 ms**。这把“读权重不多”与“实际能赢”分开。
- 在 **3 commits、100 ms = 30 tok/s** 的任意工作点，零额外延迟也要变成 **4/5/6 commits** 才达 40/50/60；LC 加 1 ms 则是 **4.04/5.05/6.06**。如果 V=3/4，部分目标连最大提交数都不够。同宽 LC 更适合作最后几百分点优化，未显示能单独填平 30→50。
- 固定 V 的 **Top-2 等预算换叶**：在根 anchor + m 个 proposal 输入节点内，从原链删除一个终端叶 l，在仍保留的父 p 下添加一个 runner-up 叶 v；不再多送一行。V3 的候选形如 `{root,a,b|a} → {root,a,a'}`，不是把两个 sibling 当顺序 token。V4 可在共享 a 后换成 `{root,a,b,b'}`。对固定 tree 和任一完整 target，令 `r(v)=P(按原 target 到达 v)`，期望提交 **1+Σ_{v≠root} r(v)**；换叶净增 `r(p)·P(y=v|p)−r(l)`，早停另裁。以 [Wave 9 小树](R2-wave9-postbugfix-and-10core.md) 作为 CPU 正对照是 **+.06752 commits**，值 **1.3504 ms @50 tok/s**，并不是实测的 runner-up rate。贪心评估用逐 anchor 0/1 路径；不能拿 softmax 直接解释贪心命中。
- 线性 [`target::drive`](../../engine/target/decode.hpp#L155) **不能**直接验证树。需树节点自己的位置、祖先 mask、SWA/DSA/IndexPool 可见性、未提交 KV 分支事务和 rollback；shared 段写一次，sibling 同 position 不互读，只有访问的已提交输入回填 cache，correction/bonus 仍 pending。若先做可运行对照，用原 target 验证各分支，实付重复行，不混进“等行预算”吞吐。树的精确采样采用 **target-first**：只在访问的前缀用原 sampler 抽一次；样本命中 child 才复用，否则发 correction 停。不会把筛过的草稿分布当未筛过的 q 做 p/q；batch 数值没有达到原 target 契约也不能宣称原分布精确。当前 worker 是 greedy，树和采样均是待实现合同。

## 2. 逐卡装箱：先防住 467.8 MB，再讨论 B25

### 2.1 物理容量、所有权、KV 字节

[历史 L1](../../control/ledger/L1-memory-tier-loader.json) 的物理总额 **17,095,983,104 / 17,163,091,968 B**，基线已用 **60,018,688 / 892,379,136 B**。不要按 2×16 GiB 自由合并；VII 的 HIP free 曾高于 sysfs，取较紧值。按 [Wave 3 的 header 账](R2-wave3-topology-and-spec.md)、[L7 text payload](../../control/ledger/L7-spec-e2e-and-sync-kill.json) 和 [L6 draft](../../control/ledger/L6-dfly-sub3ms.json)：

- **A0**：整个 backbone、KV、E、target head、DFly 在 G0；G1 可存任一 MoE 层的专家，专家跨两 GPU 及 RAM **只存一份**作为本表假设。移卡或改 writer 归属即使不动 payload，也可能改变 FP32 归约顺序；精度以同配置串行和原参考的分阶段对拍为准。文本固定 **11,126,001,252 / 0 B**，已含 **1,277,709,840 B** DFly 私有权重。
- **B25 单尾 E**：G0 层 0..24，VII 层 25..41；MoE 层数 **24/17**，DSA **7/5**，SWA **18/12**。本层热专家只能在 owner，非热由 CPU 算；不含 B+borrow。唯一 E、head 和 DFly 都在 VII，五个 taps **25/29/33/37/41** 在此，历史 KV 不跨卡。固定 **5,124,006,312 / 6,001,994,940 B**。前段从原 B25 固定块删 **933,258,720 B** ViT；尾卡 embedding 为 **742,391,808 B**（120832×3072×2），不是从 L6 加总字段反减（那会差 64 B）。若给 G0 再复制一份 E，固定另付 **742,391,808 B**，不会省 draft 阶段的总 KV。

每专家原 INT4 + BF16 scales **e=3,649,536 B**；41×512=20,992 个，共 **76,611,059,712 B（71.35 GiB）**。单槽不是均分后的“每层容量”。按 [L3 compact cache 实现](../../engine/runtime/cache.cpp#L10)、[Q8 格式](R1-wave5-kvquant-and-promotion.md)，上下文上限 n 的逐设备缓存为：

```text
d(n) = n·r_KV + 256·(ceil(n/4)+12)         # 每 DSA，IndexPool 保持 BF16
s(n) = 1152·min(n,512+8)                   # 每 SWA，含 8 回滚槽
a    = 5·9·2048·4 = 368640 B               # 5 taps、8+1 captures
r_KV = 1152 (BF16)；或 672 (DSA-only Q8_0)
       672 = 16 × (32 INT8 + 2-byte FP16 scale) + 128 BF16 RoPE bytes
K_B25 = (7d+18s, 5d+12s+a)； K_A0 = (sum(K_B25), 0)
```

4K/32K/128K 指 **4,096/32,768/131,072** 个可见及计划送验的位置上限，提交前按剩余容量裁 V，不越过 DSA arena。BF16 总字节与 [L3 planning 三点](../../control/ledger/L3-kv-engram-dfly.json) 一致；Q8 仅压 DSA latent 部分，RoPE/SWA/IndexPool 保持原格式。4/32/128 Ki 省 **22.5/180/720 MiB**；128 Ki 在 B25 按卡仅省 **420/300 MiB**。既不是整条 KV 除二，也不是当前 FP32 ABI 到 Q8 的无损变换。

### 2.2 两档预算及精确槽位

**S+（主表，保护余量单列）**：逐卡预留 **768 MiB safety + 512 MiB loader/runtime overhead**，另列 target workspace **384/256 MiB**（L3 模板、非 B25 测量），DFly 所在卡另留 **32 MiB draft + 8 MiB beam**。L6 device scratch payload **22,376,384 B** 并不含 allocator 粒度或 beam 实测。故历史快照下，**含 baseline、未含 KV/固定张量**的总扣项 A0 为 **1,846,792,192 / 2,502,991,872 B**、B25 为 **1,804,849,152 / 2,544,934,912 B**。512 MiB 是 overhead 预算；不能再加 L1 的 `sampled_peak−payload`（已含 baseline）。**S1280（可验证复用）**：只扣 baseline+768+512 MiB，把 workspace、scratch、明确的安全带包入 768；例如 owner 增量 384+40+256=680 MiB，不代表实机可重叠。仅在量出所有峰值/生命周期后采用，不把两个档位叠加。

```text
live_i = min(HIP_free_i, sysfs_total_i − sysfs_used_i)       # 真加载时采样
free_for_experts_i = live_i − fixed_i − KV_i − planned_extra_i
cap_i = min(physical-layer-limit_i, floor(free_for_experts_i / 3649536))
remainder_i = free_for_experts_i − cap_i*3649536
```

任一负值拒绝；A0 两卡上限还要确保全局不重复，B25 层限 **12,288 / 8,704**。此处以 L1 baseline 代真实占用。余数是所有预算已经扣完后的碎片，**不是**当前 HIP free。

| ctx / KV | A0 KV G0 B（G1=0） | B25 KV G0 / VII B | A0 S+ 槽 G0 / VII（合计） | B25 S+ 槽 G0 / VII（合计） |
|---|---:|---:|---:|---:|
| 4 Ki BF16 | 78,145,536 | 45,669,376 / 32,476,160 | **1108 / 4016 (5124)** | **2773 / 2351 (5124)** |
| 4 Ki Q8 | 54,552,576 | 31,906,816 / 22,645,760 | 1114 / 4016 (5130) | 2777 / 2354 (5131) |
| 32 Ki BF16 | 496,527,360 | 289,725,440 / 206,801,920 | 993 / 4016 (5009) | 2706 / 2304 (5010) |
| 32 Ki Q8 | 307,783,680 | 179,624,960 / 128,158,720 | 1045 / 4016 (5061) | 2736 / 2325 (5061) |
| 128 Ki BF16 | 1,930,979,328 | 1,126,489,088 / 804,490,240 | 600 / 4016 (4616) | 2477 / 2140 (4617) |
| 128 Ki Q8 | 1,176,004,608 | 686,087,168 / 489,917,440 | 807 / 4016 (4823) | 2597 / 2226 (4823) |

| ctx / KV | A0 S+ 碎片 G0 / VII B | B25 S+ 碎片 G0 / VII B | S1280 A0 槽 | S1280 B25 槽 | 仅物理额 A0 槽 | 仅物理额 B25 槽 |
|---|---:|---:|---:|---:|---:|---:|
| 4 Ki BF16 | 1,358,236 / 3,563,520 | 1,294,936 / 3,626,820 | 1230 / 4090 | 2883 / 2437 | 1614 / 4702 | 3267 / 3049 |
| 4 Ki Q8 | 3,053,980 / 3,563,520 | 459,352 / 2,508,612 | 1236 / 4090 | 2887 / 2439 | 1620 / 4702 | 3271 / 3052 |
| 32 Ki BF16 | 2,673,052 / 3,563,520 | 1,757,784 / 829,252 | 1115 / 4090 | 2816 / 2389 | 1499 / 4702 | 3201 / 3001 |
| 32 Ki Q8 | 1,640,860 / 3,563,520 | 2,372,184 / 2,832,196 | 1167 / 4090 | 2846 / 2410 | 1551 / 4702 | 3231 / 3023 |
| 128 Ki BF16 | 2,488,732 / 3,563,520 | 737,880 / 1,664,836 | 722 / 4090 | 2587 / 2225 | 1106 / 4702 | 2971 / 2837 |
| 128 Ki Q8 | 2,009,500 / 3,563,520 | 3,195,480 / 2,377,540 | 929 / 4090 | 2708 / 2311 | 1313 / 4702 | 3092 / 2923 |

“仅物理额”连显示/驱动都不留，不是可部署值。S+ 下 128 Ki Q8 相对 BF16，A0 **+207**，B25 **+120/+86**（floor 与旧碎片影响）；S1280 则 B25 **+121/+86**。双 E 的 B25 S+ G0 同表六行降至 **2569/2573/2503/2533/2273/2394**，VII 不变。另一个产品是**永久关闭 DFly**：若移除私有权重、5 tap captures、40 MiB，在仍存尾 E 的同一 S+ 下，A0 G0 同序为 **1470/1476/1355/1407/962/1169**，VII 不变；B25 首卡不变，尾卡 **2713/2716/2665/2687/2502/2588**。这些不能当成 DFly-ready 配额。

### 2.3 装载硬门：主存、旧 ABI 与迁移

- **原溢出复算**：A0 把 1,764 个专家给 G0，仅固定权重加专家已经 **17,563,782,756 B > 17,095,983,104 B**，差 **467,799,652 B**；不含任何 KV 或预留。即使 raw、无 KV，G0 只有 **1,635** 槽。B25 也不能原样吃旧 5,864 槽表：按层归属，旧 K1-hot 要 **3384/2480**，旧 block8 表要 **3646/2218**；B25 raw 无 KV 的 G0 仅 **3280**，旧 K1-hot 就多 **378,053,032 B**。对每个 owner 分别从训练轨迹按每层收益选 quota/ID，不能借 VII 空槽给 G0 前段。A0 也先选不重复的全局集合，再按设备容量/拓扑放 placement。
- **RAM 同时为真才可装**。以 `min(57 GiB, live MemAvailable)` 为硬帽，单列 2 GiB safety、12×(4 MiB+4096) 读 staging、512 MiB host runtime。W4 最少需要 **4,972 GPU slots**；S+ 六行 A0/B25 的**主存余量 B**（已除上述 guard）分别是 **+557,711,360/+557,711,360**、**+579,608,576/+583,258,112**、**+138,014,720/+141,664,256**、**+327,790,592/+327,790,592**、**−1,296,252,928/−1,292,603,392**、**−540,798,976/−540,798,976**。128 Ki W4 两种 KV 都不通过 S+；S1280 的 128 Ki BF16 4,812 槽仍不通过，Q8 5,019 槽才条件通过。mix 按每冷专家 **2,379,008 B** 外加全表 8 B/locator，其 S+ 主存约 **35.14–36.28 GiB**（不含 guard），前提是流式构建、不让 W4 冷副本同时常驻。不能把“loader 往 SSD 摊”算成 DDR-only decode。
- **当前可执行布局不是这张 compact 表。** [`Target::Cache`](../../engine/target/target.cpp#L24) 的 4,096 线性 FP32 含 angles/scores/IDs，**430,968,832 B**，A0 同 S+ 只能规划 **1011/4016**（S1280 **1133/4090**）。main 的 [loader](../../engine/core/tier_loader.cpp#L40) 仍按 41 层整列分配；在上述 S+ FP32 例里向下整列是 **984/3977=4961**，低于 RAM 门。必须落地逐层配额及显式 host cap（默认 host limit 不是 57 GiB），或在同一 ABI 下实测证明安全余量能包用；不能宣称已能按这些整数启动。L3 BF16 单设备 ring/IndexPool 是另一 ABI。先支持本设备 rollback，再接 Q8 读写、dequant 选中 DSA rows 到 BF16 scratch 及 DFly handoff；BF16/Q8 各以自身同配置串行作正确性对照。
- **B25 搬运要新接线，不自动省墙钟。** 入口 E 在 VII，embed 后、展开 iHC 前经 host 去 G0；第 25 层前将完整边界状态按原精度经 pinned host 到 VII；最终归一化 capture、DFly、选择与五个 tap 都在尾卡。将每层 cache/IndexPool、weights view、owner map 与事件绑到本设备；只传本轮包和见证 epoch，不搬历史 pages。B25 的跨卡 MoE legs 在 [Wave 3](R2-wave3-topology-and-spec.md) 是依赖计数，非 wait 次数。L1 的 G0 H2D/D2H **6.5056/6.5624**、VII **14.1751/14.2759 GB/s** 是 64 MiB 单流；G0 X570 Gen4×4、VII CPU Gen3×16、无 P2P。必须测小包等待、host DRAM/Engram 竞争、VII 的第 25..41 层 critical path，不能用 9070 草稿时钟或名义 HBM 峰值给 VII 定价。B25 的 32/128 Ki、Q8、prefill 和 beam 峰值都未验。
- **启动实装次序**：计算两卡较紧可用额并保留独立 KV/工作区，硬拒不可行 owner/RAM；加载后查 sysfs 与 MemAvailable，高水位覆盖最长 prefill、verify/rollback、graph、B4 和 server 缓冲，发现碎片/其它租户挤占即缩配置或拒启动。S+、S1280 是**预算合同**，不是对任何新进程、图或第二请求的保证。

## 3. 普通 coding/chat：决定速度的是最慢一域的提交/墙钟

### 3.1 实际容量下的冷读：先重选 ID，再定价

取 [L5 routes.npz](../../tracks/hotset/routes.npz) 的 40 请求/2,133 行训练、20 请求/1,103 行独立留出；code/chat 各 **4 个留出请求**、**238/259** 行。原轨迹是连续 teacher-forced **真路由**，不是 DFly proposal、错误后缀、30/128 Ki 真实 trace，也不是代表整个 coding/chat 总体。固定一张静态表，在同一请求内滑窗 1..8，跨请求不拼接。`U` 为每层每窗不同的冷专家数，`M` 为这些专家在各验证行中的活行数之和，`P` 为旧 1/2/4/8 模板填充行；读项用 `U×e`，算力项用 `M`，不能拿一者替换另一者。若是 B25，前 24/后 17 个 MoE 层分别按 cap 约束训练排序。

以 S+、A0、4 Ki BF16、**全域 K1** 收益训练的一张 5,124 槽表为例：

| V | code / chat 留出窗数 | W4 GB/窗 code / chat | 冷活行 M/窗 code / chat |
|---:|---:|---:|---:|
| 1 | 238 / 259 | 1.282475 / .877002 | 351.41 / 240.31 |
| 2 | 234 / 255 | 2.246523 / 1.566982 | 702.10 / 478.29 |
| 3 | 230 / 251 | 3.097345 / 2.194462 | 1052.90 / 716.98 |
| 4 | 226 / 247 | 3.884511 / 2.779823 | 1403.81 / 954.27 |
| 5 | 222 / 243 | 4.621315 / 3.338965 | 1754.82 / 1191.39 |
| 6 | 218 / 239 | 5.314679 / 3.878128 | 2106.50 / 1428.44 |
| 7 | 214 / 235 | 5.964621 / 4.399337 | 2458.48 / 1664.80 |
| 8 | 210 / 231 | 6.577663 / 4.906351 | 2810.36 / 1900.69 |

**最便宜的结构改动是重选热表，而不是再借槽。** 用相同训练 split，对 code/chat 的**每域平均** K1 panel 收益等权；若训练 unique 计数为 `F_d`、窗口数 `N_d`，整数排序分数为 `N_chat·F_code + N_code·F_chat`。等大小槽按收益选上限内前若干，逐层配额是选中项的自然结果；不是自动最短墙钟。固定一张表服务两域，不按请求搬专家。下面的 3:1 / code-only 是敏感性，不是在留出上挑赢家；正式还需新盲样本。

| A0 4 Ki BF16 热表，均为 5,124 槽 | V1 W4 GB code / chat | V3 W4 GB code / chat | V8 W4 GB code / chat |
|---|---:|---:|---:|
| 全域 K1 | 1.282475 / .877002 | 3.097345 / 2.194462 | 6.577663 / 4.906351 |
| **code/chat 1:1 K1（下文 CC1）** | **.956562 / .910313** | **2.444078 / 2.268979** | **5.436974 / 5.042900** |
| code/chat 3:1 K1 | .799816 / 1.168429 | 2.087344 / 2.819143 | 4.745718 / 6.064455 |
| code-only K1 | .727362 / 1.726752 | 1.917133 / 3.831329 | 4.401897 / 7.665969 |

CC1 在 V8 让 code 少 **17.3%**、chat 多 **2.8%** W4 冷字节；不是一个统一的 GPU hit 倍率。两域同时过线比对两域求平均更严格，3:1 反而可能把瓶颈转给 chat。数学/英文/未知仍走已验证的**同配置原串行**，不先查 Suffix 或发草稿；换表/精度后也要复验这些域的串行质量及延时，不能靠路由 guard 假定零回退。

相同全域 K1 的 4 Ki B25 V8 为 **6.598239 / 4.942341 GB**，不是免费减少 CPU 流量；A0 128 Ki Q8 S+ 的容量敏感性（只换配额，用同份 L5 trace）为 **6.795088 / 5.111815 GB**。所以 Q8 的主要价值是**内存可行性**，4 Ki A0 仅多 6 槽；B25 的收益应从 **同钟 critical path** 证明。若 AL 相同，B25 要赢，target 省时必须超过 draft 净增；VII/G0 的 h2048 fixture 差 **5.14261 ms** 只能作为该项的初始压力测试，非 B25 wall。

### 3.2 同钟时钟：不要再扣一次 3.54 ms

[历史 L7 `mspeed`](../../control/ledger/L7-spec-e2e-and-sync-kill.json) 是无 draft、flat138 **normal** 短窗 K1/K8：**59.791507 / 197.177728 ms**，墙钟减同趟嵌套 CPU 后的暴露残差 **29.412496 / 52.750863 ms**。L7 fenced 的 **3.535918 ms/K1** 和 **4.249557 ms/K8** 是另外的 PCIe/sync 桶，不能再加或抵扣；这里已经含 sync-kill 效果。L7 的 40.57 是 **positions/s**，不是普通请求提交速度。L1 的 **46.4443 GB/s** 是旧 12c 顺读；下面用 **46.4** 给理想读项，不当 9/10c 混载实测。

设 `S_V` 为上述 normal 残差线性插值，`a_V` 为 [Wave 9 同钟计算](R2-wave9-postbugfix-and-10core.md) 的 **12.501340→12.792736 µs/旧补齐行**插值：用 L7 两端点 CPU wall 扣 L1 顺读项，按 **同 flat138** 的 L5 `P/U` 算。两端精确对账；中间宽、`P→M`、核数缩放都是假设。对窗口均值 `u=U/N、m=M/N、g=e·u/10⁹ GB`，价格为：

```text
T_V = d·I(V>1) + ρ·S_V + 1000·f·g/β + [(12/n_c)·η·a_V·m + δ·u]/1000   [ms]
normal : ρ=η=1；β=40 (10c) / 38 GB/s (9c)；d=4.72571 ms（A0 L6 慢档）
strict : f=1, δ=0；mix : f=2379008/3649536≈.651866, δ=5 µs/冷 panel
```

`β` 是解耦出来的冷读服务参数，不是总 kernel 逻辑速率；加 `a_V` 不重复加全段 CPU wall。`η` 缩放算术/既有解包暴露项，**不**缩掉 mix 的新增 δ；`ρ` 是需要实测证实的非 CPU 暴露残差系数，不是已定位可清零的 kernel。CPU 变快会改变 overlap，`S_V` 不保证常数，部署以实测总墙钟闭环。L8 的精确 `m=1..8` 和 HYCB 的 1.53406× 例字节来自分支和 [Wave 8](R2-wave8-l7replay-and-allocator.md)；不是主线已运行、不是混载物理带宽、也不是各 panel 的天然压缩率。mix 必须量化**访问加权** f、cache line/间接访存和实际 decode 额外成本。这里对 W4 trace 不改 `U/M`，approx 部署要重采。没把 Suffix、beam 或未见 B25/长窗 pipeline 收益偷偷加进去。

设 `AL8=E[C(8)]`。几何敏感性用同一个条件 p，解 `Σ_{i=0}^7 p^i=AL8`，然后每个 V 用自己的 `C(V)=Σ_{i=0}^{V−1}p^i`，在 1..8 最大化 `1000 C(V)/T_V`，平手取窄。无 EOS、无付费 V1 回退、无额外成熟开销是乐观条件。**不用同一个 AL 填入每个 V**。若只给 AL8，不加几何假设，`1+(V−1)(AL8−1)/7 ≤ C(V) ≤ min(V,AL8)`，上下界由 survival 曲线的早/晚集中产生。例：全域表 mix 10c、AL8=3.8 即使把接受集中到最前（V4 的 C=3.8），**40** 也只给 code V4 **0.378 ms** 残差预算，**50** 连残差归零都不够。用开发期真实 conditional survival 代替 p 后，所有逆算照用。

| 假设 AL8 | 全域表 strict，A0 线性 FP32，10c：code / chat | 全域表 mix，A0 compact BF16，10c：code / chat | 同左 9c：code / chat |
|---:|---:|---:|---:|
| 3.0 | V2 16.04 / V3 19.97 | V3 19.28 / V3 23.76 | V3 18.54 / V3 22.98 |
| 3.5 | V3 16.93 / V3 21.26 | V3 20.53 / V3 25.30 | V3 19.75 / V3 24.47 |
| 3.8 | V3 17.47 / V3 21.94 | V3 21.18 / V4 26.14 | V3 20.38 / V3 25.25 |
| 5.0 | V5 19.78 / V5 25.09 | V5 24.26 / V5 30.34 | V5 23.23 / V5 29.20 |
| 6.0 | V7 22.49 / V7 28.48 | V7 27.70 / V7 34.70 | V7 26.45 / V7 33.30 |
| 8.0（全收） | V8 29.95 / V8 37.79 | V8 36.90 / V8 46.15 | V8 35.20 / V8 44.25 |

**物理敏感性**：只付一次冷 panel 的 DDR 流，46.4 GB/s，**去掉** draft、GPU/CPU 算术、I/O/同步，仅算理想 `β·C/(f·g)`。全域 compact W4 在 AL8=3.8 的 coding 最优 **36.54**、全收 **56.43 tok/s**；该流量假设下，40/50 分别至少 AL8 **5.3800/7.0880**、60 不可达。CC1 同容量把 coding 的全收带宽上界提到 **68.27**；但 AL8=3.8 时即使是这一张表 **48.51 tok/s**，50 仍需改善接受或冷读。CC1 的 strict **线性 FP32** 容量下 40/50/60 的纯读 AL8 门是 **1/5.4219/7.1174**（40 因 V1 带宽已够，非真实 40）。这不是平台永久上限：若真减少物理冷读或换表，`g` 会变；反之 DDR 重读、Engram/PCIe 和 NUMA 会吃掉预算。单纯优化 draft 或多做 verify positions 不能越过既定冷读门。

### 3.3 40/50 的最小条件集与 60 的缺口

对任一实测分布用这个逆算，不猜一个“魔法 AL”：

```text
T_allowed(V,r) = 1000·E[C(V)]/r
S_allowed      = T_allowed − (draft + cold_read + live_row_compute + unpack)
ρ_allowed      = S_allowed / S_V
```

负值表示就算残差零也不够；含新增 LC/换叶时把其**总**成本加进价格。枚举每域最好的 V，在**同一**静态热表下取两域更紧的要求；表中的阈值是达到 `≥` 的等号附近，实际过线必须留裕量。一个域达标、另一个差很多，不算普通 coding/chat 已过。不要把两域 tok/s 算术平均；实际主指标按请求合计提交和墙钟，域内单报。

| 同一张 CC1 表、相应精度/cap | β GB/s | 残差 ρ | 最低 AL8：30 / 40 / 50 / 60（两域均过） |
|---|---:|---:|---|
| strict W4、线性 FP32，10c | 40 | 1 | 6.8315 / — / — / — |
| strict W4、线性 FP32，10c | 40 | .25 | 5.1498 / 7.5262 / — / — |
| strict W4、线性 FP32，10c | 46.4 | .25 | 1 / 6.7670 / — / — |
| mix、compact BF16，10c | 40 | 1 | 5.4583 / 7.4296 / — / — |
| mix、compact BF16，10c | 40 | .5 | 3.6893 / 6.3746 / 7.9682 / — |
| **mix、compact BF16，10c** | **40** | **.25** | **1 / 5.5968 / 7.3088 / —** |
| **mix、线性 FP32，10c** | **40** | **.25** | **1 / 5.6975 / 7.3896 / —** |
| mix、compact BF16，9c | 38 | .25 | 1 / 6.0928 / 7.7209 / — |
| mix、compact BF16，10c，η=1 | 46.4 | .25 | 1 / 4.6266 / 6.6977 / — |
| mix、compact BF16，10c，η=.5 | 46.4 | .25 | 1 / 1 / 5.8033 / 7.0710 |

“—”表示**该模型就算全收也不达**；“1”可用预先选定的原串行 V1，不是付 DFly 再缩宽。除最后行外 η=1。46.4 与 η=.5 的同时成立不是健康核实测。正式 profile 只用暴露时钟比较，不把模板去 padding、内存读速率、overlap 各自当独立倍数相乘。

1. **先到 30，不靠 fib。** AL8=3.8、CC1 + mix，在正常残差仅 **V3 24.63 / V3 25.59**；将正常暴露残差实降为 **一半** 后变 **V3 30.34 / V3 31.82**。这不是“修 post-norm 自动 30”。若暂不追高 AL，继续降到 ρ=.25 也只有 **V1 35.48 / V1 36.80**；该点若要 40，V1 仅容许残差 **4.169/5.176 ms**（相比原 29.412 ms），且 50 的 coding 残差预算 **−0.831 ms**。这给出“优化串行 vs 提升 survival”的可量化取舍。
2. **40 的严格路线**：保留原 4 Ki FP32 target 与原 W4、确定性归约；按 `1011/4016` 的线性 cap 装可核验的 CC1，健康 10c、切真实 m、保持 40 GB/s 读项，实证 `ρ≤.25`、`AL8>7.5262`。例 `AL8=7.6,V=8`，模型 code/chat **40.39 / 42.94**。不需要 Q8 或冷压缩，但 acceptance 和残差门都很苛刻。若能在完整混载保持 46.4 GB/s，AL8 门降到 **6.7670**。**50 的严格路线**没有普通现成解：同读项 40 GB/s 及现有计算，连零残差、全收也不满足；46.4 GB/s 且全收时，coding V8 **118.624 ms DDR + 32.638 ms compute + 4.726 ms draft**，要 50，剩余残差最多 **4.013 ms**。另一可验的条件是保持 46.4、将暴露算术砍半且 AL8=7.5，coding V8 残差须 **<10.331 ms**；这只是预算，不是既有内核能达到。
3. **40/50 的受控有损路线（保留现行 KV，改动更少）**：保留 A0 的 **4 Ki 线性 FP32 KV**，用该容量重训 CC1；接真实 m 的健康 10c 路径，把**冷专家**压到实访 f≤.651866、增量≤5 µs/panel，再把同钟残差压到 `ρ≤.25`。这时两域过线门为 **AL8>5.6975 / 7.3896**。40 例 `AL8=6`：**V5 41.27 / V6 43.77 tok/s**，code `C=4.2258、T=102.401 ms`，预算 **105.646 ms**。50 例 `AL8=7.5`：**V8 50.75 / V8 53.77**，code/chat **147.791/139.488 ms**，预算均 **150 ms**；code 只余 **2.209 ms**。固定两例的 AL、40 GB/s 与其它开关，去掉 CC1、冷压缩或残差改善任一项都不过线；把 AL8 降回 3.8 也不过。这是**在列出的开关和价格下的包含极小解**，不是对所有算法、提示和带宽的全局最小证明。**不需要先迁移 BF16/Q8 KV，也不要求 B25、树或 beam。** 如果 compact BF16 另一 ABI 已验证，40/50 两例略升至 **41.72/44.32**、**51.31/54.45**，40/50 的 AL8 门降为 **5.5968 / 7.3088**；40 也可用更高接受换少削残差（`ρ=.5,AL8>6.3746`）。即便是较有利的 compact 9c，两例 code 也只有 **39.60/48.57**，不能把 10c 配方当默认值。
4. **60+ 的剩余缺口**：用更有利的 compact BF16 的 50 例，同 V8、`C=7.5`，目标墙钟是 **125 ms**；code/chat 还须省 **21.176/12.738 ms**（线性 FP32 配方还须省 **22.791/14.488 ms**）。在原时钟只堆 AL，coding 要 **8.771** commits，超过 V。即便给满 46.4 GB/s、`ρ=.25`，保留现有计算，AL8=8 的 code 也仅 **59.72**（**133.955 ms**）；在 AL8=7.5 仍差 **8.955 ms**。此时 code V8 除 `76.383 ms DDR + 4.726 ms draft`，**CPU 解包/算术 + S** 一共只准 **43.891 ms**，当前模型约 **52.846 ms**。若保持 `S=13.188 ms` 和 mix 解包，需把原算术暴露降到约 **.722×** 或再减实读字节/暴露墙钟。拉伸对照 `β=46.4, η=.5,ρ=.25,AL8=7.5` 给 **63.64 / 67.55**，是三项同时兑现的批准线，不是预测。优先从 DDR/CPU stage 同钟测量找等价省时，再考虑跨轮提热、拓扑或更低的冷字节；**不**默认降低活专家数、W4 hot bits 或原 target 数值精度来算成 strict。

## 4. 前线工单与放行闸门（本轮未上机）

| 次序 | 可交付改动 / 对照 | 不通过就停止 |
|---|---|---|
| 1. 健康和新基线 | 先 A0、同配置 W4 串行、关闭 ViT，显式逐卡/RAM cap；post/pre-norm **同 anchor** 审计，验 warm/cold、511/512、2047/2048/2049、全收/首拒/部分/EOS/两次 rewind、异常和 cancel。打印上一步最后已提交输入的 hidden/epoch 与选中 tap 的 indices。 | fallback 指向同配置 target；捕捉非有限、完整有序 Top-5、logit 误差及提交 ID，不能只看集合。修后 acceptance、ordered Top-5/GPU parity、ROCm 10.2 link 未验证；参考 [R1 code audit](R1-wave9-code-audit.md)。 |
| 2. DDR 与 panel | 历史映射先 9c `0–8`（3+3+3），10c `0–8,10`（3+3+3+1）只在重核 APIC/SMT/L3 和重复位级对照后试；避开 9/11 及 siblings，限制整个服务树。每 expert 只拆**输出条带**，V1 先 32 行、V8 先 64 行；保留 GU→mid/QDQ→down→原 combine 的依赖/顺序，不能把 K 或 token 分给多个 CCX 重读同权重。 | L8 12c 旧/新核已有 **25/240、12/240** 重复不一致，反转 places 仍错；原因未证。各 m 和边界固定输入至少复测同等 240 次量级，任意不一致停测吞吐。9/10c 的完整读价、算价、尾部是待测量。 |
| 3. 容量与普通域成本 | 先全域表和 CC1 在同容量对拍 K1/K3/K5/K8，固定 snapshot 不挑赢家；测 `U,M`、DDR 实读、decode 解包、owner 等待、总 wall 和真实可用峰值。按域先对 A0 直跑后才换 B25；B25 另测一轮真实 post-norm+tap bridge 与同号串行。 | 任何一侧 `used/reserve`、RAM、有限值或归约合同失败即拒启动；不要把 S+ 放不下的 128 Ki W4 改为 NVMe 缺页还报相同配方。只用 normal wall 出吞吐，fenced 缩小范围定位瓶颈。 |
| 4. LC 选择 | 固定 V3 配对同 anchors：旧 B1、同新核 B1、薄 B2；收集双分支 (slot,prev_ID)、候选 rank/logZ/w_conf、target LCP/首拒、每层 owner cold union 与 m、wall，输出需一致。B2 正收益再试 B4；树最后，先做祖先 mask/rollback 和 target-first 对拍。 | 按真实预算用 **Δ commits − λ Δ wall**；只在已送验的在险槽校准。即使候选库的**事后最好 LCP**也不够付 search/verify 则取消扩 beam。未跑过的 profile 不启用。 |
| 5. 近似与业务过线 | 独立 A/B **Q8-only、冷 mix-only、组合**；每个近似 target 先对自己的串行，再对原参考评估质量。GPU 热 W4 payload+scale 永远逐字节不变。按显著正的 held-out margin 选择 V；把 profiles/precision/placement 绑定到运行配置。 | 原 target 不因精确验证近似者而变保真。Q8 复验 DSA selection/rollback 与长文 needle/recall；mix 复验 PPL、代码通过率、chat、router drift 及访问加权字节。先用 [Wave 7 L0 reject-only](R2-wave7-vstar-and-coldbits.md) 检查淘汰坏方案；不能当最终批准。验收前冻结有损质量预算：建议两域逐域 NLL 增量 ≤0.02 nats/token、代码 pass@1/chat 任务成功率下降不超过 1 个百分点，用配对单边置信界判断；固定 36 个 needle 位置/长度对照不得新增失败。数据不够排除退化时不放行。这些是拟议门槛，不是本轮结果。 |

**验收口径。** 拟定每域至少 30 个新请求、1,000 个以上 decode 提交作第一道 gate，按 prompt/request 聚类配对 bootstrap（给出 CI 与 p95），不要将一条长轨迹的槽当独立样本。既报告该域 aggregate token/wall 也报告错误、fallback、paid-V1 与 tails；目标是 code 和 chat 各自在相同负载下达到 40/50、且下界有余量，不选 Fibonacci/计数正对照作主样本。固定锚点回放只给局部收益：变更接受长度会改变下一轮访问的 anchors、冷重用和尾轮比例；最终对每个策略完整生成同一请求，不能把配对回放当 E2E。长文 TTFT、prefill 和 needle 独立出数。以后在允许的工位把新实测入 `control/ledger/` 和 [SCOREBOARD](../../SCOREBOARD.md)，把实测负例入 [GRAVEYARD](../../GRAVEYARD.md)；本轮只交设计、回放和条件模型，不改运行时或榜单。

## 5. 本地复算入口

在 repo 根目录用已有 Python + NumPy 执行（不读模型，不启动推理、不发 GPU/SSH 命令）。台账端点、NPZ SHA/训练留出划分、原分卡溢出和 12 个装箱预算直接对原输入核验；有限词表树以有理数穷举 **3⁴ = 81** 个长度 4 输出，对比串行分布，不能代替真实树 kernel。评分合并与 BF16 舍入只在 CPU 参考上检查。

```powershell
python -B -c "from pathlib import Path; f=chr(96)*3; p=Path('docs/research/R2-wave10-lc-beam-and-50tps.md'); s=p.read_text(encoding='utf-8'); exec(s.split(f+'python\n# wave10_cpu\n',1)[1].split('\n'+f,1)[0])"
```

```python
# wave10_cpu
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

sys.path.insert(0,str(Path("tracks/hotset").resolve()))
from analyze import read_trace, indicators, windows

L=41; E=512; B=3_649_536; X=2_379_008; MIB=2**20; GIB=2**30
TRACE=Path("tracks/hotset/routes.npz")
SHA="62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9"
assert hashlib.sha256(TRACE.read_bytes()).hexdigest()==SHA
tr,te,_=read_trace(TRACE)
assert (len(tr),sum(len(x) for _,x in tr),len(te),sum(len(x) for _,x in te))==(40,2133,20,1103)
F,_,_=windows(tr)
Y,N,_=windows(te)
LL=np.arange(L)[:,None]
K=range(1,9)
Q=np.array((0,1,2,4,4,8,8,8,8),np.int64)
def source(n):
    return json.loads(Path("control/ledger",n+".json").read_text(encoding="utf-8"))
l1=source("L1-memory-tier-loader")
l3=source("L3-kv-engram-dfly")
l5=source("L5-expert-trace-and-hotset")
l6=source("L6-dfly-sub3ms")
l7=source("L7-spec-e2e-and-sync-kill")
l10=source("L10-dfly-al-audit-and-server")
assert N.tolist()==l5["profile"]["windows"]
assert l1["model"]["bytes"]["moe_with_scales"]==L*E*B
def cache(n,nd,ns,nt,q,draft=True):
    return nd*(n*(672 if q else 1152)+((n+3)//4+12)*256)+ns*min(n,520)*1152+nt*9*2048*4*draft
def plan(n,top,q,draft=True,guard=True,dual=False,packed=False,linear=False):
    if top=="A0":
        fix=(TEXT-DRAFT*(not draft),0)
        kv=(cache(n,12,30,5,q,draft),0)
        limits=(41*512,)*2
        ds=0
    else:
        fix=(BASE25_0+EMBED*dual, BASE25_1-DRAFT*(not draft))
        kv=(cache(n,7,18,0,q,draft),cache(n,5,12,5,q,draft))
        limits=(24*512,17*512)
        ds=1
    assert not linear or (top,n,q)==("A0",4096,False)
    if linear: kv=(430_968_832,0)
    fees=tuple((BASE[i]+(768+512+(0 if packed else TARGET[i]+40*(i==ds and draft)))*MIB) if guard else 0 for i in range(2))
    left=[P[i]-fix[i]-kv[i]-fees[i] for i in range(2)]
    assert all(x>=0 for x in left)
    slots=[min(maxslot,x//B) for maxslot,x in zip(limits,left)]
    spare=[left[i]-slots[i]*B for i in range(2)]
    assert all(0<=u<B for u in spare)
    host=(L*E-sum(slots))*B
    low=(L*E-sum(slots))*X+L*E*8
    guard_sum=2*GIB+12*(4*MIB+4096)+512*MIB
    return dict(key=f"{top}_{n}_{'q8' if q else 'bf'}",fix=fix,kv=kv,fees=fees,left=left,slots=slots,spare=spare,
                host_w4=host,host_mix=low,host_left=HOSTCAP-guard_sum-host,host_pass=HOSTCAP>=host+guard_sum,
                host_mix_pass=HOSTCAP>=low+guard_sum)
P=tuple(l1["physical"]["sysfs_vram_bytes"]["total"])
BASE=tuple(l1["physical"]["sysfs_vram_bytes"]["baseline"])
DRAFT=l6["memory"]["dfly_B"]
EMBED=120832*3072*2
assert EMBED+DRAFT-l6["memory"]["resident_dfly_plus_embedding_B"]==64
TEXT=l7["speculation"]["runs"]["code3"]["payload_bytes"][0]-30*L*B
assert (DRAFT,EMBED,TEXT)==(1_277_709_840,742_391_808,11_126_001_252)
VIT=l1["model"]["bytes"]["hot_including_engram_projections"]-TEXT
BASE25_0=6_057_265_032-VIT
BASE25_1=6_001_994_940
TARGET=tuple(l3["budget"]["workspace_MiB"])
HOSTCAP=57*GIB
assert BASE25_0+BASE25_1==TEXT
assert (VIT,BASE25_0,BASE25_1)==(933_258_720,5_124_006_312,6_001_994_940)
for n,p in zip((4096,32768,131072),l3["budget"]["plans"]):
    assert cache(n,12,30,5,False)==p["total_cache_B"]
    for q in (False,True):
        assert cache(n,12,30,5,q)==cache(n,7,18,0,q)+cache(n,5,12,5,q)
rows=[plan(n,top,q) for n in (4096,32768,131072) for top in ("A0","B25") for q in (False,True)]
no_d=[plan(n,top,q,draft=False) for n in (4096,32768,131072) for top in ("A0","B25") for q in (False,True)]
raw=[plan(n,top,q,guard=False) for n in (4096,32768,131072) for top in ("A0","B25") for q in (False,True)]

packed_rows=[plan(n,top,q,packed=True) for n in (4096,32768,131072) for top in ("A0","B25") for q in (False,True)]
linear=plan(4096,"A0",False,linear=True)
packed_linear=plan(4096,"A0",False,linear=True,packed=True)

def opt_mask(score,budget,ls):
    rank=np.argsort(-score[ls],axis=1,kind="stable")
    ranked=np.take_along_axis(score[ls],rank,axis=1)
    order=np.argsort(-ranked.T.ravel(),kind="stable")[:budget]
    cut=np.bincount(order%len(ls),minlength=len(ls))
    assert int(cut.sum())==budget
    m=np.zeros((L,E),bool)
    m[np.asarray(ls)[:,None],rank]=np.arange(E)<cut[:,None]
    return m

def own_mask(top,slots,k):
    sc=F[k-1]
    if top=="B25":
        ops=opt_mask(sc,slots[0],list(range(24))),opt_mask(sc,slots[1],list(range(24,41)))
        assert not np.any(ops[0]&ops[1])
        return ops[0]|ops[1]
    return opt_mask(sc,sum(slots),list(range(41)))

# Aggregate per-domain window multiplicity in one traversal.
labels=sorted({d for d,_ in te})
sets=labels+["all"]
H={d:np.zeros((8,9,L,E),np.int64) for d in labels}
HN={d:np.zeros(8,np.int64) for d in labels}
live={d:np.zeros((8,L,E),np.int64) for d in labels}
for d,a in te:
    x=indicators(a).astype(np.uint8)
    mult=x.copy()
    for w in K:
        if w>1:
            mult=mult[:-1]+x[w-1:]
        HN[d][w-1]+=len(mult)
        live[d][w-1]+=mult.sum(axis=0,dtype=np.int64)
        for m in range(1,w+1):
            H[d][w-1,m]+=(mult==m).sum(axis=0,dtype=np.int64)
H["all"]=sum(H.values())
HN["all"]=sum(HN.values())
live["all"]=sum(live.values())
assert np.array_equal(H["all"].sum(1),Y)
assert np.array_equal(HN["all"],N)
for d in sets:
    assert np.array_equal(live[d].sum((1,2)),HN[d]*L*16*np.arange(1,9))

def curve(mask,dom):
    h=H[dom][:,:,~mask].sum(2)
    cold=h.sum(1)
    M=h@np.arange(9)
    old=h@Q
    assert np.array_equal(M,live[dom][:,~mask].sum(1))
    return [[int(n),int(u),int(m),int(p)] for n,u,m,p in zip(HN[dom],cold,M,old)]

records={}
masks={}
for row in rows+packed_rows+[linear,packed_linear]:
    top=row["key"].split("_")[0]
    for k in (1,4,8):
        mask=own_mask(top,row["slots"],k)
        prefix=("_lin" if row is linear else "_packlin" if row is packed_linear else "_pack" if row in packed_rows else "")
        name=row["key"]+prefix+f"_k{k}"
        masks[name]=mask
        records[name]=dict(slots=row["slots"],d={dom:curve(mask,dom) for dom in ("code","chat","all")})
flat=np.argsort(np.argsort(-F[0],axis=1,kind="stable"),axis=1)<138
head=own_mask("A0",(1558,4100),1)
assert (Y[0]*head).sum()==442055
for tag,mask in (("L7flat138",flat),("L8hot5658",head),("legacy5864",own_mask("A0",(1764,4100),1))):
    records[tag]=dict(d={dom:curve(mask,dom) for dom in ("code","chat","all")})

cf,cn,_=windows([(d,r) for d,r in tr if d=="code"])
hf,hn,_=windows([(d,r) for d,r in tr if d=="chat"])
for which,row in (("CPL",rows[0]),("B25",rows[2]),("LIN",linear)):
    top=row["key"].split("_")[0]
    for w in (1,3,4,8):
        for a in (1,3,0):
            sc=(a*int(hn[w-1])*cf[w-1]+int(cn[w-1])*hf[w-1]) if a else cf[w-1]
            if top=="A0":
                mask=opt_mask(sc,sum(row["slots"]),list(range(L)))
            else:
                mask=opt_mask(sc,row["slots"][0],list(range(24)))|opt_mask(sc,row["slots"][1],list(range(24,41)))
            key=f"{which}_cc{a}_k{w}"
            records[key]=dict(d={d:curve(mask,d) for d in ("code","chat","all")})

R=l7["target_runs"]["mspeed"]; ref=records["L7flat138"]["d"]["all"]
S=[]; A=[]
for v,tag,n in ((1,"decode_k1",24),(8,"verify_k8",3)):
    r=R[tag]
    res=(r["wall_us"]-r["cpu_us"])/n/1000
    coeff=(r["cpu_us"]/(r["cold_bytes"]/B)-B/(46.4443*1000))/(ref[v-1][3]/ref[v-1][1])
    assert coeff>0
    assert abs(coeff*(ref[v-1][3]/ref[v-1][1])*(r["cold_bytes"]/B)+r["cold_bytes"]/46.4443/1000-r["cpu_us"])<1e-7
    S.append(res); A.append(coeff)
from functools import lru_cache

FOCUS=("code","chat")
CPL="A0_4096_bf_k1"
LIN="A0_4096_bf_lin_k1"
B25="B25_4096_bf_k1"
GAM=X/B

@lru_cache(None)
def reward(a,shape="geo"):
    assert 1<=a<=8
    if shape=="front": return tuple(min(a,v) for v in K)
    if shape=="flat": return tuple(1+(v-1)*(a-1)/7 for v in K)
    if a==8: return tuple(K)
    if a==1: return (1.,)*8
    lo,hi=0.,1.
    for _ in range(56):
        p=(lo+hi)/2
        if sum(p**i for i in range(8))>=a: hi=p
        else: lo=p
    ret=tuple(sum(hi**i for i in range(v)) for v in K)
    assert abs(ret[-1]-a)<3e-14
    return ret

@lru_cache(None)
def pieces(layout,dom,mix=False,n=10,beta=0.,eta=1.,dset=0.,beam=0.):
    beta=beta or {9:38.,10:40.}[n]
    draft=dset or (9.86832 if layout.startswith("B25") else 4.72571)
    ans=[]
    for i,(cnt,u,m,_) in enumerate(records[layout]["d"][dom]):
        u,m=u/cnt,m/cnt
        sb=S[0]+(S[1]-S[0])*i/7
        aj=A[0]+(A[1]-A[0])*i/7
        read=1000*(GAM if mix else 1)*B*u/1e9/beta
        cpu=eta*12/n*aj*m/1000 + (5*u/1000 if mix else 0.)
        d=draft+beam if i else 0.
        ans.append((sb,read,cpu,d))
    return tuple(ans)

def rate(layout,dom,a,k=1.,shape="geo",physics=False,**conf):
    check=pieces(layout,dom,**conf)
    c=reward(a,shape)
    t=[z[1] if physics else k*z[0]+sum(z[1:]) for z in check]
    ix=max(range(8),key=lambda j:c[j]/t[j])
    return (ix+1,1000*c[ix]/t[ix],c[ix],t[ix])

def gate(layout,dom,a,tps,shape="geo",**conf):
    check=pieces(layout,dom,**conf)
    c=reward(a,shape)
    s=[1000*c[i]/tps-sum(z[1:]) for i,z in enumerate(check)]
    i=max(range(8),key=lambda j:s[j]/check[j][0])
    nominal,read,cpu,d=check[i]
    return (i+1,s[i]/nominal,s[i],c[i],d,read,cpu,nominal)

def bound(layout,a,tps,shape="geo",**conf):
    return min(gate(layout,d,a,tps,shape,**conf)[1] for d in FOCUS)

def around(lo,hi,f):
    if f(lo): return lo
    if not f(hi): return None
    for _ in range(50):
        mid=(lo+hi)/2
        if f(mid): hi=mid
        else: lo=mid
    return hi

def req(layout,tps,**conf):
    a=around(1.,8.,lambda a:min(rate(layout,d,a,**conf)[1] for d in FOCUS)>=tps)
    if a is None: return None
    return [a,[rate(layout,d,a,**conf) for d in FOCUS]]


from fractions import Fraction as Fq
from math import exp,log,isclose
import struct

# LC useful work and exact packed-weight accounting.
DIMS=((3072,6144),(3072,6144),(128,3072),(120832,128))
MAC=sum(a*b for a,b in DIMS)
WB=sum(a*b//2+2*(a*b//128) for a,b in DIMS)
assert (MAC,WB,7*WB)==(53_608_448,27_641_856,193_492_992)
assert (4*(120832//32)*32+4*2*(6144+3072+128))==558_080
assert 41*16*B==2_394_095_616

def bf(x):
    v=struct.unpack("<I",struct.pack("<f",x))[0]
    v=(v+0x7fff+((v>>16)&1))&0xffff0000
    return struct.unpack("<f",struct.pack("<I",v))[0]

def summary(vals):
    m=max(vals)
    return m,sum(exp(v-m) for v in vals)

def merge(a,b):
    m=max(a[0],b[0])
    return m,a[1]*exp(a[0]-m)+b[1]*exp(b[0]-m)

z=bf(1+bf(.00391))
assert z==1 and bf(1+.00391)==1.0078125
assert max([10,10])>max([0,-4]) and .5<1/(1+exp(-4))
for chunks in range(1,10):
    xs=[((i*17)%13-6)/4 for i in range(chunks*32)]
    part=[summary(xs[i:i+32]) for i in range(0,len(xs),32)]
    x=part[0]
    for y in part[1:]: x=merge(x,y)
    direct=summary(xs)
    assert x[0]==direct[0] and isclose(x[0]+log(x[1]),direct[0]+log(direct[1]),abs_tol=1e-12)
    key=lambda i:(-xs[i],i)
    for b in (2,4):
        winners=[j for i in range(0,len(xs),32)
                   for j in sorted(range(i,i+32),key=key)[:b]]
        assert sorted(winners,key=key)[:b]==sorted(range(len(xs)),key=key)[:b]

a=({1},{2},{1})
b=({1},{2},{3})
old,new=set.union(*a),set.union(*b)
assert len(a)==len(b)==3 and (len(new-old)-len(old-new))*B==B

# An exact rational target-first tree and a one-leaf swap (independent of L5).
def law(ctx):
    if ctx==(): return (Fq(".6"),Fq(".32"),Fq(".08"))
    if ctx==(0,): return (Fq(".53"),Fq(".36"),Fq(".11"))
    return (Fq(".12"),Fq(".52"),Fq(".36"))

linear_tree={0:{1:{}}}
sibling_tree={0:{},1:{}}

def one(tree,ctx=(),p=Fq(1),cap=4):
    assert len(ctx)<cap
    for y,q in enumerate(law(ctx)):
        nxt=ctx+(y,)
        if y in tree and len(nxt)<cap:
            yield from one(tree[y],nxt,p*q,cap)
        else:
            yield nxt,p*q

def serial(start=(),p=Fq(1),cap=4):
    if len(start)==cap:
        yield start,p
    else:
        for y,q in enumerate(law(start)):
            yield from serial(start+(y,),p*q,cap)

def extended(tree):
    tot={}
    for run,prob in one(tree):
        for ids,val in serial(run,prob):
            tot[ids]=tot.get(ids,Fq(0))+val
    return tot

assert extended(linear_tree)==dict(serial())==extended(sibling_tree)
e=lambda t:sum(len(ids)*p for ids,p in one(t))
assert e(linear_tree)==1+Fq(".6")+Fq(".6")*Fq(".36")
assert e(sibling_tree)-e(linear_tree)==Fq(".104")
assert abs((2.3464-2.2876)*1000/50-1.176)<1e-12

# Cap pass/fail and archived old maps: primary trace, ledger and optimizers interact.
assert [(tuple(v["slots"])) for v in rows]==[
    (1108,4016),(1114,4016),(2773,2351),(2777,2354),
    (993,4016),(1045,4016),(2706,2304),(2736,2325),
    (600,4016),(807,4016),(2477,2140),(2597,2226)]
assert tuple(linear["slots"])==(1011,4016)
assert sum(x["host_pass"] for x in rows)==8 and all(x["host_mix_pass"] for x in rows)
assert TEXT+1764*B-P[0]==467_799_652
for w,expected in ((1,(3384,2480)),(8,(3646,2218))):
    oldmask=own_mask("A0",(1764,4100),w)
    assert (int(oldmask[:24].sum()),int(oldmask[24:].sum()))==expected

CC="CPL_cc1_k1"
LCC="LIN_cc1_k1"
assert tuple(rows[0]["kv"])==(78_145_536,0)
assert tuple(rows[-1]["kv"])==(686_087_168,489_917_440)
assert tuple(packed_rows[-1]["slots"])==(2708,2311)
assert HOSTCAP-2*GIB-12*(4*MIB+4096)-512*MIB>=B*(L*E-4972)
assert HOSTCAP-2*GIB-12*(4*MIB+4096)-512*MIB<B*(L*E-4971)
assert all(len(records[x]["d"][d])==8 for x in (CPL,LIN,CC,LCC) for d in FOCUS)

def tpair(key,a,**kw):
    return [list(rate(key,d,a,**kw)) for d in FOCUS]

CHECKS={
    "full38":tpair(CPL,3.8,mix=True),
    "cc38":tpair(CC,3.8,mix=True),
    "cc30":tpair(CC,3.8,mix=True,k=.5),
    "cc40":tpair(CC,6,mix=True,k=.25),
    "cc50":tpair(CC,7.5,mix=True,k=.25),
    "linear40":tpair(LCC,6,mix=True,k=.25),
    "linear50":tpair(LCC,7.5,mix=True,k=.25),
    "cc9c40":tpair(CC,6,mix=True,k=.25,n=9),
    "cc9c50":tpair(CC,7.5,mix=True,k=.25,n=9),
    "strict40":tpair(LCC,7.6,k=.25),
    "cc60_all":tpair(CC,8,mix=True,k=.25,beta=46.4),
    "cc60_stretch":tpair(CC,7.5,mix=True,k=.25,beta=46.4,eta=.5),
}
for tag,expected in {
    "full38":(21.18,26.14),"cc38":(24.63,25.59),"cc30":(30.34,31.82),
    "cc40":(41.72,44.32),"cc50":(51.31,54.45),"linear40":(41.27,43.77),
    "linear50":(50.75,53.77),"cc9c40":(39.60,42.05),
    "cc9c50":(48.57,51.55),"strict40":(40.39,42.94),"cc60_all":(59.72,63.29),
    "cc60_stretch":(63.64,67.55)
}.items():
    assert tuple(round(v[1],2) for v in CHECKS[tag])==expected,(tag,CHECKS[tag])
for a,t in ((6,40),(7.5,50)):
    for key,kw in ((CPL,dict(mix=True,k=.25)),(CC,dict(k=.25)),(CC,dict(mix=True))):
        assert min(q[1] for q in tpair(key,a,**kw))<t
    assert min(q[1] for q in tpair(CC,3.8,mix=True,k=.25))<t
    for key,kw in ((LIN,dict(mix=True,k=.25)),(LCC,dict(k=.25)),(LCC,dict(mix=True))):
        assert min(q[1] for q in tpair(key,a,**kw))<t
    assert min(q[1] for q in tpair(LCC,3.8,mix=True,k=.25))<t

options=[
    ("strict10",LCC,dict()),
    ("strict10_quarter",LCC,dict(k=.25)),
    ("strict10_46_quarter",LCC,dict(k=.25,beta=46.4)),
    ("mix10",CC,dict(mix=True)),
    ("mix10_half",CC,dict(mix=True,k=.5)),
    ("mix10_quarter",CC,dict(mix=True,k=.25)),
    ("linear_mix10_quarter",LCC,dict(mix=True,k=.25)),
    ("mix9_quarter",CC,dict(mix=True,k=.25,n=9)),
    ("mix10_46_quarter",CC,dict(mix=True,k=.25,beta=46.4)),
    ("mix10_46_halfcpu_quarter",CC,dict(mix=True,k=.25,beta=46.4,eta=.5)),
]
REQ=dict()
for name,key,kw in options:
    r=[req(key,t,**kw) for t in (30,40,50,60)]
    for t,x in zip((30,40,50,60),r):
        if x is None:
            assert min(z[1] for z in tpair(key,8,**kw))<t
        elif x[0]>1:
            assert abs(min(z[1] for z in x[1])-t)<1e-8
    REQ[name]=[round(x[0],4) if x else None for x in r]
assert REQ["mix10_quarter"]==[1.,5.5968,7.3088,None]
assert REQ["linear_mix10_quarter"]==[1.,5.6975,7.3896,None]
assert min(z[1] for z in tpair(CPL,8,physics=True,beta=46.4))<60
assert min(z[1] for z in tpair(CC,8,physics=True,beta=46.4))>60
u,read,compute,d=pieces(CC,"code",mix=True,beta=46.4)[7]
cpu_half=pieces(CC,"code",mix=True,beta=46.4,eta=.5)[7][2]
dec=2*cpu_half-compute
eta_max=(125-read-d-.25*u-dec)/(compute-dec)
assert round(eta_max,3)==.722

def by_dom(keys):
    return {k:{d:[[n,u,m,p, B*u/n/1e9] for n,u,m,p in records[k]["d"][d]]
               for d in FOCUS} for k in keys}

print("wave10 CPU PASS: cap arithmetic, L7 clock, routes, beam math and gate checks")
print("S+ 4/32/128 A0,B25 caps:",[(r["key"],r["slots"],r["host_left"]) for r in rows])
print("S1280 caps:",[(r["key"],r["slots"]) for r in packed_rows])
print("closed-form and paired rate examples:",json.dumps(CHECKS,separators=(",",":")))
print("required AL8 for 30/40/50/60:",json.dumps(REQ,separators=(",",":")))
print("DDR/CPU geometry [N,U,M,P,GB/window]:",
      json.dumps(by_dom((CPL,CC,"CPL_cc3_k1","CPL_cc0_k1",LCC,B25)),separators=(",",":")))
print("remaining arithmetic factor at 60, CC1 beta=46.4 V8:",eta_max)
```

