# R2 Wave 9｜Post-RMSNorm DFly、10 核 Zen 2 面板调度与 40–60 tok/s 的门槛

**2026-12-26 CST · oak-direct · Hy4.1-flash-INT4 · 单请求 decode。** 本轮用本地 Git、L5 路由及 CPU 核算；**零 GPU、零 SSH、零新模型推理**。GB/GB/s 为十进制，GiB/MiB 为二进制。所有吞吐都以 **已提交 token / 总 decode wall** 计，不以验证行、纯 DDR 读速率或平均逐轮比值替代。

**决策。** ① L7 的 pre-norm 接线错误确实存在；**修完后的 AL 没有本机实测**。用 5,864 槽反事实、L7 同钟残差与 10 核服务模型，`AL8=3.0/3.5/4.0/5.0` 的混合位宽最优分别为 **23.46/24.98/26.54/30.03 tok/s**，远未到整机 40–60。② L8 确实有 61.09% 的跨层表；5,864 槽再算为 **62.13%**，但在现有 L7 draft-resident 的 GPU0 连 payload 都超物理容量，**不是部署方案**。③ 先隔离两颗可疑核，用 9 核做正确性对照；第 10 核仅在验证通过且能缩短关键路径时，用于限量的输出条带帮工。下一项算法先试**同宽 LC 前瞻单链**，用等预算换叶的小树作对照；不盲加第二条长分支或只凭 residual 提前停算。

## 1. Post-norm 统一栈：已知接线、可复算价格、未知 AL

### 1.1 先修张量语义，不把 SGLang 的 AL 当本机结果

- [R1 Wave 8 审计](R1-wave8-core911-and-al-audit.md#L127) 和本地源码相符：[`Target::forward`](../../engine/target/target.cpp#L287) 把 HC collapse 从 `a.mix` 复制到 `a.branch`、对后者做 `model.norm`，target lm_head 吃 `a.branch`；[`Capture`](../../engine/target/target.cpp#L346) 同时返回前后两份，而 [L7 prefix](../../engine/target/spec.cpp#L57) 取的是 **`c.collapsed+(c.k-1)*width`**。本地 [L0](../../oracle/run.py#L55) / [DFlash fusion](../../oracle/extensions.py#L12) 取 **`hnorm(out["hidden"][-1:])`**，`hidden` 是 target RMSNorm 后。后续 drafter 自己的 hnorm 要保留；target gamma 是逐通道的，不能用“归一化两次会消干净”解释。
- 最小控制在同一 L7 build **只换 accepted row 的指针**成 `c.hidden+(c.k-1)*width`，保持原 FP32→BF16 cast 和其他状态，先逐张量后同请求 A/B。可见行必须是最后**已提交的输入**（绝对位置 `end-1`），下一个 pending anchor 在 `end`。`rewind` 后 `last` 随接受尾截短；多次回退或无活行拒绝读，保留 device event 与指针生命周期，不读未提交 cache tail。最小复测包括分块 prefill、首拒、部分/全中、最后一行/EOS、两次撤回。
- **不能只改一根指针就叫 L6/L7 已合一。** 本 main 的 [L6 `DFly::propose`](../../engine/runtime/dfly.hpp#L21) 要 device BF16 行与 `Cache`，注释仍写 before-norm；L7 caller 仍构造旧 `TargetPrefix`。统一接口要显式选中 accepted epoch，保存五个 tap **25/29/33/37/41** 的视图与 selection；[`compact`](../../engine/runtime/draft_mla.hpp#L45) 对 null 填 `-1`，**不是**历史 L7 的短前缀全选。给短前缀显式合法 ID，单列 511/512、2047/2048/2049、rollback 边界；若做 BF16 draft sidecar，不顺手改 FP32 target。用原 L0 诊断 hnorm/fusion、KV/rope、每槽 logits/LC/top-k，然后才测 real rollout。这里未修改或构建 engine。
- [L7 ledger](../../control/ledger/L7-spec-e2e-and-sync-kill.json) 的四个 core greedy 提示，AL **1.23–2.29**，合计 **64/39=1.641**；commit token parity 并不要求 draft 正确，所以不能排除这个 bug。Wave 8 的 94 轮还混合短序列、老 build、删失和重复提示；不能把旧 `w_conf` 校准为修后置信度。按 [R1 审计的官方表对照](R1-wave8-core911-and-al-audit.md)（[SGLang Hy4.1 指南](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash)），**2.85** 是 4×B300、8 条技术提示的 greedy（INT4 W4A16 回退），**3.52** 是 8×H200/EP2、GSM8K、INT4 W4A8 的另一组；**3.8 是本轮敏感性输入**。跨硬件、模板、长度、policy 和 dtype，不能说“修这个 bug 就必达 3.52”，更不能把好的 suffix/fib/seq 算作数学与英文的新成绩。

### 1.2 5,864 槽的真实路由账：61.09 → 62.13，不等于能装

本地 main 尚无 L8 结果文件，但分支 **`a110ad5:control/ledger/L8-hotset-and-panel-gemm.json`** 可从本地对象读取。其权重代码 `6130160`；旧 padded CPU + 新 hot-only pilot **12.995 tok/s K1 / 266.855 ms K8**，不是合并版、L0 parity 或修后 AL。台账确证 **1,558 / 4,100 / 15,334** 槽及 train-only 非均配 K1 **442,055 / 723,568 = 61.09377%**。所谓 `13+103` 均配的 **55.63886%** 另属 128 Ki 基线，见 [Wave 8](R2-wave8-l7replay-and-allocator.md#22-留出精确计数与-6109-的来源)。

按 [L5 原 NPZ](../../tracks/hotset/routes.npz) SHA-256 `62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9`，40 是训练请求、20 为留出。按训练窗 unique-panel 收益在多层等尺寸专家中取全局前 B 名（层内 rank 和层号打破平分，证明见 Wave 8），同布局跑全宽，**不**按留出切换 ID。代码复现 L8 两个 map 哈希、K8 的 131 个不重叠块 multiplicity 直方图和 original hit。对 K1/hot 既有表保留 VII 的全部 4,100 ID，只将新增的 206 个 layer/expert 给 GPU0；得 **1,764 / 4,100 / 15,128**，K1 G0/VII/DDR selections **228,113 / 221,457 / 273,998**。对 block8 独立训练同预算的另一张表：K1/K8 留出 **60.23387%/54.32054%**，主表 hot 为 **62.13238%/52.06753%**；二者不能同时取最好。K1 冷字节比 L8 hot 减 **2.67%**，K8 减 **2.46%**；即使用留出集事后选，K1 上界也只有 **65.50013%**，非可部署数字。

下表 $U$ 是每层每窗去重的**累计**冷 panel 数；$M$ 是同窗按活行 $m$ 累计实际 expert-token rows，$P$ 是旧 1/2/4/8 模板补齐后的 rows。每个 $U$ 的原 W4 **3,649,536 B**；重叠滑窗的总和不是实际 DDR 计数。至 K8 仍有 **1,335.77 U / 1,978.45 M/窗**。去 padding 让 $P$ 到 $M$ 减 **6.81% 补齐行**，不会从 $U$ 减掉一样多的面板；台账的旧 5,658 槽、不重叠 K8 是 **288,738→269,415（−6.69%）**，不要混分母。

| V | 留出滑窗 | 5,864 hot 累计 U | 累计 M | 累计 P | hot W4 GB/窗 | block8 W4 GB/窗 | 模型 10c W4 round ms | 模型 10c mix round ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1103 | 273,998 | 273,998 | 273,998 | 0.906587 | 0.952039 | 55.804 | 49.155 |
| 2 | 1083 | 477,023 | 537,081 | 537,081 | 1.607491 | 1.630807 | 85.124 | 73.336 |
| 3 | 1063 | 651,689 | 790,257 | 814,417 | 2.237406 | 2.224147 | 107.968 | 91.561 |
| 4 | 1043 | 806,311 | 1,033,184 | 1,066,700 | 2.821343 | 2.767265 | 129.683 | 108.993 |
| 5 | 1023 | 945,396 | 1,266,008 | 1,335,251 | 3.372685 | 3.275517 | 150.604 | 125.871 |
| 6 | 1003 | 1,070,869 | 1,488,986 | 1,585,517 | 3.896486 | 3.755245 | 170.862 | 142.288 |
| 7 | 983 | 1,183,958 | 1,701,958 | 1,821,267 | 4.395623 | 4.210221 | 190.526 | 158.291 |
| 8 | 963 | 1,286,344 | 1,905,246 | 2,044,414 | 4.874931 | 4.645791 | 209.722 | 173.972 |

**容量硬门。** [R1 Wave 5](R1-wave5-kvquant-and-promotion.md) 的 **720 MiB** 只对 **128 Ki、12 DSA、归一化 latent512 BF16→Q8_0，RoPE64 保持 BF16** 的规划成立；给 GPU0 +206 slots 耗 **751,804,416 B**，余 **3,170,304 B** 还没扣碎片。短窗 512 若做相同格式变更只省 **2,949,120 B**，不够 1 槽，且 L7 当前是另一份 FP32 cache。原 L7 spec 30+100 槽实际 GPU0 payload **15,614,930,532 B**（含 DFly、无 ViT），加到 1,764 需 **+1,948,852,224 B**，总 **17,563,782,756 B**，已超 [L1](../../control/ledger/L1-memory-tier-loader.json) 物理 **17,095,983,104 B** **467,799,652 B**，未预约 KV/临时缓冲。沿用峰值口径则约 **18,119,225,344 B**（差 **1,023,242,240 B**，仍是外推）。即使只重分专家、backbone 仍留 G0，按 L8 target 每卡 768 MiB 保留 + 512 MiB overhead，用 L1 的物理总额、假定没有其他占用，当前短 spec 规划最多 **1,268+4,335=5,603** 槽（每卡理论 16 GiB 也仅 5,630）。必须先重装箱或缩热表；不能以省下 RAM 抵 VRAM，也不能把 128 Ki 节约跨放置直接叠上短 L8。相对可讨论的长窗规划是 4,756→4,962（G0 533→739、VII 4,223，Q8 仍待质量和 footprint 验证）。Q8 与冷低位均有损；对各自 target 可以精确验证，但不承诺复现原 FP32/BF16 target。

### 1.3 同钟校准，只把 3.54 ms 算一次

**参照时钟。** L7 的 `mspeed` 是目标专用、无 drafter、flat138 的 **normal** 短请求，K1 **59.792 ms**、K8 **197.178 ms**；CPU nested **30.379 ms / 144.427 ms**，同钟 wall-minus-CPU **29.412 / 52.751 ms**。后者是排除了整段 CPU 之后的**暴露残差**，不是“所有其它阶段的永恒硬下限”；CPU 缩短会改变 overlap，长上下文还会变。L7 **3.535918 ms/K1** 是另一趟 fenced **unranked、同 jobs** 的 host PCIe/sync 桶，对应 K8 该 profile **4.249557 ms/block**；包括等队列，不是纯 wire time 或所有宽度都付固定 3.54。**主模型沿用已 sync-kill 的 L7 normal 残差，不再加/减该桶**；下面仅在“只留 sync”反事实里用它做价格。L6 **3.93070 / 4.72571 ms** 来自独立 GPU0 7-query 的 64/2048 历史（含 collect），不是修后 E2E。铺设定价不另挪用 Wave 8 的 Suffix，未估计它的此时绕过率。

**明确模型（不是硬件预测值）。** 记小写 $u_V=U_V/N_V$、$m_V=M_V/N_V$、$g_V$ 为上表 W4 GB/窗。$S_V$ 在 normal 同钟残差端点间直线插值。旧 CPU 的逻辑速度端点是 **40.070/36.851 GB/s**（不是 IMC 或 9/10 核）。用仅作参考的 L1 12-core 顺读 **46.4443 GB/s** 扣每面板理想读时，再除以同宽 L5 **flat138** 的**旧补齐 rows/panel**；得每补齐 expert-row 的暴露系数 **12.501/12.793 µs**（K1/K8）。记插值为 $a_V$；在同核参考上正好对回两个 CPU 端点，K8 padding 形状是 L5 proxy，非 L7 观测。把它乘实际 live $m_V$ 与 $12/n$ 是新核理想算术缩放假设，含原 CPU 剩余的解包/计算/开销，不是 m 级实测。接近计算界或新核 spill 时必须重测。写成：

$$
T_V=d\,{\bf1}_{V>1}+S_V+1000\,f\,g_V/\beta_n+
       [(12/n)a_V m_V+\delta u_V]/1000 .
$$

- $T$ 为 ms ；假设 10c/9c 的冷 stream **40/38 GB/s**，不是同机新测，12c L2 W4A8 K1/U16 逻辑 **43.14 GB/s** 也不能当 9/10c 物理测量。$\beta_n$ 定义为读项，不能代入整核吞吐再另加同一段 $a_V,\delta$。所有 verify 行均付价，不管是否拒绝；保留 $V=1$ 免 draft。
- W4 $f=1,\delta=0$；[Wave 8 冷位宽 ABI](R2-wave8-l7replay-and-allocator.md) 示例低位 $f=2{,}379{,}008/3{,}649{,}536=0.651866$（**1.53406×**），$\delta=5$ µs/实际冷 panel **仅为暴露 decode 假设**。GPU 两卡原 INT4 payload+BF16 scales 逐字节不变。用该比率需要**按访问 panel 加权**的格式比例也达到该值；真实低位精度/接受率未测。完整 round 主表取慢 $d=4.72571$。10c mix 快档改 3.93070，典型仅多 **0.19–0.24 tok/s**，不改变优先级。
- “拉伸”反事实：10c mix，$S_V$ 减半、$\beta=43.14$、快 draft，算术和解码仍付原模型；只用来显示残差的重要性。“只留 sync”反事实：46.4443、快 draft、只加 profile 桶的端点插值，**去掉算术/解码/其余 GPU/I/O**，不能作上线速率或声称 3.54 是硬下限。DDR 不含重复/cache 层、真实站点负载变化；低位减 DDR 后 CPU/GPU 谁在关键路径会变。

### 1.4 怎样从 AL 算出 V*，以及 AL 不能告诉你的事

**AL 必须先定义宽度。** 本题参数用**固定全 8 验证的期望提交数** $A_8$（含 anchor 导致的 correction/bonus；不是七槽中接受比例），因为若把同一个 AL 强塞给每个候选 V，甚至会出现 $C>V$。场景族假定每槽在前槽成功后的条件接受率为同一个 $p$。用 $1+p+\cdots+p^7=A_8$ 的唯一根，$C(V)=\sum_{j=0}^{V-1}p^j$。逐宽精算 $1000 C(V)/T_V$，严格比较，平手取窄。二分验根和全 8 宽 cost 都在附录；这是**给定 AL 映射和时间模型的精确最优**，不是已经用 post-norm 数据校准了 $p$。

| $A_8$ | 等条件 $p$ | 10c W4 V* / tok/s | 10c mix V* / tok/s | 10c mix 的 $E[C(V^*)]$ | 9c mix V* / tok/s | 拉伸 V* / tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 2.5 | 0.607412 | 2 / 18.88 | 2 / 21.92 | 1.607 | 2 / 21.28 | 1 / 29.96 |
| 3.0 | 0.682328 | 3 / 19.89 | 3 / 23.46 | 2.148 | 3 / 22.67 | 2 / 31.00 |
| 3.5 | 0.739968 | 3 / 21.19 | 3 / 24.98 | 2.288 | 3 / 24.15 | 3 / 32.65 |
| 4.0 | 0.786666 | 4 / 22.30 | 4 / 26.54 | 2.892 | 4 / 25.58 | 3 / 34.33 |
| 5.0 | 0.859648 | 5 / 25.10 | 5 / 30.03 | 3.780 | 5 / 28.89 | 4 / 37.98 |

在公开数字的 **2.85/3.52** 当作 $A_8$ 的场景下，10c mix **V3 / 22.94、V3 / 25.04 tok/s**；场景上探 **3.8** 得 **V4 / 25.83**。常驻 4,962 的长窗热表仅替换路由量（仍用短窗残差，**不**是长窗预测），$A_8=3.5$ 为 **V3 / 23.34**；同 5,864 的 block8 表是 **V3 / 24.89**，并不赢 K1 表，等到 3.8 才约 **V4 / 25.88**。主 W4 模型在 K8 保持 padding 是 **211.940 ms**，只移除 padding 变 **209.722 ms**，不把路由收益全算成新 AVX2 的速度。

**同一个 AL 可以给完全不同的 V。** 设 $s_0=1\ge s_1\ge\dots\ge s_7\ge0$，$A_8=\sum_j s_j$。任意 $V$ 都有以下**同时可达**的端点：$1+(V-1)(A_8-1)/7\le C(V)\le\min(V,A_8)$。下端让 $s_1…s_7$ 恒等（早拒后全中），上端让其从近端开始填满再置零；前缀均值不小于全体均值证明下端。表的 min/max 是同一 10c mix 时间下分别最佳；不是置信区间。补列“只留 sync”并强制 $V\ge2$，使 draft 上沿不被无草稿 V1 混淆。

| $A_8$ | 前缀最不集中 V* / tok/s | 前缀最集中 V* / tok/s | 10c mix 固定 V8 tok/s | 只留 sync W4 V≥2 / tok/s | 只留 sync mix V≥2 / tok/s |
|---:|---:|---:|---:|---:|---:|
| 2.5 | 1 / 20.34 | 3 / 27.30 | 14.37 | 2 / 38.11 | 2 / 53.35 |
| 3.0 | 1 / 20.34 | 3 / 32.77 | 17.24 | 2 / 39.88 | 2 / 55.83 |
| 3.5 | 1 / 20.34 | 3 / 32.77 | 20.12 | 2 / 41.25 | 3 / 58.54 |
| 4.0 | 8 / 22.99 | 4 / 36.70 | 22.99 | 3 / 43.08 | 3 / 61.56 |
| 5.0 | 8 / 28.74 | 5 / 39.72 | 28.74 | 4 / 47.20 | 5 / 68.46 |

特别是“只留 sync”允许无草稿 V1 时，mix 本就给 **61.50 tok/s**，连真实普通时钟的剩余阶段都未支付；不能拿这个数作为 60 路线达标。对 10c normal 模型 **即使每槽都接受**，W4/mix 全 8 宽上限 **38.15/45.98 tok/s**；mix 要到 40，等条件下至少 **$A_8=6.959$**。就算额外把非 CPU 残差砍半并提高假定带宽（拉伸板），40/50 也需 **$A_8=5.453/7.051$**；每槽全收也只有 **56.73**。这只是固定场景模型的门，不是系统不可突破的物理极限。

**真校准记录。** 先稳定做 post-norm 单点 A/B，再接 L6、再换 layout/精度（单变量和错误早停）。记录每轮 prefill-excluded wall、accepted EOS 前长度、首拒、有效宽度、causal slot confidence、V1 是否已付草稿、各层 owner 与实际 prefix union/compute histogram。固定 V8 或按预先随机宽分配小比例**安全探索**取得槽风险样本；只在前槽已匹配且该槽被验证时记 0/1，截断是删失。按请求/任务隔离训练与留出，校准 $q_j(x)$ 后用 $R(V,x)=1+\sum_{j<V}\prod_{i\le j}q_i(x)$，`argmax E[C|x]-λE[T|x]`；发草稿前含 $d$，发完后该费用已沉没但仍计总 wall。使用真实 joint `survival/cold_union/S`，不可用 $w_{conf}$ 或单个 AL 替代。线上继续保留 Wave 8 的 math/en 及未知 profile 真串行保护；旧 L7 只能用作负对照。

## 2. Zen 2：9 核对照、10 核只领有收益的工作

### 2.1 物理核隔离，与数值错误分开

L8 记录旧/新 AVX2 固定输入重复都不稳：12 物理核新核 **12/240**、旧核 **25/240** 不一致；反转 places 后新核 **28/240**，首差随两颗物理核移到不同 worker，归因未建立。**不要归咎新的 AVX2 指令、宣称 CPU 硅损坏或绕过实测，否则会把坏数据当 acceptance 问题。** 使用 [R1 隔离流程](R1-wave8-core911-and-al-audit.md#L58)：复机先核实际 core/sibling/L3/NUMA 映射和 RAS，不把 core ID、Linux CPU / APIC / OpenMP worker 混用。按历史拓扑下列为条件掩码，不是本轮已执行命令：

| 对照 | 每物理核一 worker（历史 Linux CPU IDs） | CCX 有效 workers | 忙核工作配比初值 |
|---|---|---|---|
| 9c 基线 | 0–8，整个 CCX3 与其 SMT siblings 不用 | (3,3,3) | 1/3 各组 |
| 10c 实验 | 0–8,10；禁 9/11 与 SMT siblings 21/23 | (3,3,3,1) | 30/30/30/10%，非四等份 |

用 cpuset 管整服务树，MoE worker 固定 singleton places、关闭动态改线程和迁移，**不启用 SMT workers**。I/O/owner/loader 可另分工，但要在正确的有效 cpuset 内并计干扰；把 10 号独立 CCX 交给 Engram/host owner 的 **9+I/O** 是单独对照，不当成 10 核算力。9c 也未被本轮认定绝对健康；若固定输入仍失配，停止该设备的性能结论，不增加容错近似掩盖错误。

**精度工位。** L8 `6130160:engine/kernels/moe_avx2.cpp` 是 `block=128, schedule(static,1)`、每个 `m=1…8` 真模板；main 是 64 行 `static,4` 且旧 padding。L8 target CPU 传 `rounded=nullptr`，用 W4-F32；L2 的 A8 另列。只切**输出行条带**，每个 GU 逻辑行保留 gate/up 配对，由同一 worker 做 `clip→SwiGLU`，D 的每行仍吃全 1,536 个 mid 维度。保持每输出行 12 个 g128、每组 16 个 pack FMA、组尾 scale FMA 和原 horizontal；按原 rank/owner 顺序 merge。GU→全 mid ready→（若 A8，整行 QDQ）→down→原 combine；复用每 phase 的 logical-row owner，首版留 barrier，若以后做 per-expert completion counter，必验没有 phase 间提前读。**不切 input/K 维、不把同 expert 的 m 个 token 拆给不同 worker 重读 W4**，避免改变归约或重复从 DDR 读权重。显式对齐 FP32 scratch 基址到 64 B，W4 条带取 16 行倍数（16 个 FP32 同一 cache line）；低位 bank row IDs 可能散到同一输出 cache line，必须按原 logical stripe 保持 writer 归属或计 staging/scatter，不因 bank 里的编号对齐就当原输出已无 false sharing。

### 2.2 粒度与偷取：用工作量求上界，而非只数专家

每相位每条带 $b$ 逻辑输出行、活跃数 $m$ 的预测工作为 $w_{s,m}(b)$，取实测每行 service 乘 $b$（GU 投影×2，down×1）。W4 每逻辑行 GU/D **1,584/792 B**，64 行为 **101,376/50,688 B**；条带跨 worker 的**权重不重叠**。复用的 input/mid 各 **6,144 m B**，新的 CCX 会带来激活/RFO/fabric 流量，既不是等量 DDR 两次读，也非免费。4×16 MiB L3 不是一个 64 MiB cache；单组理论只容 **4.60 个 W4 / 7.05 个示例低位** panel，实际还要给其他数据。第十核提供另一组 L3，不增加 DDR 通道。

- **计算调度。** 同速核的连续下限 $W/P$。先把 $m>1$ 整 panel 按 weight 降序，选组尾结束估计 $(A_g+w_m)/P_g$ 最小的 CCX，**仅在不超过 $W/P$** 时整件留组；组内三核各 512 行。其余（含 m1）按 $m$ 降序、最小预测队尾分派 $b$ 行。同 $m$ 的 stripes 按 CCX/worker 合并成连续区间；不为每 16/32 行开线程或抢一个原子操作。初载不超过均值时，最后完成的独立任务给出 list bound $W/P+(1-1/P)\max w_{s,m}(b)$：其发出前最空核的负载至多为此前总工作除以 $P$。有 DDR 争用、非均匀迁移或变频时不把此界当 wall 保证。
- **怎么选 $b$。** 若一相位总 $R$ 行实例，每 stripe 开销 $h$，最重每行服务 $w_{\max}$，均摊派发与最长尾的松弛账为 $hR/(P b)+(1-1/P)b w_{\max}$，最优 $b^*=\sqrt{hR/[(P-1)w_{\max}]}$。试相邻 16 行倍数，优先 1,536 的约数；合并为 spans 后重算项。K1 同重的离散最优是 $\lceil U(1536/b)/P\rceil b$ 行/最忙核。例如只有一个 panel 时，128/64/32 粒度的最长核分别是 **256/192/192 行（9c）**、**256/192/160（10c）**；10c 改 32 优于 64 仅当 $h<16 w_m$，9c 的这个特例 32 只多派发。
- **何时偷。** 同组先偷未领取的连续尾段，不撤正在跑的 stripe。若 victim 与 thief 的预计剩余时为 $L_v,L_t$，拿走 victim 的 $x$ ms，thief 相对速率为 $r$，另付 $h_{\rm x}$，比较 $\max(L_v-x,L_t+x/r+h_{\rm x})$ 与不偷的 $\max(L_v,L_t)$。试 $(L_v-L_t-h_{\rm x})/(1+1/r)$ 的邻近可行条带。只有原队是关键尾、目标组有 cache/DDR credits、收益超过估计误差才跨组发。饱和 DDR 不会因偷取变快，可能反被 fabric、普通 DMA/AIO 或队列唤醒吃掉。保护短队列和 H2D/Engram owner。
- **DDR 不是每组一份。** 相位至少受全机 $B_{\rm phase}/\beta_{\rm global}$、各组带宽/算术服务和依赖链共同约束。用 12c L1 **46.4443 GB/s** 作上限参照，平均每核需 **5.160/4.644 GB/s**（9/10c）；计工作量后的 K1/32 等效门 **5.214/4.708**、K8/64 **5.564/5.016 GB/s**，都不是测点。W4 最少点积约 **14,155,776 × m FLOP/expert**、**3.879 m FLOP/B**（mix **5.950 m**，不含 codec/scale/exp）。以 3.6 GHz、两条 256-bit FMA/周期的理想峰值举例，46.44 GB/s 的 W4 ridge $m$ 约 **5.76/6.39**、mix **3.75/4.17**（9/10c）；实际因端口/解码/spill/降频更早转计算界。L8 的 m8 汇编只证内层无栈访存，组边界会 spill；不能把 m1 的 DDR 饱和当作 m8 保证。

### 2.3 在 L5 上量的是失衡，不是 ns

固定 §1 hot 冷集合。K1 是全 1,103 行、**45,223 层实例**（**262** 空冷层）。K8 改用与 L8 对账的 **131 个请求内完整不重叠块**、5,371 层实例，**178,328 个冷 panel / 262,234 活行 / 280,929 补齐行**；m=1…8 依次 **128,975 / 30,955 / 10,092 / 4,193 / 1,933 / 1,068 / 668 / 444**。72.3% 的 panel 是 m1 可用来补缝，不能给十个核均分数量就假设工作均衡。用 [L2](../../control/ledger/L2-core-kernels.json) 12c W4-F32 U16 K1/K8 旧核 **1,323.137/2,788.787 µs** 为极端端点，只作中间 $w_m=1+0.15824406(m-1)$ 的优先级代理，非真实 m 级 ns。表为 **整体加权失衡 $100(P\sum_l L_{\max,l}/\sum_l W_l-1)$ / 非空层 P95 $100(P L_{\max,l}/W_l-1)$**，百分数；相同权重与条带，不扣队列、barrier、预取、时钟和 DDR 等待。

| 调度 | 9c K1 | 10c K1 | 9c K8 | 10c K8 |
|---|---:|---:|---:|---:|
| 整专家单核 LPT | 63.89 / 350.00 | 73.62 / 400.00 | 11.24 / 24.48 | 12.55 / 27.21 |
| 整专家只留一 CCX，组内均分 | 16.68 / 50.00 | 26.37 / 66.67 | 2.78 / 7.09 | 4.16 / 9.74 |
| L8 128 行 static,1 | 4.17 / 12.50 | 5.51 / 25.00 | 1.16 / 2.79 | 1.59 / 3.61 |
| 全局 64 行 | 2.070 / 12.500 | 2.743 / 11.111 | 0.352 / 0.912 | 0.465 / 1.127 |
| 受限混合 128 行 | 4.169 / 12.500 | 5.506 / 25.000 | 0.698 / 1.672 | 1.053 / 2.273 |
| 受限混合 64 行 | 2.070 / 12.500 | 2.743 / 11.111 | 0.350 / 0.847 | 0.522 / 1.164 |
| 受限混合 32 行 | 1.042 / 3.125 | 1.371 / 4.167 | 0.174 / 0.413 | 0.264 / 0.579 |
| 受限混合 16 行 | 0.518 / 3.125 | 0.688 / 4.167 | 0.088 / 0.236 | 0.130 / 0.303 |

- K8/64 行受限混合将“每层额外跨组激活行”代理 $R_x=\sum_e m_e(\#\mathrm{CCX}_e-1)$ 由全局条带 **19.89→1.66（9c）/32.69→2.72（10c）**；这是每额外一份 6 KiB activation 的形状代理，**不是**真实 fabric、mid+input 或 DDR 计数器。组 cap 使 10c K8/64 **最坏**层失衡从无 cap 的 **18.22%→3.74%**，9c 最坏 **2.27%**。若换成纯流量 $w=1$ 或纯算术 $w=m$ 重新排，K8/64 P95 分别 9c **1.087/0.714%**、10c **1.449/0.877%**；不能说实际失衡是此精度。
- 逐条带模型中 64→32 的盈亏点（单次派发等效于单核 m1 整 panel 工作的比例）K1 约 **0.000428/0.000572**、K8 约 **0.0000787/0.0001153**（9/10c），忽略跨组惩罚；因此 **K1 从 32 行、K8 从 64 行** 开 A/B，32/64/128 为 sweep，16 仅非常小的尾。合并成 spans 后 10c K8 估计 **58.56→58.91 个区间/层**（64→32），派发差很小，足以值得实际试 32，不等于一定赢。计算受限时在该排程下第十核使均衡提升，只有每核相对 9c 的速率仍 **≥90.29%（K1/32）/90.15%（K8/64）** 才值得；若二者都在同样 DDR roof 上或 Engine owner 被挤出，不预告 11% 提升。
- 实机准入：9c 与 10c 做同 m、多 bank、固定输入的重跑和 scalar/原 W4 交叉核；要求 rank-order 的中间与提交词对得上，记录可疑核排除后的 RAS/首差、cpuset、effective clock。再按同一负载交替测纯读 plateau、CPU MoE P50/P95/P99、每 CCX 活跃/spills/窃取次数、真实 DDR/Engram/GPU overlap、以及**提交数/总墙钟**。同一二进制、同精度、等冷集合、同 I/O runtime；不要把 12c L8 停测或旧数据塞进新核结果。

## 3. 下一杠杆：同宽 LC 前瞻，只给值得的第二枝付 target 税

**首选：用同一个 verifier 宽度改善首错分布，不先造树 kernel。** [L6 DFly](../../engine/runtime/dfly.hip#L225) 先算 7 个 anchor/mask 位置的 decoder hidden 与 private-head base logits；学习过的 LC 后读本槽 hidden 和**前一槽修正 token**的 embedding，槽 0 用 anchor。可在**同一 anchor/epoch** 内复用少量 `(slot, previous_token)` 的 LC 计算：共享 backbone，保留 slot 0/1 的 corrected top-2，给改变 previous 的一两个状态批算 LC，再选**一条**连续链去验证。这不是把旧 LC suffix 拼到不同父节点上，也不同于 [Wave 5](R2-wave5-waterfall-and-trees.md) 只对已有 proposal tree 定价：这里优化的是**草稿可复用的转移图**，target 不加行、不成树。它是否给最大真实乘数还未知，但相较先加昂贵 target 行，是本机成本结构下更便宜的可证伪试验。

1. **状态与搜索。** Memo key 只用于 LC，**不能合并不同历史的 target KV、路由或接受条件概率**。用训练风险槽拟合 $q_i(z\mid x)$；链 $z$ 的前缀存活 $s_j=\prod_{i\le j}q_i$，$C_z=1+\sum_j s_j$。给预计的目标冷 union、live rows 和关键 owner 定价，比较 $C_z-\lambda(\widehat T_z+d_{\rm LC,extra})$。只允许一处早槽偏离，之后用该父 token 重算 LC 或截短，不借原枝 logits。已有 $j$ 槽、上限 $Q$ 的前缀，余下最多贡献 $(Q-j)s_j$；用存活上界和已支付额外 LC 的成本下界剪掉注定不合算的扩展。即使最终仍选主链，也已付 probe 成本。修后新 logits 的 top-2 和置信度没有既有 L7 标定。
2. **同宽反例与停止信号。** 六提案/V7，首槽 .60、后续条件 .80 的链给 **3.213568 commits**；首槽较弱 .40、后续 .99 的备链反而 **3.340794**。若主链 90 ms，额外至多 **3.563 ms** 才提高吞吐：玩具中 +2 ms 胜（**36.31 vs 35.71**）、+4 ms 输（**35.54**）。先录修后的同宽 anchor、corrected top-2、有界备枝 LC 与真 serial 后续，在留出上算候选库的事后最佳 LCP。连这个 oracle 都付不起 LC 成本就**停止**，不造树。
3. **若单链机会不够，再试等预算换叶。** 用 slot 0/1 的一个 sibling **换掉**主链最末叶，不先把 V 加一。若父到达 $s$、该 sibling 条件命中 $r$、后继额外期望 $L=1+\sum_j\prod_{i\le j}q'_i$，收益 $s r L-M_{\rm removed}$；后项是被移除独有节点的到达质量，**不是**另一 token 的裸置信度。代价看新旧两棵树的冷 union **集合差**、live rows、LC 与 owner/time，不认为等 V 等 bytes。准入用留出置信界 $\Delta C_{\rm lower}>\lambda\Delta T_{\rm upper}$；不能估计高置信首拒和后继的条件存活，就不发第二枝。
4. **语义不变。** 首版 greedy 与同 W4 target 做 A/B；树验证用 ancestor-only attention 与索引状态，兄弟不能进入对方的 SWA/IndexPool/Engram 或 causal pool，只发布实际提交的路径。抽样要用 [Wave 5 的 target-first](R2-wave5-waterfall-and-trees.md)：每个访问的 parent 从原 target sampler 抽**一次**，命中孩子才复用，未命中也发同一 draw。草稿用独立 RNG，target RNG 只在访问节点消耗。先抽两次再挑更热的 a，即使原 $p=q=(.5,.5)$ 也会把实际 proposal 改为 $(.75,.25)$；沿用旧 $q$ 全接直接改分布。数学精确并不保证实际 HIP 位置、cache、logit 与串行一致，另做对拍。

### 3.1 多一枝的现金账

用 §1 的 10c-mix $A_8=3.5$、V3 **2.28752 commits / 91.561 ms**，$\lambda=.024984$ tokens/ms。按线性续链价多验一行 **17.432 ms**，须 **+.43552 commits/轮**。等条件模型中 $p_1=.73997$；单个 slot0 sibling 即使覆盖所有首拒也至多增 **.26003**，不值这笔时间。若实际 sibling 命中 .24，slot0/slot1（父到达 .74）的轮增量预算只 **9.61/7.11 ms**；假设非面板部分已要 5 ms、每新 mixed panel 59.48 µs 读 + 5 µs decode，最多容 **71/32 个**额外冷 panel（向下取整）。在已经 60 tok/s 的运行点，+.25 commit 只值 **4.17 ms**。

| L5 追加第 V+1 行（留出相同起点） | 真 teacher 后继：平均额外冷 panel / 纯 W4 DDR ms | 无关请求真实行压力：平均额外 panel / 纯 W4 DDR ms |
|---|---:|---:|
| V3，1,043 个起点 | 159.30 / 12.52 | 226.93 / 17.83 |
| V4，1,023 个起点 | 150.71 / 11.84 | 221.72 / 17.42 |

压力对照取下一个留出请求同模位置行，不是分歧枝测量或上下界。它否定“再一枝基本不增加 bytes”的默认假设。反例的另一端：主链前 3 槽 .74/.76/.20 的末叶质量 **.11248**，若换成真实首槽命中 **.18** 的 sibling，净 **+.06752**，按上述速率只能为换叶多付 **2.70 ms**。附录精确枚举有限树 81 条 target 路径得 **2.41488→2.48240 commits**，等 4 行的合成 mask union **7→5**；证明算式存在正例，不是本机真实收益。

### 3.2 其它方向与 40–60 的验收线

| 候选 | 取舍 |
|---|---|
| **同宽 LC 前瞻，等宽 Top-2 换叶作对照** | 首选，尽量只涨草稿少量 LC，不预付 target 额外行。看同请求 accepted-prefix、实际 cold union、target/decode wall；失败先回到原单链。 |
| **跨轮 expert-aware rerank** | 只用旧需求预测**下轮内部** union、compute 和 CCX 价作 tie-break。专家旧 ID 相交不代表周回后权重仍在 L3，更不是同 activation/KV；不能据此硬删 top-16。没有条件 LC 或实际 branch union，不排第一。 |
| **residual-guided early exit** | 不跳有效 target 行的真实冷专家。小误差能翻近并列，以及后层 router/DSA/Engram；当步 argmax 相同也未必保持采样、KV 和后续。末层严格差值 margin bound 只可能证当步 greedy，省不了 41 层大头。残差至多用来**取消未执行的投机尾行**，或明确分开有损质量轨。 |

**速度门不是单个算法能承诺的。** 当前 V3 mixed 要 40/60，整轮必须 **≤57.188/38.125 ms**，分别少 **34.373/53.435 ms**；仅非 DDR 项已 **55.098 ms**。给一个可验收的 40 场景：V4 实际 **3.4 commits/轮**（不是把 $A_8$ 当 $C(V)$），快 draft、43.14 GB/s、2 µs/panel 解码、同算术项；draft+CPU 共 **63.118 ms**，非 CPU 残差须从 **39.415** 减到 **≤21.882 ms**。50 只容 **4.882 ms**，60 连该场景的非残差都付不起。先录真关键路径，再试保持原 tie/finite 合同的 device greedy collect（[当前 target](../../engine/target/target.cpp#L297) 拷回全 FP32 logits）、batched MLA 和去压任务；不重复抵扣 3.54 ms 桶。**次序：**可装箱 post-norm W4 → L6 同钟 → 9/10 核/分层 → 独立 Q8 与 W3/W2-4 质量门 → LC 单链 → 有证据才换叶。60 仍需要改变真提交密度及暴露 target 成本，不是三种草稿技巧里选一个就到。

## 4. CPU 复现

仓库根目录、已有 NumPy 的 Python。读取固定 L5 route NPZ 与 L1/L2/L5/L6/L7 台账，对账 L8 map 哈希、AL 宽度、CCX 离散排程和 LC/换叶反例。**不导入 GPU、不开 SSH、不读 checkpoint、不改源数据**。条带重放需要一定 CPU 时间；用 **512** 个逐任务堆对照、**330** 条存活曲线和有限树概率检查验证模型逻辑。没有运行 post-norm 模型、真实 Zen 2 计时或 PPL。

```sh
python -B -c "from pathlib import Path; f=chr(96)*3; d=Path('docs/research/R2-wave9-postbugfix-and-10core.md').read_text(encoding='utf-8'); exec(d.split(f+'python\n# wave9_cpu\n',1)[1].split('\n'+f,1)[0])"
```

<details>
<summary>展开 CPU 复算：L5 布局、AL 宽度、CCX 排程、换叶与 LC 反例</summary>

```python
# wave9_cpu
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np

sys.path.insert(0,str(Path("tracks/hotset").resolve()))
from analyze import read_trace, indicators, windows, place

B=3649536
X=2379008
NPZ=Path("tracks/hotset/routes.npz")
SHA="62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9"
assert hashlib.sha256(NPZ.read_bytes()).hexdigest()==SHA
tr,te,_=read_trace(NPZ)
assert (len(tr),sum(len(x) for _,x in tr),len(te),sum(len(x) for _,x in te))==(40,2133,20,1103)
F,_,_=windows(tr)
Y,N,_=windows(te)
LL=np.arange(41)[:,None]
ks=range(1,9)
Q=(0,1,2,4,4,8,8,8,8)
def ledger(n):
    return json.loads(Path("control/ledger",n+".json").read_text(encoding="utf-8"))
J=ledger("L7-spec-e2e-and-sync-kill")
L6=ledger("L6-dfly-sub3ms")
L1=ledger("L1-memory-tier-loader")
L5=ledger("L5-expert-trace-and-hotset")
assert N.tolist()==L5["profile"]["windows"]

def global_take(k,n):
    c=F[k-1]
    ids=np.argsort(-c,axis=1,kind="stable")
    h=c[LL,ids]
    cut=np.bincount(np.argsort(-h.T.ravel(),kind="stable")[:n]%41,minlength=41)
    assert int(cut.sum())==n
    out=np.zeros_like(c,dtype=bool)
    out[LL,ids]=np.arange(512)<cut[:,None]
    return out,cut,ids

def branch8(k):
    ids,cuts=place(F[k-1],g0=38,g1=100)
    buf="".join(" ".join(map(str,(c,len(a)-c,*a)))+"\n" for a,c in zip(ids,cuts))
    sha=hashlib.sha256(buf.encode("ascii")).hexdigest()
    assert sha=={1:"d0ffc69de09ea30bd6e5bc3734b9102b127c151c062c21988a209e1d8559fbc9",
                 8:"c8abcdc7568c6fa335b1c563c6b9ea287a415b3973febbc84278ef0314e492fb"}[k]
    o=np.full((41,512),2,np.int8)
    for l,(a,c) in enumerate(zip(ids,cuts)):
        o[l,a[:c]]=0
        o[l,a[c:]]=1
    assert np.bincount(o.ravel()).tolist()==[1558,4100,15334]
    assert np.array_equal(o<2,global_take(k,5658)[0])
    return o,sha

O,sha=branch8(1)
V,sha8=branch8(8)
assert (Y[0][O==0].sum(),Y[0][O==1].sum(),Y[0][O==2].sum())==(220598,221457,281513)
m1,n1,r1=global_take(1,5864)
m8,n8,r8=global_take(8,5864)
new=O.copy()
assert not np.any((O<2)&(~m1))
new[(O==2)&m1]=0
assert np.bincount(new.ravel()).tolist()==[1764,4100,15128] and np.array_equal(new==1,O==1)
new8=V.copy()
new8[(V==2)&m8]=0
assert np.bincount(new8.ravel()).tolist()==[1764,4100,15128]
base=np.argsort(np.argsort(-F[0],axis=1,kind="stable"),axis=1)
masks={"flat138":base<138,"L8_hot":O<2,"W9_hot":m1,"W9_block8":m8,"long4962":global_take(1,4962)[0]}
H={name:np.zeros((8,9),np.int64) for name in masks}
d8=np.zeros(9,np.int64)
for _,ids in te:
    x=indicators(ids).astype(np.uint8)
    m=x.copy()
    for i in range(8):
        if i:
            m=m[:-1]+x[i:]
        for name,hot in masks.items():
            H[name][i]+=np.bincount(m[:,~hot].ravel(),minlength=9)
        if i==7:
            d8+=np.bincount(m[::8][:,O==2].ravel(),minlength=9)
assert d8[1:].tolist()==[131838,31868,10461,4332,1986,1108,688,467]
assert int(d8[1:].sum())==182748 and np.dot(d8,Q)==288738 and np.dot(d8,np.arange(9))==269415
curves={}
for key,h in H.items():
    U=h[:,1:].sum(1)
    P=h@np.asarray(Q)
    M=h@np.arange(9)
    chk=(Y*(~masks[key])).sum((1,2))
    assert np.array_equal(U,chk) and np.all(M>=U) and np.all(P>=M)
    curves[key]=[dict(N=int(n),U=int(u),M=int(m),P=int(p),gb=u*B/int(n)/1e9,
                      pad=float(p/m),mp=float(m/u),pp=float(p/u))
                 for n,u,m,p in zip(N,U,M,P)]

R=J["target_runs"]["mspeed"]
s=[]; rr=[]; old_beta=[]
for v,k,n in ((1,"decode_k1",24),(8,"verify_k8",3)):
    o=R[k]
    resid=(o["wall_us"]-o["cpu_us"])/n/1000
    cpu_per=o["cpu_us"]/(o["cold_bytes"]/B)
    fL=curves["flat138"][v-1]["pp"]
    alpha=(cpu_per-B/(L1["bandwidth"]["ddr4"]["read_sum"]*1e3))/fL
    assert alpha>0
    s.append(resid);rr.append(alpha);old_beta.append(o["cold_bytes"]/o["cpu_us"]/1000)
s1,s8=s
a1,a8=rr
p1=J["comparison"]["profile_24_same_jobs"]["pcie_ms_per_token"]
mprof=J["target_runs"]["mprof"]
p8=mprof["verify_k8"]["us"]["pcie_sync"]/3000
d=[L6["dfly"]["A8"][k]["after_us"][0]/1000 for k in ("gpu0_h64","gpu0_h2048")]
rawbw=L1["bandwidth"]["ddr4"]["read_sum"]

def time_curve(c,fmt=1.,cores=10,bw=40.,d=4.72571,du=0.,residual="normal",compute=True,padded=False):
    assert residual in ("normal","half","sync_only","zero")
    out=[]
    for v,q in zip(ks,c):
        frac=(v-1)/7
        r=s1+(s8-s1)*frac
        if residual=="sync_only":
            r=p1+(p8-p1)*frac
        elif residual=="half":
            r*=.5
        elif residual=="zero":
            r=0.
        alpha=a1+(a8-a1)*frac
        copies=q["U"]/q["N"]
        ops=q["P" if padded else "M"]/q["N"]
        td=q["gb"]*1000/bw
        comp=compute*alpha*12/cores*ops/1000
        out.append(dict(v=v,noncpu=r,draft=(0. if v==1 else d),mem=fmt*td,arithmetic=comp,
                        decode=du*copies/1000,total=r+(0. if v==1 else d)+fmt*td+comp+du*copies/1000))
    return out

hot=curves["W9_hot"]
ratio=X/B
def mk(**kw):
    return time_curve(hot,**kw)
cost={
    "ideal4":mk(bw=rawbw,d=d[0],residual="zero",compute=False),
    "idealM":mk(fmt=ratio,bw=rawbw,d=d[0],residual="zero",compute=False),
    "sync4":mk(bw=rawbw,d=d[0],residual="sync_only",compute=False),
    "syncM":mk(fmt=ratio,bw=rawbw,d=d[0],residual="sync_only",compute=False),
    "normal10_4":mk(),
    "normal10_M":mk(fmt=ratio,du=5.),
    "normal9_4":mk(cores=9,bw=38),
    "normal9_M":mk(fmt=ratio,cores=9,bw=38,du=5.),
    "normal10_Mfast":mk(fmt=ratio,d=d[0],du=5.),
    "normal10_pad":mk(padded=True),
    "half10_M":mk(fmt=ratio,du=5.,bw=43.14,d=d[0],residual="half"),
    "block10_M":time_curve(curves["W9_block8"],fmt=ratio,du=5.),
    "long10_M":time_curve(curves["long4962"],fmt=ratio,du=5.),
}
def A(p,v):
    return math.fsum(p**k for k in range(v))
def invert(AL):
    lo,hi=0.,1.
    for _ in range(62):
        m=(lo+hi)/2
        if A(m,8)<AL:
            lo=m
        else:
            hi=m
    ans=(lo+hi)/2
    assert abs(A(ans,8)-AL)<3e-14
    return ans
def best(t,R):
    rs=[1000*a/q["total"] for a,q in zip(R,t)]
    v=max(range(8),key=rs.__getitem__)
    return [v+1,R[v],rs[v],t[v]["total"]]
def shapebounds(AL):
    low=[1+(v-1)*(AL-1)/7 for v in ks]
    high=[min(v,AL) for v in ks]
    return low,high
Als=(2.5,2.85,3.,3.5,3.52,3.8,4.,5.,6.)
tab={}
bounds={}
for AL in Als:
    p=invert(AL)
    y=[A(p,v) for v in ks]
    t0={k:best(t,y) for k,t in cost.items()}
    tab[AL]=dict(p=p,reward=y,opt=t0)
    lo,hi=shapebounds(AL)
    bounds[AL]={k:[best(cost[k],y) for y in (lo,hi)] for k in ("normal10_M","idealM")}
    assert all(x<=u+1e-13 and u<=z+1e-13 for x,u,z in zip(lo,y,hi))

def minimum(t,goal):
    perfect=best(t,[float(v) for v in ks])
    if perfect[2]<goal: return [None,*perfect]
    lo,hi=0.,1.
    for _ in range(62):
        p=(lo+hi)/2
        if best(t,[A(p,v) for v in ks])[2]>=goal:hi=p
        else:lo=p
    p=(lo+hi)/2
    return [A(p,8),*best(t,[A(p,v) for v in ks])]

def budget(t,AL,goal):
    p=invert(AL)
    return [1000*A(p,q["v"])/goal-q["total"] for q in t]

def arena():
    phys=L1["physical"]["sysfs_vram_bytes"]["total"]
    sr=J["speculation"]["runs"]["code3"]
    assert sr["experts"]==[30,100,382]
    delta=(1764-30*41)*B
    return dict(sysfs=phys,spec_g0=sr["payload_bytes"][0],spec_peak=sr["memory"]["vram_peak_bytes"][0],
                extra=delta,proj_payload=sr["payload_bytes"][0]+delta,proj_peak=sr["memory"]["vram_peak_bytes"][0]+delta,
                extra_206=206*B,host_w4=15128*B,gpu0=1764*B,vii=4100*B,
                q8_128ki=12*131072*480,q8_512=12*512*480,dfly=1277709840)

all_sel=int(Y[0].sum());k8_sel=int(Y[7].sum())
stats={}
for key,hot in masks.items():
    hits=(Y*hot).sum((1,2))
    stats[key]=[int(hot.sum()),int(hits[0]),100*int(hits[0])/all_sel,int(hits[7]),100*int(hits[7])/k8_sel]
for k in (1,8):
    v=Y[k-1]
    stats["oracle"+str(k)]=int(np.sort(v.ravel())[-5864:].sum())
extra=dict(padding_l8=sum(d8*Q)/sum(d8*np.arange(9)),L8_ratio=1-sum(d8*np.arange(9))/sum(d8*Q),
           quotas=n1.tolist(),new_counts=[int(Y[0][new==a].sum()) for a in range(3)],
           K8_counts=[int(Y[7][new8==a].sum()) for a in range(3)],
           refs=dict(da=R["decode_k1"]["cold_bytes"],va=R["verify_k8"]["cold_bytes"]),
           gaps={str(al):{str(g):budget(cost["normal10_M"],al,g) for g in (40,50,60)} for al in (3.,3.5,3.8,4.,5.)})

from functools import lru_cache
from heapq import heapify, heapreplace
import random

L2=ledger("L2-core-kernels")
meas=L2["measurements"]
def measurements(x):
    if isinstance(x,dict):
        for v in x.values():
            yield from measurements(v)
    elif isinstance(x,list):
        if x and isinstance(x[0],str):
            yield x
        else:
            for v in x:
                yield from measurements(v)
cpu={x[0]:x for x in measurements(meas)}
# L2 logical service proxies include the old kernel and a different cohort.
t1=round(cpu["moe_cpu_k1_u16"][2]*1000)
t8=round(cpu["moe_cpu_k8_u16"][2]*1000)
assert (t1,t8)==(1323137,2788787)
wt=[0]+[7*t1+(m-1)*(t8-t1) for m in ks]

def bulk(L,n,w):
    # Merge arithmetic progressions L_i + j*w by (start,worker).
    l=list(L); c=[0]*len(l)
    order=sorted(range(len(l)),key=lambda i:(l[i],i))
    active=[order[0]]
    for i in order[1:]:
        z=[(max(0,l[i]-l[j])+w-1)//w for j in active]
        cost=sum(z)
        if cost>n:
            break
        for j,v in zip(active,z):
            c[j]+=v
            l[j]+=v*w
        n-=cost
        active.append(i)
    q,r=divmod(n,len(active))
    for j in sorted(active,key=lambda i:(l[i],i))[:r]:
        c[j]+=1
    for j in active:
        c[j]+=q
    return c

def test_bulk():
    rng=random.Random(92026)
    for t in range(512):
        n=rng.randrange(400); P=(9,10)[t%2];w=rng.randrange(1,50)
        L=[rng.randrange(0,1200) for _ in range(P)]
        a=bulk(L,n,w); b=[0]*P
        h=[(x,i) for i,x in enumerate(L)]
        heapify(h)
        for j in range(n):
            x,i=h[0];b[i]+=1;heapreplace(h,(x+w,i))
        assert a==b
    return 512

@lru_cache(maxsize=None)
def allocate(h,P,c,mode):
    q=1536//c
    G=[3,3,3]+[1]*(P==10)
    W=sum(w*n for w,n in zip(wt,h))
    A=[0]*len(G)
    todo=list(h)
    if mode in ("whole_ccx","hybrid"):
        for m in range(8,0,-1):
            for _ in range(h[m]):
                g=min(range(len(G)),key=lambda i:(A[i]+wt[m])*(3//G[i]))
                if mode=="whole_ccx" or (m>1 and (A[g]+wt[m])*P<=W*G[g]):
                    A[g]+=wt[m]
                    todo[m]-=1
    l=[A[i//3]*(q//G[i//3]) for i in range(P)]
    assert sum(l)==sum(A)*q
    R=0
    for m in range(8,0,-1):
        if todo[m]==0:
            continue
        a=bulk(l,todo[m]*q,wt[m])
        for i,x in enumerate(a):
            l[i]+=x*wt[m]
        pre=0
        for g,k in enumerate(G):
            z=sum(a[3*g:3*g+k])
            if z and pre%q:
                R+=m
            pre+=z
    assert sum(l)==W*q
    return max(l)/q,W,R

def static128(ms,P):
    l=[0]*P
    jj=0
    # Plan buckets by ceil_pow2(m), then ascending expert ID; ms is ID ordered.
    for m in sorted(ms,key=lambda m:(m-1).bit_length()):
        for j in range(12):
            l[jj%P]+=wt[m]
            jj+=1
    return max(l)/12,sum(wt[m] for m in ms),0

def gather_m(k):
    hist=[]
    for _,a in te:
        for t in range(0,len(a)-k+1,k):
            arr=np.zeros((41,512),np.int8)
            np.add.at(arr,(LL[None,:,:],a[t:t+k]),1)
            for l,m in enumerate(arr):
                mm=m[~m1[l]]
                hist.append(tuple(int(x) for x in mm if x))
    return hist

def summarize(P,work,spans):
    X=np.array(spans,dtype=float)
    assert np.all(X[:,1]>0)
    q=P*X[:,0]/X[:,1]-1
    return [100*(P*X[:,0].sum()/X[:,1].sum()-1),
            100*np.quantile(q,.95,method="inverted_cdf"),100*q.max(),float(X[:,2].sum()/work)]

def schedules():
    hist={}
    ans={}
    cap={}
    cnt={}
    solve=(("whole_core",1536,"global"),("whole_ccx",128,"whole_ccx"),
           ("static",128,"static"),("global64",64,"global"),
           *((f"hybrid{c}",c,"hybrid") for c in (128,64,32,16)))
    for k in (1,8):
        raw=gather_m(k)
        st=np.bincount([x for a in raw for x in a],minlength=9)
        cnt[k]=dict(layers=len(raw),empty=sum(not a for a in raw),hist=st.tolist())
        assert len(raw)=={1:45223,8:5371}[k]
        assert st[1:].tolist()=={1:[273998,0,0,0,0,0,0,0],
            8:[128975,30955,10092,4193,1933,1068,668,444]}[k]
        rows=[(a,tuple(a.count(m) for m in range(9))) for a in raw if a]
        wc=sum(sum(wt[m] for m in a) for a,_ in rows)
        panels=sum(st)
        for P in (9,10):
            calc={}
            for tag,c,mode in solve:
                ret=[static128(a,P) if mode=="static" else allocate(h,P,c,mode) for a,h in rows]
                calc[tag]=summarize(P,len(raw),ret)
            ans[k,P]=calc
            c=32 if k==1 else 64
            eps=calc[f"hybrid{c}"][0]/100
            cap[k,P]=46.4443*(wc/(wt[1]*int(panels)))*(1+eps)/P
            hist[k,P]=(calc["hybrid64"][0]-calc["hybrid32"][0])*.01*wc/(24*int(panels)*wt[1])
    lim={k:.9*(1+ans[k,10]["hybrid"+str(32 if k==1 else 64)][0]/100)/(1+ans[k,9]["hybrid"+str(32 if k==1 else 64)][0]/100) for k in (1,8)}
    return dict(checks=test_bulk(),counts=cnt,policy={str(k):v for k,v in ans.items()},
                band={str(k):v for k,v in cap.items()},q={str(k):v for k,v in hist.items()},retention=lim,
                m_scale=(t8-t1)/(7*t1))

from fractions import Fraction as Fr
from collections import Counter
from itertools import product, combinations_with_replacement
import json

def norm_gamma_check():
    x=[1.,2.,3.]
    gamma=[.5,1.,2.]
    def norm(q):
        f=(sum(t*t for t in q)/len(q)+1e-6)**-.5
        return [u*f for u in q]
    pre=norm(x)
    post=norm([u*g for u,g in zip(norm(x),gamma)])
    assert abs(pre[0]/pre[2]-post[0]/post[2])>.1
    return [pre[0]/pre[2],post[0]/post[2]]

def toy_exchange():
    # Under a fixed target probability law, proposal trees never select the emitted draw.
    alphabet=(0,1,2)
    weights={():[74,18,8],(0,):[76,14,10],(0,0):[20,56,24],(1,):[70,10,20]}
    def p(h,c):
        return Fr(weights.get(h,[31,37,32])[c],100)
    def path_prob(h):
        z=Fr(1)
        for i,t in enumerate(h):
            z*=p(h[:i],t)
        return z
    trees={
        "chain":{(),(0,),(0,0),(0,0,0)},
        "exchange":{(),(0,),(0,0),(1,)},
        "extra":{(),(0,),(0,0),(0,0,0),(1,)},
        "short":{(),(0,),(1,)},
    }
    masks={():{0,1},(0,):{1,2},(0,0):{2,3},(0,0,0):{4,5,6},(1,):{1,2,5}}
    def emitted(path,trees):
        n=0
        while n<len(path) and path[:n] in trees:
            n+=1
        return path[:n]
    full={h:path_prob(h) for h in product(alphabet,repeat=4)}
    assert sum(full.values())==1
    counts={}
    for name,tree in trees.items():
        assert all(h[:-1] in tree for h in tree if h)
        a=Counter()
        for h,prob in full.items():
            t=emitted(h,tree)
            a[t]+=prob
            assert 1<=len(t)<=4 and t[:-1] in tree
        assert sum(a.values())==1
        assert all(path_prob(t)==prob for t,prob in a.items())
        mean=sum(path_prob(h) for h in tree)
        assert mean==sum(len(t)*v for t,v in a.items())
        counts[name]=[float(mean),len(a),len(set.union(*(masks[h] for h in tree)))]
    gain=path_prob((1,))-path_prob((0,0,0))
    assert gain==Fr(6752,100000)
    assert counts["chain"][2]==7 and counts["exchange"][2]==5

    # Falsify "same V or same A8 implies equal mean commits".
    n=0
    for g in combinations_with_replacement(range(5),7):
        s=[Fr(1),*(Fr(i,4) for i in g[::-1])]
        A=sum(s)
        for v in range(1,9):
            lo=1+Fr(v-1,7)*(A-1); hi=min(Fr(v),A)
            assert lo<=sum(s[:v])<=hi
        n+=1
    assert n==330
    return dict(norm=norm_gamma_check(),branches=counts,gain=float(gain),survival_vectors=n)

from fractions import Fraction as Fra

def route_stress():
    data=[indicators(a) for _,a in te]
    reps=[]
    for v in (3,4):
        n=truel=other=0
        for j,x in enumerate(data):
            y=data[(j+1)%len(data)]
            q=len(x)-v
            u=x[:q].copy()
            for k in range(1,v):
                u|=x[k:k+q]
            absent=(~u)&(~m1)
            truel+=int(np.count_nonzero(absent & x[v:]))
            other+=int(np.count_nonzero(absent & y[(np.arange(q)+v)%len(y)]))
            n+=q
        assert n==int(N[v])
        reps.append([v,n,truel,other,truel/n,other/n,truel/n*B/46.4443e6,other/n*B/46.4443e6])
    return reps

def lc_chain_check():
    C=lambda a,p: 1+a*sum(p**i for i in range(6))
    A=C(Fra(".60"),Fra(".80"))
    B_=C(Fra(".40"),Fra(".99"))
    assert A<B_ and B_/92>A/90>B_/94
    return [float(A),float(B_),float(90*(B_/A-1)),float(1000*A/90),float(1000*B_/92),float(1000*B_/94)]

def final_output():
    check_ccx=schedules()
    check_algo=toy_exchange()
    check_lc=lc_chain_check()
    check_stress=route_stress()
    for i,v in enumerate((1,8)):
        field="decode_k1" if v==1 else "verify_k8"
        q=R[field]
        u=q["cold_bytes"]/B
        h=curves["flat138"][v-1]["pp"]
        cpu_us=q["cold_bytes"]/(rawbw*1000)+rr[i]*h*u
        assert abs(cpu_us-q["cpu_us"])<1e-6
    assert check_ccx["checks"]==512
    assert check_algo["survival_vectors"]==330
    assert arena()["proj_payload"]>arena()["sysfs"][0]
    return dict(trace=SHA,base_hashes=[sha,sha8],map=stats,curves=curves,cost=cost,
                ratio=ratio,cal=dict(residual=s,alpha=rr,logical_eff=old_beta,sync=[p1,p8],draft=d,bw=rawbw),
                tab=tab,bounds=bounds,targets={k:{g:minimum(v,g) for g in (40,50,60)} for k,v in cost.items()},
                l8_hist=d8[1:].tolist(),mem=arena(),extra=extra,
                ccx=check_ccx,algo=check_algo,lc=check_lc,stress=check_stress)
print(json.dumps(final_output(),separators=(",",":")))
```

</details>
