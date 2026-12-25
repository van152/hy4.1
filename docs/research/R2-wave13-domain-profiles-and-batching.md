# R2 Wave 13｜分域热集、C=2/4 连续合批与逐卡内存门

**建议：先给常驻的 coding 服务重选一张热表，再试真正跨请求的 C=2、无草稿合批。不做逐请求大换表，也不把聚合 tok/s 当单人响应速度。** 本轮只读取仓库内真实路由、历史台账和源码，CPU 重放；**零 GPU、零 SSH、无模型加载、无新硬件跑分**。命中、冷 panel 并集和存储字节可以精确复算；实际推理 tok/s 不能由 L5 路由和 L2 核样本唯一确定，下文给可复算的屋顶线和条件吞吐。

| 前线问题 | 本轮直接结论 |
|---|---|
| 热表怎么选 | 5,207 槽时，code 的命中由 **46.99%→57.71% / 70.06%**（80/20 / 全专用）；math、zh 的全专用各省 **.317 / .303 GB/token**。优先按服务组静态加载，不默认每请求热切 |
| C=2/4 是否提高吞吐 | 纯 code 全专用、9c 条件模型、无草稿，聚合 **19.99 → 26.90 → 32.76**，活跃用户 **19.99 → 13.72 → 8.55 tok/s**；C4 冷读真实回放仅省 **3.46%**，不等于四倍复用 |
| 是否与 DFly 叠加 | C4 只能给每用户一条候选；同模型 AL8=3.8 反低于无草稿，AL8=6 才到 **34.67 tok/s**，不是测量。4 Ki FP32 + DFly 的 C2 即使共享工作区在 57 GiB 参考下也缺槽 |

**范围。** [Wave 12](R2-wave12-overlap-and-pruning.md) / [总决策表](R2-master-synthesis.md) 已在 `main@adf140f`。沿用原 W4（INT4-g128 + 原 BF16 scales）、原 top-16/归约和 A0（9070 XT 主干、VII 专家、3900X DDR4、NVMe Engram、无 P2P）。[L17](../../control/ledger/L17-vram-cascade-and-b25.json) 的 B25/4 B 热 proxy 仅可选离线对照；切分话题不进本轮主时钟。按 [CHARTER](../../CHARTER.md)、[SCOREBOARD](../../SCOREBOARD.md)、[GRAVEYARD](../../GRAVEYARD.md) 的版次分开结论。Q8_0 只压 DSA latent，是独立精度轨；变更专家 owner 可能改变 FP32 合并，即使权重原字节未变也须对拍。同配置串行是保真基线，不拿更改精度/路由当合批吞吐。

## 1. 分域热集：固定容量，只有专家 ID 变

### 1.1 数据和公平比较

主输入 [L5 台账](../../control/ledger/L5-expert-trace-and-hotset.json#L10) / [routes.npz](../../tracks/hotset/routes.npz)。`routes <u2 (3236,41,16)`，共 **2,122,816 条 expert route**（不是 2.12M token），60 个请求，40 train / 20 test，前者 **2,133 行**，后者 **1,103 行**。每域 8 train + 4 test，真实模型 teacher-forced 连续位置，标签为 **chat、code、en、math、zh**；`zh` 是这份中文样本，不能代表任意中文 QA 或质量得分。文件不含分支提案、实际 accept、权重、logits 或每用户线上到达数据。只用 train 排序；测试用于计量，不反选 ID/阈值。L5 首抓失配后全量重抓，这里用指定 SHA 的第二份，不是跨次捕获的 bit-determinism 证明。

- 计量 K1：每用户每 token 有 `41×16=656` 条路由。expert ID 按 **(层, ID)** 去重，同名不同层不能共用。一个冷 W4 panel **e=3,649,536 B**，总专家 **20,992 份、76,611,059,712 B**。`hit=hot incidences/(656·行数)`，`W4 冷字节/token=e·(656−每 token hot incidences)`；GB/GB/s 十进制，GiB/MiB 二进制。这里的字节是未压缩 W4 逻辑载荷，不是硬件 DDR 计数或算术节省。
- 主表重放历史容量 **1,066/4,141 槽（5,207）**。`G` 用全训练 K1 计数，为等大小专家选择全局最大的 K1 边际；[analyze.py](../../tracks/hotset/analyze.py#L98) 按层切分两卡、稳定 ID/排名平分。训练目标在容量下精确最优，不是实机最短墙钟；全域重复出现在热层的专家不应按 41 层均配。历史固定 26/101×41 的 `flat` 是独立对照。训练五域等权后同容量的 K1 留出 **58.321%**，不是无代价提高每个域。
- `F_d` 是同容量的 **全域 d 专用**，按域 d 的训练计数取全局前 `S`；不是每个 d 各占一套能同时驻留的 5,207 槽。80/20 的 `T_d`固定 `floor(.8S)=4,165` 个 `G` 核心（G0/VII **853/3312**），由两卡各自已有专家按 global train 从热到冷选出，余 **1,042** 从对应训练域的**非 core**精确取边际前列。保留与 `G` 相同的已驻留专家 owner，只有新增 ID 填释放槽；不在训练中为省换表事后改测试集。
- 部署参照另用 [W10 S+ 线性 FP32](R2-wave10-lc-beam-and-50tps.md#L138) **1,011/4,016 槽（5,027）** 重选、等算法、core **809/3212**。这是旧保护档的同容量计数刻度，不是当前 A0 启动或任何 C 的实机 fit。后文 C 回放统一用这张预算下的表，避免 80/20 与 full/G 偷用不同容量。

### 1.2 K1 命中与冷字节（5,207 槽；同一批留出）

| 域 | 训练 / 留出行 | Global hit | 80/20 hit（提升 pp） | Full-domain hit（提升 pp） | W4 冷 GB/token：G / 80/20 / Full | 同 G 比少读 GB/token：80/20 / Full |
|---|---:|---:|---:|---:|---:|---:|
| code | 478 / 238 | 46.994% | 57.706%（+10.712） | 70.057%（+23.062） | 1.269011 / 1.012562 / .716873 | .256449 / .552138 |
| math | 442 / 243 | 58.449% | 64.923%（+6.475） | 71.692%（+13.243） | .994776 / .839769 / .677732 | .155008 / .317044 |
| zh | 316 / 157 | 63.884% | 70.502%（+6.618） | 76.525%（+12.642） | .864661 / .706220 / .562005 | .158441 / .302656 |
| en | 388 / 206 | 61.330% | 66.181%（+4.851） | 73.926%（+12.595） | .925795 / .809648 / .624248 | .116147 / .301547 |
| chat | 509 / 259 | 63.818% | 68.519%（+4.701） | 74.075%（+10.258） | .866236 / .753693 / .620661 | .112544 / .245576 |
| 合计（按行） | 2,133 / 1,103 | 58.550% | 65.239%（+6.690） | 73.004%（+14.454） | .992363 / .832207 / .646315 | .160156 / .346047 |

以上按 **723,568** 条实际留出路由加权，命中整数是 **423,646 / 472,050 / 528,232**。code 的 Full 少 **43.51%** 冷载、math 少 **31.87%**、zh 少 **35.00%**；对应的 80/20 仅 **20.21% / 15.58% / 18.32%**，未做零和搬运。5,027 槽对照：G/T/F 合计 **57.536% / 64.305% / 72.071%**，code **45.882% / 56.488% / 69.100%**；对 G 少 .253934/.555880 GB/token。math 少 .157726/.320138、zh 少 .157976/.301005 GB/token，结论不依赖 5,207 档位多出的 180 槽。

**请求级而非相邻 token 显著性。** 对同域 4 条测试请求，F 与 80/20 相对 G 都逐请求增加命中（共 20/20；每域 4 条仍很小）。按请求有放回全枚举 `4⁴` 个簇样本，95% 分位范围，仅作敏感性：Full/80-20 的 code **19.88…26.58 / 9.42…12.04 pp**，math **8.30…17.10 / 3.12…8.75 pp**，zh **11.37…13.90 / 5.63…7.14 pp**。在 8 条 train 中逐一删一条再拟合，固定 global/core，测试 code Full 仍在 **67.69…70.60%**、80/20 **56.25…58.44%**；并非已经覆盖未知仓库、混合 prompt 或 DFly 错误分支。

### 1.3 同一张表服务混合请求的代价

下面行是实际使用的 80/20 热表，列是用户真实域的 K1 命中率（%）；没有一行能同时达到对角线。全套 5 个 Full 的共同驻留只有 **366** 个专家；80/20 五个 profile 的非核心热尾并集 **4,611** 个，不是 1,042 个槽里能并存。

| 5,207 槽 | code | math | zh | en | chat |
|---|---:|---:|---:|---:|---:|
| Global | 46.994 | 58.449 | 63.884 | 61.330 | 63.818 |
| 80/20 code | 57.706 | 53.568 | 56.985 | 54.689 | 56.980 |
| 80/20 math | 44.068 | 64.923 | 58.299 | 56.897 | 58.538 |
| 80/20 zh | 41.887 | 53.744 | 70.502 | 59.550 | 60.747 |
| 80/20 en | 41.814 | 55.257 | 61.192 | 66.181 | 61.578 |
| 80/20 chat | 42.558 | 54.459 | 61.238 | 58.537 | 68.519 |

Full-code 错用在真实 zh / en 只中 **26.215% / 26.577%** 左右；批里不应为一条 code prompt 把其它域热集换掉。对真实域 d，正确选中的命中为 `H_d`，选错场景加权为 `H_wrong`，达到同域 G 的必要命中识别率 `q > (H_G−H_wrong)/(H_d−H_wrong)`（尚未付换表，分母 >0）。若四个错表等概率，code 80/20 与 Full 分别要 **29.2% / 46.7%**；math **39.3% / 61.5%**，zh **40.2% / 61.8%**。这是命中门而不是分类器实测；未知域保留 Global，已知用户簇可用 session/deployment 标签驻留一张表。若常驻服务客户就都是 coding，直接在冷启动选 Full-code 或先 T-code，**每请求零换表**；权重一份、代码/聊天混合高峰另比较 global 或冻结多域训练配比。难域投机仍按原 guard，用不付草稿、不查 Suffix 的同配置串行对照。

### 1.4 200 ms 是传输预算假说，不是换表合同

使用 [L1](../../control/ledger/L1-memory-tier-loader.json#L45) 64 MiB pinned fixture，一向 H2D **6.5056/14.1751 GB/s**，D2H **6.5624/14.2759**（G0/VII）。对旧 → 新 owner 逐卡统计 `D_j=#(in_new_j and not_in_old_j)`，逐卡容量固定故 `out_j=in_j`。若原始权重可直接从 RAM 上传且两卡理想并行，`T_H=max_j(eD_j/β_H,j)`；无 RAM 镜像、先退再进的两阶段参考另加 `T_D=max_j(eD_j/β_D,j)`。全双工流水即使可能，也须量两向与共享 DDR、root complex、注册页/拷贝粒度，不从单向 fixture 推导一定成功。以下都是**十进制 payload 线速折算**，无排队、drain、SSD、打包或其它租户。

| Global → 新表（5,207） | 新入 G0 / VII | H2D GB | 等效理想 H2D ms | 理想先 D2H 再 H2D ms |
|---|---:|---:|---:|---:|
| 80/20 code | 169 / 670 | 3.061961 | 172.499 | 343.780 |
| 80/20 math | 124 / 652 | 2.832040 | 167.865 | 334.544 |
| 80/20 zh | 113 / 633 | 2.722554 | 162.973 | 324.795 |
| 80/20 en | 105 / 616 | 2.631315 | 158.596 | 316.072 |
| 80/20 chat | 85 / 630 | 2.609418 | 162.200 | 323.256 |
| Full code | 523 / 2,492 | 11.003351 | 641.593 | 1,278.656 |

尾到尾并不一定比 G→尾便宜：例如 **T-zh→T-code** 已是 **201/827** 槽，单向 **212.920 ms**，双阶段 **424.337 ms**；在 5,027 槽档仍约 **206.741/412.023 ms**。G→T-code 则在 5,027 档需 **159/652**，单向 **167.865 ms**，两阶段 **334.544 ms**。经典 `≤200 ms` 只可能在驻留比高、双流/DDR 资源确实可用、pinned 懒退又能保证旧专家可读的具体病例中通过，未证一般 session start 可以。正常 decode 墙钟只在实际换表后测收益，但服务总吞吐/首响应必须**加回**切表和预填充墙钟：若同域实测每提交 token 少 `Δt` ms，至少要 `T_swap/Δt` 个后续提交才摊平；不能用纯 DDR 时间差代实际 `Δt`。

**为什么“启动时整个尾巴都有 RAM 影子”不可作为默认。** 当前 [loader](../../engine/core/tier_loader.cpp#L328) 用单一 owner、每条 packed 专家 slice 只装一份。无固定镜像时，离开 GPU 的独占 panel 必须已经有合法冷来源（保留/写回 host 或从 NVMe 重读），否则之后的 CPU miss 无法使用原 W4。给所有可换尾一份永久 host backing，相对正常分层至少多 **1,042×3,649,536 B = 3,802,816,512 B**；等价于 host 必须存 `20,992−4,165=16,827` 份，约 **57.19 GiB 裸权重**，尚未扣 2+ GiB reserve、reader 或 req/KV 元数据，直接越过 57 GiB 参照。部分 backing 也按实际 **仍驻 VRAM 的副本数**扣主存，不能把跨域重复 ID 当不同专家不可见地多算显存、少算内存。在 W10 的 2.5 GiB+readers 主存规划下，5,207 槽只余约可追加 **235** 个相同 panel 的空间（5,027 则 **55**），不是 1,042 的镜像许可。

开发第一阶段只做**加载时静态** profile；真要试热切，空闲窗口按卡小批回迁、有限 pinned scratch 与可重用 RAM 空槽；不能先释放唯一副本。用上版 [事件退休合同](R2-wave12-overlap-and-pruning.md) 等旧引用和 DMA 完成，再原子翻转 owner epoch，禁止跨请求逐轮抖动。每张卡长期库容量不叠加；做全域共服时保持一套 map，否则要对同一个 resident ledger 计全并集。变更 owner 的对照要比原配置数值与现配置串行，不能只说 INT4 字节一样就承诺 bit parity。

## 2. 连续小批：跨请求去重与条件时钟

### 2.1 计数合同：C、K 与提交数不是同一个量

对第 `t` 个 decode tick，有 `C_t≤C` 个独立请求；请求 r 送验 `V_r≥1` 行（含 pending anchor），合批 `K=Σ_r V_r≤8`。无草稿时 `V_r=1`，因此只要这些请求完成、未取消，一轮 **`C_t` 个真提交，零拒绝行**。有草稿时每个请求只提交 `1+真连续命中数`，被送验后丢弃的、随后从真实历史重算的行均付费。不能把 `C×V` 当作生成 token；也不能把两个请求的 histories 接成一条链。现行 [`Target::append`](../../engine/target/target.hpp#L46) 和 [`Run`](../../engine/target/runtime.hpp#L53) 是一条序列的 `pos/k`，[worker](../../engine/server/worker.hpp#L9) 一请求一 tip，串行 ACK；**没有跨请求合批**。把多个调用排队仍读多遍同一 expert panel，多个全模型 worker 也不能共用这份已计价权重。

```text
U_{l,j}(tick) = | union over all attempted rows of their layer-l experts on tier j |
M_{l,j}(tick) = sum over these rows of number of layer-l experts on tier j
DDR_W4 logical / tick = e * sum_l U_{l,CPU}
cold reuse fraction = 1 − sum U_{l,CPU}(joint) / sum U_{l,CPU}(same work, separate requests)
aggregate tok/s = 1000 Σ_t committed(t) / Σ_t T_tick_ms
active-user tok/s = 1000 Σ_t committed(t) / Σ_t (C_t T_tick_ms)
```

`M` 数 rows×expert 工作；只摊 `U` 的权重量，不取消 `M`、attention/KV、router、通信和每请求调度。无草稿时分开的冷并集就是冷 incidences；有草稿时每个请求内部也能先做并集，必须用“同一组实际送验行、逐请求内合并”做分母。另记录单请求完成 decode 的 `token / active_wall` 与 full tick p95；只有始终满 C 时 `aggregate/C` 才等于上述 active-user 值。真实客户端口径还须加排队、prefill、组批窗口、ACK、取消；本节无这些线上数据。

**离线口径。** 从测试 split 摘出 4 条 code 请求（238 行），以及全 20 条混合消息（1,103 行）；同一算例内每个活跃槽总是不同请求。在各自路由序列上推进真实提交，完成即由已预填充的队尾补槽，末尾允许不满；没有环绕、跨请求拼接、选最有利的 offset 或循环同一提示。code 的 C2 使用显式换序（涵盖 3 个配对分区及一种额外回填顺序），混合用 4 个预先固定的 request shuffle；C1 和纯 code C4 的无草稿价格不受排列影响，各跑一份。表只说这批调度的精确读取量，不能把 seeds、窗口或请求间的重叠当独立生产样本。每层按三份 owner mask、64-bit bitset OR 做并集、popcount；计价以一张 shared G / T-code / F-code（5,027 槽）为单位。不同模型/精度/owner epoch 不合在一个 tick。

另算**独立相位对照**：均匀选 `C` 个不同留出请求，在每条内均匀独立取一个 token。给 expert 的第 r 条请求内缺席率 `q_r`，期望联合命中存在是 `1−e_C(q_1,…,q_n)/binom(n,C)`，用 elementary symmetric 递推逐专家精确求期望；列出它与同步起步/回填的差异。作为另一个轴，同请求 K2/K4 的滑窗直接计冷并集。**跨请求支持同一复用机制，不保证有同请求相邻词的复用强度。** 资源最少情况下，若要再拟合合批热表，应用训练上的跨请求 inclusion 计数目标（选前 S 等成本 `Pr(expert in union)`），而不是拿 K1 hit 拟合后宣称它已经对 C4 最优。

### 2.2 L2 物理尺和正常墙钟的外推

[历史 L2](../../control/ledger/L2-core-kernels.json#L24) 的 **W4A32**（非 A8/QDQ）真实 panel 合成负载，HIP 设备 event 与 CPU/dual wall 分开。含本地 GU、SwiGLU、down、加权局部合并，不含真 router、job 创建、全模型、Engram、服务。P50 单层原数：

| L2 `(K,U)` | CPU 12c µs | G0 µs | VII µs |
|---:|---:|---:|---:|
| 1,16 | 1323.137 | 114.840 | 147.180 |
| 8,16 | 2788.787 | 329.510 | 1257.558 |
| 8,72 | 6750.972 | 573.275 | 1200.719 |
| 8,115 | 9765.130 | 749.755 | 1139.379 |
| 8,128 | 10699.996 | 768.030 | 1125.119 |

`K=1` 的 `M=16`、`K=8` 的 `M=128`；量纲为微秒/层，GPU 非单调数据原样保留，不硬拟合“U 越少就越快”。给三种 tier 各求 `f_8(r)` = L2 `t_8/128` 对 `r=U/M` 的分段线性插值，再用 `f_K(r)=f_8(r)+(8−K)/7·(t_1/16−f_8(1))` 估中间宽度，tier 工作近似 `t= M·f_K`，无 job 为 0。这样严格命中单层两个宽度的选定锚点，不把 12 核/整 tile 实测当 9 核的真 `m` 内核曲线；不同 `m` 桶、空 owner、GPU occupied waves 改变实际时钟。

1. **只读屋顶线**：`T_DDR=Σ_l eU_l/46.4443 GB/s`。假设每次逻辑冷 panel 真从 DDR 读一次，只有历史 L1 12c 顺读带宽，无其它算术/拖尾/SSD/草稿；是该流量假设的乐观屋顶，不是永久硬上限。
2. **L2 路由服务模型**：把 CPU 拆成读和剩余，9c 用 `c_9=eU/38 + (12/9)·max(0,c_12−eU/46.4443)`，式中统一带宽时单位；10c / 40 GB/s 做敏感性。38/40 是条件输入，不是核数正比、不是混载实测。按层 `R_l=max(c_l,h_0+W_0,h_1+W_1)`，假设现有 A0 前后段之间的 CPU/GPU 工作可按 W12 的真依赖重叠。`W_0` 是触达时本地 H2D 的 `64K+40U0` B；`W_1` 是 VII 去 `(6144+64)K+40U1` B 与回 `6144K` B 的方向线速，取 L1 比率；设备没有 jobs 时不发。因为 router/CPU/GPU join 回包仍在后面的残差内，这里不另加整段同步。此为路由服务估价；设备相同松弛归约允许减少 panel 读，不允许改变加法顺序。
3. **条件 normal decode**：`T=Σ_l R_l+S_K+d·N_draft+σ·(C_t−1)`，时钟换算为 ms。残差参考 [L7 normal flat138](../../control/ledger/L7-spec-e2e-and-sync-kill.json#L739) 的 `59.791507/197.177728 ms`（K1/K8），同趟 CPU `30.379012/144.426865 ms`；从 `wall−CPU` 再减去同 flat138 训练图在 L5 replay 中由上项已预测的 mean `Σ(R_l−c_l)`，只抵一次，K1/K8 之间线性。这是跨样本残差价格，**不是把 L5 重放当 L7 跑分**，也不会复用 L7 fenced sync 桶或再减 W12 拟议收益。`σ=0` 表示没有估额外独立历史/服务价，不是说它物理上为零；另报 `σ=4/8 ms`/额外活跃用户的敏感性，不能对长文使用同一时钟。未知的 DSA 扫历史、分段查询、内存混载和 AIO 尾部可使真实结果更差。

**DFly 价与反事实。** 用 [L6 h2048](../../control/ledger/L6-dfly-sub3ms.json) G0 eager **4.72571 ms/调用**（h64 是 **3.93070 ms**），一轮按每个实际送出 `V_r>1` 的请求付一次，尾部只剩 1 则免；假定单 G0 draft workspace 顺序复用，无 inter-request DFly 加速。草稿接受用 **明确的人造几何条件率**：`p=.769038 / .915783` 对应 `AL8=3.8 / 6.0`（`Σ_{i=0..7}p^i`），固定可重复的每请求/起点/槽随机样本；与 teacher-forced 路由独立，拒绝后依实际提交推进。同一已付窗口里未接受尾行用 teacher-forced 后续行作冷价替身，**不是错词真实路由、也不是误差的上下界**。只看 `V≤floor(8/C)` 的等宽策略，每个 C 最多 8/4/2；`V=1` off，不把已付 V1 误当免费。以下均为同样热表/精度内的隔离比较，永久关 DFly 重投热槽另算内存账。

### 2.3 无 DFly：复用没有 2×/4×，总吞吐与单人速率反向

**只数 trace**，下表同容量 5,027 槽、无接受假设。C2/C4 的 `reuse` 用**同批同样的行、不合并时**的独立冷字节作分母，包含末尾未满的 tick。独立相位列均匀抽不同请求，同请求 K4 列是相邻四行滑窗，二者均以每尝试行计，不是同一调度时钟。

| 负载 / 共享表 | G0/VII 槽 | C1 / C2 / C4 冷 GB/token | C2 / C4 实配 reuse | C4 独立相位 GB/行 | 同请求 K4 滑窗 GB/行 |
|---|---:|---:|---:|---:|---:|
| code / Global | 1,011/4,016 | 1.295647 / 1.263238 / 1.202859 | 2.50% / 7.16% | 1.214032 | .980926 |
| code / 80-20 | 1,011/4,016 | 1.041713 / 1.023043 / .987015 | 1.79% / 5.25% | .996112 | — |
| code / Full-code | 1,011/4,016 | .739767 / .731306 / .714190 | 1.14% / 3.46% | .718414 | .624523 |
| mixed / Global | 1,011/4,016 | 1.016636 / 1.005625 / .984320 | 1.08% / 3.18% | .977922 | .785726 |

纯 coding、F-code 的 C4 真跨请求复用只 **3.46%**；Global 约 **7.16%**（较多冷交集可摊）。全局 C4 的平均 ready users 只有 **3.662**（混合 **3.686**），C2 coding **1.943**，所有实际服务 token 都入账。与同请求相邻 K4 相比，纯 coding F-code 跨请求每行仍多读；通常“两个不同仓库任务”不像“一条链上相邻词”。同列不同表命中、不同 `U/M`，不把较低复用率误解释为全专用表更差：它已经先消除了很多冷读。

以下是**条件计价**：9c / 38 GB/s、`σ=0`；L2 routed 包含冷/热 shard 的层内 max 和上述 owner wire，不含 S；只有 normal 列加入 S。模型对 flat138 的 `R−CPU` 参考均值 **.017867/.000385 ms**（K1/K8），因此 `S_1/S_8=29.394629/52.750478 ms`。这两个几乎不露出的 shard 边在旧组合上不是普遍硬件约束，也不能再抵一次 W12。tick p95 用满批 tick 样本，不是含排队的交互间隔或真实硬件延迟。

| 工作负载 / 表 | C | DDR-only 屋顶 tok/s | L2 routed tok/s | normal 聚合 tok/s | 活跃用户 tok/s | 满批 tick p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| code / Global | 1 | 35.85 | 27.74 | 15.28 | 15.28 | 72.68 |
| code / Global | 2 | 36.77 | 28.30 | 19.20 | 9.78 | 113.63 |
| code / Global | 4 | 38.61 | 29.40 | 22.49 | 5.85 | 187.28 |
| code / 80-20 | 1 | 44.58 | 34.50 | 17.13 | 17.13 | 66.05 |
| code / 80-20 | 2 | 45.40 | 34.99 | 22.06 | 11.24 | 101.54 |
| code / 80-20 | 4 | 47.06 | 35.95 | 26.13 | 6.79 | 162.92 |
| code / Full-code | 1 | 62.78 | 48.44 | 19.99 | 19.99 | 56.94 |
| code / Full-code | 2 | 63.51 | 48.97 | 26.90 | 13.72 | 83.65 |
| code / Full-code | 4 | 65.03 | 49.82 | 32.76 | 8.55 | 130.79 |
| mixed / Global | 1 | 45.68 | 35.35 | 17.33 | 17.33 | 70.10 |
| mixed / Global | 2 | 46.18 | 35.63 | 22.30 | 11.40 | 103.05 |
| mixed / Global | 4 | 47.18 | 36.17 | 26.28 | 6.89 | 167.99 |

纯 code、F-code 从 C1→2→4 的聚合是 **1× / 1.346× / 1.639×**，而一个活跃用户只剩 **19.99→13.72→8.55 tok/s**；Global 是 **1× / 1.257× / 1.472×**。**主要是固定/残差工作摊薄，而不是冷读近乎只付一次**：F-code 的 C1/C4 **L2 routed ms/提交**为 **20.643/20.074**，加 S 后 **50.037/30.527**；冷省出来的 3.46% 本身解释不了 1.639×。因此先测真正的 K2 跨上下文 fixed/head/attention amortization，而非用一个线程池把请求数乘到性能上。对混合请求强上 F-code，C1/2/4 只有 **14.25 / 17.60 / 20.35**（同模型），甚至让混合 C4 低于 Global C2 的 **22.30**。

| no DFly / C4 | 9c σ=0 | 9c +4 ms/额外用户 | 9c +8 ms/额外用户 | 10c/40 GB/s、σ=0 |
|---|---:|---:|---:|---:|
| code / Global | 22.49 | 21.11 | 19.89 | 23.45 |
| code / 80-20 | 26.13 | 24.28 | 22.68 | 27.18 |
| code / Full-code | 32.76 | 29.91 | 27.52 | 33.94 |
| mixed / Global | 26.28 | 24.41 | 22.79 | 27.33 |

**不摊残差负对照。** 保持 C4 合批专家服务价不变，若每条独立历史都要完整付一次旧 `S_1`（即按 `ΣR + ΣC_t·S_1` 计，非另加罚项），Global-code / Full-code / mixed-Global 的聚合仅 **15.77 / 20.21 / 17.53 tok/s**。这一对照与 C1 的 15.28/19.99/17.33 很接近；因此 `C4=32.76` 的关键假设是**实有固定开销共用**，不能只证明 CPU 读的 panel 少了就放行。

历史 L1 理想读项下，纯 coding 的 Full-code C4 的 **65.03 tok/s** 是只读屋顶，不是“已经过 60”；L2 routed 即只 **49.82**，加上历史形状残差是 **32.76**。反过来，更换批处理内核、内存通路、缓存状态或长度会改变这些参数，不能把估价当平台永远上限。样本为 CPU 重放，**没有实机观察的 C=2/4 的 aggregate/per-user tok/s**。

### 2.4 加 DFly：尤其要看 C4 只有一槽提案

下表是 **纯 coding**、同 owner 同容量、两种合成接受律，在每个 C 的 `V≥2` 可行宽度里取条件最快（不是部署策略训练或盲测）。各列格式为 `V；聚合 / 活跃用户 tok/s`；若输给 `off`，应关草稿而不是宣布投机已获益。保持原精度轨；这些仍是条件模型，不是将 L6/L7 或 L17 跑分机械相乘。四条 code 序列用于这两组配对，该玩具选择不推广到 mixed，混合的实际 DFly 需要按域采修后联合标注。

| 共享表 | C | off：聚合 / 用户 | AL8=3.8：V；聚合 / 用户 | AL8=6.0：V；聚合 / 用户 |
|---|---:|---:|---:|---:|
| code / Global | 1 | 15.28 / 15.28 | 3；18.44 / 18.44 | 8；22.41 / 22.41 |
| code / Global | 2 | 19.20 / 9.78 | 3；20.98 / 10.87 | 4；24.87 / 12.71 |
| code / Global | 4 | 22.49 / 5.85 | 2；23.35 / 6.06 | 2；24.81 / 6.40 |
| code / Full-code | 1 | 19.99 / 19.99 | 3；25.16 / 25.16 | 8；30.85 / 30.85 |
| code / Full-code | 2 | 26.90 / 13.72 | 3；29.21 / 15.15 | 4；34.53 / 17.66 |
| code / Full-code | 4 | 32.76 / 8.55 | 2；32.60 / 8.48 | 2；34.67 / 8.95 |

- 在 `AL8=3.8` 假设下，F-code 的 C1/C2 会选 V3、**25.16/29.21** 聚合；C4 被 `K≤8` 限到 V2、**32.60 < 32.76**（无 DFly）。F-code C4 这个格理论上要付平均 **3.52 次 DFly/tick**，样本实际 **1.100 个送验行/提交**，满 tick p95 **237.77 vs 130.79 ms**（off）。更高 `AL8=6` 给 **34.67** 聚合和 **8.95** 活跃用户 tok/s，full tick p95 **239.57 ms**，同样不是无拒绝服务。相比高接受的 C2 **34.53 / 17.66** 与 p95 **224.02 ms**，C4 多占两份状态却只涨 **0.14 tok/s** 的聚合参考值。
- 用无草稿的同一批 anchors 估计“每用户再加一槽”的开关门：若固定 `V=2`，设 `λ_off` 为无草稿 aggregate tok/ms，`ΔT` 为全对照 tick 额外墙钟，`N_offer` 为尚有第 2 行的实际请求数，需 **`p_1 > λ_off·ΣΔT/N_offer`**。code/G 的 C1/2/4 为 **.559/.677/.745**；code/F 更关键的是 **.519/.690/.819**，C4 的 .819 不是“必须全收”，但已高于此处 .769 的敏感性。真策略改变下轮 anchors、冷 union 和 tick 数；只用该门做早期 sanity check，不能把它乘成部署 AL。当所有请求已在 V1，按不同 `p_i` 与预计共享 cold price 联立决策；低于门先不付草稿。
- 独立历史附加价 `σ`、DFly 真实延时和 hot-map 也能转向：例如 F-code C4 在 `σ=4 ms` 时 off/`AL8=3.8`-V2 是 **29.91/30.98**，因为投机减少整 tick 数；`σ=0` 时方向相反。改变 `d` 只可在固定回放上按 `N_paid·Δd` 进行敏感性，不当成用户长 prompt 或并行 drafter 的时间。报告执行关闭默认、等真实观测后再决策的理由正在这里。

**切表回本的方向性例子。** 只比较 C1、同样 5,027 槽、短文假设，T-code 相对 Global 条件时钟每提交少约 **7.06 ms**；`G→T-code` 理想两向分阶段 **334.54 ms** 已需要约 **48** 个后续提交。如果常驻服务标签不稳定或经常变域，这里仍未加前序请求的 drain、预填和队列；如果系统的权重本来从专用 map 冷启动，不新增一次切换。别把这组线速回本例写成真实热切成功率。

## 3. 内存门：共享的是权重和可串行复用的工作区，不是用户历史

### 3.1 A0 当前精确 KV 结构

[Layout](../../engine/target/layout.hpp#L22)、[Context](../../engine/target/context.hpp#L18) 与 [KV format](../../engine/kv.hpp#L15) 使用 12 DSA、30 SWA。每用户容量 `n`、`g=ceil(n/4)`、chunk `k`；`n≤4096` 时 SWA 和近期键均线性分配 n 行；较长时 `s=512+max(8,k)`、近期 raw keys `r=12`，DSA 始终 n 行。默认 4 Ki FP32 / chunk0、长窗 BF16 / chunk128、SWA 640 行。用真实 Layout，而不是 W10 的另一个 520-row compact ABI 把 KV 乘 C：

```text
K(n) = 12 n d + 30 s w + 12*512*(g+r) B    # MLA + 4-row FP32 IndexPool + raw keys
A(n) = 256*(2n+g) B                       # 三套 FP32 angles，若同 geometry 可共享
Layout.cache = K + A
(d,w) = (2304,2304) FP32，(1152,1152) BF16，(672,1152) DSA-only Q8_0
```

| 每用户 cap | K FP32 bytes | K BF16 bytes | K Q8_0 bytes | angles A bytes |
|---|---:|---:|---:|---:|
| 4 Ki | 427,819,008 | 229,638,144 | 206,045,184 | 2,359,296 |
| 32 Ki | 1,000,611,840 | 525,508,608 | 336,764,928 | 18,874,368 |
| 128 Ki | 3,869,515,776 | 2,035,458,048 | 1,280,483,328 | 75,497,472 |

Q8 相对 BF16 每用户省 **22.5/180/720 MiB**，只改 DSA latent，RoPE 与 SWA、封组、raw keys 不压。A0 这部分都在 G0；VII 不能借显存给 G0 的 Context。另有 240 B 非 DSA 占位、至少 `4n B` host history；现行每 [Stage](../../engine/target/target.cpp#L103) 有 `4g B` score 临时区及 4/32/128 Ki 均 **2,752,512 B** selection（按 42 层、8 行、2,048 int32 分配），在工作区内，不把它当已提交用户 KV。真实吞吐还要计每请求自己的 DSA groups 扫描和 KV 读取。

DFly 五个 taps 是现有 KV 的视图，不复制历史。[TargetPrefix](../../engine/runtime/proposal.hpp#L15) 借最后已提交的 post-`model.norm` 行和合法 selected IDs；保存 1 行 FP32 hidden 加 5×2,048 int32 为 **52 KiB/会话**。共享工作区在换用户时会覆写，必须按会话保留并校验 epoch；本表留 **0.5 MiB/会话**，容纳 8 行两种 norm + 5 个 taps 的 IDs。DFly 的 **1,277,709,840 B** 私有权重只加载一次；历史 [L6](../../control/ledger/L6-dfly-sub3ms.json#L107) **22,376,384 B** scratch payload/实例，串行复用只预算一份（S+ 40 MiB，含余量和 beam），并发发起则另计。无 DFly 权重档是**不加载**，不是在同一进程把 verify 设为 1。当前 `serve` 总会加载 DFly。

### 3.2 逐卡 S+ 与 57 GiB 主存同验（参考快照，不是启动配额）

沿用 [Wave 10](R2-wave10-lc-beam-and-50tps.md#L105) 历史 `total−baseline` **17,035,964,416 B G0 / 16,270,712,832 B VII**。各卡扣 768 MiB safety、512 MiB overhead；固定文本 **11,126,001,252 B**（DFly on）或 **9,848,291,412 B**（off）只在 G0。每份 target workspace G0/VII **384/256 MiB**，有 DFly 再留 G0 40 MiB。共享档扣 `A+C(K+240+capture_user)`，各卡只留一份工作区；私有档扣 `C(K+A+240)` 并留 C 份 target/DFly scratch，capture 已在其中。共享预算只允许一份 prefill 工作区，额外并行 prefill、graphs 或 I/O slots 另计。逐卡算 `floor(余量/e)`，任一卡固定项为负则拒，不借另一张卡。

每格为 **G0 热专家槽：共享 / 私有**（C1 同值只写一个）。VII 共享恒 **4,016**；私有 C1/C2/C4 为 **4,016/3,943/3,796**。`×` 表示 G0 连固定项和状态都超账。所有值仍须过 host；这是整数配额上限，不是推荐的固定 map。

| cap / 格式 | DFly C1 | DFly C2 | DFly C4 | 不载 DFly C1 | 不载 DFly C2 | 不载 DFly C4 |
|---|---:|---:|---:|---:|---:|---:|
| 4 Ki FP32 | 1011 | 894/772 | 659/292 | 1373 | 1256/1145 | 1021/688 |
| 4 Ki BF16 | 1066 | 1003/880 | 876/510 | 1427 | 1364/1253 | 1239/906 |
| 4 Ki Q8_0 | 1072 | 1015/893 | 902/535 | 1434 | 1377/1266 | 1264/931 |
| 32 Ki FP32 | 850 | 575/449 | 27/× | 1212 | 937/822 | 389/43 |
| 32 Ki BF16 | 980 | 836/709 | 548/167 | 1342 | 1198/1082 | 910/563 |
| 32 Ki Q8_0 | 1032 | 939/813 | 754/374 | 1393 | 1301/1186 | 1117/770 |
| 128 Ki FP32 | 48 | × | × | 410 | × | × |
| 128 Ki BF16 | 551 | × | × | 912 | 355/224 | × |
| 128 Ki Q8_0 | 758 | 407/264 | × | 1119 | 768/637 | 67/× |

```text
host need = (20,992−S_unique + S_host_mirrored) * e
          + 2.5 GiB + 12*(4 MiB+4096) + 4*C*n [B] (W10 参照)
        ≤ min(57 GiB, live MemAvailable, 有效 cgroup/全进程树余量)
```

无镜像时上表均需 **至少 4,972 个唯一 GPU 槽**；即共享 G0 最少 **956**，私有 C2/C4 分别 **1,029/1,176**。原 W4 容量不因合批自动减少，`U` 省每 tick **访问量**；冷权重放不下就不能继续套 DDR-only roofline。

- **4 Ki FP32 + DFly**：共享 C1/2/4 共 **5,027 / 4,910 / 4,675**；后两档在 57 GiB W10 账都不过。完全不载 DFly，共 **5,389 / 5,272 / 5,037**，共享档能过这张较宽松的表；工作区私有的 C4 即使无 draft 也不过。用 BF16/Q8 可使 4 Ki C2 + DFly 的共享档过表，必须独立验证质量，不是原 FP32 保真捷径。固定 5,027 热集可用于更短的 `n=512` 共享规划来隔离性能差（L5 位置数远小于该 cap），不能把此速率直接投到不通过的 4 Ki/C4 布局。
- **32 Ki**：共享 C2 + DFly 即使 Q8 也只有 **4,955**，差 **17**；无 DFly 的共享 C4 只有 Q8 **5,133** 通过，BF16 **4,926** 不过。**128 Ki**：只有 **C1、Q8、无 DFly** 能在此 S+ / W4 冷权重下满足 4,972 槽，非原精度质量保证。更长的扫索引/KV 不在 `2` 的短窗时钟，不能拿 C1 128 Ki 的容量通过当吞吐通过。
- **现行 A0 guard 要更严看。** [A0 Layout](../../engine/target/layout.hpp#L83) 的 `host_reserve=4 GiB`，另有长窗 chunk staging 与 10 个 reader；L17 已合的 57 GiB loader 硬帽只在 [B25](../../engine/target/layout.hpp#L78)，默认 A0 没有。按当前 charge 外加 57 GiB，要 **5,411 槽（短）/5,459 槽（默认长）**，不是 4,972。按历史空余，整列 prefix 4 Ki FP32+DFly 的 **1,189/4,182=5,371** 槽已要 **61,346,353,152 B** MemAvailable。真实加载必须重验两卡 sysfs/HIP 较严值、主存硬闸、owner map 和各阶段高水位；缺守卫就停。
- 多进程不会共享这份权重：即使不载 DFly，两个进程 G0 固定张量就 **19,696,582,824 B**，大于 **17,095,983,104 B** 物理总额，还没算专家/KV。一个进程里的多个现有 `Target` 可以借同一个 `Model`，但各有路由、队列、Engram 和 Context/bulk scratch，这样也不自动合并 expert union。

## 4. 前线实现次序（本轮不改 runtime）

1. **静态热表 A/B 在先。** 恢复 9 个验证过的物理核、有效 RAM/VRAM 门和原 W4/FP32 native serial/check8，保留 gold、有序 top‑5、finite、原前缀可复用行为。以相同容量的 Global、T-code、Full-code 做静态加载对照；分域报实际 `U/M`、每提交 bytes、token parity 和正常墙钟。混合队列不做逐用户换同槽，热切另案量迁进/迁回、峰值和最短回本量。
2. **C=2、无 DFly、K=2 的最小真实合批。** [现行 HTTP](../../engine/server/service.py#L176) 拒绝第二个活跃请求（429）。新 scheduler 用请求 ID 管有界 ready queue；每请求独立 `Context/history/Suffix/lease`，KV、IndexPool、SWA、Engram 和 EOS/取消彼此隔离。tick 记录 `sid,pos,width,output_row,owner_epoch`；attention/RoPE/DSA segmented，只有不混历史的矩阵投影可跨行合并。按共同 owner map 做整块 `Plan`，一组 9 核池，不让每个用户各开 OpenMP 池。回包按请求还原，只提交该用户的 exact prefix，保持 KV 落后已发序列最后 pending 一枚的合同。新模式不因另一个会话慢 ACK、chunk prefill 或取消全体阻塞；[W12 packet](R2-wave12-overlap-and-pruning.md#L16) 可以单独减尾 D2H，本模型不预支它。
3. **先公平调度，再扩 C=4。** 有界等待填批、队首年龄与 inter-token SLO、decode-priority prefill budget，不等 C 满才启动。验无重叠负例和同专家正例、不同 prompt 长度/回退点、同一批多会话的选择与错位、取消/异常只清本会话、没有 stale device/host slot。被取消的已运行行照付。统计 `C_t`、per-layer `U/M`、cold read、物理峰值、host/I/O 的正常墙钟；C=2 真赢再试 C4。仅客户端并开多个工具/agent 不代表同时有四个 ready decode。
4. **最后加 DFly。** 先测修复后每域 `a_i` 与竞争下 draft wall，用独立 workspace epoch 或顺序复用。宽度联立选，`ΣV≤8` 只有 C2 的 28 或 C4 的 70 个正整数宽度向量，目标可用 `Σ_i μ_i E[Δcommit_i]−λ E[T_batch]`，`μ_i` 加年龄/SLO；`ΔU` 依赖全批，不能每用户都扣一次“共享”省出的 DDR。可部分用户不发草稿，将槽给高收益用户；math/en/未知原未付 draft guard 不动。不要同时更换 owner、精度、draft 与 batcher 而失去因果对照。

## 5. 实测放行清单

- 同一模型、精度、热表、核数先用原生 serial、串行交错、C2、C4 依次随机配对；每道断言逐用户提交序列、异常语义、长窗/四行封组/跨 SWA 环的回退和不断流。保持冷热原 payload，按 [W12](R2-wave12-overlap-and-pruning.md) 的归约及 DMA 生命周期，避免阶段 fenced 的数字加到正常关键路径。
- 报 coding 和混合的 **总提交/外层 decode 墙钟**，另报每用户速率、inter-token gap p95、TTFT、排队与取消。超出任一用户 SLO、出现错误、峰值越线、或配对总吞吐提升没有下界就不推进。每次报告还要给 live C、`ΣV`/commit、分 tier `U/M`、各向 DMA、DDR/SSD contention、双卡 physical peak 与 MemAvailable/cgroup 最小余量。路由/样本分域外推用新盲样本，不拿 token 窗数充样本量。
- 当前只写报告；后续上机需另行授权、可信原生镜像、硬锁与空闲检查。真正的测量进 lane ledger/scoreboard，负例进 graveyard。没有实测的推理速度、KV fit 和切换墙钟不得写成已兑现。

## 6. 本地复算入口

在仓库根目录执行。Python 3.14 / NumPy 2.5 CPU 只读台账和 NPZ，不调用模型/网络。脚本分别输出精确分域计数、按明确参数的确定性批回放和容量整数账；输出 JSON 各自单行。

```powershell
python -B -c "from pathlib import Path; p=Path('docs/research/R2-wave13-domain-profiles-and-batching.md'); f=chr(96)*3; s=p.read_text(encoding='utf-8'); g=dict(__name__='__main__'); [exec(s.split(f+'python\n# '+k+'\n',1)[1].split('\n'+f,1)[0],g) for k in ('wave13_domain','wave13_batch','wave13_capacity')]"
```

```python
# wave13_domain
from pathlib import Path
from runpy import run_path
from hashlib import sha256
from itertools import product
from math import lcm
import json
import numpy as np
h=run_path("tracks/hotset/analyze.py")
NP=Path("tracks/hotset/routes.npz")
load=lambda n:json.loads(Path("control/ledger",n+".json").read_text(encoding="utf-8"))
L5=load("L5-expert-trace-and-hotset")
L1=load("L1-memory-tier-loader")
assert sha256(NP.read_bytes()).hexdigest()==L5["capture"]["NPZ_sha256"]
tr,te,meta=h["read_trace"](NP)
D=sorted({d for d,_ in tr})
L,E,R,B=41,512,16,3649536
F=L*R
assert (len(tr),len(te),sum(map(lambda p:len(p[1]),tr)),sum(map(lambda p:len(p[1]),te)))==(40,20,2133,1103)
assert sum(len(x)*F for _,x in tr+te)==2122816
def cnt(a):
    return sum(h["indicators"](x).sum(axis=0,dtype=np.int64) for _,x in a)
A={d:[(k,x) for k,x in tr if k==d] for d in D}
Z={d:[(k,x) for k,x in te if k==d] for d in D}
assert all(len(A[d])==8 and len(Z[d])==4 for d in D) and len(D)==5
Ftr={d:cnt(A[d]) for d in D}
Fte={d:cnt(Z[d]) for d in D}
Ntr={d:sum(len(x) for _,x in A[d]) for d in D}
Nte={d:sum(len(x) for _,x in Z[d]) for d in D}
G=sum(Ftr.values())
scale=lcm(*Ntr.values())
EQ=sum(Ftr[d]*(scale//Ntr[d]) for d in D)
assert np.max(EQ)<2**63 and EQ.sum()==len(D)*scale*F
def ordered(sc):
    return h["marginal_order"](sc)
def legacy_owners(sc,slots=None,fixed=False):
    ids,cut=h["place"](sc,fixed=fixed,slots=slots)
    o=np.full((L,E),2,np.int8)
    for l,(rank,n) in enumerate(zip(ids,cut)):
        o[l,rank[:n]]=0
        o[l,rank[n:]]=1
    return o
def choose(sc,k,excluded=None):
    rank=ordered(sc)
    if excluded is not None: rank=rank[~excluded.flat[rank]]
    return rank[:k]
def make_owners(sc,ids,g,slots):
    # Retain an expert's global owner whenever resident in both. Assign newly
    # resident IDs to the free G0 seats in this profile's train rank, then VII.
    o=np.full((L,E),2,np.int8)
    o.flat[ids]=g.flat[ids]
    fresh=ids[g.flat[ids]==2]
    need=slots[0]-int((o==0).sum())
    assert 0<=need<=len(fresh)
    rank=ordered(sc)
    f=np.zeros((L,E),bool)
    f.flat[fresh]=True
    order=rank[f.flat[rank]]
    o.flat[order[:need]]=0
    o.flat[order[need:]]=1
    assert tuple(np.bincount(o.ravel(),minlength=3)[:2])==slots
    return o
def occ(o,sc):
    return int(sc[o!=2].sum())
def by_req(o,d):
    ans=[]
    for _,x in Z[d]:
        rows=np.take_along_axis(o[np.newaxis,:,:],x,axis=2)
        ans.append(int((rows!=2).sum()))
    return ans
def compare(o,g,d):
    delta=np.array(by_req(o,d))-np.array(by_req(g,d))
    assert int(delta.sum())==occ(o,Fte[d])-occ(g,Fte[d])
    sizes=np.array([len(x) for _,x in Z[d]])
    ix=np.asarray(list(product(range(len(delta)),repeat=len(delta))))
    boot=100*delta[ix].sum(axis=1)/(F*sizes[ix].sum(axis=1))
    return [delta.tolist(), np.quantile(boot,[.025,.975]).tolist()]
def swap(old,new):
    incoming=np.array([((new==i)&(old!=i)).sum() for i in (0,1)],dtype=np.int64)
    outgoing=np.array([((old==i)&(new!=i)).sum() for i in (0,1)],dtype=np.int64)
    assert np.array_equal(incoming,outgoing)
    d2d=[int(((old==i)&(new==1-i)).sum()) for i in (0,1)]
    h2=float(max(incoming*B/(np.asarray(L1["bandwidth"]["pcie"]["H2D"])*1e6)))
    d2=float(max(outgoing*B/(np.asarray(L1["bandwidth"]["pcie"]["D2H"])*1e6)))
    return [incoming.tolist(),d2d,h2,d2, h2+d2,int(((old==2)&(new!=2)).sum())]

def suite(slots):
    S=sum(slots)
    g=legacy_owners(G,slots)
    eq=legacy_owners(EQ,slots)
    # 80% overall, apportioned to cards by largest remainder.
    floor=[4*x//5 for x in slots]
    for j in sorted(range(2),key=lambda i:(-(4*slots[i]%5),i))[:4*S//5-sum(floor)]:
        floor[j]+=1
    take=ordered(G)
    core=np.zeros((L,E),bool)
    for j in range(2):
        eligible=take[g.flat[take]==j]
        core.flat[eligible[:floor[j]]]=True
    nc=int(core.sum())
    assert nc==4*S//5
    full={d:make_owners(Ftr[d],choose(Ftr[d],S),g,slots) for d in D}
    tails={}
    for d in D:
        ix=np.r_[np.flatnonzero(core.ravel()),choose(Ftr[d],S-nc,excluded=core)]
        tails[d]=make_owners(Ftr[d],ix,g,slots)
        assert np.array_equal(tails[d][core],g[core])
        assert np.all(tails[d][core]!=2)
    maps={"global":g,"equal":eq,**{"F-"+d:o for d,o in full.items()},**{"T-"+d:o for d,o in tails.items()}}
    hit={k:{d:occ(o,Fte[d]) for d in D} for k,o in maps.items()}
    for d in D:
        assert hit["global"][d]==sum(by_req(g,d))
        assert occ(full[d],Ftr[d])>=occ(tails[d],Ftr[d])>=occ(g,Ftr[d])
    drift={}
    for d in D:
        ratios=[]
        for _,x in A[d]:
            drop=Ftr[d]-h["indicators"](x).sum(axis=0,dtype=np.int64)
            yy=make_owners(drop,choose(drop,S),g,slots)
            tt=make_owners(drop,np.r_[np.flatnonzero(core.ravel()),choose(drop,S-nc,core)],g,slots)
            ratios.append([occ(yy,Fte[d]),occ(tt,Fte[d])])
        drift[d]=[list(map(int,p)) for p in zip(np.min(ratios,axis=0),np.max(ratios,axis=0))]
    trans={k:{z:swap(maps[k],maps[z]) for z in ("global",*("T-"+d for d in D))} for k in ("global",*("T-"+d for d in D))}
    transF={d:swap(g,full[d]) for d in D}
    rows={d:[by_req(g,d),by_req(full[d],d),by_req(tails[d],d),compare(full[d],g,d),compare(tails[d],g,d)] for d in D}
    return maps,dict(slots=slots,core=floor,hit=hit,swaps=trans,full_swaps=transF,
                     drift=drift,rows=rows,full_intersection=int(np.logical_and.reduce([o!=2 for o in full.values()]).sum()),
                     tail_noncore_union=int(((np.logical_or.reduce([o!=2 for o in tails.values()]))&~core).sum()))

maps5207,P=suite((1066,4141))
maps5027,Q=suite((1011,4016))
fixed=legacy_owners(G,fixed=True)
flat={d:occ(fixed,Fte[d]) for d in D}
obs={d:dict(train=[len(x) for _,x in A[d]],test=[len(x) for _,x in Z[d]],train_n=Ntr[d],test_n=Nte[d]) for d in D}
assert round(sum(P["hit"]["global"].values())/(1103*F),6)==.585496
domain=dict(labels=D,obs=obs,pack5207=P,pack5027=Q,flat=flat)
if __name__=="__main__": print(json.dumps(domain,separators=(",",":")))
```

```python
# wave13_batch
from pathlib import Path
from math import comb
import json
import numpy as np

# The domain block defines shared inputs and fixed owner maps, never writes files.
if "maps5027" not in globals():
    t=Path("docs/research/R2-wave13-domain-profiles-and-batching.md").read_text(encoding="utf-8")
    f=chr(96)*3
    k=t.split(f+"python\n# wave13_domain\n",1)[1].split("\n"+f,1)[0]
    src={}
    src["__name__"]="imported"
    exec(k,src)
    for name in ("tr","te","D","G","B","L","E","F","L1","load","h","maps5027"):
        globals()[name]=src[name]

L2=load("L2-core-kernels")
L7=load("L7-spec-e2e-and-sync-kill")
ops=("avx2","gfx1201","gfx906:sramecc+:xnack-")
base=("moe_cpu","moe_vram","moe_vram")
lookup=[{q[0]:q[2] for q in L2["measurements"][k]} for k in ops]
t1=np.array([s[b+"_k1_u16"] for s,b in zip(lookup,base)])/16
t8=np.array([[s[b+f"_k8_u{u}"] for u in (16,72,115,128)] for s,b in zip(lookup,base)])/128
knots=np.array((16,72,115,128))/128
bw=L1["bandwidth"]
beta12=bw["ddr4"]["read_sum"]
up=np.asarray(bw["pcie"]["H2D"]); down=np.asarray(bw["pcie"]["D2H"])
d=4.72571
R=L7["target_runs"]["mspeed"]
L7cpu=np.asarray([R[b]["cpu_us"]/n/1000 for b,n in (("decode_k1",24),("verify_k8",3))])
L7wall=np.asarray([R[b]["wall_us"]/n/1000 for b,n in (("decode_k1",24),("verify_k8",3))])
assert np.allclose(L7wall,[59.791507,197.177728],atol=2e-6)
pc=np.bitwise_count
# Ordered [CPU,G0,VII], layers independent. Cost unit: microseconds.
def service(k,u,m,n):
    assert 1<=k<=8
    z=np.divide(u,m,out=np.ones(m.shape,dtype=float),where=m>0)
    cols=[]
    for i in range(3):
        q=np.interp(z[...,i],knots,t8[i])
        cols.append(m[...,i]*(q+(8-k)/7*(t1[i]-t8[i,-1])))
    c,g,v=cols
    read=u[...,0]*B/(1e3*beta12)
    if n==9:
        c=u[...,0]*B/(1e3*38.)+(12/9)*np.maximum(c-read,0.)
    if n==10:
        c=u[...,0]*B/(1e3*40.)+(12/10)*np.maximum(c-read,0.)
    # Only owner dispatch/remote result wire reference here, not router wait,
    # G0 result upload, shared compute or whole host fences.
    ph=(k*16*4+40*u[...,1])/(1e3*up[0])
    vh=(k*(1536+16)*4+40*u[...,2])/(1e3*up[1])
    vd=k*1536*4/(1e3*down[1])
    g=g+ph*(u[...,1]>0); v=v+(vh+vd)*(u[...,2]>0)
    return c,np.maximum(np.maximum(c,g),v)
assert np.allclose(t1*16,(1323.137,114.84,147.18))
for u0 in (16,72,115,128):
    q=np.tile(u0,(1,3)); m=np.tile(128,(1,3))
    c,_=service(8,q,m,12)
    assert c[0]==lookup[0][f"moe_cpu_k8_u{u0}"]

def packed(x):
    return np.ascontiguousarray(np.packbits(x,axis=-1,bitorder="little")).view(np.uint64)

def prep(reqs,o):
    mask=packed(o[None,:,:]==np.array([2,0,1])[:,None,None]).transpose(1,0,2)
    # bitset [layer,station,8] in each row/window; m preserves incidences
    P=[]
    for _,r in reqs:
        rbits=packed(h["indicators"](r)).astype(np.uint64,copy=False)
        rb=rbits[:,:,None,:]&mask
        assert np.all(pc(rb).sum(axis=(2,3))==16)
        mm=pc(rb).sum(axis=-1,dtype=np.int32)
        z=np.pad(mm.cumsum(axis=0,dtype=np.int32),((1,0),(0,0),(0,0)))
        bs=[None,rb]
        ms=[None,mm]
        for k in range(2,min(8,len(r))+1):
            bs.append(bs[-1][:-1]|rb[k-1:])
            ms.append(z[k:]-z[:-k])
        us=[None]+[pc(x).sum(axis=-1,dtype=np.int32) for x in bs[1:]]
        assert all(np.all(u<=m) for u,m in zip(us[1:],ms[1:]))
        P.append((bs,ms,us))
    return P

ranks=np.argsort(-G,axis=1,kind="stable")
refmap=np.full((L,E),2,np.int8)
np.put_along_axis(refmap,ranks[:,:38],0,axis=1)
np.put_along_axis(refmap,ranks[:,38:138],1,axis=1)
REF=prep(te,refmap)
X=[]
for k in [1,8]:
    v0=[]
    for _,mm,uu in REF:
        c,e=service(k,uu[k],mm[k],12)
        v0.extend((e-c).sum(axis=1)/1000.)
    X.append(float(np.mean(v0)))
res=L7wall-L7cpu-X
assert np.all(res>0)
def end_res(k):
    return res[0]+(res[1]-res[0])*(k-1)/7

def indep(P,c):
    # Exact expectation over unordered distinct requests with uniform independent
    # positions inside each request. Elementary symmetric recurrence, not a union
    # over a fabricated concatenated trace.
    miss=np.zeros((c+1,L,3,64*8)); miss[0].fill(1.)
    for j,(bs,_,_) in enumerate(P):
        u=np.unpackbits(bs[1].view(np.uint8),axis=-1,bitorder="little")
        q=1-u.mean(0)
        for k in range(min(c,j+1),0,-1):
            miss[k]+=q*miss[k-1]
    return (1-miss[c]/comb(len(P),c)).sum(axis=(0,2)).tolist()

def p_of(al):
    a,b=0.,1.
    for _ in range(60):
        p=(a+b)/2
        if sum(p**j for j in range(8)) < al: a=p
        else: b=p
    return (a+b)/2

def evaluate(P, ids, c, v, p, seed, sharp=False):
    # Each C-way schedule starts with distinct, already prefetched requests.
    rng=np.random.default_rng(1300+seed)
    lengths=[len(x[0][1]) for x in P]
    rand=[rng.random((l,7)) for l in lengths]
    pos=[0]*len(P)
    todo=iter(ids[c:])
    live=list(ids[:c])
    ticks=[]
    while live:
        js=[]
        for j in live:
            i=pos[j]
            k=min(v,lengths[j]-i)
            n=1
            while n<k and rand[j][i,n-1]<p: n+=1
            js.append((j,i,k,n))
            pos[j]+=n
        ticks.append(js)
        ll=[]
        for j in live:
            if pos[j]<lengths[j]: ll.append(j)
            else:
                a=next(todo,None)
                if a is not None: ll.append(a)
        live=ll
    assert pos==lengths

    def work(offers):
        u=[]; m=[]; k=[]; paid=[]; single=0
        for js in offers:
            K=sum(w for _,_,w in js)
            assert 1<=K<=8 and len(js)<=c
            k.append(K)
            paid.append(sum(w>1 for _,_,w in js))
            union=P[js[0][0]][0][js[0][2]][js[0][1]].copy()
            for j,i,w in js[1:]:
                union|=P[j][0][w][i]
            u.append(pc(union).sum(axis=-1,dtype=np.int32))
            m.append(sum(P[j][1][w][i] for j,i,w in js))
            single+=sum(int(P[j][2][w][i,:,0].sum()) for j,i,w in js)
        u,m,k,dp=np.asarray(u),np.asarray(m),np.asarray(k),np.asarray(paid)
        assert np.all(u<=m) and np.array_equal(m.sum(axis=(1,2)),F*k)
        return u,m,k,dp,single

    def costs(u,m,k,dp,n):
        a=np.empty(len(k))
        for w in sorted(set(k.tolist())):
            ii=k==w
            _,t=service(w,u[ii],m[ii],n)
            a[ii]=t.sum(axis=1)/1000.+d*dp[ii]
        return a
    offers=[[(j,i,k) for j,i,k,_ in js] for js in ticks]
    u,m,k,ds,iso=work(offers)
    users=np.asarray([len(js) for js in ticks],dtype=int)
    routed=costs(u,m,k,ds,9)
    res_tick=end_res(k)
    tt=routed+res_tick
    elapsed=np.zeros(len(P))
    commits=sum(n for js in ticks for _,_,_,n in js)
    for js,t in zip(ticks,tt):
        for j,_,_,_ in js: elapsed[j]+=t
    assert int(k.sum())>=commits==sum(lengths)
    assert v!=1 or (int(k.sum())==commits and not ds.any())
    cold=int(u[:,:,0].sum())
    assert cold<=iso<=int(m[:,:,0].sum())
    est={}
    if sharp:
        assert v==1
        alt=[[(j,i,min(2,lengths[j]-i)) for j,i,_ in js] for js in offers]
        a,b,w,dp,_=work(alt)
        z=costs(a,b,w,dp,9)+end_res(w)
        sites=[sum(vv>i for js in alt for _,_,vv in js) for i in range(8)]
        est[2]=[float((z-tt).sum()),sites]
    norm=float(tt.sum()); live=int(users.sum())
    return dict(norm=norm,roof=cold*B/(1e6*beta12),routed=float(routed.sum()),
                wire10=float((costs(u,m,k,ds,10)+res_tick).sum()),
                wire12=float((costs(u,m,k,ds,12)+res_tick).sum()),
                time4=norm+4*(live-len(tt)),time8=norm+8*(live-len(tt)),
                rb=commits,attempt=int(k.sum()),draft=int(ds.sum()),ticks=len(tt),live=live,
                user_ms=float(elapsed.sum()),tok_user=(1000*np.asarray(lengths)/elapsed).tolist(),
                wall_ticks=tt.tolist(),full_ticks=tt[users==c].tolist(),
                occ=np.bincount(users,minlength=9).tolist(),cold=cold,iso=iso,
                mc=int(m[:,:,0].sum()),whole=int(u.sum()),gate=est)

def fold(t):
    a={key:sum(x[key] for x in t) for key in ("norm","roof","routed","wire10","wire12","time4","time8","rb","attempt","draft","ticks","live","user_ms","cold","iso","mc","whole")}
    a["rates"]={k:1000*a["rb"]/a[k] for k in ("norm","roof","routed","wire10","wire12","time4","time8")}
    a["user_rate"]=1000*a["rb"]/a["user_ms"]
    a["users"]=np.quantile(sum((x["tok_user"] for x in t),[]),[.10,.50,.90]).tolist()
    a["p95_tick"]=float(np.quantile(sum((x["full_ticks"] or x["wall_ticks"] for x in t),[]),.95))
    a["occ"]=np.sum([x["occ"] for x in t],axis=0).tolist()
    a["mean_w"]=a["live"]/a["ticks"]
    a["range_tps"]=[float(v) for v in (min(1000*x["rb"]/x["norm"] for x in t),max(1000*x["rb"]/x["norm"] for x in t))]
    a["gate"]={}
    for k in t[0]["gate"]:
        dt=sum(x["gate"][k][0] for x in t)
        v=sum(np.asarray(x["gate"][k][1],dtype=float) for x in t)
        loss=a["rates"]["norm"]*dt/1000.
        # Compare to same-anchor reference, not an adaptive production guarantee.
        if loss<=0: pg=0.
        elif float(v[1:].sum())<loss: pg=None
        else:
            lo,hi=0.,1.
            for _ in range(55):
                q=(lo+hi)/2
                if sum(q**i*v[i] for i in range(1,8)) < loss: lo=q
                else: hi=q
            pg=(lo+hi)/2
        a["gate"][k]=[pg,float(dt/a["ticks"]),v.tolist(), None if pg is None else sum(pg**i for i in range(8))]
    return a

case={}
for label,work,map_name in [("code/G","code","global"),("code/T","code","T-code"),("code/F","code","F-code"),
                             ("mix/G","all","global"),("mix/F","all","F-code")]:
    req=[(n,x) for n,x in te if n==work or work=="all"]
    P0=prep(req,maps5027[map_name])
    # Four repeated model trajectories; code C2 covers the three distinct
    # pair partitions (orders are explicit, not chosen by result).
    orders=([0,1,2,3],[0,2,1,3],[0,3,1,2],[3,0,2,1]) if work=="code" else [
        np.random.default_rng(1317+s).permutation(len(req)).tolist() for s in range(4)]
    vals={}
    for C in (1,2,4):
        v1=fold([evaluate(P0,os,C,1,0.,s,sharp=(label!="mix/F")) for s,os in enumerate(orders[:1] if C==1 or (C==4 and work=="code") else orders)])
        alt={}
        if label in ("code/G","code/F"):
            for al in (3.8,6.0):
                alt[str(al)]={V:fold([evaluate(P0,os,C,V,p_of(al),s) for s,os in enumerate(orders)])
                              for V in range(2,8//C+1)}
        vals[C]=dict(base=v1,alt=alt,indep=indep(P0,C))
    case[label]=vals
same={}
for name, reqs, mask in [("code/G",[p for p in te if p[0]=="code"],maps5027["global"]),("code/F",[p for p in te if p[0]=="code"],maps5027["F-code"]),("mix/G",te,maps5027["global"])]:
    ph=prep(reqs,mask)
    same[name]={w:[sum(len(uu[w]) for _,_,uu in ph), sum(int(uu[w][:,:,0].sum()) for _,_,uu in ph), sum(int(uu[w].sum()) for _,_,uu in ph)] for w in (1,2,4,8)}
out=dict(t1=t1.tolist(),t8=t8.tolist(),ref_extra=X,S=res.tolist(),cases=case,same_req=same)
if __name__=="__main__": print(json.dumps(out,separators=(",",":"),default=lambda x:x.item()))
```

```python
# wave13_capacity
from pathlib import Path
import json,math
GiB,MiB=2**30,2**20
E=3_649_536
X=20_992
rd=json.loads(Path("control/ledger/L1-memory-tier-loader.json").read_text(encoding="utf-8"))
card=rd["physical"]["sysfs_vram_bytes"]
free=tuple(t-u for t,u in zip(card["total"],card["baseline"]))
assert free==(17_035_964_416,16_270_712_832)
fs={"fp32":(2304,2304),"bf16":(1152,1152),"q8":(672,1152)}
def parts(N, fmt, chunk):
    d,w=fs[fmt]
    short=N<=4096
    sw=N if short else 512+max(8,chunk)
    recent=N if short else 12
    g=(N+3)//4
    return 12*N*d+30*sw*w+12*512*(g+recent), 256*(2*N+g)

def caps(N,fmt,D,C,private=False):
    chunk=0 if N<=4096 else 128
    k,a=parts(N,fmt,chunk)
    keep=(k+a+240)*C if private else a+C*(k+240+int(D)*MiB//2)
    nwork=C if private else 1
    g0=free[0]-(768+512)*MiB-9_848_291_412-1_277_709_840*D-(384+40*D)*MiB*nwork-keep
    g1=free[1]-(768+512)*MiB-256*MiB*nwork
    return [None if u<0 else u//E for u in (g0,g1)]

R=(57*GiB-(2*GiB+512*MiB)-12*(4*MiB+4096))
assert X-R//E==4972
def host_slots(N,C):
    return X-(R-4*C*N)//E
A0=[X-(57*GiB-(4*GiB+(0 if c==0 else 128*MiB+c*320*1024))-10*(4*MiB+4096))//E for c in (0,128)]
assert A0==[5411,5459]
mat={}
for N in (512,4096,32768,131072):
    mat[N]={}
    for fmt in fs:
        kv=parts(N,fmt,0 if N<=4096 else 128)
        for C in (1,2,4):
            assert host_slots(N,C)==4972
        mat[N][fmt]={"K":kv[0],"A":kv[1],"cells":{C:{D:[caps(N,fmt,D,C,p) for p in (False,True)] for D in (0,1)} for C in (1,2,4)}}
assert mat[4096]["fp32"]["cells"][1][1][0]==[1011,4016]
assert mat[4096]["fp32"]["cells"][2][1][0]==[894,4016]
assert mat[131072]["bf16"]["K"]-mat[131072]["q8"]["K"]==720*MiB
assert (X-4165)*E>57*GiB
print(json.dumps(dict(capacity=mat,ram_min=A0)))
```
