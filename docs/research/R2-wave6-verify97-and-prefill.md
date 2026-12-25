# R2 Wave 6｜97 ms 验证蓝图、共激活布局、32K–128K Prefill

**2026-12-26 CST · Hy4.1-flash-INT4 · oak-direct · 单请求。** 对象是 RX 9070 XT (G0, Wave32, X570 Gen4×4) + Radeon VII (G1, Wave64, CPU Gen3×16) + 3900X (12C、AVX2/FMA、4 个独立 16 MiB L3 域)，约 57 GiB 可用 RAM、NVMe Engram。遵守 [Charter](../../CHARTER.md)：本轮只有轻量只读 SSH 与本地 CPU；**没有运行 GPU 命令、新推理或构建**。实际模型为 **12 DSA + 30 SWA、41 MoE（512→16）**。GB/GB/s 十进制；容量用 GiB/MiB。主指标是已提交 token/墙钟，不是填满的 verifier positions/s。

**结论。** ① L4 的 301.834 ms 没有 normal-clock 分桶；355.474 ms 的 profile 可严格对账。新找到的 L5 真实教师路由表明：在相同预算下，连用 held-out 数据事后挑选最好的**静态** K8 热集，冷读按 L1 速率仍约 **103.03 ms**；不能把静态 placement、去 fence 与去 padding 相加后承诺 97 ms。② 共激活布局只有先做 row-mask 消息才可能省 PCIe；本次同热集优化令双 GPU 同时触达行数降 7.79%，但 VII 活跃行仅降 0.82%、VII panel jobs 升 3.85%；不默认部署。③ 32K/128K 的关键是让**较大的按层权重复用 supertile**包住较小的 causal query tiles，只把高复用冷专家送 VII；不能将所有冷权重在每个小块全流式上传。严格 FP32 128K 还需解决容量缺口。

## 1. 97 ms 是验收线，不是当前 K8 加速预测

### 1.1 对账：normal 301.834 ms，逐段计时 355.474 ms

[L4 ledger](../../control/ledger/L4-e2e-target-engine.json) `d1bea62`：3 个 8-row blocks、短上下文、known-correct ID causal replay。normal **301.833558 ms/block，26.50 pos/s**；含全 logits 返 host、argmax，不含 draft/load/prefill/rewind 比较。profile **355.474056 ms/block**，二者差 **53.640498 ms** 来自不同运行及可观测性差异，不能归成一项可删同步。不移植 K1 的 18.95 ms。下表是 profile 的**独占**桶（除以 3），有源时刻/依赖而无 normal 逐段数据的限制见 [Wave 5](R2-wave5-waterfall-and-trees.md)。

| L4 K8 profile 桶 | ms / block | 优先保持的合同与消融 |
|---|---:|---|
| embed | 0.060 | 真 token/position，不展开全表 |
| Engram I/O | 4.347 | 4 站 gather；移到 producer-ready，不省查表 |
| Engram compute | 1.787 | 原 hash/feature/QDQ/norm；query gate 等真 residual |
| iHC | 9.673 | pre/post/final collapse，固定 reduction |
| SWA proj | 53.225 | Q/KV/gate/out 分别计；W4A32 target 不降精度 |
| SWA MLA | 27.187 | 先批 8 行 absorb/expand，保每行窗口与 sink |
| DSA proj | 11.593 | 与 MLA 不重记收益 |
| DSA index | 1.239 | 此短块不触发 >2048 真 rank；长历史另测 |
| DSA MLA | 9.903 | 每行可见的组/key 与选中 ID 保持 |
| dense/shared | 8.200 | shared 任务可与 CPU cold 并发，但共享 G0 时隙 |
| router/latent | 9.812 | 原 FP32 router、带 bias top-k、未加 bias 合并权重 |
| dispatch | 4.633 | CPU top-k、plans、shard merge |
| parallel MoE | 182.692 | 内层 CPU 180.240、G0 5.253、G1 17.779，**重叠不相加** |
| PCIe/sync | 26.758 | 12,863,448 B/block，非纯线速 |
| LM head | 1.916 | greedy 回执可小，vocab projection 仍在 |
| other | 2.449 | wall 减上述桶，不给它虚构可省路径 |
| **profile wall** | **355.474** | normal 只能由配对改动归因 |

原 profile 每块 **1743.333** 个唯一冷 panel，$b_e=3{,}649{,}536$ B，逻辑读 **6.362358 GB**。若每块由 DDR 读一次，以 L1 的 **46.4443 GB/s** 作为空载参考即 **136.989 ms**；不是测得物理流量，也不是 DDR 理论峰值。不能靠砍 26.758 ms 的 profile 桶，或只去掉重复行计算，就跨过这条校准线。

**新证据：L5 分支已完成的 ledger，不属于本地 main。** 只读核实 remote worktree `87581b0385e9d6455ce16262f29f2ef5d0e3cbdd`、code `6591180a`、fixture `42830822`；无这两工件的未提交变更。账本路径 `/mnt/z/aiproject/hy4-infra/wt/L5-expert-trace-and-hotset/control/ledger/L5-expert-trace-and-hotset.json`，SHA-256 `ebfbccdf8d7c26a7157833cd0d8d6624f4e81bd19c4c7be563cfe2909f164366`。同树 `tracks/hotset/routes.npz` SHA-256 `62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9`。本轮只把这 2.95 MB 的 route ID 文件读到**本地 CPU**校验/计算，不运行该 branch 的 GPU replay。40 train requests/2,133 rows 与 20 test/1,103 rows；5 个域、42L L0 FP32 teacher-forced，切分固定、绝不跨请求取滑窗；**不是 DFly proposals 或 32K 实际路由**。L5 首次 capture 有 L25 失配被废弃，重抓后部分 routes 改变，以下结果以发布 trace 为条件；L5 的 DFly probe 被 MemAvailable guard 中止，无新接受率。

| L5 held-out K8，963 滑窗 × 41 层 | 平均冷 U/层 | 每块逻辑 GB | 独占 DDR 参考 ms |
|---|---:|---:|---:|
| ID prefix（26/101 slots 的 L5 对照） | 50.8519 | 7.609 | 163.83 |
| K1 frequency hot-set | 35.3319 | 5.287 | 113.83 |
| K8 block-aware static（5,207 GPU slots） | **33.7912** | **5.056** | **108.87** |
| 本轮：train K8 fit（§1.3 的 5,279 GPU slots） | 33.4864 | 5.011 | 107.88 |
| **holdout 神谕静态最优**（同 5,279 slots，只作下界） | **31.9782** | **4.785** | **103.03** |

L5 的 K8 独立站级实测 **5.801 → 3.394 ms/层块**（prefix→block8，**仅 6 层**非重叠 teacher blocks，排除 attention/router 投影，不是 41 层总和或 L4 剩余时间）；同步 probation K1 比静态 hot **慢 6.85%**，不把高 hit 当 wall 改善。上表按全 41 层 trace 的冷集合算**逻辑字节**，不是用 6 层时延乘 41。复算神谕用 test 各 (layer,expert) 出现于 K8 union 的次数，按降序挑前 M 个 slots：因为每个 resident 的收益正好等于其计数，它在只限制总量、不卡别归属/负载时是**任一静态布局**的上界；不能拿它部署。要在 46.4443 GB/s、留 **20 ms** 其它成本下达 97（平均 **23.90 冷/层**），神谕也要 **7,291** slots，比 5,279 多 **2,012 / 6.84 GiB**。在这些 teacher windows、无额外 RAM/LLC 省读、同带宽假设下，静态布局无法满足条件，**不是**对全部未来 prompt、动态驻留或更好的复用的不可达证明。

### 1.2 工程线：同时过容量、冷 union、实际 CPU 与依赖 DAG 四道门

$d=3$ ms、$C=6$ commits/round 时，60 tok/s 要 **target ≤97 ms**，比 L4 normal 至少少 **204.834 ms**。现 [L3](../../control/ledger/L3-kv-engram-dfly.json) 的 7-query p50 仍 **10.594/14.047 ms**（64/2048 selected history）；相同 $C$ 的 target 限额分别是 **89.406/85.953 ms**。若实际只提交更少，不用 97 作为达标证据。令 $S$ 是在同一 DAG 实证不和冷读重叠的时间，$\beta$ 为同机混载可用速率。$B_{\rm cold} \le (97-S)\beta/1000$ GB 是独占重叠边界；背景 copy/DDR 也要占预算。两速率只是校准和敏感度：

| 暴露非 DDR $S$ | L1 46.4443 GB/s：GB / panel 每层 | 混跑假设 38 GB/s：GB / panel 每层 |
|---:|---:|---:|
| 15 ms | 3.808 / 25.45 | 3.116 / 20.82 |
| 20 ms | 3.576 / 23.90 | 2.926 / 19.55 |
| 25 ms | 3.344 / 22.35 | 2.736 / 18.28 |
| 30 ms | 3.112 / 20.80 | 2.546 / 17.02 |
| 40 ms | 2.647 / 17.69 | 2.166 / 14.48 |

**一个必须以 trace 推翻或通过的 envelope。** 设短请求 front+join+不可藏 I/O 等实测总暴露 ≤25 ms，留下 72 ms 给 per-layer 三站临界路。用 [L2](../../control/ledger/L2-core-kernels.json) **W4/FP32** 原端点（m=1/8，U=16）拟合 CPU 12 核 $aU+sN$，$a=69.609902$ µs、$s=13.086161$ µs/row-call；拟合不是物理 miss 计数。若真实 **$U\le680,N\le1400$** 且去 padding/不重读，算例 CPU 服务 **65.655 ms**，2.482 GB 冷读在 38 GB/s 约 **65.307 ms**；72 ms 的 DDR 总预算还剩 **0.254 GB** 给其它流量或尾巴。两数有重叠，**不能相加**。稳定同层三站时需
$$
I=\sum_\ell\max(t_{c,\ell},t_{0,\ell},t_{1,\ell})-\sum_\ell t_{c,\ell}\le6.345\,{\rm ms};
$$
实际另有 branch-ready/transport/resource edges，用 full max-plus 检查。680 ≈16.59 cold/层，远低于 L5 teacher K8；这是针对**选得出的低 union rounds** 的门槛，不是预测调完布局就有此数据。超预算的输入应退到最优 V_eff 或不用 draft，承认达不到 60。

**切换顺序与配对门。** 不作跨时钟抵扣；对同 seed/anchor/trace 与输出，每个变更报告 normal 的新增 $\Delta T$，报告 blocked。用 Wave 5 规划线 **301.834 → 286.834 → 224.834 → 163.667 → ≤97.000 ms** 作激进验收梯：先 coalesce / async（−15）、再热集布局（−62）、再批 MLA/投影、CPU 形状和可藏阶段合计（−61.167）、最后以 union 和实际 $C$ 在整图再找 ≥66.667 ms；这些是**差额分摊**，不是测得的逐项可省时间。若 V 被改，162/97 的线不能只比 ms，不同时读回 $C$ 就不能升档。L5 block8 优先于在线换库；不要拿其 6 层均值乘 41 报 30/60。

### 1.3 Asymmetric VRAM：先装箱，再按层分配

用 L4 **38/100/374** 的专家 payload 作 iso-budget 对照（同物理预留和短 target 已有 cache），而不是把 L5 的热集合当可直接载入。G0/G1 原专家槽 **1558/4100**；单 DFly **1,277,709,840 B** 需要约 **351** 个等价槽。以下条件算例：DFly 置 G0、额外 G0 **64 MiB**/G1 **32 MiB**（planning allowance，不是已测 workspace）、文本 no ViT；长期 cache 改成原精度 FP32 payload、SWA 520 ring、DSA token 只保小 tail + 全长 compact groups。L4 短 512 的被替换 core cache **53,477,376 B**（42L linear latent + DSA token keys + pool；未拿其它 metadata 抵开销）。长 cache 用
$$
K(n)=4[12n(576)+30\min(n,520)(576)+12\lceil n/4\rceil(128)+12(12)(128)].
$$
只将相对短 core 的 delta、上述 workspace、DFly 从旧可用专家 payload 扣掉；新 RoPE/index scratch/大 query tile 还须另加。容量同时过真实 sysfs/HIP、768 MiB/device、host 2 GiB guards，不挪用已有 reserve。

| 输入上限 / 状态 | core cache GiB | G0 / G1 专家槽（全 41 层合计） | 唯一 RAM 专家 GiB |
|---|---:|---:|---:|
| 512；DFly-ready | 0.050 | **1189 / 4090** | 53.407 |
| 32 Ki；DFly-ready | 0.924 | **932 / 4090** | 54.280 |
| 128 Ki；DFly-ready | 3.596 | **146 / 4090** | **56.952** |
| 128 Ki；仅 prefill、无 DFly | 3.596 | **496 / 4090** | **55.762** |

若 host cap 57 GiB 留 2 GiB，最后两行即使**没计其它 host scratch**也超 55 GiB，分别至少要腾 **575 / 225** panels，不能直接宣称严格 FP32 128K 已装箱。L3 的已测 128 Ki 分配 **1,930,979,328 B** 用 BF16 cache；它不是 L4 cache 的可逆压缩。严格轨不把 [R1 的可选 Q8/FP8](R1-wave5-kvquant-and-promotion.md) 当无损。先做 A0，B25 只有实作 per-owner cache 和 DMA DAG 后才是对照；仅把 cache 从 G0 挪 G1 不会释放相同两卡总物理 payload，双份 embedding 更贵。

每层 GPU0、VII 的 $q_{g,\ell}$ 不必等列；所有约束按**两张卡各自**的实际余量 $\sum_\ell b_e q_{g,\ell}$、每层 eligible experts、热 kernel/return 负载。按训练窗 $p_{\ell,e}^{(V)}=P(e\in U_{\ell,V})$（不是 raw call frequency）先买冷 bytes relief，再按 §2 的三站目标分派；共享 $\lambda$ 要计 VII 算力、HBM 和 G0 主干任务。短 DFly 算例的 5,279 slots 上，本地按 L5 block8 同算法重训得到 G0 每层 **0–79**、G1 **52–163**（总量未超），只是数据驱动候选，实际还要避免任一层极端栈或 $I$ 上升。独立发布 K1/verify/layout-long 配置，版本固定到一轮结束，避免 V 变了就在热验证中迁页。

### 1.4 Zen 2 去 padding：不改运算次序，仍只读一次 panel

[`Plan`](../../engine/kernels/moe.hpp#L26) 把一个 expert 的 $m$ 行分入 1/2/4/8 桶；[AVX2 `chunk/dot`](../../engine/kernels/moe_avx2.cpp#L52) 为无效行复制首行指针，多余结果不写回但仍有 FMA。设 $H_m$ 为各 expert multiplicity 的个数：
$$
N=\sum_m m H_m,\quad N^\star=\sum_m 2^{\lceil\log_2 m\rceil}H_m,\quad
\Delta F=14{,}155{,}776\,(N^\star-N)
$$
为被去掉的**逻辑主投影 FLOP**，不含 scale/activation/其它 launch。Wave 5 的同一 L41 正解 K8 sample，$H_{1..8}=[34,7,7,1,1,1,0,0]$，$U=51,N=84,N^\star=96$，可去 **12/96=12.5%** 的 padded 主投影工作；DDR panel 字节不变，不能去掉 CPU wall 的 12.5% 作承诺。最坏 m=5 跳 8 只是局部 **37.5%** 多余算术占比；未拿到 L5 真实 speculative $H_m$。

- **算法与 ABI。** 先只 special-case m=3，再 m=5/6/7，或用同 128-input stripe 的 4+2(+1) 子 tile，不重新调度整专家。g128/offset-binary INT4、BF16 scale、FP32 FMA 与 horizontal reduction 顺序不变，按原 row-slot 写中间/partial；只剔除没有消费者的虚拟 row。Zen 2 只有 16 个 YMM；若一微核同时保 $m$ 组 group accum 与 $m$ 组 end accum，再加 weight/scale，m=7/8 就有逼近或写溢的风险，需检查编译寄存器/实际 load-store，不能因为 template 更小就保证变快。
- **同核/域共享。** expert 本身 3.480 MiB，不能装入 512 KiB 核 L2。现 64 输出行（含尺度）gate+up panel **101,376 B**、down **50,688 B**；做 g128 级 unpack+FMA，只有对应输入 stripe（8 行最多 **4 KiB**）与小输出块常驻 L1。同专家同一组行分派给同个 CCX 的 worker lanes，逐块输出行切分；同 L3 域复用 packed panel，不靠整个缓存命中。大量 $U$ 按 expert-major、少量 $U$ 再跨 64-row tiles 喂饱核；留 AIO/event 控制线程，不在 12 个计算核上忙等。按 10/11/12 物理核、真实 route 冻结，扫描 m=1..8、相同 $U,N,H_m$，计每 CCX refills、cycles、spill、RAM 逻辑/物理字节、worst layer。若 4+2+1 导致一个 g128 的 raw 或 expanded stripe 读两三次 DDR，先回退。
- **数值门。** 去虚拟行可以做到同 AVX2 真行逐元素位一致。跨 CPU↔GPU 则不自动等价：L4 GPU FP32 与 AVX2 使用不同 SIMD reduction，移动 expert 还改变 `G0+(VII+CPU)` 三个原分组的成员。严格 L4 bit-contract 要同 dot/舍入再按**原逻辑归约组和 expert ID**重放（若传逐专家 FP32 输出，**6 KiB/route**，加入 PCIe 类目）；或明确把新的规范算术定为 target 后重新做 reference 与 sampling 验收。不能把 L5 的 rel-L2 ≤约 $5.39\times10^{-7}$、短 fixture 的 greedy parity 或 INT4 原字节相同当作精确概率同一性。

### 1.5 无逐包全流等待，而不是无真依赖；按 union 决定 V_eff

1. **包/槽。** [L4](../../engine/target/routing.cpp#L117) 先保持 CPU exact routing，把 router+latent 做一个 pinned 读回包；各 device jobs/gains/所需 latents 一包（VII 稀疏格式另做 A/B）。producer event 完成后才交 CPU cold 和 hot 两站；VII copy/compute 返回立即排队，CPU 与其运行并行；只在分支输出 ready 才合并并写回 owner。每 ring slot 固定 pinned/device 容量、$({\rm request},layer,chunk,epoch)$，生产者与消费者事件均完成才复用；有 host 可见性要求不能禁 system fence。没有 P2P、没有跨设备 graph 默认成功或不受控的 mapped polling。两卡流分别 [Graph 外提交](R1-wave4-prefill-and-hipgraph.md)，CPU 不在每次 upload 后 `hipStreamSynchronize`，**保留**事件依赖、必要 host continuation 与最终 reply 等待。见 [Wave 5](R2-wave5-waterfall-and-trees.md) 的 9→至多 5 packets/MoE 合同与逐方向对账。
2. **批量 fixed work。** [L4 MLA](../../engine/target/target.cpp#L123) 在 K8 中逐 row 调 absorb/splits/merge/expand，原 BF16 `kv_b` 逻辑全层 **1.057 GB/行**，ideal 重用去掉 **7.399 GB** K8 逻辑 loads，不等于实际 HBM 或省时。先 batched Q/V weight projection/原顺序积累，softmax 保 sink/mask。shared FFN 与冷计算只在同 $x$ ready 后并发；Engram 预 hash/prefetch 与同站独立，但 residual 的 query 等真 row。prefix wavefront 按 Wave 4 仅跨不同 causally-complete rows，有 tile 间 panel 重读时计 multiplicity/DDR，不把理论重叠登记成省时。FP32 背骨和合并的稳定次序、SWA wrap、DSA rank/tie、replay 与拒绝回滚先过才开快速路径。
3. **按 bytes/commit 变宽。** 锁 placement epoch，$\hat U_v$ 是**先验**预测（真 router 在前层与本层 attention 之后，不能偷看）；用 L5 标签/最近接受路由分域校准 $U,N,H_m$，按照 $R-\lambda\,T$ 扫 v=1…8，真 target 决定所有已算行的 route/weights。令 $s_i=P(A\ge i)$ 为原 target 审核下的条件生存（累积），$R_v=1+\sum_{i=1}^{v-1}s_i$，EOS/边界按实际 commit。按 $T_v$ 的混跑模型与尾部分位约束；比较 suffix-first（只查已提交 history）与 DFly。预测错了只影响时间/选择宽度，不剪 top-16 或改 rejection law。可早退的 suffix/二段只省之后的 DAG，尤其不要把 batch 内新增 panel 或 rejected 的准备当免费。
4. **窄不是天然更快。** 本轮短 DFly-fit 静态布局的 held-out cold-only $V=1/4/6/8$ 平均 **6.9075/20.0005/27.1018/33.4864** panel/层，L1 DDR 参考 **22.25/64.44/87.31/107.88 ms**。即使理想 $C=V$、再加 3 ms draft 与 20 ms 串行其它，乐观 tops **22.10/45.75/54.39/61.12 tok/s**；V8 若只提交 6，变 **45.84**。因此优先选择**有实证的重复/低并集**分桶，而非预设 4 或 8 万能。按 commit、p95、decoder 实际字节复盘；L5 教师数据不能给真实接受率。

## 2. 共激活分区：热集合先定，随后只在有价值的设备触达边上聚类

当前 [L4 routing](../../engine/target/routing.cpp#L117) 给 VII 发每行 latent、回每行部分和，并对 host/G0 做定形归约；有些行甚至该卡没有专家。**只变专家所在卡或地址不改数据契约，dense payload 不会减少。** 要省 scatter/gather，先做 exact row mask $I_{\ell,g,r}=\mathbf1[S_{\ell,r}\cap H_{\ell,g}\ne\emptyset]$，在 batch 内每个卡/row 仅一次输入/输出，按 row ID scatter 回原次序。全 batch 若没有该 tier 工作才去掉该包/launch；CPU cold 行并集及 host join 单独计（block 仍有专家则不能口头“少一跳”）。同热集合换卡不改冷 union。当前需要 CPU route，router D2H 不自动消失；如 CPU 仍需 latent，同一次 host ready 可以给 CPU 与 VII fork。

**不是 pair-edge-cut 就结束。** 一行的 top-16 是一个 hyperedge；把它分 8/8 与 1/15，pair cut 分别 64/15，可都是 **一次** VII latent 和 **一次** return，同样接触两设备。若全 clique 给 VII，可能反向压垮其热算/回程。目标示意：
$$
\min_{z:\ {\rm budgets}}\ \mathbb E\sum_\ell
\Big[S_\ell+\max(C_\ell(U,N),G_{\ell0},G_{\ell1})+J_\ell\Big],
$$
把消息项放在真实 release/return 带宽与每包启动 $\alpha$ 上：$R_{\ell g}=\{r:I_{\ell,g,r}=1\}$，$B_{\ell,{\rm VII}}=(6144+6144)|R_{\ell1}|+$ ids/jobs/gains/shapes；回 G0 的 shard merge 行集合是 $R_{\ell1}\cup R_{\ell c}$，不等于混合热行数。对不同布局可定价 $\alpha\mathbf1[|R|>0]+\beta^{-1}B$ 以及 station CPU/GPU work。Block union（冷成本）、row hyperedge（激活 fan-out）、slot 限额（不对称）、row-call 和 panel counts（GPU负载/DDR）是不同指标。普通 [KaHyPar](https://kahypar.org/) cut-net/connectivity 可产生 seed，不能直接当具有方向时序和预算的时间最优解。

**实测 trace 上的 CPU 隔离实验。** 固定 L5 **block8** 热 membership 与每层 G0/VII quota，L5 完全相同的 train/held-out split。从训练矩阵给每个专家一个 row bitset $M_e$ 与 sliding-K8 窗口 bitset。交换跨卡两个热 ID 时，卡的活跃掩码由 $\mathrm{OR}_{e\in H\setminus\{x\}}M_e\mid M_y$ 精确求（前后缀 OR），至多 12 个严格增益 swaps/层，目标 **4×VII active rows + 1×mixed hot rows**。guarded 另限**训练**每层 VII row-calls、K8 unique jobs 双双在原值 ±5%（向上取整）内；这是代理，不是 timing 或 p95 约束。unbounded 作负对照。没有使用下表的 test 拟合，原热集合与冷 union 逐层不变。

| 20 请求 held-out，45,223 layer-rows / 39,483 K8 layer-windows | L5 block8 | guarded row hypergraph | unbounded |
|---|---:|---:|---:|
| VII 活跃行 | 44,996 | **44,628 (−0.82%)** | 44,770 |
| 两卡都活跃行 | 40,508 | **37,352 (−7.79%)** | 29,177 (−27.97%) |
| VII row-calls | 249,532 | **260,196 (+4.27%)** | 306,288 (+22.74%) |
| VII K8 unique panels 合计 | 906,390 | **941,257 (+3.85%)** | 1,003,083 (+10.67%) |
| VII 每窗 panels p95 | 36 | 38 | 39 |
| VII 为零的 K8 layer-windows | 0 | **0** | 0 |
| G0 回写的行并集（稀疏假设） | 45,223 | 45,219 | 45,221 |

guarded 338、unbounded 460 次训练 swaps；guarded 仅在**实现稀疏包后**可对应全 held-out row 样本 VII 往返少 **4,521,984 B**，不省一个 K8 VII 整包启动，CPU cold 仍触达 **44,971 / 45,223** 行。不能把 −7.79% 双卡 co-touch 当延迟 −7.79%。即使均匀无放回 top-16 的 L4 冷/卡 quota，仅有 $P(\text{VII 空})=\binom{412}{16}/\binom{512}{16}\simeq2.916\%$ 每行；均匀 iid 8 行时“整 VII 空”约 $5.2\times10^{-13}$（只作 null，不套真实相关性）。**默认保 L5 block8 设备分派**，先上线真正 row-mask、计 bytes 启动和每卡 wait；只有净临界时延赢才允许 clustering 改设备。

**独立的连续打包。** 只在每层每卡内重排物理 slots，ID→view 查表不变；每专家四个 packed/scale 片段做完整、可校验的 panel，64 B 对齐，按实际读取 stripe 与 copy batch 组织。对一个活跃集合，按物理顺序的连续 runs $=|S|-\sum_{\text{邻接 }e,f}\mathbf1[e,f\in S]$。训练按 K8 共现 bitset 选邻接（从最小 ID 开始，每次加到训练收益最高的一端，平局右端/小 ID，若不赢原 ID 顺序则 fallback）；固定 L5 原设备分派在 test 的假想 runs **940,082 → 711,665（−24.30%）**。这是**run count，不是计得的 cache miss、DMA 或 latency**：原 L4 就不逐 resident panel DMA；HBM 字节与触达专家数不因此减少。收益可能来自描述符/页局部性、CPU CCX 地址亲和/更少 copy submissions，分别测 LLC/TLB/actual H2D/TTFT。若需要跨过一个未用 panel 才并包，VII 单个 hole 就付约 **257 µs** 孤立 copy 参考及 DDR 字节，除非已测可少的启动/等待抵得上；K8 不先默认搬空洞。大 prefill 才容易打包连续 2/4/8 个**真要读**的 panels。静态 ID 保存到 manifest；恢复原逻辑专家 ID 和数值聚合顺序做 parity。

## 3. 32K–128K Prefill：大块复用权重、小块守住因果

### 3.1 450–575 是校准起点；每个 expert 的 m 和尾站决定是否上传

[R1 Wave 4](R1-wave4-prefill-and-hipgraph.md#12-交叉式与可复算数值) 的 **450/575 tokens** 是均匀独立路由、L2 W4A8 仿射拟合与 VII 14.1751/11.8 GB/s、全流、无额外开销且计算藏在 copy 后的交点；**不是实测**。用 §1 W4/FP32 端点拟合，CPU $a+s m$，VII 每 panel DMA $d=b_e/\beta_1$、GPU $g(m)$，双缓冲均匀稳态近似 $\delta+\max(d,g(m))$。纯 copy、$\delta=0$ 时 $m>(d-a)/s$ 为 **14.35/18.31**，均匀条件均值 $(B/32)/(1-(31/32)^B)$ 首过的 B 为 **460/587**。严格轨只传原 INT4+scale，不先解压 BF16/FP16 再搬。改 activation 精度、算术/归约树必须独立验。

真实 $m_e$ 不齐，**部分卸载可赢，即使全流输**。在本层真 router/latent 完成后，每个 cold job 要么留 CPU grouped、要么给 VII（不复制两份求更快）；G0 留主干/自有 hot。候选分配 $x$、VII 拷贝顺序 $\pi$ 的目标是
$$
T_\ell(x,\pi)=S_\ell+\max(T_{\rm CPU}(1-x),T_{\rm VII}(x,\pi;\mathrm{hot}),T_{\rm G0,hot},T_{\rm DDR},\ldots).
$$
真实 release/return/join 加到事件图，$S_\ell$ 只取证实串行的阶段。每 panel 读一次、pageable bounce 为源读+staging 写+DMA 读时，DDR 摊销至少 $[b_e|E_\ell|+2b_e N_{\rm bounce}+B_{\rm act}+B_{\rm I/O}]/\beta_{\rm DDR,mix}$；**CPU 与 VII 仍共享 DDR，直接送卡也不消掉原 $b_e|E_\ell|$**。空载 46.44 与 14.18 不能同时发给各自满载；测混跑和指令。

**VII 两槽、两流、有限生存期。** 第 $i$ 个 batch 复制时长 $d_i$、计算 $g_i$、输入就绪 $r_i$，排序固定、显式独占资源时：
$$
H_i=d_i+\max(r_i,H_{i-1},G_{i-2}),\qquad
G_i=g_i+\max(G_{i-1},H_i)
$$
（零/负下标补 0）。DMA done 才释放 host staging，compute done 才覆写 VRAM slot；输出回传/buffers 另 lease。VII resident 热任务要排入同 compute queue；可与 weight DMA 重叠，不把它移出成本。均匀 n jobs 的确切时长 $d+g+(n-1)\max(d,g)$：有 fill/drain。先试 2/4/8 真连续 panels 一组，2 槽×4 experts **27.84 MiB/device** 的权重 scratch，另计 host/activations。给定少量 jobs 枚举 assignment+order 用上式/DAG 得有限问题最优；386/396 jobs 先用 CPU saved work、VII 增量、DDR credit 排队再做小 swap，不能用一个 $m$ 阈值冒充全局最优。

**算例说明别在全 CPU 与全流中二选一。** B=512，386 cold experts 都 $m=16$，W4/FP32 CPU 拟合，VII 有效 1.0 TFLOP/s（计算 **226.49 µs/panel**），无 resident/AIO/返回，DDR 共用校准另取 max。全 CPU **107.690 ms/层**；14.1751 GB/s 双缓冲全 VII **99.606 ms**，联合枚举把 **200** 给 VII、186 给 CPU，理想 **51.892 ms**。若 11.8 GB/s，全 VII **119.610 ms**（输全 CPU），但 183/203 的理想 split 仍 **56.825 ms**。不是 measured speedup 或 TTFT；增加 hot/传输/staging 或真实 $m$ 分布立即改变答案。

### 3.2 B 负责权重复用，Q 负责因果和 SRAM；先过 128K 容量

[L4 ¤Target¤](../../engine/target/target.cpp#L243) cap **4096、append≤8**，[L2 Plan](../../engine/kernels/moe.hpp#L33) 也拒绝 >8。L3 的 128K 实载不等于已有长 prefill writer。不能用现 CLI 声称已支持 32/128 Ki，也不能把长提示切为 8 行反复重扫权重。相位计划：

1. **按层处理 contiguous supertile $B$。** 先扫 512/1024/2048，与 256 对照。层内用较小 causal query tile $Q=32/64/128/256$，投影/sparse select/MLA/封存 group；本层 B 个 post-attn rows 产出后，按真 routes 将同 expert 的全部 $m_e$ 归并，复用一次 packed panel。让大 B 负责重量复用，而不是每 Q 再构造一次冷 expert table。m 大时仍分小算术 tile，以同 stripe/CCX 重用；结果回原 row 并按 canonical merge。新 plan 要支持 ragged counts/route indices，不假设扩数组就能让现 kernel 高效。
2. **真 SWA/DSA 窗。** 若先预写 Q 个 keys，再算最早 query，需要至少 **$512+Q-1$** 个活跃 ring slots（历史足够长时），或将旧窗与暂态独立。520 ring 不是 1024 行预写缓冲。DSA 只 rank 严格更早的完整 4-token groups，当前组只展开本 query 合法的 1…4 行。批 Q×keys、保序的 exact top-511：每 tile 取同 comparator 的 top-511，合并后再 top-511；未进本 tile 的项有 ≥511 个更优，不可能进全局。避免写全时间×历史 score 矩阵，使用原 sink、原 KV/IndexPool 精度与 ties；FP32 次序变化须重新对拍。[FlashAttention](https://arxiv.org/abs/2205.14135) 只作 IO-aware exact tiling 参考，不外推其速度/算法 precision。
3. **空间与 TTFT。** streams 4×3072×FP32 是 **48 KiB/row**；B=512/1024/2048 单份 **24/48/96 MiB**（双份 48/96/192），未含大 Q 的 KV ring、latents、mid/part/scratch、hot arena。照搬 L2 在 B=1024 的 mid+part 就 **192 MiB/device**，需 ragged lists/按 wave 合并，不三站全复制。整个 32K/128K layer-major 单份 streams **1.5/6 GiB**，不能暗算进两卡余量。最后一层只需**最后一行 prompt 的 lm_head**出首 token（除非 API 要 prompt scores）；若全回 logits，32/128 Ki 仅 D2H 就 **15.838/63.351 GB**。不削后续 verifier 所需 logits。首 token 和接入 DFly 前的 re-layout 独立报告；第 2 token 的 stalled ITL 不能隐瞒。
4. **Engram 生产者与资源优先级。** 已知完整 prompt，就可提前 hash 1/11/21/31 层所需 n-grams；按同 table/4 KiB page 合并 AIO，记录原行 offsets/顺序，计算 query gate 仍等本层 streams。有效行 96 BF16=192 B，4×16 lookups/token，32/128 Ki 逻辑 **0.403/1.611 GB**；不去重且每 lookup 一 4 KiB page 为 **8.590/34.360 GB**，跨页另加（R1 均匀原表约 4.69% 跨页）。L3 的 64 行 ready p50 **488.487 µs**；串行外推 32/128 Ki **16.01/64.03 s**（用 L1 另一个 611 µs 则 **20.02/80.08 s**），不是混载真实 IOPS/TTFT。显式 layer/chunk/epoch lease、按 deadline 的 bounded AIO，独立 worker/消费事件；NVMe/X570、CPU DDR 与 warm H2D 竞争就压后台队列，先救最早将阻塞的 Engram/CPU。
5. **128K 严格容量不够就明确换 tier。** §1.3 `同精度` 预算连无 DFly 仍缺 ≥225 RAM panels（带 DFly ≥575，未含额外 scratch）。一种保真解是**显式 SSD packed-weight backing**，挑可留冷的原字节，按 layer/supertile 做有界读、只缓存真要用的 panels；不要靠 OS page cache 赌命中。128K 在 B=2048 有 64 个块，若 225 个 SSD panels 每块全触达，多 **52.55 GB** 读（要校准并发 Engram，不是免费），比随机召回的 DSA KV 放盘易调度。若无此 tier 或其它实证字节释放，**严格 L4 FP32 128K 是 blocked，不默认降为 BF16**。L3 128K BF16 可作为独立参考/质量轨；扩大 Q/weight slots 后再做物理装箱，不复用短 verify 的 64/32 MiB scratch 假设。

### 3.3 两个量级检验与 TTFT 求解

**冷权重重复扫。** 为与 R1 可比，用 L3 32/128 Ki 的冷容量参考 **386/396**（不是 §1 的 FP32 布局）。均匀独立路由，每层每 supertile 触达 $C_{\rm cold}[1-(31/32)^B]$，每 panel 一读，不假设跨块留存。下表 DDR 列是全部冷逻辑字节/L1，VII 列是假设**全流**的纯 H2D，不与 DDR 列相加；实际混合只发一部分。

| B | 32 Ki 逻辑 TB / DDR s / 全流 VII s | 128 Ki 逻辑 TB / DDR s / 全流 VII s |
|---:|---:|---:|
| 256 | 7.391 / 159.13 / 521.39 | 30.329 / 653.02 / 2,139.60 |
| 512 | **3.696 / 79.59 / 260.77** | **15.169 / 326.61 / 1,070.12** |
| 1024 | 1.848 / 39.79 / 130.39 | 7.584 / 163.30 / 535.06 |
| 2048 | 0.924 / 19.90 / 65.19 | 3.792 / 81.65 / 267.53 |

这是 no-prefix-hit 的流量模型，没有算真 rank、算力、NVMe、bounce/launch，**不是 TTFT**。它解释为什么 512→1024 先近乎减半权重重扫，再讨论 450/575。反过来大 B 不减少真 expert 算术：32K/128K 所有 activated expert 三投影约 **304.29/1,217.16 TFLOP**，均匀上述 cold fraction 约 **229.41/941.40 TFLOP**。如果只省读却不把大 m 的 compute 调到非瓶颈站，81.65 s 仍可能远不够。真实 prefix cache 命中另报 warm-prefix，不与冷提示混算。

**长 DSA 的另一格。** 长度 $n=4G$，每 query 之前完整组有 $\lfloor p/4\rfloor$ 个；前 2048 queries 全收回、不必 rank。若之后逐组 exact 评分，12 层 pair 数
$$
12[\,2G(G-1)-2\cdot512\cdot511\,].
$$
32 Ki/128 Ki 为 **1.604/25.763 十亿 group-query pairs**；16×128 dot 取 4096 FLOP/对约 **6.57/105.52 TFLOP**，不含 pooling、选择、head 权重/缩放、softmax。这是这条 exact 算法的工作量而非普适下界/时间。逐 query 逻辑扫 BF16 groups 约 **410.7 GB / 6.60 TB**（FP32 ×2），Q×key tile 与 exact hierarchical top-k 减物理重复，而不是删掉需要参与的历史。SWA 捕获边数每层 $512n-512\cdot511/2$，线性。L4 短 DSA index 那 1.239 ms 从未测到此 rank；L2 单 query 选组也不能乘到整 prompt 充当实测 TTFT。

**求解并复验。** 先按同机校准 $d_e,g_e(m)$、CPU $c_e(m)$、混 DDR/AIO 及 Q-scale 真 attention/rank，固定一个小网格和内存上限。对连续超块 $[i,j)$，给每层以实际 routes 的主动负载，在既定预算下搜索 VII subset/双缓冲顺序（小例精确枚举、真实规模以 exact delta swap 验证局部胜负），取完整 max-plus 代价 $T(i,j)$. 强制超块 barrier、固定 layout/不跨块 AIO 时，prefix 已提交状态仅取决于 $i$，有限网格的最小 TTFT 为
$$
F(j)=\min_{i<j,\ j-i\in\mathcal B,\ {\rm fit}} [F(i)+T(i,j)]
$$
加最后单行 head 和必要 host 回执，末块允许实际短长，不 pad 假 token。跨块 AIO/流水的方案需带 lease 与站 ready 时刻进状态，不能先于这条 DP 再凭空扣重叠。真实未来 route 未出前只能用 offline oracle 或在线更新估计，非全局最优保证。生产顺序 **有界 AIO ahead → owner 小 Q 因果 producer → 同层真 routes → G0 hot || CPU grouped || VII resident+双缓冲高 m → canonical merge → 下一层**。

**前线验收。** 冻结同输入权重/语义/route，先 B=512/1024（及 256/2048 对照）和 m=1/3/5/7/8/16/32/64，对照 all-CPU、VII 单/双缓冲、hybrid，分别 Engram off/on，记实际驻留/页/PCIe bytes、GPU/DDR p95、flow fill/drain、CPU 物理核占用、P99 workspace。先做短 2K/4K、SWA wrap、DSA 2048/2049 rank 与部分组/回滚；再定 32K/128K TTFT，分 warm-model、cold-prefix、首行已采样与首次 decode ITL，附 peak RAM/VRAM 和首个 parity 差。触发现有 GPU/watchdog、MemAvailable guard 不削/绕过，不报截断。**本轮无 GPU；所有前线执行需现有保护和适当时窗。**

## 4. CPU 复算入口

下面只复算 FIFO 双槽及 toy 分工；不导入 GPU，不模拟真实 L4 kernel。共激活分析只加载已取证的 2.95 MB route IDs，在本地按 L5 train/test 与精确 per-layer bitsets 执行，§2 给出完整修约和 tie-break 规则可重复。

```python
from math import ceil

PANEL = 3_649_536


def two_slot(copy_ms, compute_ms, release_ms):
    assert len(copy_ms) == len(compute_ms) == len(release_ms)
    H, G = [0.0], [0.0, 0.0]  # Logical H[0]=0, G[-1]=G[0]=0.
    for i, (d, g, r) in enumerate(zip(copy_ms, compute_ms, release_ms), 1):
        H.append(d + max(r, H[i-1], G[i-1]))
        G.append(g + max(G[i], H[i]))
    return G[-1]


def strict_core(n, q=8):
    # F32 causal DSA groups/12 recent tokens and SWA ring.
    return 4*(12*n*576 + 30*min(n, 512+q)*576 + 12*ceil(n/4)*128 + 12*12*128)


def split_512(pcie=14.1751):
    experts, m = 386, 16
    s = (2788.787-1323.137)/(16*7)
    a = 1323.137/16-s
    c, d = (a+s*m)/1000, PANEL/(pcie*1e6)
    g = 14_155_776*m/1e9  # 1.0 TFLOP/s, ms
    common_ddr = experts*PANEL/(46.4443*1e6)
    return min((max((experts-j)*c, two_slot([d]*j, [g]*j, [0]*j), common_ddr), j)
               for j in range(experts+1))


if __name__ == "__main__":
    for bw in (14.1751,11.8):
        print("Toy wall ms, VII jobs:", split_512(bw))
    print("128 Ki F32 core bytes:", strict_core(131072))
```

**本轮复核。** 16 个 L4 profile 桶与 normal 总时钟逐项取原 JSON；对照 L5/hash 锁定 trace 复现 41 层 held-out cold union、控卡量的 train/test 共激活试验、slot 与 TTFT 账。上面 Python 已执行：320 个独立双槽事件模拟、7 个 undersized SWA ring 负例、256 个含平分的分块 exact top-k、128 个静态覆盖/连续 runs 穷举或对照。它们不证明 HIP 事件、kernel/timing 或长 prompt 质量已过。

**交接。** L5 合并前核上述版本/recapture，先 static block8 的真 re-budget，再用成对请求测 mask/cluster；L7 先正常时钟的 async+batch MLA+state parity，再 adaptive V；L2 的 unpadded K≤8 与大 m FP32 grouped 分开消融；prefill 独立推进 32K 可装箱 causal writer，128K 严格 spill 或 BF16 轨另批。仍缺 L7 same-clock breakdown、L6 rollout 接受/真实 union、混 DDR/PCIe p99、长真实 prefill traces/TTFT。按 Charter 写 lane ledger/Scoreboard/Graveyard，不把研究算例填成 GPU 里程碑。

## 公开来源

- [KaHyPar：hypergraph partitioning 的 cut-net / connectivity](https://kahypar.org/?ref=graphusergroup.com)。
- [FlashAttention：exact attention 的 IO tiling](https://arxiv.org/abs/2205.14135)。均为方法对照，不作同机测量。
