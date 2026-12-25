# R1 Wave 9：target/runtime/core 奇偶审计与复机集成手册

**范围。** 先审 `main@4500962`；中途 `46d7b1a` 合入 L10，故报告又复查 `main@80898be`（L13 brief）和交付前的 `main@59ff2b5`（L11 合入）。后者增 `bench/`、`engine/vision/`、台账/文档，不改上述 target/runtime/core 路径。SWA/DSA/Engram/loader 的证据沿用，drafter、driver、服务按合并后的源码判定。L7–L11 用提交快照复核，不把未提交内容算作可发布代码。依据 [L0 数值规范][spec]、[oracle 主入口][oracle]、[Scoreboard][score]、[Graveyard][grave] 与各 lane 台账。机器仍是 Ryzen 3900X / 约 60 GiB DDR4 无 swap、RX 9070 XT 16 GiB + Radeon VII 16 GiB、NVMe RAID0、Hy4.1-flash-INT4。**本轮零 SSH、零 GPU、零推送、无模型运行或 Linux/HIP 构建；命令均是现场 runbook。**

**先看三个结论。** 现有 target 的 **SWA 是线性 KV，不存在已发生的 512 槽覆盖**；直接移植 L9 的 512 槽环会引入 Wave 3 缺陷。DSA 封组/可见性和 Engram 末两 ID 在现有串行请求的成功路径上符合规则。**L10 已在源码层接通快 drafter 并修正 post-norm 和短选行，GPU parity 与 AL 尚未验。** 仍需优先关闭 57 GiB 硬守卫、非有限值漏检与事务失败隔离。另在本地实跑当前 `compare.py`：**5 行有序 Top‑5 都错、集合仍全对，旧门仍通过**；不能把打印的 ordered 统计当成硬门。

## 1. 缺陷与修复表

`B` 为已确认的源级行为（有一项已由 L10 修复）；`I` 为进入统一引擎时必须封住的接口/移植风险，不宣称在当前 5-token fixture 或 L7 实测触发。标 `P0` 的项在 GPU 验收前关闭；`P1` 随同一集成提交加 discriminator，不靠放宽门槛通过。

| ID | 定位与裁决 | 同一集成周期的修复 / 反例 |
|---|---|---|
| **B1 · L10 已修，GPU 门未验：pre-norm / API** | `4500962:engine/target/spec.cpp:57–64,98–102` 是旧 `TargetPrefix` 调用且取 `collapsed`，`4500962:engine/runtime/dfly.hpp:25–36` 当时无该重载。**现在** [engine/target/decode.hpp:39–50,129–145][target-hook] 默认取 `c.hidden+(c.k−1)*width`；[engine/runtime/dfly.hpp:20–32][draft-api] 和 `engine/runtime/dfly.hip:312–325` 接 FP32 view，只在 GPU0 转 BF16 并 gather 被选行，保留训练的 `hnorm`。和 L0 `oracle/run.py:55–63` / [oracle/extensions.py:9–21][oracle-draft] 一致；不是重算 target norm，也没有另驻整份 BF16 KV。 | L13 以这条桥为基准，别重写或回退成 pre-norm。把 `end / epoch / dtype / rope_next / device` 和 producer→draft fence 纳入 handoff。真权重同 anchor 对拍 fusion、5 层、LC top‑k/置信度，再测净 AL；`HY4_PRE_NORM=1` 仅作负对照，不以 2.85 硬判，也不把历史 L6 合成 7/7 当集成证明。 |
| **B2 · P0 RAM cap 漏接；VRAM guard 只测了装载终点** | [engine/target/main.cpp:290–324][target-budget] 默认 `Budget` 无 `host_limit` 赋值，L9 `04b1699:engine/prefill/main.cpp:107–122` 同样漏设；[engine/core/tier_loader.hpp:102–109][budget-h] 默认 `SIZE_MAX`。`engine/core/tier_loader.cpp:69–73,292–314` 守 payload + staged bytes 和 live `MemAvailable`，与固定 cap 不是一回事；target/cache/draft 在 `Model` 之后才建；`serve` 在 `main.cpp:321–325` 直接返回，无 CLI 的 `Monitor::report()` 终态验收，Python `engine/server/backend.py:19–28` 的 ready 只核 capacity。只有 [engine/runtime/cache.cpp:29–42][cache-budget] L3 路径显式 57 GiB。 | target、prefill、server 统一钳上 **57 GiB（61,203,283,968 B，含 reserve）**，主线保留 2 GiB、L3 保留其 1536 MiB 的历史配置。预算器先算对齐后的实际 arenas、pinned、AIO、页表/元数据及并存 runtime，再用 live RAM/cgroup 和两卡物理/HIP min 做阶段预约；`ready` 后重核 VRAM reserve。保留 L9 分层 VRAM 定额；**别照搬 BF16 `RuntimeBudget` 到 FP32 target**。测试 cap、cap+1、live 低水位和 late runtime reserve。 |
| **B3 · P0 AIO/HIP 出错不等于可回滚会话** | [engine/core/engram.cpp:73–86][core-aio] 的短读/致命错误会销毁 AIO context；[engine/runtime/engram.cpp:59–77,125–150][engram-io] 异常留在 future，下一次 prefetch 或 gather 可再失败，早先层已可能排了新工件。`engine/target/target.cpp:331–343` 仅缩回 history、抛出；`engine/target/routing.cpp:162–181` 两卡可能仍有已提交工作。当前 CLI 错误退出；L10 `engine/server/worker.hpp:38–53` 只在完成 append/rewind 后 ACK，`backend.py:52–73` 需 `done 0` 或关掉失败 worker。这是已有 fail-closed 组件，不代表任意 GPU 错误已完成排空。 | 未排空前不复用 slot、pinned buffer、cache 或请求；错误当轮标 `FAILED`，停止投件，等待/回收 AIO 与两卡 event 后销毁或重建。不能证明设备停 DMA 时该 worker 失败退出，不在进程内重试。注入某个中间 Engram 站短读、投递后 H2D/D2H 失败或取消，下一请求要么干净重建，要么 fail closed。 |
| **B4 · P1 logit 非有限值可漏过，正常有限行不改变 argmax** | [engine/target/decode.hpp:79–83][spec-guard]、`engine/target/main.cpp:92–105` 只查 `max_element` 的赢家，`engine/target/main.cpp:350–361` 的 `decode` 连赢家也不查；`[2,NaN,1]`、`[2,1,-Inf]` 的赢家都有限，不能证明整行有限。`engine/target/routing.cpp:70–81` 查 sigmoid+bias 后的 score，原始 ±Inf 可被饱和掉；同理 DSA `engine/kernels/indexer.hip:71–84,127–131` 不是非有限值拦截器。 | 共用一次遍历的 finite+argmax（平分取小 ID），在**发布和提交前**拒绝非有限；设备侧可聚合一个错误位，故障调试定位层、行和值。归一化、QDQ、ReLU 之前加审计探针，不用 clamp 当纠错。逐入口喂 leading/trailing NaN、±Inf 与正常 exact ties，错误不得出 token/完成状态。 |
| **B5 · P1 现有 golden 驱动的 ordered 门有空洞** | [engine/target/compare.py:10–24,60–89][target-compare] 统计 `top5_ordered`，只对 `top1`、`top5_set` 硬判。L7 历史“ordered exact”仍是那次数据的事实，不是脚本承诺。同脚本只抽到 `L0..2` 和 `L1` Engram，不是所有长边界的证明。 | 在指定 L0 fixture 硬判 ordered Top‑5（冻结稳定 tie 策略和 margin），同时保留 exact discrete、finiteness、abs 与相对误差门。L11 的 `495723d:bench/parity.py:39–63` 已有稳定 ordered 判，移植契约而不是只打印。在真正 `compare()` 中翻转近并列 rank 的负对照见 §2.4。 |
| **B6 · P1 固定 checkpoint 的语义未完全绑定** | [engine/core/safetensors.cpp:135–159,249–313][catalog] 验证格式、布局、量化权重组、Engram 站点/专家数；没有绑定路由 gain、clamp、SWA width、DSA 站点、sink/gate 模式、RoPE 与 Engram seed/pad 全部语义。`engine/target/target.cpp:33–43` 按 sink 形状+总数分 12 个 DSA，不能识别交换两层的同计数配置。现有模型常量与 L0 匹配，**不是当前 checkpoint 的 gain 错误**。 | 第一版沿用 L0 的已审计 config/layout 指纹或逐项断言合法值和层位；加载前匹配 `routed_scaling_factor=3.998`、routed SwiGLU 10、window=512、预期 DSA taps、sink/gate、norm/rope/Engram 约定。换 config 值但维度相同必须拒绝，不隐式支持变体。 |
| **B7 · P1 DFly 有两处 nonfinite 漏报，L10 合并后仍在** | `engine/runtime/dfly.hip:88–95,276–292` 的 confidence 写入不设置 `invalid`，`collect` 只查该位；NaN 置信度在 `engine/runtime/hybrid.hpp:206–213` 会缩路，而不报 draft API 失败。[engine/runtime/draft_mla.hpp:153–185][draft-mix] 虽将未来 slot 的 p 置零，mix 仍做 `0×NaN`；`engine/runtime/quant.hpp:40–44,58–63` 的 `fminf(abs(NaN)/scale,448)` 又能变回有限码（软件 A8、LC）。对有限 key 的 mask 规则本身没变。 | mix 按该 slot 的因果 n **不消费未来 V**；对实际消费的 Q/K/V 及进入 QDQ 的值合并 finite 错误位，confidence 也接 `invalid`，按请求安全退出或明确 target-only 降级并记账。独立对照：只坏 confidence bias、只坏所选 latent、只坏未来 V，固定同 prefix，A16/A8 两档、两卡读回 error；不能只查最终 logits。 |
| **I1 · P0 SWA 环不能直接换模数** | `engine/target/target.cpp:24–47,174–216` 现在一次在**线性**区间写 K 行；`engine/target/ops.hip:71–85` graph K1 也按绝对位置写。L6 `engine/runtime/cache.cpp:10–12,132–149` 用 520 slots；L9 `04b1699:engine/prefill/engine.cpp:30–64,188–225` 则先 gather 旧窗口+当前块到 staged，再 commit 整块。 | 解码采用 520 槽或独立 tentative overlay，按 commit/abort 可见；bulk prefill 保留旧窗口直到所有 query 用完。用 `P=512,K=8` 负例锁死 7 行覆盖，并覆盖跨物理环的**写端 scatter**、graph position 和读端取模；先 eager 正确，再启图。 |
| **I2 · P0 DSA + DFly 是两种视图，不可共用一个含糊指针** | [engine/target/target.cpp:146–216,346–354][target-dsa] 在绝对长度 `>2048` 逐 query prune；在短前缀用 null 表示 dense/full。`4500962:engine/runtime/draft_mla.hpp:45–68` 的 null 曾压空，**L10 已改**：[engine/runtime/proposal.hpp:14–28][proposal-h] 对长缺选行拒绝，[engine/runtime/draft_mla.hpp:45–74][draft-select] 在短 null 生成 `[0,end)`。`engine/runtime/cache.hpp:39–51,67–85` 的 Cache producer 仍须填选行；`compact` 不拒重复 ID，L0 正常 producer 不会生成它，但外来/陈旧快照须封口。`Capture` 的 scratch 仅限最后 append/rewind 所保行，不能当任意时间点 checkpoint。 | 显式 `FullPrefix(end)` / `SparseRows(ids,valid,end,epoch)`，核验唯一、因果、同 epoch，同一次 commit 的 post-norm 和每一 tap；不让空指针或未初始化 selection 代表“我猜是短前缀”。第 2048 行之后按平面真实绝对 ID；若将来扩到理论 1M 上限，候选器仍内部算 7 queries，临界 `rope_next>1048576−7` 时走 target-only，不仅缩 verify width。测试 `P%4=0..3`、2047/2048/2049、fill→reject→不同 token 重新 seal、K=1..8 等价。 |
| **I3 · P0 多模态 Engram mask 与数值档不可省** | [engine/target/memory.cpp:54–101][target-engram] 当前只支持 unpadded 文本，未消费 `Rows.live`，而 `engine/runtime/engram.cpp:131–140` 会查 mask；若开放图片/视频/PAD，全零 lookup 行仍会经带 bias 的投影被 `inject`。`engine/runtime/residual.hip:16–48` 是另一条 native BF16 Engram（无表行 QDQ，key/query ε 为 `2^-7`），不能代替 L0 F32/QAT（`2^-23`）。 | 独立接 `live` 到实际 `inject` 和 trace；屏蔽当前位置残差**必须零**，但 raw ID 仍推进 last‑2。保留系数、bias、QDQ/ε profile，不能用 L3 standalone bit-exact 代替 L0；PAD 中间插入、同 token 不同图、拒绝/重试后第一合法 token 分层对拍。 |
| **I4 · P1 归约顺序和精度是模型 contract，不是名义公式一致就过** | L0 `oracle/text.py:149–173` 按专家 ID 升序累加；[engine/target/routing.cpp:137–193][route-merge] 在每 tier 内排序，再 `(GPU1+CPU)+GPU0`，GPU lane FMA、CPU 归约不同；不保证跨 placement 位等，也不证明真实 logits 已错。`engine/target/target.cpp:107–117` target FP8 走解码权重的 FP32 激活；`routing.cpp:53–54,169–170` 传 `rounded=nullptr`。 | 以 L0 **f32** 为现行目标，单列 A8、BF16 cache、panel、高速路径；路由必按 ID 对齐、compare near ties/边界 margin，再看 logits。若切 placement 改离散结果或过容差，保留 per-route partial 的 ID 顺序参考归约定位，禁用问题路径而不是一律改成 A8。 |
| **I5 · P0 L9→decode 交接和 `all` gate 尚未存在** | `634370b` 记录 L9 离线验证但实机 0 次；L9 `engine/prefill/engine.hpp:4–17` 只返回 logits，`bench.py:138–181` 按层间隔传 iHC 文件，不导出 target decode 的完整状态，也不做 verify rewind。L11 `495723d:bench/__main__.py:21–65` 是几个独立命令，无 `all`。 | 明确同一版本的 handoff / 物理 vs RoPE 位置 / 双端所有权。不能用 L9 `recall_at_1` 等于 decode 或 live recall；每级必测项与退出码齐全才发布“集成通过”。命令见 §3。 |

## 2. 核心边界与证据

### 2.1 SWA-512 与提交长度

- [L0 SWA mask][oracle-attn] 在 query `p` 读取 `[max(0,p−511),p]`（含自己）。令进入验证的已提交长度 `P`、新写 `K`，则 `engine/kernels/mla.hip:39–54,140–166` 的每行长度 `L=P+K−(K−1−b)=P+b+1` 给出相同 mask。`Target` 最大 context 4096，`p%capacity` 在当前线性区间恒等；graph 只 K1 SWA，按 `a.position` 取绝对行，按 `ceil(min(L,512)/64)` 选择 tiles（`engine/target/target.cpp:49–88,272–278`）。`rewind(n)` 只改变逻辑长和最后 capture 行数，旧 KV 没被覆盖，后续同逻辑位重写即可。
- **反例，不能略过。** `P=512,K=8`，预写 `[512,520)` 到裸 512 环会撞 slot `0..7`。首 query `p=512` 应读 `1..512`，旧 `1..7` 已失；`C=0` 完全 abort 旧 `0..511` 更丢 **0..7**。L6 的 `W+B=520` 刚好容纳完整旧窗+8 tentative 行，`captures=9` 恰好保旧选行+8 新行；只有上限 8、单活动事务、正确事件次序才成立。Prefill 一次 B=128/256/512/1024 不能用 520 槽假装安全，先 gather 加 staging 或细分 commit；写端跨槽用分段/scatter，不只改读取 modulo 和 HIP graph 参数。[Wave 3 覆盖反例][w3]
- [engine/target/decode.hpp:121–176][acceptance]（历史 `4500962:engine/target/spec.cpp:90–123`）的验证输入是 `[anchor,d0,…]`，返回 logits 的第 `b` 行预测**下一个** token。匹配首 `A` 个草稿时提交 `C=1+A` 个输入行（已吃 anchor），发出 `A` 个草稿+一枚 target correction/bonus；最后发出的 token **尚未**缓存。首槽错 C=1，全拒绝/取消的事务 C=0 是接口级 abort，不是发 correction 的 greedy 拒绝。EOS、最大输出长度和末枚无 KV 不能改成“总把输出整个 append”。强制拒绝、部分、全中、提前 EOS、取消、二次续跑均要与独立逐 token target 对拍。

### 2.2 DSA IndexPool：封组不等于对该 query 可选

- [L0 DSA 规范][spec-dsa]：4-token group 作 gated pool，RoPE 用该组**首行**。`P` 为 block 前长度，`E=P+K`：`first=floor(P/4)`，只写 `floor(E/4)−first` 个已封组；下轮回到 partial group 时从同样 `first` 重算，不使用旧的 tentative pooled key。[`index()`][target-dsa] 先写本批逐 token key 再封组，物理上存在更后的已封组，不代表 query 能读它。对 `p` 仅 `g < floor(p/4)`，按权重和 ReLU dot 选至多 511 个历史组，再补自己的 `p%4+1` 行；即使 `p%4=3` 已封组，**自己的整个组也不进历史排序**。`engine/kernels/indexer.hip:138–150,193–224` 使用 `(tokens−1)/4`。L9 版 `select_tile` 计算一批共享 stride，但每 row `tokens` 用独立偏移，不能换成 tile 最后一行的 `tokens` 给每行。
- 零基 query `p=2047,2048,2049,2050,2051,2052` 的有效行数 **2048,2045,2046,2047,2048,2045**。不要为凑满 2048 把未来行或拒掉的块尾加进去。若 `P=2047,K=8,C=1`，旧 row 2047 属 dense，后面 sparse selection 不得被 `capture` 看见；若提交到 2049 则正确取 `b=C−1` 的真实 sparse 候选。给旧 selection/pooled 页写 canary 来证明确实没有读到。
- L6 standalone 的 `engine/runtime/cache.cpp:45–80,118–159` 已有 12 token-key slots、9 tap capture slots 和 commit；header 仍要求 producer 写完每个可见字段。历史 [L3][l3] / `engine/runtime/measure.cpp:92–161` 检查合成 ring/last‑2/selection，L0 [oracle][oracle] 限 **1–16 tokens**。二者都不能证明长文本的数值准确。实际 fixture 要比 `tokens/index_k/selected` 和 attention，再比最终 logits；score 等分时 native 选较小组、L0 `torch.topk` 没约定相同 tie order，单测 tie policy，并另测 cutoff margin 正的真权重样本。

### 2.3 Engram、MoE 与 attention 常量

| 项 | 本轮判断 / 不能误改的地方 |
|---|---|
| **Engram last‑2** | `Target::append` 插入本次 K 个 ID，`Memory::prefetch` 从 `max(0,P−2)..P−1` 重建种子；每站 `Engram::prefetch` 按本批 raw ID 独立移入，因此 n-gram 只看自己及之前。成功 `rewind` 后下一批重新取截断向量的尾两项，没有额外滞留哈希。按 `docs/model_spec.md:161–184` 比四站 `{1,11,21,31}` 的 16 行地址/行顺序；不要把 `Rows.live` 当“从历史删掉”。成功路径 router 等待与末尾 wait 保住 stage，**新增异步/取消不是同一合约**。 |
| **`routed_scaling_factor`** | `engine/target/routing.cpp:70–88` **3.998**，bias 只参与 top‑16；gain 用无 bias sigmoid `p` 除 `(sum+1e−20)`；routed→加 shared→单 combine RMSNorm（`target.cpp:226–249`）。与 L0 公式一致。`F32` 浮点归约换顺序可变结果：合成已加权贡献 `[2^24,1,−2^24]` 逐 ID 加为 `0`，按 tier 合成可为 `1`；是真实算式差别，**不是模型观察的漂移**。 |
| **`swiglu_limit`** | `engine/kernels/moe_avx2.cpp:70–91` / `engine/kernels/moe.hip:43–51` routed 为 `SiLU(min(g,10))*clip(up,−10,10)`；`engine/target/ops.hip:88–91` 的 dense/shared 无 clip，才是 L0。接 L8 精确 m 或 L9 streamed panel 时，至少用 `g>10`、`g<−10`、`up>10`、`up<−10` 比 routed、shared 和 GPU1；不要全局换一个带 clip 的 SwiGLU。 |
| **`learnable_sink`、`gated_mla`** | `engine/kernels/mla.hip:69,94–114,117–146` 用 `1/16`，每 head 每 query 合并 softmax 时**只加一次** sink（零 V，丢权重不再归一），展开 W_V 后乘 sigmoid(gate)，再由 target o_proj→post norm。与 `docs/model_spec.md:112–140`、`oracle/text.py:101–142` 一致。fixture 用 2 个零 score、V=2/4、sink=ln2、gate=ln3（logit），输出应 **1.125**；重复 sink 或对有效 KV 再归一就不同。保留 FP32 attention reductions；abs/rel、top‑k 不等价于 bitwise，尤其近 ties。 |
| **57 GiB 与放置** | 用真实 L1 专家列字节数的 **30/86/396** 三 tier 方案，host payload + 12 staging + 2 GiB 为 **61,451,730,944 B**；live `MemAvailable=59 GiB` 仍可通过旧预算，固定 cap 必拒（超 **248,446,976 B**）。这是算例，不是新实载。固定模型 host stride 是页倍数；扩展布局/槽、COW、页对齐 DIO 仍须按真实字节计。主线 FP32 target 仅 `Cache` 的静态 payload：512 为 **53,772,804 B**，4096 为 **430,968,832 B**（约 411 MiB，不含 workspace/alloc 粒度/DFly）；给 VRAM 预算另留，不把早期 `Model` 采样当 ready 守卫。 |

### 2.4 本轮验证的边界

- **Python CPU 状态模型**，从本地源码常数和关键表达式校验后构造不同候选/位置 tag；365 组 `P,K`，线性 SWA / 520 环 / DSA / Engram 各 **1,604** 行；**1,969** 个 commit/abort 和同数 capture 位置，**1,963** 次重写后 seal / 续跑。负例：512 环首读失 7 行、取消后失 8；用 batch end 做 DSA 可见上限引入未来 2049..2053；不重新封组保留第 512 组旧值；让被拒尾部 `[18,17]` 污染 Engram，重试应是 `(91,13,12)`，不是 `(91,18,17)`。这不是执行 C++ 或 GPU；另独立的 CPU Engram 夹具核对四站乘子、180 个历史切点、1,203 个 BF16 行的 QDQ，未读真实权重。
- **实际调用 `engine/target/compare.py:compare()`**，文件 I/O 用内存 fixture，合成 5 行近并列 score：`top1=5/5, top5_set=5/5, top5_ordered=0/5`、`max_abs≈1.00e−5`、`rel_l2≈5.33e−6`，旧脚本成功返回；将第 5/6 名互换导致集合变动，脚本确实抛错。L11 的图像身份判定也用它的真实 `Plan.expand`/PNG 生成/裁决代码跑了轻量 fixture：同几何的两张图 **28** slots，同 token 摘要、不同图片摘要应通过；重复媒体、不同占位和伪造同 feature 摘要都拒绝。该夹具替身是像素解码与模板渲染，**不是 ViT 或图片问答**。
- **复跑新 L10 的现成入口**：`python -B -m unittest discover -s engine/server -v` **14 通过、2 跳过**（真实 tokenizer/template 和本地编译 CPU worker 可选项未配），含 loopback SSE、hold/ACK/cancel、坏 worker 退休。`python -B engine/target/audit.py` 从 L7 史料再得 **64/39=1.641**，条件式 full-width `64/35..64/29≈1.829..2.207`，不是 L10 的新 AL。L10 台账提供本 lane 先前的 offline C++ / HIP IR 结果，不等于本轮重验，也不等于 ROCm 10.2 link 或实机。
- L11 合入后，本轮实际运行 `python -B -m unittest -v bench.test_suite.GuardTests bench.test_suite.DecodeTests bench.test_wire`，**18/18 通过**。包括真实 CLI 对模型/二进制缺失返回 `BLOCKED`、历史账本重放、mocks 下守卫和 loopback wire；未执行本机目标或视觉塔。

## 3. oak-direct 复机手册

以下由现场工程师在授权窗口执行，**本轮未跑这些 Linux、Git 远端或 GPU 命令**。顺序是「取证 → 隔离并做 CPU canary → 发布审核后的 ref → 在同一 integration SHA 上串行验收」。遇 MCE/数据错误、GPU idle/内存守卫失败、超时或少测项即停；不扩大权限、不清日志、不放宽 guard。

### 3.1 先留上一启动证据（Linux，先于模型和压力）

```bash
journalctl --list-boots --no-pager
journalctl -k -b -1 -o short-monotonic --no-pager
journalctl -k -b 0  -o short-monotonic --no-pager
journalctl -b -1 -n 200 -o short-precise --no-pager
dmesg --time-format=iso
journalctl -k -b -1 --no-pager |
  grep -Ei 'mce|machine.check|hardware error|smca|ipid|edac|ecc|ghes|umc|synd|watchdog|lockup|thermal|aer|amdgpu|nvme' || true
ls -ld /sys/fs/pstore /var/lib/systemd/pstore /sys/devices/system/edac/mc
# 仅在已安装且记录可用时读；先审完整日志，再解码具体记录。
if command -v ras-mc-ctl >/dev/null; then
  ras-mc-ctl --status
  ras-mc-ctl --error-count
  ras-mc-ctl --errors
fi
lscpu -e=CPU,SOCKET,CORE,NODE,CACHE,ONLINE
for c in 9 10 11 21 22 23; do
  d=/sys/devices/system/cpu/cpu$c
  printf 'CPU %s SMT: ' "$c"; cat "$d/topology/thread_siblings_list"
  for p in "$d"/cache/index*; do
    [ "$(cat "$p/level")" = 3 ] && printf 'L3: %s\n' "$(cat "$p/shared_cpu_list")"
  done
done
```

`dmesg` 只看本次启动；`-b -1` 不存在不等于无 MCE。保存 boot ID、绝对/相对时间、APIC+SMT+L3 映射、`Bank/STATUS/IPID/ADDR/SYND`、微码、EDAC CE/UE、看门狗/NVMe/AER/GPU reset 与电源事件。SMCA **不是按 bank 序号猜 core**；缺日志记未保留。L8 首差随 9/11 的证据足以隔离，不足以给芯片定责。未解释的硬错误、9 核仍复现或 UE/再冻结 → 停业务、做硬件维护；不回 12 核碰运气。完整拓扑/只读取证见 [Wave 8][w8]。

### 3.2 双层绑核：先围栏，再 OpenMP

确认复机 sysfs 仍是 `i ↔ i+12` 且最后一个 L3 `9–11,21–23`；若不同，用当前 CPU ID 重建掩码。优先 10 核；10/22 未通过或要整 CCX 保守恢复时切 9 核，**两组掩码都排除坏核的 SMT**。

```bash
# 10 物理核；若选 9 核，改用下面两条注释里的 CPU 设置。
export HY4_CPUSET=0-8,10,12-20,22 OMP_NUM_THREADS=10
export OMP_PLACES='{0},{1},{2},{3},{4},{5},{6},{7},{8},{10}'
# export HY4_CPUSET=0-8,12-20 OMP_NUM_THREADS=9
# export OMP_PLACES='{0},{1},{2},{3},{4},{5},{6},{7},{8}'
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread
unset GOMP_CPU_AFFINITY KMP_AFFINITY
run_pinned() { taskset -c "$HY4_CPUSET" "$@"; }
run_pinned bash -c 'awk "/^Cpus_allowed_list:/ {print}" /proc/self/status'
# 已有 L11 文件和 Python 依赖时，从对应 repo 根执行一次短 canary：
run_pinned "$PY" -m bench.affinity --check
```

服务/正式验收必须另用 **cgroup v2 `AllowedCPUs=`**（或等价外层 cpuset）约束整个进程树；例如经现场批准、CPU controller 已委派时，在同一终端进入 `systemd-run --user --scope -p "AllowedCPUs=$HY4_CPUSET" bash`，检查 `/proc/self/cgroup` 对应 `cpuset.cpus.effective` 后再跑；不可用就用管理员配置的 scope，**不要只靠 `taskset` 启服务**。在 scope 内重新定义上面的 shell 函数。工作负载下逐 TID 核对 `/proc/$pid/task/*/status` 的 `Cpus_allowed_list`、实际 `sched_getcpu` 和 OMP worker mapping。`engine/target/main.cpp:21–39` 当前仍把 initial 和 places 求并集，L13 用 `∩ health_cpus` fail closed。

**不要信包装器表面上的 env。** 当前 L7/L10 `engine/target/run.sh:9–10` 和 `main` 的 `engine/kernels/run.sh:5` 覆写成 12/cores/close；L9 `04b1699:engine/prefill/run.sh:9` 保留线程数但覆写 places；L8 `a110ad5:engine/target/run.sh:12` / `engine/kernels/run.sh:5` 保留显式线程数和 places 但设 close。先让统一 wrapper 尊重显式设置，且 loader/辅助线程实际在 cpuset；没改的 wrapper 数据不能标“10-core throughput”。L11 `495723d:bench/affinity.py:36–62` 刻意设最多 **4** 线程，是健康烟测，不算 9/10 核验收。

在已核对的 L8 工作树，使用已构建的 CPU bench 走 `run_pinned bash engine/kernels/run.sh cpu moe` 和 `run_pinned bash engine/kernels/run.sh cpu moe-a8`，它们检验 scalar tolerance 与 `m=1..8` 路径（不选 `dual`）。L8 台账里的 240 次逐位复跑是独立复现，原 CLI 不保证输出每轮 checksum；验收另需 **固定输入/权重、每 mask/实现 ≥240 次 `mid/part/out` 完全相等**、比 scalar、同 stripe 单核和反转 pinning，记录首差 CPU、页位、温度和新 RAS。缺这个 fixture 就写未验证，不算通过。先后用 9/10 核同形状测 DDR 与 MoE；[Wave 8][w8] 的 44.12 GB/s 是**建议近饱和门槛**，不是已测 10 核数字。

### 3.3 健康后才发布：Windows 本地 Git，显式六个 ref

配置的 `origin` 是 `oak-direct:/mnt/z/aiproject/hy4-infra/hy4-infra.git`；本轮仅核本地配置/缓存 `origin/main`，**未探测远端**。发布前按 `git worktree list --porcelain` 在每个登记工作树检查 `git status --short --branch` 和 diff：请 lane owner 审核并提交需要交付的未提交文件，不自动 `add -A` 或 stash 其他会话。发现 `git diff --name-only --diff-filter=U` 非空、未结束的 merge/rebase 或工作树分属其他会话，先停，交由 lane owner 处理；本轮曾观察到 L11 合并中的 `SCOREBOARD.md` 冲突，未介入；分支负责人完成合并后复查未再见未解决项。不把实验台账的 `BLOCKED` 变成已通过。审计快照如下，实际发布以本节命令冻结的 reviewed SHA 为准：

| Ref | 快照 | 审计结论 |
|---|---|---|
| `main` | `59ff2b5` | L7、L10、L11 已是祖先，含 L13/L14 brief；L8/L9 的实现仍是独立分支。 |
| `exp/L7-spec-e2e-and-sync-kill` | `65a130e` | 已是 main 祖先；历史 paired traces，非最新 fast drafter。 |
| `exp/L8-hotset-and-panel-gemm` | `a110ad5` | 分支有 [L8 brief][l8-brief] 对应代码和台账（`git show a110ad5:control/ledger/L8-hotset-and-panel-gemm.json`）。61.09% 是 held-out hotset 命中；另有旧 CPU hot-only pilot，整合 L0/E2E `BLOCKED`。 |
| `exp/L9-fast-prefill-and-longctx` | `634370b`（代码 `04b1699`） | 台账明确 **0 次实机**；Windows AVX2/历史 dry run + device IR，不是 ≥300 tok/s、native link 或 decode handoff。`git show 634370b:control/ledger/L9-fast-prefill-and-longctx.json`。 |
| `exp/L10-dfly-al-audit-and-server` | `ff0f339`，`46d7b1a` 已合 | `ab881f5` 接线+服务、[L10 台账][l10]；本地 CPU/offline IR，未跑本机模型。 |
| `exp/L11-vit-and-bench-suite` | `632011f`（代码 `4e8e037`） | CPU Vision 与分项 CLI；缺模型/二进制时报 `BLOCKED`，setup 不计通过。`git show 632011f:control/ledger/L11-vit-and-bench-suite.json` 记录 Windows 同机 L0 64×96 各阶段 `max_abs=0`，但跨 host 的旧 oak golden 首差在 `vision_embed`；2048² 全 27 层超时、无最终输出，只有单独 block 0→project/scatter 测到 4160 features / 4162 positions。不能称 native/live QA 已通过。 |

仅现场负责人在确认可达、目标身份与 ref 没有非 fast-forward 更新后执行（PowerShell，下面冻结 OID，避免审核后有并发提交改变要推的内容）。远端 dry-run 拒绝、atomic 不支持或目标冲突就停，**不要强推或 `--all`**。

```powershell
$names = @(
  'main',
  'exp/L7-spec-e2e-and-sync-kill', 'exp/L8-hotset-and-panel-gemm',
  'exp/L9-fast-prefill-and-longctx', 'exp/L10-dfly-al-audit-and-server',
  'exp/L11-vit-and-bench-suite'
)
$refs = @($names | ForEach-Object { "refs/heads/$_" })
$expected = @{}
$specs = @(foreach ($ref in $refs) {
  $oid = git rev-parse --verify "${ref}^{commit}"
  if ($LASTEXITCODE -ne 0) { throw "Missing $ref" }
  $expected[$ref] = $oid
  "${oid}:${ref}"
})
$expected.GetEnumerator() | Sort-Object Name | Format-Table
# 核对上表为已批准的 OID；若未审核，停在此处。
git ls-remote --heads origin @refs
if ($LASTEXITCODE -ne 0) { throw 'origin unreachable' }
git push --atomic --dry-run origin @specs
if ($LASTEXITCODE -ne 0) { throw 'dry run rejected; inspect refs, do not force' }
git push --atomic origin @specs
if ($LASTEXITCODE -ne 0) { throw 'push failed' }
$actual = @{}
$advertised = @(git ls-remote --heads origin @refs)
if ($LASTEXITCODE -ne 0) { throw 'cannot verify remote refs' }
foreach ($entry in $advertised) { $sha, $ref = $entry -split "\s+", 2; $actual[$ref] = $sha }
foreach ($ref in $refs) {
  if ($actual[$ref] -ne $expected[$ref]) { throw "Unexpected published ref: $ref" }
}
```

Linux 侧用专用工程 worktree `git fetch`/核对已批准的 **integration SHA**，不要在运行中的 lane 切分支。上面发布六个 ref **不等于合并或验收**。按 [L13 brief][l13] 先接 L8 的单 owner map/panel（保留 packed+scales 一致归属；主线 `HY4_RANKS` 是列内排序，L8 `HY4_EXPERT_MAP` 是逐层归属，不同时启用两个解释器），再接 L9 prefill 状态 handoff，保持 L10 fast draft/原始 f32 parity 和已经合入的 L11 CPU Vision/bench；真正 Vision→target handoff 再独立接入。L9 与 L7 都改了 `engine/kernels/{fp8,indexer,mla}.hip`；合并必须保住 L7 的 `mla(...,K)` per-row 语义和 L9 `mla_tile`，不能以某一边覆盖。**Q8_0、热位重算、HIP Graph 和 Wave 8 异步冷装各放独立 A/B**，不把四项同时开启的失败归因给 AL。交接最少包含已提交 IDs/LCP、每层 SWA chronological suffix、DSA 全历史 latent/绝对 ID 与 index tail/完成组、最后两 raw IDs、最后 post-norm row/selection 和物理位置 vs RoPE 位置，且生产者已完成。交接后第一 decode round 与整条 K1、拒绝后重跑对拍，非 `out.bin`→`in.bin` 层间文件就绪。

### 3.4 联合基准：运行存在的子命令，按 gate 聚合

**没有现成的 `bench all`。** 下列 block 是发布候选的分阶段命令；只有 stage 1–5 全部有同一 SHA、同一配置和必要原始工件才称“mega-integration 通过”。可以在各分支先跑烟测，但不能拼成一个结果。路径按现场填写：`I` 为已批准 checkout 根，`PY` 为已有 venv 的解释器绝对路径（NumPy/h11/Jinja2/tokenizers；Vision 另需 CPU torch/Pillow），`RUN` 为新报告目录，`GOLD_DIR` 为 L0 的 `build-gold/`。不要自动安装或下载权重。统一 wrapper 已通过 §3.2 后，在 cpuset 内设置：

```bash
set -euo pipefail
: "${I:?reviewed integration checkout}" "${PY:?existing test venv}" "${RUN:?fresh run directory}"
cd "$I"
export MODEL=/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4
export GOLD_DIR=/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold
export PYTHON="$PY" GOLD="$GOLD_DIR/full.npz" HY4_GRAPH=0
unset HY4_PRE_NORM HSA_ENABLE_SDMA
mkdir "$RUN"
git rev-parse HEAD | tee "$RUN/commit.txt"
"$PY" -c 'import h11, jinja2, jsonschema, numpy, tokenizers'
test -r "$GOLD" && test -r "$MODEL/config.json"
```

1. **CPU 门，先于 GPU。** `run_pinned make -C engine/target cpu-check`（L10，header-only CPU driver fixture），`run_pinned "$PY" -m unittest discover -s engine/server -v`。L9 已接后 `run_pinned make -C engine/prefill check`、`run_pinned "$PY" engine/prefill/bench.py trace`；L8 固定输入 240 次门见 §3.2。L11 合入后 `run_pinned "$PY" -m bench --out "$RUN/ref" parity "$GOLD_DIR"` 仅锁原 golden，`run_pinned "$PY" -m bench --out "$RUN/replay" replay` 仅复盘 L7，二者不算实机结果。CI/预批准环境完成新合并树的 host + 双架构 ROCm 10.2 link，再运行以下短且互斥的测点。不要把 LLVM IR 生成当 link。
2. **L0 与 target 边界。** 一次只跑一个 guard：`run_pinned bash engine/target/run.sh parity | tee "$RUN/target-parity.jsonl"`，保存 `compare.py` 和可选 `EXTENDED` 的真 NPZ；源码正修有序门及 finite 后才判 PASS。用独立逐 token baseline 在 `P=510/511/512/513/519/520`、`2044…2053`（及多个长尾）对拍 `K=1..8`、每个接受长度、特殊 token、取消/再次分叉，日志必须包含实际 query/选行/Engram 地址和第一次差分；当前 `parity`/`speed` 入口还不覆盖所有强制边界，须把该驱动接入集成验收，未接即 `BLOCKED`。支持范围内禁止用“最后一个 token 相同”替代整段。
3. **DFly / hotset / 净吞吐。** 同 placement、同 IDs，先用 L10 已有 `audit` 同 anchor 比两种 hidden，再 `check8` 的 `HY4_PRE_NORM=1/0`，最后 `check` adaptive 对 serial。最短真实固定入口如下；扩成台账四条 `code3/math3/zh3/en3` 和 L11 锁定留出组；L11 `bench decode` 传 **二进制**（它内部持锁），其 4-thread 配置单列，不能替代正规 10 核测试。L11 96/128-token 留出组在冷启动下可能被 30 s watchdog 卡住：仅用 L7 的 21.23 s load 和 17.23/17.71 tok/s 估算，96 枚 paired 已约 **32.2 s**（还不含 prefill/尾部开销）。阻塞就单列低 N 的 smoke 或等受批准的常驻测法，不偷偷减 cap 或延长 watchdog。`check8` 为无 adaptive 的固定上限，仍受 EOS、terminal/cap/非法 ID 限制，不保证每轮八行。记 tokens/min-margin、C（decode 提交）、A（接受草稿）、Q（实际送验草稿）、V（实际验证行）、首槽/各 slot 命中、draft 与 verify p50/p95、冷字节/commit、load/ready/TTFT、峰值 GPU0/GPU1/RAM 和净 tok/s。AL=C/全部 decode 轮；K8 的 pos/s 不是净生成 tok/s，也不用 `audit` 的 tok/s。

   ```bash
   en=(48 25 3477 341 269 8778 299 12749 2472 32 25)
   run_pinned bash engine/target/run.sh audit 17 "${en[@]}" | tee "$RUN/en.audit.jsonl"
   "$PY" engine/target/audit.py "$RUN/en.audit.jsonl"
   run_pinned env HY4_PRE_NORM=1 bash engine/target/run.sh check8 17 "${en[@]}" | tee "$RUN/en.pre.full.jsonl"
   run_pinned bash engine/target/run.sh check8 17 "${en[@]}" | tee "$RUN/en.post.full.jsonl"
   run_pinned bash engine/target/run.sh check 17 "${en[@]}" | tee "$RUN/en.post.adaptive.jsonl"
   # 独立锁包裹的留出样本；编译完成、无其它 GPU 用途且预算足够后才执行：
   run_pinned "$PY" -m bench --out "$RUN/code.fix" decode --model "$MODEL" \
     --target "$I/engine/target/build/target" --case code.fix
   ```

4. **L9 长 prefill 和 handoff。** 先 `run_pinned "$PY" engine/prefill/bench.py parity`；L9 自己的 byte-exact gate 用 `parity --exact` 单列结果，不能用相对误差冒充 exact。32K 性能前先 `sweep`（层局部，B=128/256/512/1024）、`prefill --length 512 --batch 512`（单段），穿越边界用下面 4K paired `needle`。**读取输出门**：`hits=2/trials=2`、改变唯一答案 token 后预测改变、每份 `ranked=24576`、`evictions=107520`、有 live 审计及有限 logits；`bench.py:237–249` 打印 recall 但 `hits<2` 不保证非零退出。4K 过后逐级 8K、32K，验证真正 decode handoff 后第一轮及 rollback。审计段、纯 prefill 首 token 与长请求完整 TTFT/后续生成分列；不得拼分段 wall 当单请求 warm TTFT。

   ```bash
   run_pinned "$PY" engine/prefill/bench.py needle --length 4096 --batch 511 \
     --segment 4 --audit --word blue --control-word green | tee "$RUN/prefill.4k.audit.jsonl"
   ```

5. **L10/L11 服务与 Vision。** CPU 先 `mkdir "$RUN/vision"`，用实际 L11 CLI 输出 `vit.npz`，再对 [L0][spec] 64×96 `image_features` 的约定布局和 stage arrays。分开报告同 host 数值误差和冻结 oak SHA；不是相同 host/工具链的 hash 不能冒充 bit-exact。`bench wire` 不带 endpoint 仅 raw fixture；L10 `run.sh serve 512` 是共享锁内 **30 s 含装载**的 loopback smoke，可在另一终端等待 `/health/ready` 后发一条短 JSON/SSE 请求，验证退出/取消。完整 wire、工具、多轮和 media/长上下文的 API 验收，需要已批准 supervisor 持**同一共享锁**且用明确 bounded lifecycle，不把 30 s wrapper 当服务，不裸启第二个 GPU worker，不对外监听。L10 现行 text-only 限 **4096 prompt+output**；L11 live needle 的 4096/32768/131072 还各需 **+32 个物理输出槽**，L9 上限 32768 **且只 prefill**。没有能力便写 `BLOCKED`，不把 `--export`、无 endpoint 的 QA 举作 live pass。

   ```bash
   run_pinned "$PY" -m engine.vision --model "$MODEL" --fixture --out "$RUN/vision/vit.npz"
   run_pinned "$PY" -m bench --out "$RUN/vit-gate" parity "$GOLD_DIR" \
     --case vit --candidate "$RUN/vision"
   run_pinned "$PY" -m bench --out "$RUN/wire-fixture" wire
   # 确认审批窗口及 loopback 8080 端口后，单独持锁、执行短 smoke：
   run_pinned bash engine/target/run.sh serve 512
   # 另一终端：短 smoke 只发一条请求，不额外取 GPU 锁。
   curl -fsS --max-time 3 http://127.0.0.1:8080/health/ready
   curl -fsS -N --max-time 5 -H 'Content-Type: application/json' \
     --data '{"model":"Hy4.1-flash-INT4","messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"stream":true}' \
     http://127.0.0.1:8080/v1/chat/completions
   # 以下完整 live probes 只对已获批、单持锁、预算足够的服务执行：
   "$PY" -m bench --out "$RUN/wire-live" wire --endpoint http://127.0.0.1:8080
   # 只有已接 Vision→text 后再跑配对 RED/BLUE 真实图像问答：
   "$PY" -m bench --out "$RUN/qa-live" qa --model "$MODEL" --endpoint http://127.0.0.1:8080
   ```

**锁与终止不变。** `engine/target/run.sh:30–78` / L9 `run.sh:9–13` / L11 `bench/decode.py:185–217` 都在自己的边界拿 `/mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py`，预检和锁内检查两卡 `<3072 MiB`、`≤30% busy`；一管一锁，**不要外面再套同锁**。Runtime PM suspended/无采样按各 wrapper fail closed 或锁内唤醒复核，不改 guard。`75` idle 或 `124` watchdog、没有 final telemetry、decode matched 不齐、native 对拍缺项 → 保留 stdout/stderr 和资源回落证据，写 `BLOCKED` / `FAIL`，不计吞吐、不再排队重试直到原因清楚。明确正常结束后的 GPU0/GPU1/host RSS、MemAvailable、cgroup `memory.events` 与 AIO/worker 回到基线，守卫记录齐全才可发布账本。

## 4. 交付核验边界

本档不改 engine、brief、账本或别的工作树；本轮未推任何 ref。源码和 CPU fixtures 支持排除当前线性 target 的 512 环覆盖与成功路径的 Engram 尾污染，证明若干本地可区分的门槛缺口。**仍未验**：`oak-direct` 复机 RAS/CPU 9–10 核性能、ROCm 10.2 native link、修后真权重 DFly 接受率、L8 panel E2E、L9→decode 交接、长上下文 needle 与 live SSE/图文组合，本轮也没有测任何吞吐。现场先完成表中的 P0、冻结同一 integration SHA，再将上述矩阵分别写入 lane ledger；不要宣布“合并即通过”。

[charter]: ../../CHARTER.md
[score]: ../../SCOREBOARD.md
[grave]: ../../GRAVEYARD.md
[spec]: ../model_spec.md
[spec-dsa]: ../model_spec.md#L112-L140
[oracle]: ../../oracle/run.py
[oracle-draft]: ../../oracle/extensions.py#L9-L21
[oracle-attn]: ../../oracle/text.py#L69-L142
[w3]: R1-wave3-pcie-and-serving.md#L101-L111
[w8]: R1-wave8-core911-and-al-audit.md
[l3]: ../../control/ledger/L3-kv-engram-dfly.json
[l8-brief]: ../../control/briefs/L8-hotset-and-panel-gemm.md
[l10]: ../../control/ledger/L10-dfly-al-audit-and-server.json
[l13]: ../../control/briefs/L13-grand-unification-v1.md
[target-hook]: ../../engine/target/decode.hpp#L39-L50
[spec-guard]: ../../engine/target/decode.hpp#L79-L83
[acceptance]: ../../engine/target/decode.hpp#L121-L176
[draft-api]: ../../engine/runtime/dfly.hpp#L20-L32
[proposal-h]: ../../engine/runtime/proposal.hpp#L14-L28
[draft-select]: ../../engine/runtime/draft_mla.hpp#L45-L74
[draft-mix]: ../../engine/runtime/draft_mla.hpp#L153-L185
[target-budget]: ../../engine/target/main.cpp#L290-L324
[budget-h]: ../../engine/core/tier_loader.hpp#L102-L109
[cache-budget]: ../../engine/runtime/cache.cpp#L29-L42
[core-aio]: ../../engine/core/engram.cpp#L67-L95
[engram-io]: ../../engine/runtime/engram.cpp#L59-L150
[target-compare]: ../../engine/target/compare.py#L60-L89
[catalog]: ../../engine/core/safetensors.cpp#L249-L313
[target-dsa]: ../../engine/target/target.cpp#L146-L216
[target-engram]: ../../engine/target/memory.cpp#L54-L101
[route-merge]: ../../engine/target/routing.cpp#L137-L193

