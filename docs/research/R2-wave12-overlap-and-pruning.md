# R2 Wave 12｜设备端 greedy 回包、层内事件与廉价截宽

**结论：先做不改数值的尾包替换和廉价选宽，再做新增层内重叠；层 0…3 探针只有在胜过已有草稿信号时才值得上线。** 建议验收顺序见 [R2 总决策表](R2-master-synthesis.md)。本轮只审本地源码、历史台账和 CPU 回放；**零 GPU、零 SSH、无模型加载、无 runtime 实现、无新推理速度**。

| 决策 | 本轮能确认的数字 | 还不能宣称的收益 |
|---|---|---|
| GPU0 同一个 FP32 head，另做设备 greedy reducer | V8 的 vocab D2H **3,866,624 → 160 B**；按 L1 大包带宽等效 **0.589 ms/轮** | 不是实际 D2H 延迟、也不是净墙钟；head 权重流仍在 |
| 同层保整块、不按验证行切 tile | [A0 routing](../../engine/target/routing.cpp#L156) 已先发 hot/shared/VII，再跑 CPU cold；Engram 四站在 embed 前已发 | 只量**新增**暴露重叠；不扣第二次 sync-kill、shared 并行或 AIO |
| 先 pre-draft 免付，再 post-DFly 选连续前缀 | 已有 `R−λT` 枚举；应替换未校准命中先验和线性 cold 代理 | 无修后普通 coding/chat 的联合命中、冷并集和同钟数据 |
| 0…3 之后 V8→V4 | 教师路由同起点、同热表，仍可少触达 **2.060 / 2.009 GB** W4 等价冷权重（code/chat） | 正确性由后续完整 target 保证；**探针未证能辨出后缀**，不能报净 tok/s |

**版本边界。** 审计从 `907d3fa` 开始，封稿运行时证据钉在 `main@47f1e1a`：新合 [L17](../../control/ledger/L17-vram-cascade-and-b25.json)（`f29394d`，代码 `5714f48`）；`47f1e1a` 本身只加 L19 工单。[L18](../../control/briefs/L18-device-greedy-and-overlap.md) 仍是本规范的实现任务，不等于已交付。A0、cascade off 仍是默认，本篇的 CPU 回放、包价格和事件 DAG 以此为对照。L17 已加入 **B25 owner-local**、尾卡 head/DFly 以及 opt-in 的 **4 B proxy 断点掩码**，但 exact greedy 仍回传整块 FP32 logits，**没有**这里的回包、删等待或 L3 同遍截宽。L17 的 113 kernels/arch 为本地 IR，串行/回滚与 DMA legs 只验 mock/stub，**无真机模型 parity、吞吐、物理带宽或峰值**。本轮不执行 L17–L19 工单。

按 [CHARTER](../../CHARTER.md)、[SCOREBOARD](../../SCOREBOARD.md)、[GRAVEYARD](../../GRAVEYARD.md) 区分原生、离线和负例。物理目标为 RX 9070 XT (G0, gfx1201/Wave32) + Radeon VII (G1, gfx906/Wave64)、3900X、DDR4、NVMe。A0 主干/head/DFly 在 G0，G1 只分专家，**无 P2P**。真实架构是 12 DSA、30 SWA、dense L0 + 41 MoE，4 个 Engram 站在 1/11/21/31。[L13](../../control/ledger/L13-grand-unification-v1.json) 确立短窗默认 FP32、长窗 compact BF16/DSA-only Q8_0、SWA 环 `512+max(8,chunk)`（109 kernels/arch 离线）。保真对照用原 W4/FP32、固定 owner 和相同归约；BF16、Q8_0、冷混位或改变 owner 后的数值不得自动等同原 target。

## 1. 回包规格：保留全 logits 路径，greedy 只传 ID 与可用置信特征

### 1.1 入口与事务

现行 [Target API](../../engine/target/target.hpp#L46) 和 [forward](../../engine/target/target.cpp#L315) 总是做 `lm_head: [k,120832] FP32`，把整块 D2H 到 `std::vector<float>` 后等 head owner（A0=G0，B25=VII）；[drive](../../engine/target/decode.hpp#L184) 在 CPU 扫每一送验行。**第一版不融合/重排 LM head，不改精度，不做采样，也不移掉 post-norm hidden/capture。**

- 原 `Target::append(ids, profile, trace, stats)` 完全保留；新增 `Target::append_greedy(ids, GreedyRows::all|last, StepStats*) -> GreedyBlock`。内部共用 `append_impl` 的 ID/容量检查、tentative history、epochs、forward、事件排空和成功发布；`GreedyBlock` 按值拥有主机结果，不返回 pinned 指针。ABI 限单未 padding 序列、`1≤k≤8`；不是 HTTP 协议。普通 `decode` 的独立 K1 循环也得显式接入（[main.cpp](../../engine/target/main.cpp#L338)），否则只优化一部分入口。
- `GreedyRows::all`：串行/验证检查所有送验行，**包括稍后会丢弃的后缀**；不在 reducer 里过 EOS/pad 或替换词表。`last`：只用于最后一块普通 prompt tile，检查最后一行，保留整块 cache/capture。A0 bulk / B25 no-output tiles 的 `prefill` 继续无 logits；初版不改其它普通 prompt tile；可另测 head-free 中间 tile，不能把 TTFT 省时计入 decode。server 的精确前缀命中仍重放最后 prompt 行（[worker.hpp](../../engine/server/worker.hpp#L29)）。
- `audit` 的 pre-/post-norm 双探针是同一串行 anchor 的 DFly 对照，不是采样或完整 logits 消费者；先留旧路，避免同时改变审计入口。`trace`、golden、`exercise/speed/bench` 对完整 logits 的比较、[compare.py](../../engine/target/compare.py)、[audit.py](../../engine/target/audit.py) 和采样/调试不得由 top‑2 替代。加一个同一 forward 双回传的 parity 模式；它不参加计时。包开关与 events 开关互相独立，首轮默认关；不把 D2H/host 回调塞进现有 SWA pre-route graph。
- 成功顺序：发起时使旧 `PrefixLease` 失效；完整 forward（包括 hidden、索引和当前缓存写）→ `head_ready` → reducer → `packet_ready` → pinned D2H 与 `copy_done` → host 校验元数据、有效行和错误 → 本次 `last/high_water` 内部可见。用 `Target::tail()` 选择实际 head owner，在对应设备上建 scratch/event，并以该 stream 顺序或显式 event 接边；不能把 packet 为 B25 搬去 G0。`drive` 再按首错接受、回滚、同步更新 Suffix 历史，核对长度，才调用 progress。每轮 output 最后一枚 correction/bonus 是**下轮 pending anchor**，不算本轮已缓存。对同一 configured target，须始终有 `target.length()==suffix.size()==prompt.size()+output.size()-1`。
- API 仍串行、无同时读写 `Target`；事务内暂存长度不得被工作线程/客户端当成可复用状态。非法 IDs/超 cap 沿原前置检查（输入禁 120002/120120/120124），不因此给 **输出** argmax 掩码。异步或包结构出错不回发、先隔离并排空已提交设备/I/O/CPU 消费，再使 lease/所有前缀失效并走 `rewind(0)` 失败路径；若无法确认排空，poison session、退出 worker，不复用任何 slot，也不假装成功降级。`rewind(0)` 本身只改逻辑状态。取消仍遵守 `cancel → done 0` / 下请求无旧 tip 的 lock-step 合同（[backend.py](../../engine/server/backend.py#L55)）。合法数字 fallback 见下节，和故障 fallback 分开。

### 1.2 固定 160 B 私有 ABI

对同一编译环境的 host/device，按固定宽整数与 IEEE FP32 定义，little-endian；用 `static_assert(sizeof/offsetof/alignof)` 锁 **32 + 8×16=160 B**（建议 `alignas(16)`、无指针/`bool`/依赖编译器 bitfield）。D2H 只发一个固定大小 pinned 包，kernel 参数带本轮 identity，不为每行另发传输。

| byte offset | 数据 | 约束 |
|---:|---|---|
| 0, 4, 6, 7 | `magic:u32=0x50473448`、`version:u16=1`、`rows:u8`、`purpose:u8` | `rows` 是实际送验行数；`purpose=1` all、`2` last |
| 8, 16 | `epoch:u64`、`start_pos:u32` | 绑定这次 append 与其起点；epoch 只认等值，不推论 retirement |
| 20…23 | `check_mask,legacy_ok_mask,all_finite_mask,top2_valid_mask`（4×u8） | all: 低 `rows` 位；last: `1<<(rows−1)`；返回状态是检查掩码的子集，top2 有效蕴含 legacy 有效 |
| 24 | `reserved:u64=0` | 前向兼容；错误版本/掩码/起点不得消费 |
| 32 + 16j | `top1_id:u32, top2_id:u32, top1:f32, top2:f32` | `j=0…7`；未检查/非有效分量为 `UINT32_MAX,+0.0`，K8→K1 必须写全包，不能泄漏旧 slot |

校验 `rows/mask/version/epoch/pos` 以及有效 ID 范围、top‑2 ID 不重复、值和排序合法。内部 policy 使用 top‑1；top‑2 是可关闭的 telemetry。这里的 confidence 仅指原 target 最后 head 的 token 次优差；传原 FP32 数，若两项有效，在 host 用 FP64 相减（两个有限 FP32 的差可在 FP32 溢出）。**不是概率、不等于 DFly `w_conf`，也来不及作本轮早停。** 不做 softmax、logZ 或把 NaN/异常置信度替换成新 token。

### 1.3 两级 reducer、finite 与平分

1. 每已检查行用 `472×256=120,832` 元素扫描，block 内对有限输入按 `(logit 降序, ID 升序)` 归约 top‑2（不同 ID，两个原 bit pattern 保留）；相等包括 `+0/−0`，取较小 ID。用整数检查 FP32 exponent/mantissa 或禁止 finite-math 省略检查的 TU；不用 `fmax` 代替带 ID 的序比较。每 tile 可写 `24 B`（两组 index/value，flags，reserved），最多 **90,624 B** scratch；单块第二级的 256 lanes 必须 stride 收完 472 项（另 216 项，覆盖 ID **65,536…120,831**），不依赖 32/64 wave 的默认为同。
2. **现有 `best` 只检查赢家**（[decode.hpp](../../engine/target/decode.hpp#L83)），和“任一 logit 非有限即失败”不同。主线常见前向 `<` 扫描对 `[1,NaN,2]` 选 2；`[NaN,1,2]` 首值保留后失败；`[−Inf,1]` 是合法的。归约若给出兼容诊断：排除非首位 NaN、在其余有序数（含 ±Inf）中收 top-two，另传首位 NaN、任一非有限的 OR；兼容赢家非有限/首 NaN 则 `legacy_ok=0`；runner 非有限只使 margin 无效。不要拿普通树的 unordered 比较冒充串行或假定所有 C++ library 对 NaN 的行为相同。
3. **推荐首版快路只消费 all-finite 行**。任一**被要求检查**的行非有限时，从同一尚未被覆盖的 `a.logits` 用旧全量读取与实际旧 `best` 处理该批，在发布前完成或报错；若旧 `best` 可用，保留其 ID、不依赖异常包 margin。严格 all-finite 的失败策略另用 parity/audit 开关（可允许进一步单列诊断）；不把未合 L15 的严格规则默默替换成当前行为。对未检查 prompt 行不扩展失败条件。verify 即使预期在 slot 1 拒绝也检查已实际计算的所有行，不能借截取包掩盖错误。
4. CPU 夹具须区分：跨 tile tie、±0、末 ID 真赢家、K8→K1 清空、NaN/±Inf、FP32 margin 溢出；原生双 arch 另用同一 logits 对拍 `k=1…8`。不要求原 W4/FP32 目标跨精度逐位相同，只要求同一模式、同一 owner、同一 shape 的 reducer 无改变，以及 K1/K8 提交与能继续生成的状态通过原 parity 门。

### 1.4 节约线与可归因指标

H2D 不变，回收是命令尾端的大包 D2H 与 host 分配/扫描，非 head 的 120,832×3,072 投影和 logits 写出。设备 reducer 会重新读 logits；把完整 V8 的 **3.867 MB** 按 G0 **640 GB/s** 峰值换算，读项约 **6.04 µs**，不是 reducer 实测，另有 scratch/两次 launch/reduction/packet DMA。初版 pinned 双 slot 共 320 B 有用载荷，计实际页/注册开销；回包不承诺减少旧 head scratch。按 [L1 64 MiB pinned 对照](../../control/ledger/L1-memory-tier-loader.json#L45) G0 D2H **6.5624 GB/s** 折算：

| V | 当前完整 logits D2H | 提案固定 D2H | 少传字节的线速等效（ms） |
|---:|---:|---:|---:|
| 1 | 483,328 B | 160 B | .073627 |
| 3 | 1,449,984 B | 160 B | .220929 |
| 4 | 1,933,312 B | 160 B | .294580 |
| 8 | 3,866,624 B | 160 B | .589184 |

`vector<float>` 不是 L1 大包 pinned fixture，160 B 受固定 call/DMA 唤醒延时影响。量 `end_of_head→host 有效 ID` 与整轮 wall，分别看原 full D2H、**pinned full D2H**（分离 staging）、packet；设备归约、host 验证和 `bad_row` 合并计入。B25 改按 VII head D2H 14.2759 GB/s 参考，V8 也只是 **.271 ms** 大包等效；不要用 G0 率或把 cut bridge 算进头包。净门：`旧暴露拷贝+分配/host scan > 新归约+launch+packet 暴露 copy/wake+校验+异常回退期望`。分宽报告 p50/p95 和 fallback 概率，K1 的 .074 ms 预算比 V8 更紧；若 K1 wall 或尾部不赢就先只开盈利宽度。不要把减少的字节再抵进原 head kernel 或历史 sync-kill。

## 2. 层内事件 DAG：保留同层整块专家计划

### 2.1 当前已省什么；不能再省什么

[routing.cpp](../../engine/target/routing.cpp#L76) 做 host 真 top‑16：`sigmoid(logit)+correction_bias` **只排序**，平分小 ID，选后按 ID 排好，按原序用未加偏 sigmoid 的归一化 gain。`Plan` 按各 owner 形成一份 layer/expert job 和真实命中行串列；CPU 保留 L13 的真 `m=1…8` 与 GU→mid→down，按输出条带而非 K/输入方向拆 job，不复制读权重。G0 的 FP32 router/latent **合包 D2H + wait** 是此模型的路由闸。之后主路已提交 G0 hot、同流 shared、VII hot/D2H 再做 CPU cold；同一行要等当层归并和 iHC post 才能进下一层。并发 ≠ 跳因果边，也不等于多卡带宽可相加。不新增 GPU router、远卡 P2P、B25 或头部融合；原热专家 INT4-g128/BF16 scales 逐字节不改。

Engram 的 [prefetch](../../engine/target/target.cpp#L319) 在 block embed 前已经为四站发 [AIO](../../engine/runtime/engram.cpp#L125)。只新提早 **用当前 token、前两个已知 token 决定的**行回收、词法特征、可选不依赖 `streams` 的投影；注入前仍需该层正确的 iHC streams。当前 [Memory::add/apply](../../engine/target/memory.cpp#L65) 的每 stage 单 host staging 依赖插在两站间的 router wait 回收；删除 wait 不能默默沿用这个假设。四站每 token **12,288 B** 有用 BF16 embedding 行和 **24,576 B** FP32 特征 H2D，不含 4/8 KiB AIO 对齐、DDR 和抢占；提早执行不消除这些流量。DFly 用已提交 post-norm 与五个 taps，不在这一 request 的未归并位置抢跑。

### 2.2 可落地的单层排程（A0；`profile/trace` 保留原道）

`tr0` = G0 主干/本地 hot 队列，`down0` = G0 D2H，`sh0` = G0 shared，`r1` = VII compute/copy 队列；先用各设备自己的事件和固定 host 控制线程桥接，不靠跨设备事件可移植性。只有控制线程改 session metadata/累加 Run counters；worker 只以带 generation 的结果发布，不能并写 `StepStats`。所有操作带 `(epoch,layer,pos,width,slot_generation)`。一个层计划覆盖这一层**所有尝试行**；不为抢发某个 token 重抓同一 panel。

| 顺序 / 落点 | ready 条件 → 动作 | 可覆盖的新窗口 / 必须保留的下一条边 |
|---|---|---|
| ① [target.cpp](../../engine/target/target.cpp#L223), `tr0` | `J_(l−1)` + 本站 Engram feature/proj 如需 → 注入 → attention → iHC/MLP norm → `MIX_l` → gate+latent → `R_l` | `MIX_l` 是 shared 输入就绪；首版**等 `R_l`** 再发 shared，避免提前抢 router 算力 |
| ② [routing.cpp](../../engine/target/routing.cpp#L156), `down0`/`sh0` | 两队列分别等 `R_l`；D2H 到固定 Hrouter 段，记 `R_host_l`；shared 做原 gate/up/swiglu/down，记 `S_l` | shared 可以覆盖 **router D2H 与 host dispatch**；等特定 D2H event 而不是等 `sh0` 或整个设备。`a.mix`、shared GU/scratch 到消费完成前不可覆盖 |
| ③ host + `tr0/r1` | host 确认 `R_host_l` 后跑同一 `choose/Plan`，打包不相交的 pinned 段，尽快发 VII H2D→GU/down→combine→D2H，记 `P1_l`；发 G0 packet H2D→hot，记 `H0_l`；同轮启动 CPU 冷专家，记录 `C_l` | 保留已有两卡+CPU overlap；对换 enqueue 次序须实测。`Plan` 发布后只读；不按谁先算完改归约。不在进入 CPU MoE 前等待 VII 或 shared |
| ④ host + `tr0` | `C_l∧P1_l` 后按原次序做 host merge，上传 G0（首版用 `tr0`），记 `F_l`；设备本地 combine 已完成才 add | `H0_l∧F_l` 是 routed-ready；G1 空只 copy CPU，CPU 空保留旧初始化，G0 空不额外做 add |
| ⑤ `tr0` | `routed_ready_l∧S_l` → routed-up → **按原次序加 shared 再 RMS** → iHC post → `J_l` | `l+1` 不能越过依赖；共享 event 只需在最晚消费者前等，不同于在 host 先围栏 |
| 并行边：`Memory` / 有界 worker | 已知本块 ID/history → 既有 AIO → 核对同 epoch/site 的行 → 可做原 feature 的 CPU 准备 → 可选 feature H2D/独立 value、key projections | 后段 prototype 才加投影专流；用独立 scratch；仍原次序调用 inject。若没有经验证的空闲核/带宽就保持现状，不拿旧 AIO 节约再计一次 |

[`cpu_moe`/`gpu_moe`](../../engine/kernels/moe.hpp#L67) 的 per-owner 局部 reduce 不动。host 有 VII 时执行 `peer += CPU`，否则 copy CPU；G0 有本地时用原 `local += peer_or_cpu`，再 routed-up、shared 与 norm。FP32 反例 `home=−1e20, peer=1e20, CPU=1`：现序是 0，重结合成先加 home/peer 得 1（[add_shard](../../engine/kernels/moe.hip#L82)、[FFN](../../engine/target/target.cpp#L216)）。不因零值消除原有 add/cast 路径，不在 device 端改变 gain 归一、排序或浮点合并。

### 2.3 Slot 所有权、背压与故障

| 区域 | 生产者 → 消费者 | host/设备何时才能复用 |
|---|---|---|
| `a.packet`、Hrouter / CPU `x,gains` | `R_l` → D2H；host 解析和 CPU 冷专家读；G0 hot 还读 device 原 latent | Hrouter 在 **D2H 完成且 host 最后读/复制完成** 后；是否还被 VII H2D 借用取决于 alias，首版用不相交范围；device latent 还要等 hot 最后消费 |
| Hlocal/Haway、各卡 device packet | host pack → 本卡 H2D → GU/down/combine | host 段等 H2D retire；device 段等最后 kernel，不能把同一个 event 复录当 fence |
| Hpeer → merge → G0 upload | VII D2H → host 读/原地加 CPU → G0 H2D → G0 add/up | host 段等前一轮 **G0 H2D 完成** 才接下一次 VII D2H；设备输出等该轮最后读取。空 owner 有显式状态，不等未记录的 event |
| Engram row/feature | AIO completion → 一次 `future.get` 的 owner → feature reader → pinned H2D → GPU projection/inject | row 不改直到最后 feature 读；host staging 到 H2D 完成；device feature/value/key 到最后 use。异常/裁尾只丢逻辑结果，不能省 drain |
| logits 与 pinned return | head → reducer/原 raw D2H fallback → host 按值接收 | `copy_done` + host 消费，数值 fallback 结束前保留原 logits；跨请求仍校验 generation |

每段使用 `FREE → WRITING/IN_FLIGHT → READABLE → RETIRED`；只有 host `hipEventQuery`/`hipEventSynchronize` 成功（或已验证的同事务完成依赖），且所有 CPU 消费完成，才返 FREE。预先排队的 `hipStreamWaitEvent` 不证明 host 已看见完成，也不意味着已能复录/释放旧 event。空位不足时等最老已发消费者完成，返回可预期的背压，不在 GPU stream callback 中调用 HIP API 或卡住 AIO。设备用 `DeviceGuard` 检查各自 event/stream owner；跨设备仅通过完整的 host 段传递。复用、reset、析构和异常均要等对应队列与 worker 手中引用；采用 [L9 延迟 event 第三 panel 负例](../../GRAVEYARD.md#L59) 来验新状态机，而不是只用立刻完成的 stub。

**预分配上界示例，非实际峰值。** 按 `k=8,U≤128,dim=1536,Job=40 B`，每逻辑 routing slot 数据段：Hrouter **65,536 B**（只收 `512+1536` FP32/行），Hlocal **5,632 B**，Haway **54,784 B**，Hpeer **49,152 B**。两 routing slots、四个站各一份 **49,152 B** Engram staging、两个返回包共 **547,136 B** 有用 pinned 载荷上限示例，**不含** CPU 独立 gain/mid/part、AIO 对齐页、allocator 页、额外投影 device scratch；复用已有区时也不要重复加它。环只放有界槽，不按 41 层每层无限堆积。上线按两卡各自较严 HIP/sysfs 余量和有效主存预算重算，当前仍是 [同步 reader](../../engine/core/tier_loader.cpp#L228)，**默认 A0** 未设 L12 的 57 GiB 硬帽；[L17 只在 B25 分支赋 57 GiB](../../engine/target/layout.hpp#L78)，两者均不能代替全进程树有效 cgroup 和实测峰值，也没有启用 L12 异步 credit ring（见 [R1 合并前审计](R1-wave11-anthropic-and-coldaudit.md#L114)）。

### 2.4 真正能省的墙钟

一个隔离用的**单 GPU0 compute lane、无新增争用**模型：以 `R_l` 为 t=0，令 `g` = router D2H + host dispatch，`H,S` = G0 hot、shared，`M=max(CPU, VII packet→result)`（从 `g` 算），`J` = 未变的后继 merge/up/norm。只把 shared 前移到 t=0，不凭空重叠两个占满同卡的 kernel：

```text
old = g + max(M, H+S) + J
new = g + max(M, H+max(0,S−g)) + J
0 ≤ old−new ≤ min(S,g)                 # 仅该理想受控模型
```

例如 (`g,H,S,M`)=(.18,.23,.36,.42) ms，去掉共同 `J` 是 **.77→.60 ms**；若 `M=.80 ms`，都是 **.98 ms**。若 G0 并发 work 抢 HBM/SDMA 或额外 feature worker 抢 DDR，让 `M` 或前序 FFN 变长，真实净差可为负。Engram 只记住 `max(0, feature_ready−use_time)` 在**同一日程**里减少的那一段及因果注入后移；提前 DMA 如果把冷读从 40 压到 38 GB/s，单轮 5.5 GB 的服务项就多约 **7.24 ms**。初版按以下切开：A=原样，B=只换 router D2H 可等事件和前移 shared，C=B+原 AIO 后的 feature 预作，D=C+确测获益的独立投影；不要把 ready gap 和被覆盖的 kernel 时长相加。若 B 不赢，先判断 `M` 是否已遮住 shared，不用扩大队列来“证明”收益。

[L7](../../control/ledger/L7-spec-e2e-and-sync-kill.json#L24) normal HOT K1/V8（旧 flat138、无 draft）为 **59.792 / 197.178 ms**，同趟 CPU **30.379 / 144.427 ms**，残差 **29.412 / 52.751 ms**。fenced 的 18.951→3.536 ms/K1 是旧 sync-kill 对照，不是现在可再省的 wire。要压至 1/4，残差还须少 **22.059 / 39.563 ms**；仅用回包线速份额参照，V8 的 .589 ms 约相当于这个缺口的 **1.49%**，不是把 .589 从台账扣分。正常 A0 快路径的显式等待是 `42+#VII_active`（41 个 router 加最后 head 回包，再加实际 VII 层）；变成事件仍要满足此处的因果边。切 V8 为 4+4 不是本方案：[W11](R2-wave11-vram-cascade-and-overlap.md#L200) 同起点重复冷 panel 单项可加 **14.131/12.575 ms**（10c mix 模型）。只有实测同钟净墙钟显著下降才接受“残差被隐藏”，不以 waits 个数、利用率、上下两张卡各自累计事件时间为准。

### 2.5 已合 B25：另建对照，不能套用 A0 的隐藏量

[现行 B25](../../engine/target/main.cpp#L235) 令 G0 跑 0…24、VII 跑 25…41（含 head、E、DFly 与五个 taps）。每轮仍有 E 的 BF16 行反向 host bridge 和 4-stream FP32 在切点的正向 bridge。`Routing::apply` 的 [split 分支](../../engine/target/routing.cpp#L212) 在 CPU 结束后把 **CPU sum + local gains/jobs** 合为一次 H2D，接 owner hot/原归并；shared 已可与 CPU 并行，但 **owner hot 不在 CPU 前提交**。这是一段可测的权衡，不是 A0 那种既有 hot 并行：先用合包作为 B25 对照，另试先传计划并启动 owner hot、CPU 结束再独立 H2D sum，按 owner 保持 `local += CPU`；只有新增一段 DMA/call/争用后仍有净省才保留。L17 同步 HIP stub 中精确路径全触达 `data_legs=164/86`（A0/B25）、包括其它 copy 的 `copies=210/91`，都不是硬件等待数。B25 无 L9 的 GPU0-only bulk dispatcher：长 prompt 仍用 ≤8 行 owner-local tiles，chunk 控制 ACK（[prefill](../../engine/target/target.cpp#L366)）。先通过其自己的 native check8，不把 L17 清单当真机证明。

## 3. 廉价截宽：先免整次调用，再缩已知连续前缀

### 3.1 保真与价格：acceptance 只看原 target

一轮 `V` 行 = 现有 pending anchor 加 `V−1` 个提案。令 `L` 为原 target 对这条提案连续匹配的长度（无 EOS/长度终止的分析域）；保留 `w≤V` 行则 `C(w)=1+min(L,w−1)`。第一处不匹配发原 target 的词并停；全中发原 target bonus。将未送验的候选尾丢掉，只可能使本轮确认/吐出更少，不改变串行 greedy 的最终输出：每个被访问历史上的 token 仍来自原 target，已生成的最后一枚 token 下轮才入 KV。真实 `C` 按 EOS 120025、输出/KV 预算和候选合法性截断后的提交计。未来采样须独立采用 [W5/W11 原 target-first](R2-wave11-vram-cascade-and-overlap.md#L70) 或显式正确的采样合同；在实际访问前缀按原 RNG 采一次，不能提交 proxy 的 KV、分数或 RNG 进度，也不能拿筛选后的提案冒充原 `q` 做比率验收。

给定决策时已知特征 `x`、第 `i` 槽风险集 `L≥i−1`，令 `a_i=P(match_i | prefix_alive,x)`、`s_i=P(L≥i|x)=∏_{j≤i}a_j`、`s_0=1`。`E[C(w)|x]=1+Σ_{i=1}^{w−1}s_i`；`AL8` 只表示固定全宽 8 的期望，不表示任何更窄策略的接受。若上下文未知或难域必须原来一样快，直接走**未付 draft、未查 Suffix、同精度/热表/上下文/核数的串行**；不拿容易的计数/Fibonacci 代替 coding/chat 两域。

在正常 decode Wall 的参考机会率 `λ=ΣC/ΣT_ms`（tok/ms）上，枚举可行前缀而非只数候选：

```text
w* = argmax_w [ E[C(w)|x] − λ E[T_remaining(w)|x] ], 平手取窄
cut(V→w) wins at λ iff
h + E[Δredo + Δcontention | x]
    < E[ T_remaining(V) − T_remaining(w) | x ] − (Σ_{i=w}^{V−1} s_i)/λ
```

`T_remaining` 用未发送的工作和仍会暴露的时钟；探针 `h` 包括它引入的 CPU、额外 fence、small DMA、scheduling 和 sanitation，重排/重读必须入账。对同一起点集合和参考策略，`Σ(ΔC−λΔT)>0` 与比参考的实际提交/墙钟高等价；策略改变下轮 anchors，离线比较不能当整请求成绩。相邻增量的读价由 `U(w)−U(w−1)`，而不是 “16 个专家都新读”；追加第 `i` 个候选的提交增量是 `s_i`。`s_i` 非增而价差不必非减，因此即使首个边际分数 ≤0，也要枚举整个可行前缀。例两个增量 `.9/.8` token、`50/2 ms`，`λ=.020`：得分先减 .100 再加 .760，更宽总分反而高。

**冷价要有身份。** 令 `U_l(w)` 为当层 CPU owner 的 unique 冷 panel，`M_l(w)` 为活跃 expert×row（含最终不提交的行）；逻辑 W4 载荷 `B×Σ_l U_l`，`B=3,649,536 B`/专家。新增行若命中已有 panel 可以不加 `U`，仍加 `M`、 attention/KV、GPU、回传成本；若切成两批或重放，把 panel 物理载荷再加，不能说它是免费 cache hit。只在路由后知道当层 `U_l,M_l`，早层统计**不是**后 38 层的并集。训练部署时在冻结 owner/格式/域/长度档上存 1…8 的边际墙钟与 `U,M` 联合先验，用同一 run 的 normal wall 初始化并校准；置信和代价有关时条件化估计，不能默认独立。

### 3.2 三次决策，按性价比分开上

1. **草稿前，能免整次就免。** 不调用 DFly 的基准是 `C=1,T_serial`，包括合法强 Suffix 的独立分支。对候选宽度代入完美接受给发起 DFly 一个上界：若所有宽度的最大改进连预测 draft 价格也不够，就直接不发。上线未知域 guard 放到 Suffix 查找之前；普通域可以先保留 [strong Suffix](../../engine/runtime/hybrid.hpp#L181)（order≥6、shared≥3，旧 .95 是先验）。付 draft 之前另可用 `E[max_w(收益−剩余价)|x]` 的已校准估计；不要把激进 forecast 当严格硬件上界或为了探针先做一趟热 target。
2. **草稿后，一次性选宽。** 已拿到最多七槽的 `Proposal::confidence`，[DFly](../../engine/runtime/dfly.hip#L88) 用 hidden/LC low-rank 的 `w_conf` 点积、bias、BF16 舍入和 sigmoid；不是 LM softmax/target margin，也没有修后普通域的可靠条件概率。可用特征：槽位、DFly 分数和相邻槽变化、连续 Suffix agreement、位置/域/长度、近期同宽真实冷价、在同配置下训练的预估冷并集。只留合法连续前缀，不能把后面一个高置信词跳过低置信词拼进另一条 chain。现行 [`HybridPrior`](../../engine/runtime/hybrid.hpp#L144) 的 `.10/.35/.60/.85` 与 `.30/.55/.80/.95` 是示意 bins；[`Forecast`](../../engine/target/decode.hpp#L60) 线性拟合冷 panel、`6 ms`/额外行、初值 `4 ms` draft，不是后验价格。**保留已经枚举的 `select` 和 lazy precheck；先换风险集和价格，不重发草稿。** 此时 draft 是已付固定价，选 `w=1` 也入整轮墙钟。所有槽同时已在内存，逐槽算边际不需要逐槽 host↔GPU fence；若要真提前停 LC 边，还得切 kernel/提交重新量，不能把 L6 已付 backbone 或七槽 LC event 均值当每槽 eager 节省。
3. **仅若有新增信息，才尝试 mid-pass。** 用便宜策略的 `x` 加早层信号 `y`，与同一 `x` 上已优化的草稿后策略做对照。若 `y` 不改接受与剩余代价的条件分布，且同宽 mid-pass 已付 ≥ pre-pass 的工作，则 `E[max_w payoff_mid(x,y)]` 不可能超过无需探针的最优值。即使 `y` 真提高 Brier 或 AUC，也须过上面的机会率门。**先 shadow，无新完整 head、无额外热 42L。** L0 是 dense，只可试极少量激活特征；L1…3 的 CPU router 已有 top‑16、gain 与 owner map，可在**既有**收包后聚合冷增量/重合、路由 margin、原 gain 分散度等。与 cheap 特征做对照；不能拿路由 margin 当 token margin。若试 L3 输出激活 norm/轻量已训练 probe，使用极小摘要回包，计一次真依赖、归约和 D2H；不要把 post-L3 激活喂原完整 LM-head。当最小收益预算不足、超采样或探针未能在提交 L4 前就绪，按原选宽继续，不阻塞等待“预测更准”。

**与已合 L17 hot screen 分开。** `HY4_VRAM_CASCADE=1` 当前使驱动走 full DFly 再 `Target::screen`（而非原 `hybrid`；[decode.hpp](../../engine/target/decode.hpp#L157)）。A0 用 G0 全 42 层 local-hot proxy；B25 从尾卡 E 开始只跑 25…41，跳 Engram，屏蔽非 owner 的 top-16、**不重归一**。不合格候选（该 scoring 行非有限或候选相对最大 logit 低 **>5 nats**）有标记，D2H 仅 4 B，至少保留 anchor；只按完整 exact append 的 logits 提交。proxy **不推进逻辑 history、会使 capture 失效，并会真实写 guard/未封合组**，随后 exact 覆写（[screen](../../engine/target/target.cpp#L426)）。4 B 是 proxy mask，不是 exact greedy 返回；少主机模型 payload 不是零 DDR 系统流量。首轮把它关掉；以后另做同拓扑、开关配对，计整遍 proxy、丢弃真 prefix 与重复写的价。不能把 W11 的重归一 toy 数字拿来当这个筛选器的质量。

### 3.3 一个 checkpoint 的状态机，不是对有效行跳 MoE

首个实验仅在 L3 真路由的统计可用后决策（可与 L3 FFN 尾并行），**在任何依赖 L4 的命令发布前**生效；起始是 L0…3 的完整 `V`，之后 4…41 只跑开头 `w≥1` 行。L0 dense + 3 个真 MoE 已经付费，剩余确为 **38 MoE**。每个保留行经过所有 42 层真 target；不得用 residual 预测跳有效行的专家、认定尾词合法、删掉前部某个空洞或提前发 token。累积到 cut 的 attention、panel、CPU、AIO 都沉没；未-ready AIO 可不递交新 claim，但已发 NVMe/H2D 必须计入并正常退休。若 L4 已发过大块/开始处理完整宽度，削减收益仅认确实未发的工作。先关闭现有 graph 路，别同时引入新的捕获时序。

- 事务显式保存 `base_pos,V,w,highest_phys_pos,generation,per-layer attempted_width`，已发任务使用不可变 ID/维度。切换只改变**后续** `Run.k` 与对应 view/packet 步幅，不能重解读前 4 层仍在途的内存；验 `k*experts` latent 偏移、`k*dim` DMA、scratch/selection stride。当保留行结果与从头只跑这些行一致才能发布，不能假设同一 floating kernel 对 `m` 改变天然逐位同。
- [Context](../../engine/target/context.hpp#L24) 在短 FP32 可原位写 KV，compact 则 `publish/store_kv`；L0/1 的 DSA 投影、四行组封合和近期 raw keys 已可能写入丢弃槽。将 `base+w` 用作逻辑可见长度，仅保留正确封组与 retained 行的 selections；跨多个四行组用有效组上界和 raw key 重建/重封，安全证明不了的覆盖必须 journal/save-restore，计入 `Δredo`。不可把丢弃尾组标成 live。SWA 保证 `512+max(8,chunk)` 环与足够 rollback；`high_water` 保守认**实际最远触碰**，不是缩 a posteriori 宽度后假装没写过。若旧前缀已不可复用，按现行 `reusable` 规则拒或从零重放；不偷借 SWA 历史。
- 先停在本事务内的 `base+w`，head 计算 w 行、metadata 全通过后才将其作为 `append` 暂定结果；drive 还要按 `C≤w` 做普通首错回滚，`last`/per-tap selection/Post-`model.norm` hidden 都取最后**已提交输入**行（[capture](../../engine/target/target.cpp#L462)、[prefix](../../engine/target/decode.hpp#L41)）。原 drafter `hnorm` 保留；`PrefixLease` 在切换/回滚时不借用旧 buffer。提前预取的 Engram 快照与 any rejected row epoch 不得变成下一轮历史，以合法前两个 token 重算词法输入。所有 sent/attempted 宽度、部分走过的各层 `U/M` 和废弃工作入台账。已运行行的异常不得吞掉；未运行尾部当然不能声称已经验证了其中的 logits 或 finite。

## 4. 同起点回放与敏感性：有工作可省，不等于有净收益

### 4.1 留出路由的新增 CPU 复算

用 [L5 routes.npz](../../tracks/hotset/routes.npz) 和 [W10 线性 FP32 的 CC1 装箱/排序](R2-wave10-lc-beam-and-50tps.md#L148)：A0 **1,011/4,016** 的预算例、总 **5,027** 份冷热分界，按训练域等权 K1 边际排序；不是现行 oak 实机容量。冻结整张热表，不在留出选专家；code/chat 各 4 个留出请求，V8 分别 **210/231** 个完整起点（V4 **226/247**），仅同一请求窗口的真 teacher-forced 路由。**没有分支/错误尾、`w_conf`、激活或接受标签。** 固定外层宽度 V，在同一个窗口把前缀 `w=1…V` 配对，不混用别的 V 窗口样本。仅统计逻辑 W4 panel/行，GB 是十进制。

| V8 同起点（每窗均值） | code | chat |
|---|---:|---:|
| 已付模型 L1…3 的 `U / M` | 174.83 / 206.17 | 123.19 / 141.02 |
| 后 38 层 `U / M` | 1,333.35 / 1,919.88 | 1,278.26 / 1,892.39 |
| 已付 W4 GB / 全层 W4 GB | .638061 / 5.504161 | .449588 / 5.114659 |
| 后 38 层占全段冷字节 | 88.41% | 91.21% |

下面是 **在 L3 后裁到 w** 相对 `V=8` 不裁能够避开的**后 38 层**，没有接入 runtime。用 W10 历史 normal CPU 剩余项的 `a_8=12.792736 µs/活行代理`（从旧 padded 同钟残差拟合；代真 m、缩核数皆是假设），固定外层宽度的 `a_V` 保持分段可加。条件服务价 `c(u,m)=1000·(B_used·u/10⁹)/β+[ (12/n)·a_V·m+δ·u ]/1000` ms；W4 9c 取 `B/38 GB/s/δ=0`，10c mix 另取 **2,379,008 B/40 GB/s/δ=5 µs/panel**。这不是已启用混位，更不是 W4 parity 的提速。这里只定冷工作，未假设 head、attention、join 或 Engram 都按比例缩短。

| V8→w | 晚段 W4 等价 GB 少读：code / chat | W4 9c 冷服务少付 ms：code / chat | 10c mix 冷服务少付 ms：code / chat |
|---:|---:|---:|---:|
| 1 | 3.983 / 3.819 | 133.430 / 128.817 | 96.120 / 92.956 |
| 2 | 3.280 / 3.166 | 110.841 / 107.704 | 80.018 / 77.879 |
| 3 | 2.649 / 2.570 | 90.132 / 88.004 | 65.179 / 63.739 |
| 4 | 2.060 / 2.009 | 70.556 / 69.208 | 51.103 / 50.197 |
| 5 | 1.503 / 1.476 | 51.796 / 51.097 | 37.574 / 37.106 |
| 6 | .974 / .964 | 33.783 / 33.531 | 24.545 / 24.374 |
| 7 | .476 / .475 | 16.592 / 16.552 | 12.071 / 12.041 |
| 8 | 0 / 0 | 0 / 0 | 0 / 0 |

V8→V4 仅 38 GB/s 的 W4 读价约 **54.213/52.872 ms**，不能再把同一字节的 DDR 读与 W4 冷服务价相加。若草稿后一开始就只送 V4，另可免前 3 个 MoE 的 **9.547/6.955 ms**（W4 9c 条件价），也可少做早 attention/交换；mid-pass 不能把这些入收益。原本只出 V4 再裁 V2，晚段少 **1.216/1.153 GB**、W4 9c **40.020/38.315 ms**，说明不必强制做 V8 探针。V8→V4 的晚段少读 GB P10/P50/P90：coding **1.635/2.102/2.388**、chat **1.496/2.022/2.529**；四条轨的请求均值范围 **1.864…2.174 / 1.983…2.033**。先看信号是否只是识别提示：`ΔU_early` 与 `ΔU_late` 的窗内样本 Pearson 分别 **.360/.706**；按请求去均值后 **.244/.724**。只说明该采样中早段读价与晚段读价并不等同，**与能否猜中 target 完全不是一项检验**。

### 4.2 机会率逆算：比较好基线，不只赢固定 V8

用上表平均分段冷价 `E_w,L_w`。一个干净的敏感性实验：`T_pre(w)=d·I(w>1)+S_w+E_w+L_w`，其中 `w=1` 是未付草稿的串行；`T_mid(V,w,h)=d+S_V+E_V+L_w+h`。`d=4.72571 ms` 只是 [L6](../../control/ledger/L6-dfly-sub3ms.json) G0 h2048 eager p50 参考，`S_w` 取 L7 normal 残差插值；mid 模型对残差**不记省时**，只认晚冷工作。不混 fenced，也不再抵扣 W11 的 overlap。此为按窗平均价格与人造 accept law 彼此独立的 toy，**不是**修后 AL、误杀率、带宽或本机速率。

- 例 **V8→V4** 盲裁：假定几何风险率 `p=.915783`（`AL8=6`），少 `p⁴+p⁵+p⁶+p⁷=2.4775` commits。以 50 tok/s 作**机会价目标**，机会成本 **49.551 ms**，10c mix 的晚段冷服务模型仅给探针和其它罚项剩 **1.553/0.647 ms**；以 40 计反成 **−10.835/−11.741 ms**。没有新信息就算 probe 免费也不能把它描述成“干净净赢”。这里不是说基线已经 40/50；AL8=3.8 的同一盲裁少 .9847 commits，也得先同无探针的窄宽对照。
- 下表用 **W4 9c** toy 的最佳无探针固定宽（含原串行）作 `λ_ref`。上限是一位只知道真实首错 L 的“神谕”：`h_max^*=E[max_{1≤w≤1+L}(w/λ_ref−T_mid^0(V,w))]`；不是实际可用的特征。为了给误杀标价，另造一个“强”门：每真匹配槽留存 `α=.99`，第一错误留 `β=.25`，错误后再留 `γ=.50`。从第一个拒绝信号截断，计所有错留行。“弱”门为 `.85/.60/.80`。每个门的最高可付 `h=E[C]/λ_ref−E[T_mid^0]`，**严格大于**实际曝光开销才赢。

| 起始 V / 假设 AL8 | 最佳无探针 w、参考 tok/s：code / chat | 神谕可付 ms：code / chat | 人造强门可付 ms：code / chat |
|---|---|---:|---:|
| 4 / 3.8 | 3、19.75 / 3、20.65 | 21.923 / 21.407 | 16.773 / 16.489 |
| 4 / 6.0 | 4、24.32 / 4、25.52 | 9.728 / 9.297 | 7.012 / 6.708 |
| 8 / 3.8 | 3、19.72 / 3、20.82 | 31.393 / 30.907 | 21.354 / 21.323 |
| 8 / 6.0 | 7、25.24 / 7、26.61 | 35.616 / 34.237 | 28.045 / 27.070 |

V8 / 3.8 的人造弱门就变成 **−25.170 / −22.781 ms**；强、弱误杀率现实中均未验。另一个警示：神谕只比固定 V8 时该格名义可付 **77.304 / 75.175 ms**，和可部署对照相差很远。若同一个强信号在草稿后已免费存在，在 head 前作 mid-pass 反而**多付**早层成本。正式先给 offline 真实联表的 **有信号空间上界**，再做便宜候选；不上仅凭“38 层很贵”得出的闸。

## 5. 放行、对照与记录（仅工单，不在本轮执行）

| 顺序 | 工程验收 | 否决条件 |
|---|---|---|
| P0，先恢复可信对照 | 按 [总表](R2-master-synthesis.md) 确认有效 CPU mask/cpuset、每 TID、逐卡和主存峰值硬闸；9c 逐 m 固定输入重复、原 W4/FP32 A0 原生 serial→check8→adaptive，留 gold/logits 有序 top‑5 和异常对照。试复机才按共享 GPU 锁和双卡空闲/短窗口，未经授权不上机；[入口](../../engine/target/run.sh#L21) 现写死 10c 不能直接充 9c | 可疑核失配、预算门不明、仅 offline IR 或可疑的回放失败就停止，不解释成调参噪声 |
| P1a，shadow 再 gate | 冻结模型、热表、核数和后 norm handoff。以相同 serial anchors 做 post/pre-norm paired audit，采七槽有效 proposal IDs/features；在完整 target gold 匹配，或小比例按**记录概率**随机送宽探针，以同起点记录各层 `U,M`、reject 柱和 wall。风险集必须前槽全匹配且本槽真有标签；没送验/首错之后均是删失，不记成功失败 | 按**请求**训练、校准及盲测，防重叠窗口/模板泄漏；每域报每槽样本量、置信区间、可靠性/Brier、冷价分位及 policy regret；没有支持的域/宽度默认退回，不用旧 pre-norm L7 或 NPZ 合成接受率 |
| P1b，packet 独立开关 | 两 arch reducer；`k=1…8`、首/末、等值、负无穷、NaN、signed zero、跨 tile、mask、stale epoch、EOS/pad 区分、partial rewind 和取消；先同 logits 双回读，再用各自入口独立计时，保留原始 logits 工具、buffer 峰值 | 任何 token/错误/后续 KV 影响、未排空 DMA、坏 slot 或 p95 恶化拒；不得以 set-only top‑5/SWA 序列短跑替代 ordered 和后继生成 |
| P1c，先 B 后 C/D | 记录 host 单调时钟的 `submit/observe_ready/wait-enter/wake/merge`，各设备局部 `route/DMAs/hot/shared/feature` events、CPU 分片、各向物理或逻辑 bytes 标记、`U/m` 直方图、AIO 缺页/对齐、高水位。延迟事件 stub 注入 K8→K1、无 job owner、slot 不可用、失败与双等待；两 GPU 时钟不可直接互减 | 全部未拆面板、owner、每层路由/gain、FP32 加法顺序不变；事件只证明边，端到端不赢就不晋级。用 normal wall 的随机配对 AB/BA 重验，事件或 fenced 单独做诊断 |
| P2，早层特征/回滚 | 首先离线同一成本/接受联表，量相对最优 post-DFly 的 `E[C]−λE[T]`；然后只启 L3 一次 cut。对每 `V→w` 以及 `C≤w` 两次回滚，按固定/compact 格式做 causal prefix 与下一轮连续生成对照，覆盖 511/512/513、2047/2048/2049、4-row 封组和两个边界、multi-wrap、chunk→普通 tile、取消/异常/新会话。核对尚在途 AIO、坏槽、capture 的五 taps | 对相同 `w` 的无探针基线不能多错、不能偷过早层开销，且须赢**最佳廉价**策略；没有 native 长上下文 parity 前只用已证短模式；离线定价/神谕不放行 |
| P3 无损之外 | Q8/mix、B25/尾卡 DFly、LC 换叶分别独立 gate；鲜读峰值而非额外预验墙钟 | 不把四项假设乘起来；未验质量不投产 |

整请求以 `Σ提交 token / Σ正常 decode 墙钟` 排名，取外层 `decode_us` 而不是求和内层 `round_us`，首 token、TTFT、启动/装载另报；有 server 工况则同 ACK/transport 条件配对、service wall 另列。coding/chat **分别**过线，报告以请求为 unit 的配对置信区间（不是把相邻窗当独立样本）、p95、拒尾/回退、真实 `E[C(V)]`、每层 attempts/retained、实际温度/峰值；math/en/未知确认未付草稿未查 Suffix。以同一总墙钟逐项消融 packet、events、廉价 gate，不能把各自分瓶颈的节约直接相加。建议默认启用门：匹配数/输出状态/异常条款全部通过、无峰值越线、两个普通域的配对净提速置信下界大于零且服务尾部不回退。实测进 `control/ledger/<lane>.json`/SCOREBOARD，真正失败走势进 GRAVEYARD；本轮不写新跑分。

## 6. 本地复算入口

在 repo 根目录运行，Python/NumPy 仅从本地历史台账和 NPZ 读数据，stdout 为 JSON，不导入 GPU 或模型。`wave12_price` 沿用 W10 附录的训练掩码/端点定价，另外直接在同起点重算 3/38 层拆账，比对 NPZ SHA、宽度计数和原 W10 `U/M`；`wave12_contract` 是私有 ABI 的 CPU 规格夹具，不冒充 HIP。后者覆盖 **1,308 组**平分/有限值用例、**157,464 项**前缀提交对照，检出漏掉后 216 tile 的负例、4 项 slot 提早复用负例及 FP32 归并反例。真实硬件 reducer、DMA 退休、长窗检查点和端到端收益未验。

```powershell
python -B -c "from pathlib import Path; f=chr(96)*3; s=Path('docs/research/R2-wave12-overlap-and-pruning.md').read_text(encoding='utf-8'); [exec(s.split(f+'python\n# '+k+'\n',1)[1].split('\n'+f,1)[0],{'__name__':'__main__'}) for k in ('wave12_contract','wave12_price')]"
```

```python
# wave12_contract
from itertools import product
from pathlib import Path
import json
import math
import struct
import numpy as np

N, TILE, LANES, K = 120832, 256, 256, 8
HEAD = struct.Struct("<IHBBQIBBBBQ")
ROW = struct.Struct("<IIff")
TILES = (N+TILE-1)//TILE
MAGIC = 0x50473448
NONE = 2**32-1
assert (HEAD.size,ROW.size,TILES,24*TILES*K,HEAD.size+K*ROW.size)==(32,16,472,90624,160)

def serial_best(x):
    winner=0
    for i in range(1,len(x)):
        if x[winner]<x[i]: winner=i
    return winner if math.isfinite(x[winner]) else None

def top_two(it):
    return tuple(sorted(it,key=lambda p:(-p[0],p[1]))[:2])

def blocks(x):
    by=[]
    for j in range(0,len(x),TILE):
        z=x[j:j+TILE]
        by.append((top_two((v,j+i) for i,v in enumerate(z) if not math.isnan(v)),
                   all(map(math.isfinite,z))))
    return by

def packet_row(x, miss_late=False):
    ps=blocks(x)
    if miss_late: ps=ps[:LANES]
    lanes=[top_two(q for ids,_ in ps[l::LANES] for q in ids) for l in range(LANES)]
    cand=top_two(q for lane in lanes for q in lane)
    valid=bool(cand and not math.isnan(x[0]) and math.isfinite(cand[0][0]))
    conf=valid and len(cand)>1 and math.isfinite(cand[1][0])
    a,b = cand[0] if valid else (0.,NONE)
    c,d = cand[1] if conf else (0.,NONE)
    return (b,d,a,c),valid,all(ok for _,ok in ps),conf

lo,hi=-math.inf,math.inf
nan=float("nan")
edge=((-0.,0.), (1.,nan,2.), (nan,1.,2.), (hi,1.,nan),
      (lo,lo,nan), (lo,1.,nan), (1.,lo), (1.,hi), (nan,nan),
      (np.finfo(np.float32).max,np.finfo(np.float32).min))
def check(x):
    (i,j,a,b),ok,finite,two=packet_row(x)
    g=serial_best(x)
    assert ok==(g is not None) and i==(g if ok else NONE)
    assert finite==all(map(math.isfinite,x))
    if ok:
        assert struct.pack("<f",a)==struct.pack("<f",x[g])
        want=sorted(((-q,k) for k,q in enumerate(x) if k!=g and not math.isnan(q)))
        assert two==bool(want and math.isfinite(want[0][0]))
        if two:
            assert j==want[0][1] and struct.pack("<f",b)==struct.pack("<f",x[j])
    else:
        assert j==NONE
    return i,j,a,b

for x in edge: check(x)
for x in product((-0.,0.,1.,lo,hi,nan),repeat=4): check(x)
tie=[-3.]*N
tie[255]=tie[256]=tie[65536]=tie[-1]=7.
assert check(tie)[:2]==(255,256)
last=[-3.]*N
last[-1]=7.
assert check(last)[:2]==(120831,0)
assert packet_row(last,miss_late=True)[0][0]!=serial_best(last)
with np.errstate(over="ignore"):
    assert math.isinf(np.float32(edge[-1][0])-np.float32(edge[-1][1]))
assert math.isfinite(float(edge[-1][0])-float(edge[-1][1]))

def pack(xs,check_mask,epoch=7,pos=19,purpose=1):
    body=[]; ok=finite=two=0
    for i in range(K):
        if i < len(xs) and check_mask>>i&1:
            row,x,y,z=packet_row(xs[i])
            ok|=int(x)<<i; finite|=int(y)<<i; two|=int(z)<<i
        else:
            row=(NONE,NONE,0.,0.)
        body.append(ROW.pack(*row))
    return HEAD.pack(MAGIC,1,len(xs),purpose,epoch,pos,check_mask,ok,finite,two,0)+b"".join(body)

large = pack([(-0.,0.)]*8,255)
for k in range(1,9):
    for mask in ((1<<k)-1,1<<(k-1)):
        small=pack([(-0.,0.)]*k,mask,purpose=1 if mask==(1<<k)-1 else 2)
        physical=bytearray(large)
        physical[:]=small
        h=HEAD.unpack_from(physical)
        assert len(physical)==160 and h[2]==k and h[6:10]==(mask,)*4
        for i in range(K):
            j=ROW.unpack_from(physical,HEAD.size+i*ROW.size)[0]
            assert j==(0 if mask>>i&1 else NONE)
probe=HEAD.unpack_from(pack([(math.nan,1.),(7.,math.nan),(4.,3.)],7))
assert probe[6:10]==(7,6,4,4)  # legacy ok differs from strict finite; last row has top2

def target(ctx):
    return (len(ctx)+sum((j+1)*v for j,v in enumerate(ctx))+ctx[-1])%3

def one(hist,anchor,d,V):
    ids=(anchor,)+d[:V-1]
    y=tuple(target(hist+ids[:i]) for i in range(1,len(ids)+1))
    C=1
    while C<V and y[C-1]==ids[C]: C+=1
    live=hist+ids[:C]
    emitted=y[:C]
    z=hist+(anchor,)
    want=[]
    for _ in range(C):
        want.append(target(z))
        z+=(want[-1],)
    assert emitted==tuple(want) and live==z[:-1]
    return C

checks=0
for hist in ((),(2,),(0,1,2)):
    for anchor in range(3):
        for d in product(range(3),repeat=7):
            n=one(hist,anchor,d,8)
            for V in range(1,9):
                assert one(hist,anchor,d,V)==min(n,V)
                checks+=1

# Both directions of the completion edge matter. An enqueued wait is not retirement.
def claim(done,needed):
    if not needed<=done: raise RuntimeError("busy slot")
    return True

cases=[({"ack"},{ "router_d2h","last_host_read"}),
       ({"recorded","stream_wait_enqueued"},{"peer_done","last_g0_read"}),
       ({"aio_ready"},{"aio_ready","feature_read","stage_h2d"}),
       ({"old_epoch_invalidated"},{"head_d2h","host_copied_packet"})]
for done,needed in cases:
    try: claim(done,needed)
    except RuntimeError: pass
    else: raise AssertionError("premature reuse accepted")
    assert claim(done|needed,needed)

def shared_price(g,h,s,m):
    ref=g+max(m,h+s)
    new=g+max(m,h+max(0,s-g))
    assert -1e-12<=ref-new<=min(s,g)+1e-12
    return ref,new
assert np.allclose(shared_price(.18,.23,.36,.42),[.77,.60])
assert np.allclose(shared_price(.18,.23,.36,.80),[.98,.98])
r=np.float32
assert r(r(-1e20)+r(r(1e20)+r(1)))==0
assert r(r(r(-1e20)+r(1e20))+r(1))==1

l1=json.loads(Path("control/ledger/L1-memory-tier-loader.json").read_text(encoding="utf-8"))
bw=float(l1["bandwidth"]["pcie"]["D2H"][0])
x=4*N
t=[(x*v-160)/(1e6*bw) for v in (1,3,4,8)]
assert x==483328 and x*8==3866624 and abs(t[-1]-.5891844435)<1e-8
assert (8*(512+1536)*4,8*16*4+128*40,8*(1536+16)*4+128*40,8*1536*4)==(65536,5632,54784,49152)
assert 2*(65536+5632+54784+49152)+4*49152+2*160==547136
print(json.dumps(dict(packet_ms=t,greedy_checks=checks,finite_cases=len(edge)+6**4+2,
                      late_tile_bad=True,retire_negative=len(cases))))
```

```python
# wave12_price
from pathlib import Path
import json
import hashlib
import numpy as np

f = chr(96) * 3
src = Path("docs/research/R2-wave10-lc-beam-and-50tps.md").read_text(encoding="utf-8")
W = {}
exec(src.split(f + "python\n# wave10_cpu\n", 1)[1].split("\nfrom fractions import Fraction as Fq\n", 1)[0], W)
B, X = W["B"], W["X"]
S, A = np.array(W["S"]), np.array(W["A"])
key = "LIN_cc1_k1"
slots = tuple(W["linear"]["slots"])
assert slots == (1011, 4016)
score = W["cf"][0] * W["hn"][0] + W["hf"][0] * W["cn"][0]
hot = W["opt_mask"](score, sum(slots), list(range(41)))
assert int(hot.sum()) == sum(slots)
dp = W["pieces"](key,"code")[1][3]
assert dp == 4.72571
ledger = Path("control/ledger/L7-spec-e2e-and-sync-kill.json")
assert hashlib.sha256(ledger.read_bytes()).hexdigest() == "41ffdf163f16582231b7c429f0407a245cc4141345bc25e8cf017332449d4a50"
assert np.allclose(S, [29.41249583333333,52.75086333333333], atol=1e-6)
assert np.allclose(A, [12.5013396065,12.7927361913], atol=1e-9)

def get(dom, V):
    parts = []
    for d, route in W["te"]:
        if d != dom: continue
        n = len(route) - V + 1
        z = W["indicators"](route) & ~hot
        u = np.zeros((n,41,512),np.bool_)
        m = np.zeros((n,41),np.int64)
        ks=[]
        for w in range(1,V+1):
            row = z[w-1:n+w-1]
            u |= row
            m += row.sum(axis=2,dtype=np.int64)
            k = u.sum(axis=2,dtype=np.int64)
            # NPZ MoE columns 0..2 = model layers 1..3. L0 is dense.
            ks.append(np.stack([k[:,:3].sum(1),m[:,:3].sum(1),
                                k[:,3:].sum(1),m[:,3:].sum(1)],axis=1))
        parts.append(np.stack(ks,axis=1))  # anchors by prefix by [UE,ME,UL,ML]
    data = np.concatenate(parts)
    assert len(parts)==4 and np.all(np.diff(data,axis=1)>=0)
    own = W["records"][key]["d"][dom][V-1]
    assert [len(data),int(data[:,-1,::2].sum()),int(data[:,-1,1::2].sum())] == own[:3]
    assert np.all(data[:,:,::2]<=data[:,:,1::2])
    return parts, data

def probe_law(p, V, alpha, beta, gamma):
    good=[1.]; bad=[0.]
    for i in range(1,V):
        good.append(good[-1]*p*alpha)
        bad.append(bad[-1]*gamma+good[-2]*(1-p)*beta)
    reach = np.array(good)+bad
    dist = reach - np.r_[reach[1:],0.]
    assert dist.min() >= -1e-12 and abs(dist.sum()-1.) < 1e-12
    return sum(good), dist

def scenarios(dom, V, avg, config):
    n,bus,bpe,unpack = (9,38.,B,0.) if config=="w4" else (10,40.,X,5.)
    sv = np.linspace(S[0],S[1],8)[:V]
    a = np.linspace(A[0],A[1],8)[V-1] * 12/n
    E = (bpe/(bus*1e6)+unpack/1e3)*avg[:,0]+a*avg[:,1]/1e3
    L = (bpe/(bus*1e6)+unpack/1e3)*avg[:,2]+a*avg[:,3]/1e3
    pre_paid = dp+sv+E+L
    pre = pre_paid.copy()
    pre[0] -= dp
    mid = dp+sv[-1]+E[-1]+L  # no assumed residual savings after the gate
    assert np.all(mid>=pre_paid-1e-12) and abs(mid[-1]-pre[-1])<1e-12
    res={}
    for al in (3.8,6.0):
        R = np.array(W["reward"](al))[:V]
        p = float(R[1]-1)
        ix = int(np.argmax(R/pre))
        lam = R[ix]/pre[ix]
        s = p**np.arange(V)
        law = s-np.r_[s[1:],0.]
        j = np.argmax(np.arange(1,V+1)[None,:]/lam-mid[None,:]
                      - np.triu(np.full((V,V),np.inf),1),axis=1)
        h_oracle = law@((1+j)/lam-mid[j])
        lam0=R[-1]/mid[-1]
        h_same = law@np.array([max((1+w)/lam0-mid[w] for w in range(l+1)) for l in range(V)])
        h_oracle_enum = law@np.array([max((1+w)/lam-mid[w] for w in range(l+1)) for l in range(V)])
        assert abs(h_oracle-h_oracle_enum)<1e-10
        assert h_same >= -1e-10
        perf_c,perf_dist = probe_law(p,V,1.,0.,0.)
        assert np.allclose(law,perf_dist)
        c,dist = probe_law(p,V,.99,.25,.50)
        h_signal = c/lam - dist@mid
        weak_c,weak_dist = probe_law(p,V,.85,.60,.80)
        weak_ms = weak_c/lam - weak_dist@mid
        assert max(h_signal,weak_ms) <= h_oracle+1e-10
        res[str(al)] = dict(p=p, optw=ix+1, rate=1000*lam, fixed=1000*lam0,
                           signal_c=c, signal_t=float(dist@mid), oracle_ms=float(h_oracle),
                           oracle_vs_full_ms=float(h_same), signal_ms=float(h_signal), weak_ms=float(weak_ms),
                           signal_r=float(1000*c/(dist@mid)))
    return dict(E=E.tolist(),L=L.tolist(),pre=pre.tolist(),mid=mid.tolist(),toy=res)

out={}
for dom in ("code","chat"):
    out[dom] = {}
    for V in (4,8):
        parts,data = get(dom,V)
        d = data.mean(0)
        du = data[:,-1,None,:]-data
        k = 2 if V == 4 else 4
        saving = (data[:,-1,2]-data[:,k-1,2])*B/1e9
        early = [p[:,-1,0]-p[:,k-1,0] for p in parts]
        late = [p[:,-1,2]-p[:,k-1,2] for p in parts]
        corr = lambda a,b: float(np.corrcoef(np.concatenate(a),np.concatenate(b))[0,1])
        cent = lambda u: [x-x.mean() for x in u]
        t = {}
        for how in ("w4","mix"):
            t[how] = scenarios(dom,V,d,how)
        out[dom][str(V)]=dict(n=len(data),request_n=list(map(len,parts)), avg=d.tolist(),
            avoided=np.mean(du,axis=0).tolist(),
            qgb=np.quantile(saving,[.10,.50,.90]).tolist(),
            req_gb=[float(np.mean(l)*B/1e9) for l in late],
            corr=[corr(early,late),corr(cent(early),cent(late))], tables=t)
print(json.dumps(out,separators=(",",":")))
```
