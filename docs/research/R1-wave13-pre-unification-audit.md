# R1 Wave 13 — Grand Unification v2 前置审计与隔夜发布清单

**结论：现在可以签「离线审计」，不能签「统一栈已通过 / 24×7 可启用」。** 在本次审计的 `main` 上，默认 **A0 / cascade=0** 仍是复机对照组；它缺 B25 已有的部分装载保护，**两种拓扑都缺完整的进程树、全行 logits 和有序 Top‑5 发布闸**。先统一这些不变量，再合 L15/L16 的功能。不要把 fast path、README 或 unit 模板当作守卫本身。

**取证切点（2026-12-26）**：初读 `main@67cafbc`，复核 `main@adf140f`；主线只新增 L20 brief（`6b66768`）与 R2 文档，审计代码未变。主线 L17 为 `f29394d` 合入的 `d12932c`（实现 `5714f48`）。L15=`aff22bd`（实现 `b8a971c`），L16=`e16074c`（实现 `fe1f613`），L14=`f7d34e6`（实现 `c959fec`），三者不在该主线上。L18=`907d3fa`、L19=`47f1e1a` 在固定切点只有 brief；另捕获 `exp/L20-grand-unification-v2@afbbadd`（父提交 `6b66768`、`e16074c`）：**已有 L16 × L17 候选合并，未进 main，不含 L15 的 beam 实现，L18/L19 仍无对应实现证据**。主线行号与候选检查分列，不把未提交代码列为工件。历史硬件和 checkpoint 约束来自 [Charter](../../CHARTER.md)、[Scoreboard](../../SCOREBOARD.md)、[Graveyard](../../GRAVEYARD.md) 与固定台账。本轮 **零 GPU / 零 SSH / 零部署**；只写此审计，不改引擎、包、unit、脚本或其他 lane。

## 1. 合并前必须修的行：共同闸，分别保留 A0/B25 布局

### 1.1 RAM：把 57 GiB 放到所有 Model 入口实际经过的地方

| 位置（主线 `adf140f`） | 已有行为 / 缺口 | 最小改法及通过门 |
|---|---|---|
| `engine/core/tier_loader.hpp:104–145`、`engine/target/layout.hpp:58–99` | `Budget::host_limit=SIZE_MAX`。B25 的 `reserve_split` 把它夹到 57 GiB，保留至少 **2.5 GiB** host；A0 分支只设置 4 GiB + bulk host reserve，**不设 cap**。B25 的 S+ 只限制 slot，不是实测 VRAM，也不是可借给 A0 的值。 | 定义唯一 `host_ceiling=57*GiB`（**61,203,283,968 B**）。`Budget` 默认该值；`Layout::reserve` 在拓扑分支**之前**夹到 `min(caller,host_ceiling)`，并在 loader 内再次执行，适用于直接 `Model`、standalone prefill、slice/bench 与服务。保留更低 caller 上限和各模式 reserve，不为“跑通”改 4 GiB 为 2.5 GiB。保留 B25 两卡 local slot cap / owner 检验与 A0 KV credit，禁止重复加 credit。 |
| `engine/core/tier_loader.cpp:17–32,73–143,305–362` | 早期只算 `host_bytes + readers*scratch_bytes + host_reserve`；`check_ram` 只读全机 `MemAvailable`。实际 materialize 有 256 B 对齐、arena、entries/slices、Job 表；代码在 `arena.allocate()` **之后**才重复粗略 RAM check。与 L16 的 pinned ring、页表、栈、临时表、HTTP/Vision/runtime 预算不同。 | 保留 `payload == (host,gpu0,gpu1)` 和按 shard/adjacent owner run 的布局。先 dry plan 拒绝明显超限；再按同一 slice builder 算末端对齐、page-round 实际匿名 arena，并在分配 arena / pinned stage **前**复核完整 `host_charge`。所有乘加和取整 checked。对元数据/栈/页表、同步 scratch 或异步 ring、Target/DFly/bridge/Engram/HTTP/Vision（含 pinned）、OS 留量分别入账；仅对**证明不重叠**的阶段取 max，共存取和，已计在 B25 reserve 或 L16 runtime envelope 的字节不再加一遍。每个 plan 记录 `host_payload / host_arena / load_peak / serve_peak / host_charge / host_limit`。 |
| `engine/core/tier_loader.cpp:199–251,256–279,345–368` | 同步按块 `hipMemcpy`，reader 每 64 jobs 取一次全机余量，只有当前入参 cap 参与计划；post-load 检两卡 `min(HIP free, physical free)`。没有 L12/L16 的 `HY4_LOAD_SYNC`／`HY4_LOAD_TRACE` 或每个祖先内存闸。 | 带阶段的 admission 读取 `MemAvailable` 和所有可见 cgroup v2 祖先 `memory.max/current`（解析实际挂载和本进程 cgroup，不在服务模式把读不到当 `max`）。启动前对**增量**和剩余工作量比较，已在 RSS/cgroup 里的 charge 不再当未来增量；运行中覆盖压力、锁页失败、部分分配及取消。复用 L16 asynchrony 要移植 per-tier event/credit 与 drain，不复制 A0-only owner 分配；停提交、join、等待 GPU 和 AIO 的最后 consumer 后再退 lease。未证 drain，禁止复用/启动下一 owner。进程树另用系统硬限，**估算 charge 不是 OS 强制**。 |
| `engine/target/main.cpp:250–311`、`engine/target/target.cpp:291–352` | `Model` 在 Target/DFly 前；load JSON 是**分配完 Model**的日志，不是 READY。只有 B25 在 Target 和（若启用）DFly 后复查双卡各 **768 MiB**、全机 **2 GiB** 可用。B25 有 front/back/cache、pinned bridge；A0 可能另有 bulk engine。服务的 Monitor 线程故障只是置 stop，常驻 `serve` 路径不调用 `report()`。 | 去掉 `check_headroom` 的 A0 早退，把“基础实测 reserve”与“预算中将被消费的工作区”分开；给两种拓扑做共同 READY gate：实际总 charge/cgroup、所有 TID、双卡物理/HIP、BDF 与新鲜 RAS/温度，覆盖非 speculative 与 worker+DFly；保留 DFly 在 `target.tail()` 的语义。监控异常要让 supervisor 关 admission/锁存，不靠正常退出时打印。握手必须带拓扑、KV、chunk、loader 模式、限额、charge 与 ABI，不能由前端看到首行 JSON 就放流。 |

**数字的停止线。** `engine/core/expert_plan.hpp:9–16` 的 W4 slot 为 **3,649,536 B**；L17 台账的 B25 BF16 上限（不是实配）对应 4096 / 32768 / 131072 行时，按当前代码仅算 41×512 减去两个 GPU 已分配 slot、12×(4 MiB+4 KiB) staging、2.5 GiB reserve，得到 **60,645,572,608 / 61,061,619,712 / 62,495,887,360 B**。32K 只剩 **141,664,256 B（135.10 MiB）**，即使新增 charge 只是数十 MiB，实际 slot 比快照少 **39 个**也会单独吃光余量。128K 连 Q8_0 快照粗算也 **61,744,082,944 B**，先拒绝，不降低 reserve、不引用别的布局体检。该算式不含重新接入异步后各阶段的实际峰值；9/10 核改变 staging 数量时应重跑计划。L16 的 4096 FP32 双 16 GiB 合成 charge **61,026,871,520 B** 也不是 B25/真机 fit。见 `control/ledger/L17-vram-cascade-and-b25.json:13–25,40–50`、`e16074c:control/ledger/L16-anthropic-vision-handoff.json:22–28`。

**移植顺序。** 先挪 L16 的 charge/check 及事件链（`e16074c:engine/core/tier_loader.cpp:44–74,247–261,498–500,699–705`），保留 L17 `hot_device/check_split/check_slots`；L15 的 `192 MiB extra_host_bytes` 是其原路径假定，**不作合并版上限**。现树留下的 L12 `engine/core/tier_loader.test.cc:211–273` 引用了已不存在的 `async_load/ring_slots/extra_host_bytes/host_charge` 等字段；仅源码已证不相容，本轮没编译它。恢复测试入口时要同签实际 loader，不从文件存在或 `cpu-check`（只跑 decode/KV）推断 loader 通过。新矩阵须有 A0/B25、显式 lower cap、**恰等 57 GiB 通过 / 超 1 B 在 arena 之前拒绝**、overflow、嵌套 cgroup/不可见 controller、RAM/两卡一字节不足、短读和 HIP event pin/record/sync 失败、取消后无悬挂 consumer/无新 admission。同步/异步对比固定同矩阵、owner 和输入，记录物理读量、峰值、第一失败点。

**候选 `afbbadd` 的接手点（只读源码，不是验收）。** 已把 `host_ceiling` 作为 `Budget` 默认，`Layout::reserve` 在拓扑分支前夹限；`preflight` 在 arena 分配前按 padded arena、staging、页表、worker 栈与元数据复算 charge，并接回 bounded async。B25 保留 per-card slot cap，前后 stage 各守 owner，尾 tile 只在其 owner 做 head；A0 服务的 2 GiB HTTP/Vision 预算从原 4 GiB envelope 拆出，B25 在其 reserve 之外入账，须按候选布局重新 dry plan，不沿用上文的主线余量。`available_commit()` 只在写死的 `/sys/fs/cgroup` 找到 v2 内存文件时参与比较；找不到会退回 `MemAvailable`，不是服务 fail-closed。启动序仍先扩 affinity，且 post-Target/DFly 复查仍 **B25 专属**；`append()` 仍在收到输出后直接发布 `high_water/last`，比较器未闭合 §1.3 的 gate。保留已合入的 charge 和状态改动，优先补实际控制器/全树/两拓扑 READY、全行 finite 和 ordered Top‑5，再做同候选构建签收。定位：`afbbadd:engine/core/tier_loader.hpp:105–143`、`afbbadd:engine/core/tier_loader.cpp:45–74,241–261,702–724`、`afbbadd:engine/target/layout.hpp:58–104`、`afbbadd:engine/target/main.cpp:250–256,287–306`、`afbbadd:engine/target/target.cpp:394–413,437–458`、`afbbadd:engine/target/compare.py:10–23,67–89`。

### 1.2 CPU：9/10 核是经验证的有效集合，不是 reader 数或日志字符串

- **主线缺口**：`engine/target/run.sh:17–33` 写死历史 10 核 mask 和 OpenMP places，且先 build；`engine/target/measure.hpp:14–30` 把 initial mask 与 OMP places 做并集、只恢复调用线程。直接跑 target、server worker 或 standalone prefill 可绕过脚本；`engine/target/main.cpp:250–256` 在旧 affinity 扩张后启动 Monitor，B25 设 **12 readers**、A0 **10**，均不等于经审核的物理核；`engine/core/tier_loader.cpp:199–251` 没有每 reader 的单核 readback。
- **共用入口改法**：用 `engine/core/cpu_affinity.launch.cc:9–18` 的无 OpenMP launcher 在 libgomp 前绑定；显式加入 `engine/target/Makefile:11–22,48–50` 的发布构建（保留 raw target 给受审夹具，正式 CLI、bench live、server 与 replay 不走裸 CLI）。外部有效 cpuset 从**装载前**包住 supervisor、HTTP、monitor、AIO、读者、OMP、native 全树，独立读取所有 TID；启动前按本 boot 核对 online/SMT/L3/APIC，保存 boot/RAS 凭证。按过往确证拓扑，9 核 `0-8,12-20`、10 核 `0-8,10,12-20,22`，隔离 `9,11,21,23`；**不是当前现场读数**，也不能由 CPU 编号推出物理故障。
- **内层精确落点**：替换 `main.cpp:250–256,299–305` 的 `LoadAffinity`/固定 reader 数；在 `Catalog/Monitor/Model` 前验证有效拓扑及 OpenMP singleton places、线程数、每 worker 绑定及 AVX2/FMA canary。复用 `engine/core/cpu_affinity.hpp:77–87,105–140,199–243` 时，发布档 9/10 要求**精确数量和批准 group**：`select()` 目前只拒空交集，`startup()` 还会并入 OMP places；不得当族群边界，拒绝超集/缺项/继承的错误 places。在 `tier_loader.cpp:199–251` 给 reader/submitter/RAM worker 有编号地绑定 verified worker（总线程/栈/并行度有预算，辅助线程允许共用健康核，不偷用隔离 SMT），在初始化/装载/READY/运行阶段做 readback。单测/假 affinity 验被上层约束到 8 核、伪 topology、wrong OMP places、循环线程迟到/出界、probe 错误均禁装载；Linux 现场再验 TID、重复 bit parity 与 RAS。L15 `aff22bd:engine/target/main.cpp:295–326` 可作移植源，但其 OpenMP 验证在 Model 之后，不照搬顺序。

### 1.3 数值：exact 路径全行先校验，proxy 只裁宽，Top‑5 是离线发布门

| 位置 | 具体修复 |
|---|---|
| `engine/target/target.cpp:315–342,403–423`、`engine/target/state.hpp:18–25` | `forward()` 成功返回原始 logits，暂入 history 的 batch 随即发布 `high_water/last`。在 **exact tail 的 D2H+wait 后、trace/返回/发布 lease 前**校验 `k×120832` 的每个值（包括非 argmax 列、预填中间行及最终拒绝的 suffix）。移植 L15 `StepStats::classify`，保留 L17 `data_legs/copies`，一次扫描产生低 ID 优先 argmax。失败走 `rewind(0)`、失效 epoch/lease，错误/无成功终态；stream 未证排空则退休 owner。不要只给有统计指针的调用加检查。未物化 logits 的 prefill 块查状态/路由/有限性见证，最后 bulk tip 同 exact 验收；不伪造“校验了不存在的 logits”。 |
| `engine/target/decode.hpp:83–87,116–129,173–200`、`engine/target/main.cpp:22–31,97–120,338–344` | `best()` 和 CLI `greedy()` 只查 max element，NaN、−Inf 可躲在未获胜列；端到端 greedy 两边一样也能漏。合成/raw backend 的共同 helper 做全批 shape/finite 扫描再选择；统一到 prefill、verify、serial、leaf 合法复算，验完才提交 token/history。对 `target.cpp:128–199` 的 DSA/归约与 `engine/target/routing.cpp:76–93,156–172` 加 raw router/gate、CPU cold、Engram、draft/selected 状态边界的有限值测试；当前 router 的 post-sigmoid 分数检查不能检出被饱和成有限值的 raw ±Inf。不用 fast-math/finite-math 消除判据。 |
| `engine/target/target.cpp:426–459`、`engine/target/ops.hip:28–39` | proxy 的近似非有限值目前将对应位拒绝，首个拒绝点裁宽、至少留 anchor；它**不是** exact 结果，也不应让 future device-greedy 跳过 exact 检查。保持 screening 不推进 history、失效捕获，后续严格覆写并验证 ring/IndexPool/Engram；硬件/stream 错误仍退 worker，不能当正常 proxy miss。L18 压包可在设备归约 `{finite,fault_row,top1_low_id}`，返回所有实际 verify 行的状态，再进入 commit；full logits 的 parity/audit 路径保留，不把“4 B proxy mask”当 exact/双架构已实现。 |
| `engine/target/compare.py:10–23,67–89`、`engine/prefill/bench.py:81–101` | 目前 target 只校验 actual finite、写出有序计数却**只 gate Top‑1/set**；prefill wrapper 也只取 set。移植 L15 两侧 finite + 稳定 score 降序、**同分 token ID 升序** + 每行 ordered Top‑5（原 logits max abs ≤0.01 / rel L2 ≤5e−4 照旧，不放宽）；`bench/parity.py:39–64` 已是两侧 finite/稳定有序、按它自己的逐行阈值，不降级。只有真 vocab logits 做 Top‑5，Vision feature 用 shape/有限/同 profile 容限。错误诊断可原子落 status=FAIL + 首差，不以 `comparison.json` 存在判 PASS（旧脚本在 gate 前已写它）。 |

**已判别负例（本机）**：直接运行固定主线和 L15 的 `compare()`，只用内存合成文件读写。交换第 2/3 名、保留 Top‑1/Top‑5 set，max abs **1.00136e−5**、rel L2 **2.26763e−6**：主线实际放行（**5/5、5/5、0/5**），L15 报拒。对参考行的 NaN/±Inf，主线 `metrics()` 会产非有限值而非入口拒绝；最终严格 JSON 序列化可能拦下，**不声称整个 compare 会发布 NaN**。L15 `metrics()` 与主线 `bench.parity.compare_array()` 对三种值均在入口拒绝。目标 C++ full-row 未在本轮编译复跑；合并后用脏非获胜列、最后一个被拒绝的 verify 行、tie、第一/最末非有限行，断言没有新合法 prefix/ACK 输出/工具终态，并观察 worker 退休与后续冷启。

## 2. L15 脚本：保留可取证的 probe，不继承默认发布流程

固定对象 `aff22bd` 有真检查：冻结 OID、只发布显式 `exp/` ref、查远端/脏树、不强推、atomic push 后查 SHA；CPU topology/canary、L0 parity、真实 DFly 权重+**合成 target state** 的 LC 控制（ctx 64/2048、B2/4 的 845,824 logits+ID/置信度）、同 target 的无 draft K1／spec 比对、ordered Top‑5。台账的现场状态仍是 **历史 SSH 255，发布前停止，GPU runs=0**；不把其 offline/模拟 transport 当真实恢复。脚本本轮仅做 AST、Bash syntax 和内嵌 Python 判定器对照。证据：`aff22bd:control/recover_and_verify.ps1:19–96`、`aff22bd:control/recover_oak.sh:92–198`、`aff22bd:engine/runtime/measure.cpp:445–488`、`aff22bd:control/ledger/L15-lc-beam-and-audit-fixes.json:20–51`。

**P0｜拆开审批、准备、分诊、晋级。** `recover_and_verify.ps1:55–92` 的 `-PlanOnly` 在脏树检查**之前**退出；正常模式重新取 OID、SSH 采证并编译 canary，随后 dry-run/**实际 push**，再 SSH 建/复用 detached worktree、构建、跑十个 GPU 入口。`ConnectTimeout=5` 不是阶段时限；锁内每次 30 s 也不包括 SSH/构建/等待锁，不证明 SIGTERM 后排空。四个 beam/swap 冷启动单是允许的锁内时间就可占 **120 s > E 的 115 s**。boot ID 直到 push 后的 suite 才复验；suite FAIL 不撤销已推广的 ref。原脚本保留作维护期的 L15 专用入口，最终版缺省只出**已审核计划**，把分支发布、签收 staging 和晋级显式分开。审批绑定 immutable manifest（含候选与原生二进制 hash、选项、工具链 ABI、模型和金标、真实目的地、批准人/时效），不把 `-AlsoPublish` 或 `-ReviewedPreviousBoot` 的布尔值当审批。所有传输需明确无 BOM UTF‑8 和 exit/超时契约，不直接使用 PowerShell 用户默认 stdout→原生 stdin 编码发送 shell 源码。

**P0｜安全闸前后都有空档。** `recover_oak.sh:20–69` 对缺上一 boot journal/可选 RAS 数据只记提示，有限 grep 匹配为空仍可能放行；采样未绑最新 boot/阈值/审批，`pinned` 的 user scope 只查 cpuset（`:72–99`），没有有效内存祖先/cgroup、所有 TID/BDF 两卡温度/余量证据。末尾 `release`（`:191–198`）只写 MemAvailable/used snapshot；即使 VRAM 不退或读数空也不判失败，无 drain/锁读回。 `src-$sha.lock` 是源码树锁，不是 GPU lock。不能把 `finally Pop-Location` 当远端清理。另有小竞态：`engine/target/measure.hpp:37–67` 的采样 catch 与正常停止共用 `stop`，若背景采样在 `report() exchange→join` 之间失败，最后一次采样成功时可能不报。用独立故障位/异常对象、采样时戳和最大断档；H 必须现场证明确已停。

### 2.1 原样保留 8 个绝对窗口，只加有证据的用例

用 [总手册 §4](R1-master-synthesis.md#4-授权现场900-秒恢复与验证) 的命令卡与 `SITE_CHECK` 合约，**不是**把下表拼成现场自动脚本。T0=授权控制台的单调时钟，不能靠再次调用重置；前工序不完不借后窗，最后 60 s 仅清理。每案在预置 scope + 唯一共享 GPU 锁下，锁前/锁内 idle 与 guard；外层限锁等待、READY、运行和 cleanup，超时不能确认 GPU/AIO 已停时阻断后续。没有已链接 prebuilt/guard/相同 profile 的金标→**BLOCKED**；具备前提且实跑违背→**FAIL**；只有该 case 全部后置证据满足→**PASS**。安全 P0 任一未证/异常，只读取证与 H，不运行其他硬件窗口。

| T0 起秒数 | L15 现有覆盖与漏签 | v2 预置件的判定 |
|---|---|---|
| **0–120 s** | **G**：查 mount/boot 日志、历史 SMT/L3、canary；previous 缺失、APIC/有效整树 RAM、BDF/温度、RAS delta、上一 owner 排空均不足。 `aff22bd:control/recover_oak.sh:7–99` | 管理员核前一 boot（缺失不能当无 MCE）、本次 boot 复核和所有 TID/controller；有效 9 核、两卡身份/余量、manifest/锁存已验证才放行。10 核单独验。 |
| **120–230 s** | **A / L1、L10、L12**：L15 `check 17` 有旧 charge/峰值，不是主线短 W4/L12 同布局 sync/async。 `aff22bd:control/recover_oak.sh:155–175` | A0/off 单个签收现版 **`check 9`**（短 IDs）记录实际 loader charge/cgroup 与两卡峰、serial/greedy、真实 verify 宽度。旧 L12/L16/A0 的布局/异步模式不可互换；有余力才做同布局同输入同步对照。 |
| **230–330 s** | **B / L8、L12**：原有 loader/CPU、L0 对拍，不见真实权重的非连续 owner、多 token panel 和 stock W4/HYCB 匹配路线。 `aff22bd:control/recover_oak.sh:121–138` | 所有 owner 唯一；同精度 W4 / panel m=1 与 m>1 的完整值、重复性、finite/ordered 指标。只在无 resident server 且 RAM 余量签收时加 L12 预建 CPU 短对照；大 U 质量/PPL、同 layout IO 出窗，不给 L18 low‑m 优化签提前通过。 |
| **330–455 s** | **C / L9、L13、L16、L17**：L15 的短输入 audit/check 不走 L9 3+2 或长容量环，其 Target 只收 ≤4096。 `aff22bd:engine/target/target.cpp:309–312` | A0 先验同 Context 的真 bulk/末行/post-norm/IndexPool/Engram/DFly/K8 回退。环须 `capacity>4096` + 跨实际 guard span，不能把短线性当过。B25 在此窗**最多**加一个签收短对拍，若挤掉 A0 或不能排空，完整 L17 四格出窗。B25 的 `HY4_CHUNK` 目前控制 ACK，compute 是 owner-local ≤8 tile，不给它签 GPU0 bulk。 |
| **455–580 s** | **D / L11、L14、L19**：L15 明确 omit ViT；无 CPU 64×96 tower、HIP 小图或 WMMA。 `aff22bd:engine/target/main.cpp:299–307` | 同权重 64×96 CPU 金标→9070 XT 预建 HIP small→特征/位置/newline/iHC/真实首语言 token 分签；VII 经单独预算再跑。WMMA 只对签收实现追加小图 numerical smoke，1K/2K SLA、驻留/2K 物理峰值与 VQA 出窗。 |
| **580–695 s** | **E / L15、L18**：现脚本 `draft_slots && Q` 不要求实际 V=8；`swap=1` 并不要求触发（`swaps=hits=0` 仍合格）。`parity/speed` 的 legacy K8 replay 不能替代同 beam 用例。 `aff22bd:control/recover_oak.sh:137–189` | 先 B1 同输入 K1；已预置时做 B2/B4 和明确 hit/miss/sibling 履历的用例，需见证实际 V=8、`1≤V_exec≤budget≤8`、replay/回退、low-ID ties。evidence 缺 hit/miss 标未覆盖。L18 精确设备包需有同输入的全 logits D2H 对照，不以小 packet 或正面 greedy 代 NaN 负例。 |
| **695–840 s** | **F / L10、L11、L16**：只有 unittest，没有 native 联版 READY + curl/SDK 真回环。 `aff22bd:control/recover_oak.sh:124–133` | 同一个签收进程先 `/v1/models` 与 Chat JSON/SSE，再按 manifest 声明测 Messages（版本、thinking、两工具回放、usage/终态）与 inline 图。坏 sibling、stop/length、断线、native 无 done 用确定性假 worker，检查 raw bytes 及无可执行工具，不发真实工具动作。URL 当前不支持，feature 声明若与实际 404/拒绝矛盾才 FAIL。 |
| **840–900 s** | **H**：仅日志和 used 数字，不判 ACK/drain/锁归还。 `aff22bd:control/recover_oak.sh:159–198` | 停接单，查所有 TID/子 cgroup、共享锁及 GPU/AIO drain，核两卡回到签收 idle/reserve、RAS delta 和剩余高水位。写独立 boot/SHA/phase/result/first_diff 报告。排不干净保持锁存；900 秒到点只报告，不杀别人的 owner 或启动新进程。 |

**同一可执行入口选择与日志**：用总手册的 prebuilt argv，不跑会 build 的 `run.sh`、`bench.py` 或 L15 默认脚本；`bench.decode.live` 已取同一锁，不再套同锁。A0 基线环境显式 `HY4_TOPOLOGY=A0 HY4_VRAM_CASCADE=0`、默认 B1/leaf off、graph off、post-norm、固定 KV/owner；B25 用实际批准的 map/order **绝对路径**（`k1` 是 wrapper 解析，不是 native argv），`HY4_COLD=cpu`，不能让旧 HOT/rank 或可见卡序从会话泄漏。所有 deadlines/CPU mask、命令和输入摘要进入 manifest，以实发 `topology/kv/chunk/width` 和证据为准，非只看 env。**主线 `bench.decode.parse` 只找 `mode="adaptive"`，而 `check8` 发 `full`、开 screen 发 `cascade`；不能把后两者改名伪装通过**。合并 L15 的树验证，再为 L17 加 manifest 驱动的验证器：校验 expected mode、与各自 serial 对拍、`proposed_rows≥V_exec`、pruned_rows/counters、leaf 与 exact history、release evidence，失败不写 PASS。 `engine/target/main.cpp:234–249,324–337`、`bench/decode.py:67–121,171–217`、`aff22bd:bench/decode.py:67–145,195–206`。

### 2.2 超出 900 秒的联合签收：每个能力有正例、有拒绝、有状态见证

| 合并面 | 必跑的正/负例与归档 |
|---|---|
| **L0–L13 共用底座** | build-only 窗跑 L0 固定 checkpoint/gold、L1/L12 load 峰/模态与 copy faults、L2 双 arch 覆盖 AVX2/HIP、L3 Engram/index/SWA hash/KV、L4/L7 独立 serial vs K8、L5/L8 唯一 owner+非连续 map/route、L6/L10 post-norm + 7Q/8V、L9/L13 真实 prefill→verify、L11 target/ViT+bench。L10/11 的 CPU fixture/历史 replay、L13 109 kernels IR、L17 113 kernels IR 是不同档次；加完整 ROCm native link/ISA/ABI，再由已授权现场用同 SHA 真权重，不能用 IR/同名 fixture 单独晋级。 |
| **L15 × L17** | 先 **A0/B25 × cascade off/on** 4 个单 owner cell（manifest 固定 W4/precision、短 `check8`；下同拓扑固定 owner，分拓扑各自 serial 基准；另以同 fp32 gold 交叉比 A0↔B25）。短 CLI 的 cap 为 `max(512,prompt+gen)`，测 4096/32K 容量要用预置 `serve CAP`/对应 fixture。再验 B1→beam B2/B4/leaf on/off，组合不能跳过 masked proxy/nonfinite→trim（anchor 存活）、确实进过 screen、确实有 prune/miss、回退/取消/稀疏与跨环、tail capture/weights/device 一致。先不混开 leaf 与 cascade；联合开启须明确 screen 对合法 sibling slot 的作用、**exact-only** commit、无额外 target 行，账单看真实 cold jobs/bytes 与 `V_exec`，不是估算 AL。L17 的 164→86 data legs 和 4 B mask 来自 host 仿真，不是真 DMA 或整轮流量。 `control/ledger/L17-vram-cascade-and-b25.json:7–11,27–50`。 |
| **L16 × B25** | `e16074c` 原生 Python HTTP adapter 的确收 JSON/SSE、已证独立 fixture 的 849 个 stop/length 切分、真实 SDK/BPE+脚本/CPU worker（台账）；**仅 loopback 受信子集**。它不是 Wave 11 全合约：`service.py` 没有版本头白名单/认证，`messages.py` 支持的是 `enabled/budget_tokens` 与 disabled 路径，不是 adaptive/full API；503 ≠ 设计 529；签名只证明进程内原文，不签租户/成功终态；inline PNG/JPEG，不接 URL，也未用 L14 HIP。发布前明确支持的两版本和 Pi/SDK 字段、合法签名/篡改/异常未封存/重启过期、工具回放双射、成功/断线/stop/length、half-close；未做认证/隔离不开放给不受信调用者。L16 44 个 handoff 配对、25 个 slice/policy 组合与 7 类 mock fault 不代表 B25：A0 bulk 末块的 tip/所有 recall、B25 owner-local ≤8 的前后两 stage、后置 capture 与末层同步、DRAM bounce 和尾设备 DFly 必须各验。合并时先以 owner+position ABI 适配，图片未证的拓扑明确拒绝而不静默丢图；用真正 C++ pipe 与 L0 同精度首 token 证明图→embedding→iHC/M-RoPE→state。 `e16074c:control/ledger/L16-anthropic-vision-handoff.json:7–36`、`e16074c:engine/server/messages.py:10–16,45–75,86–117`、`e16074c:engine/server/service.py:92–105,195–235`、`engine/target/target.cpp:304–342,362–388,462–474`。 |
| **L18** | 固定对象仅计划。设备 greedy：每个 exact row 的 FP32 logits 与 host argmax 对拍，两架构/tail owner、半槽/all equal/tie/非获胜 NaN/±Inf、最后拒绝行、reset/cancel、无 packet 或非法计数/epoch；只在完全相等且返回包实测 <256 B 后换默认。V=8 原 full D2H **3,866,624 B**，纯 copy 按旧独跑 D2H 约 **0.589 ms / 0.271 ms**（9070/VII），非实机收益。intra-layer overlap 不拆 V8，观测同一 layer 的事件关键路径、CPU m=1..8 复用与实际 decode，保 barrier/收尾顺序；低 m HYCB 用同 routes/稀疏 union/dtypes、完整 parity、大 U 配对及 p95，不能以尚未定因的 cache 或解包作为现场结论。 `907d3fa:control/briefs/L18-device-greedy-and-overlap.md:8–16`。 |
| **L19** | 固定对象仅计划。gfx1201 BF16/FP16 WMMA 双架构构建、gfx906 fallback、保持 FP32 softmax/LayerNorm/acc、按 L0/L11 → 64×96/矩形 → 1K/2K 阶段数值与语言输出签收；先 parity/显存/取消，再分冷暖计时。总手册 2K d80 的 **261 ms 纯算术下限**、933 MB/图上传约 **143 ms** 仍成立，不能把 200–250 ms 或 1K<80 ms 写进验收通过项。当前 Engram 是按 site 提交（`runtime/engram.cpp:125–150`）、按 row 读 4/8 KiB（`core/engram.cpp:39–77`）；新增跨表 page dedup 要以 shard 身份+对齐 offset 去重，跨页 row 两段散回原序、排除 padding，保留 prev2/rollback，验证每槽、每层 byte parity；**512 rows 不等于最多 512 页/一次系统调用**，部分 submit/完成乱序/EINTR/短读/取消要有界且排空。B25 共用 descriptor/host 结果但按各 stage 释放；proxy 必须不触发该 I/O。单测通过后记录 requests、aligned bytes、真实读量、layer 1/11/21/31 等待和 layer 0 重叠，不预报 100% 隐藏。 `47f1e1a:control/briefs/L19-vit-wmma-and-engram-prefetch.md:8–15`。 |

### 2.3 定稿时的分支快照：哪些已写进代码，哪些还不能签

最终把后续状态另钉在 `main@9e8b502`、L18 `7225fe4`、L19 `4be138f`、L20 `3e0dfac`，不随分支再次移动。主线 `adf140f..9e8b502` 仅增 R2 文档和 brief，所审源码及 §1 行号不变；本机主线回归仍记在实跑的 `adf140f`。§2.2 中的 brief 只描述初审切点，不能据此称新固定对象仍无代码。

- **L20 `3e0dfac` 已接 L15 + L16，未接这两个 L18/L19 实现。** 相比 `afbbadd`，现在构建 `build/safe`、早检查 9/10 核数量、在 A0/B25 的 Target、以及启用时的 DFly 构建后都调 `ready`（估算 charge、全机 ≥2 GiB、双卡各 ≥768 MiB）；exact tail `forward` 在 D2H 后、trace/状态发布前分类全部输出行。两侧 finite、有序 Top‑5 比较器和 bench 三模式计数门都在候选：本轮同 SHA 合成 `test_compare` **2 通过**、`DecodeTests` **7 通过**（含 cascade 的 prune/leaf 预算及历史 replay），不等于真权重。仍要补：实际 controller 缺失拒绝、全树 cap/TID 读回、把 OpenMP 验证从 Model 之后前移、替换未经联合测量的 192 MiB 额外 charge，并单独证明 A0 bulk tip（不是该 `forward` 路径）的有限值和发布顺序。两份恢复脚本与 `aff22bd` **逐 blob 相同**，P0 发布顺序、时限和 H 的缺口不因合并而消失；L16 Python 树与 `afbbadd` 相同，native 状态另验。定位：`3e0dfac:engine/target/Makefile:11–22`、`3e0dfac:engine/target/main.cpp:19–27,274–289,321–335`、`3e0dfac:engine/target/target.cpp:339–348,387–395`、`3e0dfac:engine/target/compare.py:10–23,67–89`、`3e0dfac:bench/decode.py:67–96,211–222`。
- **L18 `7225fe4`（代码 `689a751`）已有设备 greedy、整轮 overlap 与 low-m HYCB。** 台账的实际 verifier 是 CPU/delayed-copy mock：K8 head D2H 请求 **3,866,624 → 64 B**、K1 **483,328 → 8 B**，含 signed-zero/低 ID ties、非有限拒绝与错包负例。不是实际 DMA 或 GPU shuffle/ISA 已验。合并后先保留 host/check 和审计用全 logits，按 §2.2 在两架构、两拓扑尾设备验；独立分支默认 device 不作为联合栈默认的依据。HYCB 配对区间跨 1，部分 p95 回退，仍不替换 W4 默认。见 `7225fe4:control/ledger/L18-device-greedy-and-overlap.json:5–16,55–66`。
- **L19 `4be138f` 只接了 Engram 页/范围合并，未接 WMMA ViT。** 代码基于 committed history 生成四个 site 的 round 请求，合并提交后再按 site 收取、散回；现有 fixture 覆盖最坏 **512 rows / 1024 pages**、重复/跨页和部分提交。仓库新增 mock `check-engram` 与 Linux 真权重 direct-pread 对拍入口 `check-engram-real`，本轮未执行，不据此签实际 SSD/RAID 等待或“完全隐藏”。L18 的逐 site feature futures 与 L19 的单 round I/O 都改 Engram；联合时保留单一请求/排空 owner 并验证顺序/字节/错误路径，不叠两层提交。只有同 SHA 的签收短探针才在 C 的同次短 prefill/verify 记录页与各 site 等待，不另加冷启动；否则列出窗未签。见 `4be138f:engine/runtime/engram.cpp:61–118`、`4be138f:engine/core/engram.test.cc:147–171,193–215,303–325`、`4be138f:engine/core/Makefile:8–23`。

**后到对象的范围核验（不重开验收切点）。** `main@88bea74` 仅新增 L21 brief。L19 在 `4be138f` 之后的 `e0f8643` 已追加 streaming SigLIP2、gfx1201 Wave32 BF16/FP16 WMMA 和 gfx906 Wave64 分派；源码有双架构 `check-ir` 入口，不代表已原生链接或已跑。此对象未进 `3e0dfac`，本轮没有执行其 IR、HIP parity 或计时；D 窗和出窗 SLA 门不变。见 `e0f8643:engine/vision/Makefile:5–29`、`e0f8643:engine/vision/vit_wmma.hpp:35–39`、`e0f8643:engine/vision/vit_hip.hip:362–369`。

## 3. 隔夜交付：先提供真实 quickstart，再装可启用的 unit

**缺件已核实。** 固定树 `adf140f` 无根 `README.md`、根包入口/构建清单、`pyproject.toml`、`hy4-server`／`hy4-engine` 已注册命令或任何被追踪的 `.service`；已有的是子目录 Makefile、`engine/server/requirements.txt`、源树 module 和 [Wave 10 的待实现 unit 草案](R1-wave10-client-handoff-ops.md#32-拟交付的-user-unit)。此报告内给可落地样板；**没有新增这些可执行件、没有安装、没有把当前 repo 称为 turnkey**。

| README 首屏要写清 | 当前事实与包验收 |
|---|---|
| **支持范围／零承诺路径** | 版号、Git OID 与构建 SHA，默认 A0/greedy/cascade off；当前 main 文本 Chat 对**受信本地**客户端、单序列、默认 127.0.0.1:8080/4096 槽，没有认证，`X-Hy-Session` 不是身份。 `/health/live` 是进程 HTTP、`/health/ready` busy 也 503，不能拿它当 watchdog。Messages/Vision 只有对应签收 build 才列支持；L16 没有 URL、多租户/全 Claude API；L14/L18/L19 没有真机 SLA。 `engine/server/__main__.py:14–32`、`engine/server/service.py:165–198,234–235`。 |
| **依赖与产物** | Linux x86‑64 AVX2/FMA/OpenMP、ROCm/原生 ABI（gfx1201 + gfx906:sramecc+:xnack-）、`libjansson.so.4`；`engine/target/Makefile:1–22,42–50` 生成 `engine/target/build/target`，无独立包/镜像。Python 建议 pin 经实测 ABI 和 wheel hash：主线 h11/Jinja2/tokenizers；bench 还需 Python≥3.11 + NumPy/jsonschema，CPU Vision torch/Pillow、独立提取权重时 safetensors。L16 wire 多 jsonschema，Vision 另列可选 extra。模型/templates/金标来自授权路径，不内嵌 checkpoint 或真实密钥，不在启动下载或安装依赖。 `engine/server/requirements.txt:1–3`、`e16074c:engine/server/requirements.txt:1–5`、`bench/__main__.py:22–65`。 |
| **命令名不是等价包装** | 现在：`python -m engine.server --model … --target … --port … --capacity …`；预建 native `target MODEL {parity|bench|speed|serve|decode|spec|check|check8|audit} …`；`python -m bench`（`--out` 在子命令前，目录新建、不能用已有目录）。待打包：`hy4-server` 走同一个受审 supervisor，不直接跳过锁启动 Python；`hy4-engine` 保留 native 位置参数并走 safe launcher+同一锁；`bench` 保留 module 为主（可装 `hy4-bench`，不抢通用命令名）。`--help`/版本/doctor 检查仅静态，不装载。所有名字在干净 venv/bundle 中实跑 --help、错误参数和无权/缺 guard 负例后才在 README 标为可用。 `engine/target/main.cpp:199–233`、`bench/__main__.py:41–75`。 |

### README 可复制示例（标明哪些是 CPU-only 和现场限定）

**这几条只用已安装依赖，不会打开现场 GPU**。在源码树根执行；`$OUT` 指新的输出父路径，子目录由 bench 创建；wire 不传 endpoint 是脚本化流，replay 是历史 L7，均不能当模型通过。

~~~bash
python -m engine.server --help
python -m bench --help
python -m bench --out "$OUT/wire" wire
python -m bench --out "$OUT/replay" replay
~~~

**只有已通过 §1 与 G 的预建工件才使用下面入口。** 安装过程在准备窗单独完成；`r1_locked` 指总手册的单锁函数，内层 site check + 外层阶段监督是必需依赖，不是 PATH 上现有命令。先做一次 native，排空后才在另一阶段启 server；不并发、不重入同锁。主线不合格时保持 BLOCKED，不把以下示例当作 workaround。

~~~bash
# oak 专用短检查（绝对 TARGET/MODEL，审批的 IDS、参数和预算来自 manifest）
r1_locked env HY4_TOPOLOGY=A0 HY4_VRAM_CASCADE=0 "$TARGET" "$MODEL" check 9 "${IDS[@]}"
# 次阶段：短回环 HTTP smoke，不是由 systemd 常驻的入口
r1_locked env HY4_TOPOLOGY=A0 HY4_VRAM_CASCADE=0 "$PY" -m engine.server \
  --model "$MODEL" --target "$TARGET" --port 8080 --capacity 4096
# 服务 READY 后在观察终端发无工具测试，必须验 HTTP/JSON 的真实终态
curl --fail-with-body --silent --show-error --noproxy '*' --max-time "$HTTP_S" \
  http://127.0.0.1:8080/v1/models
curl --fail-with-body --silent --show-error --noproxy '*' --max-time "$HTTP_S" \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"Hy4.1-flash-INT4","messages":[{"role":"user","content":"OK"}],"max_completion_tokens":8,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' \
  http://127.0.0.1:8080/v1/chat/completions
~~~

永远区分 `engine/target/run.sh serve` **会 make、用硬编码站点参数、锁内 30 s**（`engine/target/run.sh:17–33,74–122`）与不 build 的签收启动器。在线 `bench decode` 也会自行取得共享锁，不能在服务占有时并发或嵌套；900 s 已用手册短 IDs，不用名义 `code.fix` 做满 cap。公开 README 不贴私有 IP、鉴权头、日志 payload。若站点只能给本地单用户访问，就只发布 loopback 本地用法。

### systemd 样板（设计件，直到 supervisor 与 guard 到位之前禁止 enable）

选择 `oak-direct` 的**管理员安装 system unit + 非 root 专用 UID**，避免把 Wave 10 的 `oak-ubuntu` user/linger、mount 和权限直接套用。路径仅为拟发布布局。资源 drop-in 由管理员签收才写；未知主机无默认 CPU mask。针对当前主线，`hy4-supervisor` 尚不存在，**不要把 ExecStart 改成裸 `python -m engine.server` 假装支持 notify**。

~~~ini
# Proposed deploy/systemd/hy4-server.service; not installed
[Unit]
Description=Hy4 guarded single-owner inference
RequiresMountsFor=/mnt/z /opt/hy4
StartLimitIntervalSec=1h
StartLimitBurst=3

[Service]
Type=notify
NotifyAccess=main
User=hy4
Group=hy4
WorkingDirectory=/opt/hy4/current
ExecStart=/opt/hy4/current/bin/hy4-supervisor --config /etc/hy4/site.toml
StateDirectory=hy4-server
StateDirectoryMode=0700
RuntimeDirectory=hy4-server
RuntimeDirectoryMode=0700
UMask=0077
LimitCORE=0
NoNewPrivileges=yes
MemoryAccounting=yes
MemoryMax=57G
MemorySwapMax=0
OOMPolicy=kill
TimeoutStartSec=6min
TimeoutStopSec=45s
WatchdogSec=60s
KillMode=mixed
Restart=on-failure
RestartSec=20s
RestartPreventExitStatus=77 78

[Install]
WantedBy=multi-user.target
~~~

`57G` 为二进制 GiB；这是**整树最后一道上限**，不是给模型的配额。site drop-in 必须下发获准 `AllowedCPUs` 和 `MemoryHigh < MemoryMax`，必要时下调 hard cap；历史 9 核值只在 G 重证后可用。supervisor 应判定配置/控制器缺失即 78，查看 `EffectiveCPUs`、祖先和 `memory.{current,peak,events,high,max}`、`memory.swap.max` 及每个 TID，不接受仅打印预期。服务 UID 需经审核的模型读权限、共享锁协议权限与实际两卡 DRM/KFD group/device ACL；不要用 root 运行，也不要添加会挡掉 GPU/监控的随手沙箱选项。管理员 guard 提供带 boot/单调时间/安全阈值的只读样本，持久硬件 latch 不由服务自行清除。

**启动/结束语义是包内接口**：`GUARD → LOCK → LOAD + ABI/owner/calibrate → WARMUP → READY`，PID 主进程在真回环/资源闸通过后发 `READY=1`，`WATCHDOG=1` 只随事件循环、native ACK/真实计算进度与 RAS/温度样本健康发送；busy 不是故障。锁跨 cold load/warmup/服务/ACK drain 持有，重启先确认上个 owner 与设备已释放，老 KV 无条件丢弃。错误码建议 77=硬件/排空锁存、78=预条件不齐、70=可冷恢复的软件故障；热/不可纠正 RAS/OOM 重复必须让独立守卫阻断无限重启。 `KillMode=mixed` 让主进程先停 admission、取消和等子进程；超限清理整个 cgroup 仍不证明 GPU/DMA 停止。时间值是**常驻 commissioning 起点**，不继承 smoke 的 30 s、不替代逐阶段实测。现场发布前用目标机的 `systemd-analyze verify` 和 `systemctl show` 读回资源；经批准才做首次启动、忙负载无误重启、合成 RAS/压力负例、退出/重启/空闲显存与守卫复位演练。本轮 Windows **没有运行 systemd 或安装 unit**。参见 [systemd.service][sd-service]、[资源控制][sd-resource]、[cgroup v2][cgroup]。

### 出版判定（给发布负责人）

1. **整合前**：冻结一份 Git SHA 和所有 lane 的已签收源，先拉通 A0/B25 的 loader/affinity/数值与 bench v2，再并 L15 beam / L16 wire、loader、handoff，不整目录覆盖 L17。L18/L19 若不进本 release，显式 feature-off/缺件记录，不能写“全 lane PASS”。适用的 root README、CLI wrapper/help、依赖 lock、版本/预建 artifact 清单、ops 与 unit 配置示例作为同一个候选审查。
2. **窗前**：CPU、完整语法/协议/错误负例、双 arch 构建与**原生链接**；输出 manifest 含仓库 SHA、binary/.so/venv hash、ROCm/驱动与 BDF、checkpoint revision、gold hash、预算、CPU/TID/内存 cgroup、flags、test IDs、阈值、预计耗时与升级联系人。准备回退到上一个**已验签的不可变 bundle**（不是换环境变量继续用旧 KV）；发布与开机必须有分离批准，不能 auto-push/自动启用。
3. **窗内与出窗**：先只跑上表，留原始、可重放、脱敏的 JSONL 和绝对时间/退出原因；出窗分别签同 build 的 B25/beam/工具/Vision/Engram/线程故障、性能回归及 24/7 生命周期。只有实际 feature 满足启动资源、原生数值/HIP/端到端判据，才可宣告该 feature 支持。任何 P0 缺证：发布候选仅可**待验**，不启用常驻 unit、不促进默认。
4. **失败恢复**：停止整树并确证释放，保持硬件锁存。审阅 first_diff/真实 VRAM/CPU/RAS 再决定批准的版本 rollback；不删除热工件、不自动清 latch、不杀非本 owner、不重试已可能产生工具副作用的请求。后续恢复走同一条 guard 与 probe。

**本轮实际执行**：主线 `adf140f` 两条 Python CLI `--help`；服务 loopback **14 通过、2 跳过**（本地 tokenizer / 已编 native CPU fixture），选定 bench **18 通过**；实走 `bench wire`（1 条合成 PASS）和 `bench replay`（6 条历史 PASS），不是模型吞吐。固定 L15 脚本 AST/Bash/Python 语法与纯内存 verifier 对照：**V 最大仅 3、swap/hit=0** 可过当前判定；异常 synthetic VRAM 数字也能过（只校验两个元素），删 peak 则拒。当前 PowerShell 的 dummy 原生管道字节以 `EF BB BF` 起始，提示该配置下的编码风险，**不是复现 SSH 失败**。同样以主线实际 parser 核实 adaptive 正例通过，full/cascade 被旧 mode 筛选拒绝。没有执行两份恢复脚本、运行真实模型/设备、构建 C++ 或采集现场值。

**L16 证据边界。** `e16074c:control/ledger/L16-anthropic-vision-handoff.json:7–36` 的 **24 项服务、27 项 Vision/bench 通过、1 项 ViT oracle 跳过** 是历史独立分支记录。Vision 使用真实 PNG/JPEG 预处理和合成 `8×3072` 特征，不是全链路真图推理。本轮固定 L16 的整个服务 suite 在 **43 s** 的本机期限内未完，849 切分挑测也未完整跑完。L20 候选的 `engine/server`、`engine/vision` Git tree 与 L16 完全相同；对 `afbbadd` 固定快照重跑 `/v1/messages` 的 thinking/工具回放和缺 native `done` 的 fence，实际 **2 通过、0 跳过**（loopback、Python 夹具，无 SDK/真 tokenizer/模型）。这不替代整套服务回归，也不证明新合并的 native loader/state、真权重、两卡原生链接或现场 drain。`afbbadd:engine/server/test_http.py:323–370,410–448`。

## Sources

- 本地固定对象与行号见各节；既有 [900 秒总手册](R1-master-synthesis.md)、[双协议合约与 L12 审计](R1-wave11-anthropic-and-coldaudit.md)、[systemd 与现场守卫草案](R1-wave10-client-handoff-ops.md)。
- [systemd.service][sd-service]、[systemd.resource-control][sd-resource]、[Linux cgroup v2][cgroup]：启动通知、控制器/有效 cpuset、内存硬限和实际读取语义。文档不是目标站点版本、控制器或权限已通过的证明。

[sd-service]: https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html
[sd-resource]: https://man7.org/linux/man-pages/man5/systemd.resource-control.5.html
[cgroup]: https://docs.kernel.org/admin-guide/cgroup-v2.html
