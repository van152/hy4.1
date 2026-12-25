# R2 Wave 17 — oak-direct 复机两小时 A/B 与自动晋级协议

**结论：先做短窗原 W4 保真，再比较速度；不把两小时当成全栈签发期限。** L5 已见过分开跑数秒就反转赢家：本协议用固定时间槽内的随机 **ABBA/BAAB**、同输入重置、请求组级置信界和独立排空门。坏健康/坏数值立即停；样本不足、路径未接通、同窗原精度参考装不下，一律不晋级。本文只设计未来经授权的现场实验；本轮 **零 GPU、零 SSH**，没有恢复、推送、部署或新的 tok/s、PPL、recall 实测。

## 1. 先冻结能执行的比较

机器为 RX 9070 XT 16G（G0，gfx1201 wave32）+ Radeon VII 16G（VII，gfx906 wave64）+ Ryzen 9 3900X/60 GiB DDR4/NVMe。对象是 Hy4.1-flash-INT4（[Wave 15 固定 checkpoint](R2-wave15-memory-envelope.md)，revision `511b3709fccd1889fbc2f5abb8b957fbdbaf1872`）。GB/s、GB 用十进制，GiB/MiB 用二进制。以下「已合入」按本地审计切点 `0c2b0e2ad8f820ef28cbc7ef9b3ef98e84f71f86`，不是现场工件签收。

| 候选 | 实际可见入口与限制 |
|---|---|
| A0/B25、post-RMSNorm DFly、LC B=1/2/4 | `HY4_TOPOLOGY`、`HY4_PRE_NORM=0`、`HY4_LC_BEAM`。B25 尾 25…41、唯一 E/head、DFly 与五个 taps 在 VII；不是单一拷贝开关。`check`/`check8` 内部**先串行后投机**，可对 token，不是平衡的测速入口。`check8` 也不保证真 V8。[main.cpp:270–402](../../engine/target/main.cpp#L270) |
| 64 B greedy / overlap | L23 代码 `836b69c`，merge `8bde6f9`，`HY4_GREEDY=host/check/device` 已在主线；测 host vs device，check 只取证；`HY4_OVERLAP` 固定，默认 off，不把它的收益送给 greedy。L23 的 IR/mock、native CPU wire、synthetic fit 均非 ROCm 10.2 双卡验收。[L23 ledger](../../control/ledger/L23-l18-merge-and-packaging.json) |
| global/code | 用冻结的 train-only 完整 ID order、实际 owner 与同槽上限；联合代码有 `HY4_EXPERT_ORDER`/`HY4_BASE_SLOTS`/`HY4_REINVEST`，这是**加载参数**。[L21 分支](../../control/briefs/L21-domain-hotset-profiles.md) 的 profile/morph 与 [L26 接线](../../control/briefs/L26-unify-l21-domain-profiles.md) 不等于此 SHA 已有 `--profile code` 或安全热切换。落盘表可先走 stock order+重载，不擅自启 morph。 |
| Q8_0 / HYCB / A70R | `HY4_KV=q8_0` 有布局入口；无端到端已验性能/全网质量。W4 是原始冷格式；[L24](../../control/briefs/L24-cold-mixedbit-e2e.md) 仍是 mixedbit loader/dispatch 工单证据，不能靠传 `HY4_COLD_FORMAT` 证明走过。A70R 另需变长 sidecar ABI、protected IDs 与 exact owner，不能用固定 HYCB 的库测试替代。 |
| C=2 / compensated FP16 ViT | [L22](../../control/briefs/L22-prefix-tree-and-c2.md) 是分支证据；[联合 HTTP](../../engine/server/service.py#L207) 第二活动请求返回 429。ViT `fp16x2` 是 G0 的 [HIP encoder](../../engine/vision/hip.py#L24) 选项；gfx906 此模式回 FP32，**不算命中**。默认 [HTTP vision](../../engine/server/vision.py#L50) 可走 CPU tower，不能用其返回 200 当 WMMA 端到端验收。 |

**清单（先登记，后开盲）：** SHA/二进制及依赖 SHA、checkpoint/tokenizer/chat template、同 boot ID、BDF→HIP index/实际 ISA、亲和/OMP、控制器和功率策略、路径/容量/owner map 与冷热 ID、精度/sidecar、context/chunk、图/重叠/级联/leaf、prefill/reuse、seed、采样/stop、输入 cohort 与排班、端点/最小效应/样本数/绝对截止全部冻结。缺少参数实际读回或实际 kernel 路径证据＝`BLOCKED`。只用 greedy、无 sampling/温度/罚分；默认 A0/W4/FP32/9 核/C1、host、draft/图/overlap/cascade/leaf/reuse off，显式传参，不依赖默认值（长窗 KV 默认会变 BF16）。试验复制进程不能并存模型；试验期间不改 governor/SDMA、不 drop cache。

**P0 硬前置：** 有本/前 boot RAS 证据、NVMe/model/gold/预建件可读，确认排他 owner 锁前/锁内均 idle；本 boot 重测 CPU/core/cache/SMT，旧候选 mask `0–8,12–20`、OMP 单核 `0…8`；禁旧问题核及兄弟 9/11/21/23，核对全 TID（含 AIO、reader、Python、worker）。对 native AVX2/FMA 原核及候选核做固定输入各 **240 次** K8/U16 同实现逐位复跑、跨实现数值/短宽金标和错路 rollback，无漂移才签 9c；12c 的 25/240、12/240、反转 places 28/240 是停用证据，不是硬件病因结论。10c 不在本轮。

- 逐卡 `F_d=min(HIP_free_d, sysfs_total_d−sysfs_used_d)`；该卡各 arena/对齐/staging/KV/tail 加 reserve 后 ≤`F_d`，**READY 至结束每卡剩 ≥768 MiB**，峰不超该卡 total（用物理采样及分配/回退高水位交叉查，不把两卡合池、不把 Q8 credit 算两次）。A0/B25 及所有阶段单独核验。
- 含 loader/pin/AIO、页表/栈/metadata、KV/ViT/草稿/HTTP/C2 及各阶段重合量：`0<charge≤configured≤61,203,283,968 B`。逐有限祖先 `current + 本 case 尚未入账增量≤memory.max`，守较小 caller cap；封闭 scope 整树峰 ≤有效 limit、swap=0、无新增 high/max/OOM/kill 事件，`MemAvailable≥2 GiB`。无法读任一关键控制器不按无限处理。[W15 §§2–5](R2-wave15-memory-envelope.md)、[R1 恢复审计](R1-wave15-verdict-and-final-audit.md)
- W15 的 **8.33 MiB** 是 L20 空卡合成差额；L23 改账之后 9c 空卡 4K 模型余 **269,436,704 B（256.95 MiB）**，两卡各少 160 MiB 则拒绝，仍不是本 boot 余量。历史逐卡可用 **17,035,964,416 / 16,270,712,832 B** 仅供重算盘；优先试 `capacity=512` 短 CLI，不能拿它签 4K HTTP、更不能强塞 5,207 槽。
- **不把 `recover_and_verify.ps1` 当成两小时入口。** L23 版虽先采 RAS+CPU，仍在远端 pinned build/GPU smoke **之前实际 push**；`run.sh` 先 make，默认 10c，30 s 只在锁内，不包等待、编译、锁外比较或排空。以已授权、预建、同 SHA 的单 owner runner 开始；不调用恢复脚本、不推送。现 checker 已查 greedy=check/overlap=1/ring=8/charge，但 `check8` 的非零 proposal、leaf 计数、双正数峰值与 JSON 默认解析不能替代最大真宽、活 leaf、物理峰及重复键拒绝。[恢复入口:82–96](../../control/recover_and_verify.ps1#L82)、[run.sh:25–43,84–111](../../engine/target/run.sh#L25)、[checker:14–80](../../control/verify_recovery.py#L14)

现成命令只作授权后的 **smoke**：在受控 scope 内用 [预建 `bin/hy4-engine`](../../bin/hy4-engine) 的 `$MODEL parity $TRACE_DIR`（目录已存在），GPU owner 释放后以 `python3 engine/target/compare.py "$TRACE_DIR" "$GOLD"` 对 L0；`bin/hy4-engine "$MODEL" check8 17 48 25 3477 341 269 8778 299 12749 2472 32 25` 对投机，`audit` 核同 anchor 的 pre/post；每命令另显式设置已冻结 flags。入口自己拿共享锁，不再双锁套用；它只能做 30 s 预建 smoke，不能凭 `speed`/`check8` 的顺序测速过门。确认至少需能读回所需 flags、按固定槽发两个独立请求、重置到冷逻辑状态、切换或重载臂、输出 normal wall/覆盖并独立 drain 的已审 runner；当前 stock 私有 [worker:17–63](../../engine/server/worker.hpp#L17) 没有逐请求切这些旗标。没有工件就记 BLOCKED，不绕过锁或改生产脚本。

## 2. 配对结构、时间与样本

[L5 Graveyard](../../GRAVEYARD.md#L32) 的 8 行轮转与数秒分跑反转是直接负例；同批 recapture 还变了 **130/45,223** 个 held-out top-16 set。先冻结语料和参考，路径错跑/不重复不是可剔除的「离群」。L5 train 用于排名；L5 test 可复算命中，**不再当做新盲性能/质量测试**。

1. **试验单元为四腿 block，不是 token、layer、verify 行或四个独立样本。** 同一分层从封存列表取两个不同请求 `x,y`；等间隔时间槽依次跑 `x,x,y,y`。每 block 独立随机一比特：0 → `A(x), B(x), B(y), A(y)`；1 → `B(x), A(x), A(y), B(y)`。同一输入只与自身比，顺序互反；两臂槽位索引之和都为 3，消除等间隔、加性一阶时间漂移的主效应，不保证消除非线性、carryover 或与策略交互。seed 和分配表事前冻结，不能按观测速率重新抛签。`B` 指候选臂，与 LC beam 宽的 `B=2/4` 区分。
2. **快切与重载，用同一配对结构。** 快切须同预建 image、同一个 owner、每腿独立 `rewind(0)`/allocator generation、KV/DFly/Suffix/Engram 状态及待退休 DMA/AIO 清零，重新 prefill 同 IDs；原 W4 热 payload/scales 不动。bench-only runner 若不能真正在请求边界切某开关，就按重载做：**每腿**销毁旧 owner 并完成 drain，等锁、load、READY、等量固定 warmup、试验、退出；连中间同臂两腿也重新启动。不得双模型、非平衡先跑完 A、跳过 READY 或用旧 QA/CLI 结果补腿。热 cache 条件保持等价；冷 cache/冷热 morph 的代价单列，默认不改文件缓存或系统。对 layer/固定输入诊断仍每 8 行轮换，不把它当生成样本。
3. **固定格点（含 wall 外成本）。** 先做 2 个不计分的 A/B block（互反顺序）测 prepare/normal decode/drain；槽长 `δ=P+J+D`，每段取两种臂 pilot 最大时长加 0.25 s 向上整秒。`P` 含 reset/等锁/装载/暖身/prefill，`J` 为 normal decode，`D` 为腿末清理。每腿在槽起点加 `P` 开始计分（误差 ≤100 ms）；空余等到固定下一槽，不追赶。C2/ViT 另记从事前同一请求到达的 TTFT，不把等槽填充算进 TTFT。每个窗口留出 pilots、取证/分析与 drain（`≥180 s` 给重载确认）；开跑前检查 `4nδ+附加成本≤窗长`。迟到不延长 T0，不能丢慢臂；无法按计划完成是 HOLD，不用短账过门。
4. **短窗最小样本。** 单一业务层（如纯 code）固定 `n=16` blocks，32 个不同请求、**32 请求/臂**；五域产品声明固定 `n=25`，code/math/zh/en/chat 每域 5 blocks、**50 请求/臂**。每轮按五域各一次排成一个时间 cycle，共 5 个 cycle；域次序事前固定。测试短文档 ID（约 48–192 prompt IDs）、同最大 17 输出、**每个正常计分请求 16 个 decode commits**（故 512/800 commits/臂）；选择锁定参考达到此长度的独立请求，不按候选 EOS 或耗时选取。未齐 16 的腿保留并报告；若语义应等价则以参考序列判错，否则不能签此定长吞吐。C2 用相同两独立会话构成一个请求单位（每用户 16，64 请求和 ≥1,024 commits/臂/16 blocks）。ViT 每声明尺寸桶 16 blocks/32 独立图文请求/臂，输出定长同前。`bench/cases.jsonl` 的 12 个现有长输出病例可做配对正确性和独立外部复核，重复同 prompt 不得给 n 增量。
5. **温度/干扰判据先于解盲。** 同时记录 CPU Tdie 与两卡 hotspot/有效频率、功限/节流、外部 runnable/CPU、NVMe & cgroup I/O、PSI、RAS/重置/进程、peak、锁与队列上/下沿。相同暖身探针之后，配对腿起点 CPU 差 ≤3°C、每卡 hotspot 差 ≤2°C、各核心/两卡探针有效 clock 差 ≤5%；无别的 GPU owner/热节流。示例操作线冻结为非试验 CPU ≤0.45 个物理核等效、非试验 NVMe I/O ≤20 MB/s、memory PSI full ≤1%（腿窗）；证据缺失不算合格。前/后以同 A 做各 2 个 A/A blocks：合并假增益绝对值 ≤2%（64 B 效应较小，要求 ≤0.5%），前/后对照速度漂移 ≤5%；超线整窗 HOLD。慢本身、B 引起的功耗/热/等待/页错误计为结果，不能当外扰删掉。只能在标签盲态按明确**外部**事件废整 block，保留原始记录，按预排每域/单层最多一个替补；硬故障、错结果、timeout 不得替补漂白。不得只收 ABBA 或只保留赢的一腿。

## 3. 计分与置信界

**运行速度 = 总有效 decode commits / 外层 normal decode 墙钟。** 从 prefill 产出首 token（pending anchor）之后到最后一轮提交并等完所需依赖，首 token **不计**为 decode commit；含草稿、suffix、所有 verify、拒绝/rollback、paid V1、EOS/发布前 CPU 等待。TTFT（含预处理/prefill、有队列的含排队）、load-to-READY、drain、per-user 统计另表。不得用 K8 positions/s、fenced `bench`、嵌套 kernel event、只成功的部分窗，或把多次 per-case tok/s 做算术平均。L23 [`decode_us`](../../engine/target/decode.hpp#L145) 是外层边界的起点；比较 HTTP 时固定 ACK 路径并另报端到端，不拼接 native 与 HTTP 钟。

- 每轮重算主 append 宽 `m`、活 sibling `h∈{0,1}`、`V=m+h`、`Q=V−1`、`A` 为实际接受的非 anchor 行、`C=1+A`；`1≤C≤V≤8`，`sum(C)=len(output_ids)−1`。另存 pruned/屏筛成本、实际送入/预测 IDs、正确前缀、EOS、KV 回滚及 head bytes。送验后拒的行仍计 V/时间，筛前裁的行只不进 exact V（其筛成本仍计）。`AL=sum(C)/rounds`；分 policy、域、档位同时报 paid 草稿率、paid-V1、按真实 V 的 AL/拒绝、无草稿槽，`sum(C)/sum(V)` 与冷 bytes/commit。固定 V8 AL 不替真实宽度，7+1 两次 append 不算一次 V8。[bench/decode.py](../../bench/decode.py)、[L7 ledger](../../control/ledger/L7-spec-e2e-and-sync-kill.json)
- 对有效 block `i` 明细汇总 `(C_Ai,T_Ai,C_Bi,T_Bi)`，增益 `R=(ΣC_B/ΣT_B)/(ΣC_A/ΣT_A)`。时间、ITG/TTFT、单用户速率、PPL 同时按下述有配对的 resample **重新计算**各自统计量；不分别 resample 两臂。ITG=p95 用户可见非空产出块间的墙钟空档（含停顿，不将一次多 token burst 平均成多个小间隔），nearest-rank p95。尾比记 `H=p95_B/p95_A`；报告事件数、请求数及最慢请求，短窗 p95 不是长压 SLA。
- **Bootstrap 固定 100,000 次，种子 `17000+门编号`。** 主分析按域有放回抽同量整四腿 block；单业务层另做环形相邻 2-block bootstrap，五域另做按完整时间 cycle 抽样（每次仍覆盖五域、保持 cycle 内时间顺序）。报告主分析双侧百分位 95% 区间；晋级用两种分析中较保守的单侧界（下界取 min，上界取 max）。百分位取经验 CDF 的左逆，序号 `max(1,ceil(p×B))`。持续自相关超过上述簇、两种结论冲突或 A/A 不稳时 HOLD，换独立时间窗，不假称 bootstrap 消除了偏差。
- **只一次固定 n 读晋级**；不按当时赢家选 profile/beam、上下文、尺寸或增加样本直到过。编号 01–12 一轮最多 12 个预登记候选，`α=.05/12=1/240`，使用 `q(α),q(1−α)`。同一候选的所有约束必须同时通过（交并检验；不把各客群边界宣传成同时 95% CI）。主效果正向的计分另对 block 的 `T_A−T_B`（ViT 用图文 TTFT 和）做随机化符号翻转，n=16 枚举 `2^16`，n=25 固定 131,071 次翻转并用 `(1+#≥observed)/(1+draws)`；要求 `p≤α`，仅检验尖锐「任一时槽均无处理效应」的零假设，不把它当平均 ≥门槛的精确检验。效应置信界仍以 bootstrap 为准，故跨家族 5% 是设计目标，不是带相关性的分布无关保证；精确二项 needle 界另见 §5。
- **n 是可用下限，不承诺功效。** 例如 block log-ratio SD=.04，真实 6% 要明确跨过 3% 门，正态近似 80% power 约需 **24** blocks；16 个常应 HOLD。只可按**独立 pilot、未知确认结果前**上调固定 n 并重新冻结排期，不能用同批 pilot/report 自选通过。多个容量/域/beam/图像桶若独立发 verdict，须各占登记槽或以后另立批次；两种服务目标（speed/memory）不能看完数据选对自己有利的。

## 4. 逐开关自动晋级线

表中 L/U 是 §3 的晋级界，不是点估计。每行先过 P0、§5 同 scope 质量、覆盖、同值 clock/cap、无 stop/error/取消/丢请求、独立 drain。除特殊注明，`U(p95 ITG 比)≤1.10` 且 `U(p95 TTFT 比)≤1.10`；等号合格，缺数据不合格。owner/precision/业务只准一维变化；唯一合并实验是最后的栈复核。

| 门 | A→B；适用范围 | 额外必过的精确线、覆盖和失败去向 |
|---|---|---|
| 01 | W4 无 draft → 同驻留 post-RMSNorm DFly adaptive，LC1、cascade/leaf off | `L(R)≥1.05`；ITG `U≤1.25`。≥64 paid draft rounds，跨 ≥16 请求；其中 ≥32 真送验 `V≥2`、至少一轮真实主 V8 在**独立制导 correctness** 中命中；拒绝后 commit/rollback 与同 target 串行逐 token 同。先核同 anchor 的 pre/post taps/采集，再跑 adaptive；这是整个 post+suffix policy 收益，不是把 RMSNorm 修复差单独算速度。 |
| 02 | global order → code order；冻结纯 coding 输入、同拓扑、同实际逐卡槽数、同 KV/草稿/冷格式 | `L(R)≥1.10`，冻结 teacher ID 路由重放的实际 GPU hit 差 `L≥+0.10`（+10 pp）；每 commit 冷 payload `U(B/A)≤0.90`。若运行时读回不同槽或 order，拒绝归因。「70.06%」是历史 1,066/4,141 槽的路由锚，不是强制命中率或容量；未知混域保持 global。 |
| 03 | A0 → B25，host full logits、W4、同 KV、同草稿状态、cascade=off | `L(R)≥1.03`。同 rank、相同可执行的逐卡 caps、同请求与形状；证实 owner/tail/桥与有效 payload。owner 改变导致热 ID 改变时，只签「布局+其确定性放置」整体，不能归因给桥或 64 B；若公共槽/容量不成立则只记容量，不能用另一长窗凑对。 |
| 04 | 同一 tail 的 host → device greedy，check 在独立质量腿 | `L(R)≥1.005`，两尾分别签（只登记一个尾作确认，另一尾先 smoke）；实际 K1 是 `483,328→8 B`，单次 K8 是 `3,866,624→64 B`，check K8 `3,866,688 B`。所有实际提交/弃行同 argmax，K1…8 正例、低 ID tie/±0/坏非获胜元素负例，full-logit/trace/采样仍可用。没有 score/数值同源校验，或只命中 7+1，不能签 64 B 单包。 |
| 05 / 06 | LC1 → LC2 / LC4，只改 beam，swap off | 分别 `L(R)≥1.03 / 1.05`，ITG `U≤1.25`；各有 ≥64 paid beam rounds/≥16 请求、≥32 轮真送验 ≥2，实际 beam 宽、有序候选/置信度日志和分宽接受/成本账。两者均过默认选 **LC2**（少状态/成本）；要宣称 LC4 更快需另做 LC2↔LC4。leaf swap 不晋级：若另测，必须见活 hit 和 miss rollback，flag=1 不是覆盖。 |
| 07 | BF16 DSA→Q8_0 DSA（SWA 等不变、无 slot reinvest） | speed 型 `L(R)≥1.02`；或事前登记 memory 型 `L(R)≥0.98`，实读 KV payload 差至少 `12×480×physical_DSA_rows_per_layer B`（等行数；逐层求和），且计划 & 实峰有余。32K/128K 全 logical rows 对应 **188,743,680 / 754,974,720 B**，不是 token/s。BF16 同窗参考不足只记装箱。 |
| 08 | 原 cold W4→固定 HYCB v1，hot INT4-g128 与 BF16 scales 逐字节相同 | speed 型 `L(R)≥1.05`；或事前登记 memory 型 `L(R)≥0.97`。每冷 panel 原 `3,649,536` B→`2,379,008` B，核实际 arena/padding/峰 (无全量 W4 影子)；同 cold IDs、`m=1…8` 命中原生混位。60 s screen 仅拒绝性；正式原 W4 同窗质量不可缺。memory 型还要当次 peak 低于 scope cap ≥1 GiB，签名不写成「提速」。 |
| 09 | 固定 HYCB→A70R（同 hot/owner），另有对原 W4 质量臂 | `L(R)≥1.03`、实际 padded cold resident `W4/A70R≥1.700`（按此 owner 冷 ID，包括 115 个未见 cold W4 identity 的规则，不套访问均值）；正式 PPL 同时过固定例与 W4，见 §5。只有 byte gain/NLL 不显著则 HOLD「共赢」。 |
| 10 | C1 单路串行 dispatch → C2 双路，分别独立 histories、无 draft | 两请求同一时刻到达、先各 prefill 后开纯 decode 钟；C1 逐个 decode，C2 同 clock 下共享 MoE 任务，`L(R_agg)≥1.20`。另跑等到达 HTTP/服务腿（C1 客户端排队，不把 429 当吞吐）：`U(p95 TTFT 比)≤1.10`、`U(每用户 p95 ITG 比)≤1.50`、每用户活跃速率相对自己 C1 `L≥0.60`（从该用户首次 decode dispatch 到最后提交，含过程内的所有等待；首 dispatch 前排队另进 TTFT）；0 丢单、串历史、提前结束或饥饿。记录共享 task 数/unique panels/重复量、第二套 KV/Engram 峰；`append(2)` 同一历史和两份各装一次权重都不是 C2。W13 模型 C2/C1 聚合 26.90/19.99，用户 13.72/19.99；L22 replay 冷 panels 只少 1.14%，不把模型增益归给 DDR 去重。 |
| 11 | 同 G0 HIP ViT FP32→fp16x2，LLM、pixel/resize、cache、上下文固定 | 主要是延迟：`U(p95 图文 TTFT_B/TTFT_A)≤0.85`、`U(p95 纯 encoder wall 比)≤0.90`；图文文本 decode `L(R)≥0.98`、`U(ITG 比)≤1.10`，纯文本路径不变。按 64×96、256×288、2048² 实际网格单列；只签已完整独立配对的桶，不能把 IR/算力下界或 CPU→GPU 搬家算精度提速。 |
| 12 | 冻结已逐项过门的完整组合 vs 同 scope 初始控制 | 新盲 blocks，`L(R)≥1.05`，重验累积质量（对最初同窗 W4/FP32 或已声明参考）、实际峰和排空；不能乘单开关 CI、跨 workload 接阶梯或以组合成功归因给某一个开关。不签长窗/服务就不更新该作用域。 |

## 5. 保真、PPL 与 32K/128K recall

**因果参照和取样不能省。** 必须有相同 tokenizer/IDs、位置/网格、逐 leg 独立状态和同精度参照；量化比较只改一个因素。所有真实请求 correctness 另走未计时 full-logit shadow/replay；teacher forcing 对同 (doc, prefix, position, next-id)；对 speculative **每个实际送验 row（包括将拒的 suffix/sibling）**用该分支的同前缀串行重算，不能拿正确主路的别行当 reference。比较 full vocab 120,832，NaN/±Inf（含非胜者）或漏行直接 FAIL。对小金标、EOS/部分拒绝、chunk tip/回滚、前缀 changed/image swap、同一 input 三次可重放做确定性负控。日志比较用固定的低 ID tie、±0 等价；head `check` 当前检 argmax ID，现场还需验同 logits 胜者 score 或在独立固定行 fixture 中核 score，不能声称现 checker 已覆盖。

**严格定义（下表均为 proposed 放行线，例外注明既有门）：**

- `e∞=max_row,vocab |z_B−z_A|`，`e2=max_row ||z_B−z_A||₂/max(||z_A||₂,1e−12)`；不中心化 logits、不对列截断、用 FP64 归约。Top-5 是**整行同序列表**比率，不是 set/交集；按域给最差者，且过小金标每行 top1 不变。误差最大值是已测行的硬上限，不把它当总体上界。保真所有测试行 top1、ordered top-5、set 必须相同，所有自由生成 IDs/停止理由/commit 后状态同；不同 owner 或归约顺序的浮点路径允许误差窗口，不称逐位等价。Device greedy 对**同一** logits 的 key 仍为 exact；Q8/HYCB/A70R 可以对自己的串行目标 exact commit，不等于恢复 W4/FP32。
- **五域 PPL：** 每域 ≥40 独立、与 train/tune/测速不重叠的文档（同一文档多个窗口合并成一个簇），每 doc 256 固定有效 next-token labels，即 ≥10,240 labels/域。固定 tokenize/BOS/EOS/ignore mask、上下文桶和标签位置；不要用自由生成字符重新 token 化。大 logits 逐 KV 窗流式对账或用已签参考 trace，不让两份全 logits 或 W4/混位模型同时驻 RAM，也不在测速时开 trace。计算 `d_g=Σdoc,t(NLL_B−NLL_A)/Σdoc,t1`，用 FP64 logsumexp；`ΔPPL_g=100·expm1(d_g)%`，报告各臂 PPL、绝对差、相对差；三臂宏平均按五域等权、同文档对齐抽样。每域配对 doc bootstrap 100,000 次，种子同上、重采整文档；按 §3 单侧界在 log 域过门。下表「+x%」指 `U(d_g)≤log1p(x/100)`；Top-1/Top-5 比率同用 doc 簇下界并按域，不把 10,240 标签当独立。图文域为 image-conditioned 的 code/math/zh/en/chat 标签（固定同图/同 scatter IDs），另查纯文本不受影响；纯文本 PPL=0 差不能替 image-conditioned。不同 context 桶不混 PPL；短 PPL PASS 不外推长窗。
- **Needle：** 每个 cap=32,768/131,072，各 10/50/90% 深度，各 positive、changed、absent 独立判（18 格）；input 必须预留 32 output slots，准确计划 **32,736 / 131,040** 个渲染后 ID（含模板和图像占位），按实际 offset 校验。用 `answer.strip()==gold` 保留大小写且不接受解释，changed 禁旧值、absent 的 gold 锁为 `NOT_FOUND`；未标定达标的 baseline 不能当参照。每格的 n 是不同底文/needle 的配对数，同一底文的变体不重复算组内 n；正例 warm cache 回放只作状态负控。现 [bench needle](../../bench/__main__.py#L51) 的 `--length` 是输入长度，只接受 4096/32768/131072，且 [要求 `context>=length+32`](../../bench/probes.py#L142)。其 36 个确定性变体是 smoke，不是 n。要做**正好** 32K/128K cap，须预建导入 exact IDs 的 runner 或等价的可校验语料构造；CLI 现状不能用 `--length 131072 --context 131072` 凑数。
- **Needle 的统计门：** 逐格记录 `A✓B✓,A✓B✗,A✗B✓,A✗B✗`。对两臂各 `L_CP(recall)≥.90`（positive/changed），`L_CP(recall)≥.95`（absent）；对 `A✓B✗/n` 用单侧 Clopper–Pearson `U_CP(k,n;α)`，不以 B-only wins 抵销遗失。零损失仍有上界 `1−α^(1/n)`，不能 bootstrap 全零声称「零风险」。按冻结的各格检测，α=1/240；若 n=200/300/600 且 0 损失，上界分别 **2.7031% / 1.8103% / 0.9093%**。样本/参照缺一格只签实际覆盖，不宣称完整 32K 或 128K。

| 质量类型 / 同场 A | LM logits `e∞ / e2`（最大值） | Top-1 / ordered Top-5 | 五域 ΔPPL 上限 | 32K 和 128K 每格 |
|---|---:|---|---|---|
| Lossless：布局/热表/DFly/LC/greedy/C2 对同原 W4/相同 KV，同图条件 | **0.01 / 5e−4**（L20/L23 ordered parity 既有；扩展到本协议有效行） | **100% / 100%**，逐 token/EOS 等价 | 每域 `L(d_g)≥−ln(1.001)` 且 `U(d_g)≤ln(1.001)` | `n≥600`、逐例输出等价、0 新错，`U_CP≤1 pp`；两臂 recall floor |
| Q8_0 对 BF16（12 个 DSA latent；SWA、RoPE 等不变） | **0.25 / 0.012** | 下界 **99.5% / 97%** | **+0.5%** 每域 | `n≥300`，`U_CP≤2 pp`；两臂 floor |
| 固定 HYCB 对同 owner W4 | **0.50 / 0.020** | 下界 **99.0% / 93%** | **+1.0%** 每域 | `n≥200`，`U_CP≤3 pp`；两臂 floor |
| A70R 对同 owner W4；另对固定 HYCB | 对 W4 **0.50 / 0.020** | 下界 **99.0% / 93%** 对 W4 | 对 W4 **+1.0%** 每域；对固定例宏平均 `U(d)≤ln(.999)`、各域 `U≤ln(1.001)` | `n≥200`；对 W4 及固定例各 `U_CP≤3 pp`，三臂各 floor |
| G0 compensated FP16 ViT 对同 HIP FP32 ViT | 下游 LM **0.05 / 0.002**；features/锁定 stage **0.01 / 2e−4**（L19 原视觉门） | 下游下界 **99.5% / 99%** | 图文每域 **+0.3%** | 带同图上下文 `n≥600`，`U_CP≤1 pp`；另验纯文本等价 |

- **校准依据不是实证放行。** L13 synthetic Q8（2,048 行 latent e2 .00535447、max .0196533）不是整网 logit 门；Q8 先比 BF16 才能隔离，声称相对原 FP32 须再有同窗 FP32 累计 A/B。L19 的 small/rect compensated CPU rounding 最坏阶段 **.00102997/.000009263**、**.00473023/.000054622**，V26 未补偿 BF16/FP16 max **5.204/.160**，不是 HIP 2K 质量。ViT feature/grid/packing 新行、patch 顺序、相同 pixel hash、变图不得旧 cache 一并查。[L13](../../control/ledger/L13-grand-unification-v1.json)、[L19](../../control/ledger/L19-vit-wmma-and-engram-prefetch.json)
- **冷混位筛查不是 PPL 试验。** 先预打包并做 W4 同 owner identity stamp；不把 pack/identity 算进 60 s。W16 CPU-only 卡上 4 线程、L0 五 ID `802 8778 299 12749 341`、604,160 logits 全 finite、5 行 top1 相同、4 标签平均 `d≤ln(1.01)`、确认真实 cold touches。内层 60 s 包 imports/I/O/forward/score；外层按 W16 用 58 s+2 s 的停机/排空保护，124/未排空不 PASS。A70R 声称「PPL 更接近 W4」另要同 doc 三臂 bootstrap `U(mean_g(|d_A70R,W4,g|−|d_HYCB,W4,g|))≤0`；更低 PPL 与更接近原模型不是同一句话。[实现](../../engine/kernels/cold_mixedbit.py#L202)、[Wave 16 §5](R2-wave16-layer-adaptive-bits.md#L162)
- **W4 参考 B25 32K/128K 有真实装箱先决条件。** W15 历史费用下，B25 128K Q8_0 CLI 原 W4 **62,181,013,184 B** 超帽，固定 HYCB **41,597,912,768 B**，A70R **37,801,080,512 B**，只是条件装箱。先过 32K 再试 128K；没有同窗合法原 W4 reference（或同模型、ABI、owner、精度、输入、口径可证同值的预先签收金标），只能给 `CAPACITY_FEASIBLE / QUALITY_BLOCKED`，不能以 HYCB vs A70R 或缩短窗口代原 W4 reference。Q8 若以同 HYCB 下的 BF16 对照，仅证明该配置的增量质量。记录原精度参照如何取得，不提高现场硬帽绕过。[W15](R2-wave15-memory-envelope.md)、[W16](R2-wave16-layer-adaptive-bits.md)

## 6. 绝对两小时排班（未来授权后；到点不借窗）

所有时间相对首次持有本 run 监督的 T0，准备好同 OID 工件、语料、对照及参考后才起钟。此处不重启、不拉取/构建、不部署，不让 30 s 内 timeout 冒充现场 supervisor。**每个确认使用新盲 blocks**；先依赖安全、再用计分证据。「探针/允许下一个实验」和「晋级」严格分开。

| 分钟 | 固定动作、退出条件 |
|---|---|
| **00–10** | P0：RAS/CPU/互连与本 boot 9c AVX2 canary，scope/逐卡容量与硬截止；任一不可证都不拿 GPU owner。确认试验 runner/工件与 manifest。 |
| **10–22** | 9c A0 短 CLI 原 W4/FP32、无草稿/host，先金标、K1/K8 真宽、错输入/重置负控、A/A 与本 boot 串行正常基线。最低可用档不通过则停止。先准入尽量小的短窗，不要求 4K HTTP。 |
| **22–36** | P2：在同驻留条件下验 post-RMSNorm captures、串行 commit、paid V1，然后尝试 **01**；同槽 code 先准备 order/验 manifest、剩余才跑平衡探针。可逆 runner 不存在就不拿 `check` 的串行先跑作确认。P2 纯容量 BLOCKED 且 P1 健康，允许下窗独立短 B25；正确性/健康失败禁止跳级。 |
| **36–49** | P3：短 B25 原 W4+host 先验真尾/桥/ordered parity 与容量，已入围的臂才做 64 B check（不可同 A0→B25 一次换两个变量）。若 B25 未签，仅在原 A0 做独立 64 B correctness。慢重载通常只够 1–2 个不计分平衡 blocks，不签 **03**。 |
| **49–56** | P4：前 GPU owner 清理证实后，已有 pack/W4 identity/同 owner 与匹配本机库才做**一个** 60 s CPU 拒绝筛查，默认固定 HYCB；否则仅 dry 布局。A70R 只有固定例通过后才作为另一预登记候选，不串三次 full forward。 |
| **56–60** | 第一小时独立 H：停止 admission、验证 drain，封存证据，确定第二小时在预登记范围内选快速或重载轨。不是重置 T0；没有 H 不进任何下一轨。 |
| **60–73 / 73–85 / 85–99** | 快轨：**02 code** → **04 64 B** → **05 LC2**、有整窗预算才做 **06 LC4**；按各自门的前置和固定 n 走。未签 B25 则 64 B 用最后已签 A0，仅签该尾；code 不能热安全切换时走重载轨或 HOLD。光装载已超窗口的开关不通过减少样本补齐。 |
| **99–104 / 104–108 / 108–112** | 快轨剩余诊断：先 07 Q8 和 08/09 长度/sidecar/参照装箱；再 10 C2 双历史+共享/拒绝路径；再 11 Vision 同 HIP 网格/feature 路。仅已有**同 scope 正式质量证据**且能按完整 n 取样才计确认，否则只记 smoke/BLOCKED。12 组合复核同理，不能从各窗借样本。 |
| **60–112（重载轨，替代快轨）** | **只确认一个**事前指定且过前置的重载开关（优先纯 code 的 02；若预登记主要问题是 tail 则 03；无合格参照则不转入近似速度宣称）。16 blocks 需 **64 次**单 owner 启动；L1 历史 21.71 s 当作每次装载，**仅 load 23.16 min**，不含等锁/READY/warm/timing/drain。16 blocks 加 ≥180 s 后 `δ≤45 s` 才可能入窗；五域 25 blocks 要 `δ≤29 s`。本 boot pilot 不满足则只取平衡探针，留窗外确认；不把反复请求塞进一次 load 来伪造独立重载 n。 |
| **112–120** | 独立 H：禁止新 admission，收取消/EOF/native ACK，等待真正 AIO/HIP 完成，确认专用 scope 进程树为空、共享锁归还、两卡回该 boot idle、RAS/cgroup/peak 无新增坏事件并 seal。外部绝对截止包锁等、子进程、比较和排空；失联/未证释放时锁存拒下一 owner，不能去杀别的 owner。 |

**自动判定仅输出签收记录，不触碰生产默认。** 每个 `(boot,OID,model,scope,A,B,protocol_seed)` 生成 `REJECT`（硬门错）、`BLOCKED`（无参照/入口/允许容量）、`HOLD`（超时、缺样本、界未达到）、或 `PROMOTE(scope,mode)`（全证据、H 通过）；health/drain 异常全局 `STOP`。 `SMOKE_OK`、`CAPACITY_FEASIBLE` 可作为观测字段，不能覆盖 HOLD/BLOCKED。已签短 CLI 不授权服务/长窗，2 小时后仍默认上一条已签回退配置。

每 block 记 ordinal/slot/比特、case/digest、实际 flags/topology/owner 与 format、输入输出及各轮 ids/rows、`N,T,TTFT,ITG`、load/reset/drain、逐卡 HIP/sysfs/分配字节与 cgroup/CPU/clock、invalid 理由。严格 JSONL：拒重复键、非有限、缺失/重放的腿、错误顺序/身份、假峰或未真正结算；保留原 logs/阈值/CI seed/退出码，不只保存 PASS 摘要。`PROMOTE` 需独立审阅的证据指纹与 rollback 选择，生产变更需另获批准。

## 7. 最终测速阶梯：历史值、条件模型、现场门分栏

以下是**同 workload/短窗/有效 scope**的记账方式。令 `S_i` 为此 boot 下一行的**配对控制臂** normal tok/s，非老记录或之前单独热跑的数；现场门实际查 `L(R)`。右栏演示**仅当**同一 live workload 起点刚好为 16.724783、且每阶恰到相对门时的算术，不是下界连乘 CI 或未来预报。五域→纯 coding 不允许沿同一个数字分母；切域先重测 `S_i`。

| 顺序 | 已知数据 / 条件估价（非新实测） | 实际晋级目标 / 条件算术例 |
|---|---|---|
| L4 → L7 | L4 历史 uniform **11.27 K1 tok/s**（K8 **26.50 positions/s**）；L7 HOT flat138 normal **16.724783 K1 tok/s**，59.791507 ms/K1、197.177728 ms/K8、**40.572534 K8 positions/s**。L7 另一次 fenced sync **18.950593→3.535918 ms** 不能再扣进 normal。 | 历史锚 **11.27→16.72**；本 boot P1 重测，不要求复制 12c/旧布局历史绝对值。 |
| L7 档 → post-RMSNorm DFly | 修后的真实 AL/出速**未知**。W14 A0 5,207 槽、10c/40 GB/s 模型：global W4 K1 **15.071**；假定 AL8=3.8/6.0 时 **17.724/V3 或 22.842/V7**。L7 旧四例 AL 1.641、**17.232 vs 17.713**；旧六例 20.443 不能冒充修后。 | `L(R)≥1.05`，以同常驻、同 9c 原 W4 无草稿 `S_1` 为基准；例 **17.56**。 |
| DFly → 70.06% coding 表 | W14 路由 **73,371→109,378 / 156,128 =46.994→70.057%**；条件 W4 冷读 **1.269011→0.716873 GB/token**。同模型 code W4 K1 **19.888**；spec **24.352/V3 或 31.674/V7**。当前实际 slot 要重算，纯 coding 才用 code。 | `L(R)≥1.10`，同 coding requests 的 global `S_2`，例 **19.32**；不是把命中率倍率乘前档。 |
| A0+code → B25+code；再 host→64 B | **两跃分别测**。B25 跨 owner bridge 仍在（K8 两类 49,152 / 393,216 B/leg）；[L17](../../control/ledger/L17-vram-cascade-and-b25.json) 的 164→86 是满触达 mock legs。K8 head 减 **3,866,560 B**，L1 大包 D2H 单流等价 **G0 0.589199 / VII 0.270845 ms**，没扣归约/小包/host wakeups。不是 B25 加 64 B 的净提速；若测不到净收益保持 host 或 A0。 | `L(R_topo)≥1.03`（例 **19.90**），再 `L(R_head)≥1.005`（例 **20.00**），各用自己的 live A；无可核 B25 绝对 tok/s 预报。 |
| B25+64 B 原 W4 → HYCB 1.534× | 条件压缩 **1.534058×** 不是速率。W14 的 **28.495/V4 或 37.956/V7** 仅是同样 5,207 槽 **A0**、10c/40 GB/s、cost 4.72571 ms、混位 5 µs/unique panel 的模型；9c/38、5,027 槽对照 **27.103/V3 或 35.811/V7** 同为模型。没有 B25 原生解包/驻留与同精度配对 AL，**不填 B25 混位绝对预测**。 | speed 型 `L(R)≥1.05`（例 **21.00**），且对真实同窗 W4 过正式质量；memory-only 无提速里程碑。 |

来源：[L4](../../control/ledger/L4-e2e-target-engine.json)、[L7](../../control/ledger/L7-spec-e2e-and-sync-kill.json)、[L1](../../control/ledger/L1-memory-tier-loader.json)、[L6](../../control/ledger/L6-dfly-sub3ms.json)、[W13](R2-wave13-domain-profiles-and-batching.md)、[W14 §3](R2-wave14-domain-matrix-and-morph.md#L111)、[W15](R2-wave15-memory-envelope.md)、[W16](R2-wave16-layer-adaptive-bits.md)、[R2 总览](R2-master-synthesis.md)。例如用 L7 的 normal 时墙和 L6 G0 h2048 草稿代理 4.72571 ms，固定 V8 的条件 break-even 是 `E[C8]>(197.177728+4.72571)/59.791507=3.37679`；现场应该按真实 V 与实际 paid/no-draft 轮比较 `ΣC/ΣT`，不从一个 AL8 反推整机速度。现场交付表填写本 boot 的 control/candidate tok/s、CI、ITG/TTFT、AL、peak、质量和 **PASS/HOLD/BLOCKED**，空项不填模型数。

## 附：CPU-only 统计核参考

以下 Python ≥3.10 片段只复核 estimand、重采样单位、门线算术、二项零错上界；**不是** telemetry/质量/自动部署程序。`strata` 每项为同域四腿块列表，`time_groups` 单域用循环相邻两块，五域用完整时间 cycle；`draw_time` 总是返回恰好 n 个 block。完整 scorer 对 PPL/尾部/needle 必须照前述作用域和计数合同分别重算。

```python
# wave17_stats
import math
import random

ALPHA = 1 / 240
DRAWS = 100_000

def quantile(sorted_values, p):
    return sorted_values[max(1, math.ceil(p * len(sorted_values))) - 1]

def throughput_ratio(rows):
    ca, ta, cb, tb = map(sum, zip(*rows, strict=True))
    assert min(ca, ta, cb, tb) > 0
    return (cb / tb) / (ca / ta)

def paired_bootstrap(strata, cycles=None, gate=1, draws=DRAWS):
    rows = [row for group in strata for row in group]
    n = len(rows)
    assert n and all(strata)
    rng = random.Random(17000 + gate)
    def draw_by_stratum():
        return [rng.choice(g) for g in strata for _ in g]
    def draw_time():
        if cycles is not None:
            assert len({len(c) for c in cycles}) == 1
            out = [r for _ in cycles for r in rng.choice(cycles)]
        else:
            assert len(strata) == 1 and n % 2 == 0
            out = []
            for _ in range(n // 2):
                i = rng.randrange(n)
                out.extend((rows[i], rows[(i + 1) % n]))
        assert len(out) == n
        return out
    primary = sorted(throughput_ratio(draw_by_stratum()) for _ in range(draws))
    temporal = sorted(throughput_ratio(draw_time()) for _ in range(draws))
    lo = min(quantile(v, ALPHA) for v in (primary, temporal))
    hi = max(quantile(v, 1 - ALPHA) for v in (primary, temporal))
    return throughput_ratio(rows), (quantile(primary, .025), quantile(primary, .975)), (lo, hi)

def cp_upper(k, n, alpha=ALPHA):
    assert 0 <= k <= n and n > 0 and 0 < alpha < 1
    if k == n:
        return 1.
    if k == 0:
        return -math.expm1(math.log(alpha) / n)
    lo, hi = 0., 1.
    weights = [math.comb(n, j) for j in range(k + 1)]
    for _ in range(54):
        p = (lo + hi) / 2
        cdf = math.fsum(w * p**j * (1-p)**(n-j) for j, w in enumerate(weights))
        if cdf > alpha:
            lo = p
        else:
            hi = p
    return hi

if __name__ == "__main__":
    assert [math.ceil(math.log(ALPHA) / math.log1p(-m)) for m in (.01, .02, .03)] == [546, 272, 180]
    assert all(cp_upper(0, n) < t for n, t in ((600, .01), (300, .02), (200, .03)))
    assert cp_upper(1, 600) > .01  # no-loss bound must not certify a hidden miss
    equal = [(32, 2., 32, 2.)] * 16
    win = [(32, 2., 32, 1.8)] * 16
    assert paired_bootstrap([equal])[2][0] < 1.05 < paired_bootstrap([win])[2][0]
    # No causal effect, but a linear warming trend would make a separate pass win.
    t = (1.12, 1.08, 1.04, 1.00)
    assert throughput_ratio([(32, t[0]+t[1], 32, t[2]+t[3])]) > 1.05
    assert math.isclose(throughput_ratio([(32, t[0]+t[3], 32, t[1]+t[2])]), 1.)
    print("Wave 17 CPU-only statistics: PASS (no live evidence)")
```
