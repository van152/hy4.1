# R1 Wave 15 — 恢复判定器修复规格、L21/L22/L23 合流审计与晨间交接

**发布仍为 BLOCKED。** 底层验收器把「输出一致」与「目标路径实际跑过」混为一谈，也缺同 boot 的物理峰值上界、证据绑定及 H 排空总闸。保留已合入的 L19/L20，先封住共同安全和协议接口，接经签收的 L23，再分别签 L21 静态 profile、L22 文本 prefix；**热切、C=2、混位、长容量不作首启默认**。本轮交付修复规格与 [晨间命令卡](../MORNING-QUICKSTART.md)，未改恢复代码或合并分支；零 GPU、零 SSH、未执行现场恢复、重启、推送或真实服务。

## 1. 固定证据

适用模型与硬件：Hy4.1-flash-INT4，RX 9070 XT 16 GiB + Radeon VII 16 GiB、Ryzen 3900X / 60 GiB RAM、NVMe。下文硬件门使用本 boot 的物理读数，不从标称容量推算。

| 对象 | 固定切点 | 证据范围 |
|---|---|---|
| main | `a79c976` 为复现切点，运行码沿用 `9c2eb6b` 已合 L19/L20，`f259959` 添 R2 八份 ASCII order；`8665ee9` 落定 R2 Wave 15，`bfc56c1` 追加 L25 brief；从 `a79c976` 到这两次收尾切点，所审引擎/恢复入口未变 | 实际入口为 `python -m engine.server`、预建 `target`、`python -m bench`。有单活动序列的 loopback Chat/Messages、inline PNG/JPEG CPU encoder 和私有 worker pipe；不是 v3 已包装服务。 |
| L21 | 初捕 `88bea74` 活树 25 改＋4 新；复核为 `ac8c22a`（实现 `88bd600`，后加台账），当次树干净 | 早期跟踪补丁 SHA‑256 `91f108c2328d432b1c0a823f9b8725def2035372df7866f7e22e3303131c14cf`；当前冲突矩阵用提交对象。台账的 CPU/mock 与双架构 IR 属 L21 自测，不是移植签收。 |
| L22 | `21b1498` 为 brief；初捕 12 改＋8 新，随后提交实现 `49730ae`、台账 `0f31529` | 阶段性活树跟踪补丁 SHA‑256 `85ad69a3d8b8d45c7381cc3e07c7e226536be37abbbf2ce0237e91562bb5c735`（不含 8 个新增）；最后矩阵用固定 `0f31529`，相对 brief 改 25 路径。内存桩测的是活树；再静态确认提交仍有裸等 future 和先发 `[DONE]` 的路径，不当作重跑全套。 |
| L23 | `9c2eb6b` 正合 L18 `7225fe4`，有 `MERGE_HEAD`；初捕和复核均 15 个 unmerged 路径 | 活树新增恢复、README 与包装草案，未进入 main。无已解 L23，不构造其所谓 clean merge；只核真实冲突和路径交集。 |

依据 [Charter](../../CHARTER.md)、[Scoreboard](../../SCOREBOARD.md)、[Graveyard](../../GRAVEYARD.md)、[Wave 13](R1-wave13-pre-unification-audit.md)、[Wave 14](R1-wave14-final-merge-plan.md) 及各固定台账。L20 台账的 **68 项 Python、125 kernels/arch IR** 是既有离线结果，不是本轮重跑、原生 ROCm 链接或双卡通过；L19 encoder 已入库也不等于 HTTP 走 HIP。历史硬件、RAS、RAM 和 PCIe/BDF 只是现场核查参照。以下当前源码行号以 `a79c976` 为锚，活树另注。

## 2. Fail-closed 修复规格：按实际事件和签收用例判定

**本机已复现。** `a79c976` 的真实 `python -B -m control.verify_recovery`；既有 cap/telemetry、cascade、无 proposal、ordered、matrix CLI **5/5**。另用纯内存参考谓词对拍宽度、leaf、物理峰值，四条反例被区分、三条正对照通过；**不是生产补丁或完整站点判定器**。

| 单独偏差（其余旧字段合法） | 现 checker | 新谓词 |
|---|---|---|
| `check8` 有真 proposal，最大实际 V=3 | exit 0 | `K8_NOT_OBSERVED`；只能签小宽 smoke。 |
| B2 + swap=1，V=8，但所有 `leaf_slot=-1` | exit 0，swap/hit=0 | `LEAF_HIT_NOT_OBSERVED`；开关不证明走过路径。 |
| slot=1，先在 slot=0 拒绝，未到 sibling 祖先 | exit 0，swap=1、hit=0 | `ELIGIBLE_MISS_NOT_OBSERVED`；死分支不算真实 miss。 |
| V=8 对照的卡 0 peak = 测试物理 total + **1 B** | exit 0 | `VRAM_RANGE`；连最小越界都必须拒。 |
| 一个对象有两个 `fusion` 键，后一值覆盖前值 | 当前 `check()` 接受 | `DUPLICATE_KEY`；严格解码当场拒绝。 |
| 干净单次 K8、实际 sibling hit、到达祖先的 sibling miss | 分别 exit 0 | 各自满足对应覆盖合同，不要求同一轮同时命中。 |

`control/verify_recovery.py:16–37,53–91` 目前只问是否有 `draft_slots && Q`，汇总 hit 而不判发生，峰值只要两个正整数；`bench/decode.py:67–159,176–222` 基本逐 token 对拍应保留，但聚合 `V_exec` 是**总和**。`engine/target/main.cpp:144–205` 的 `width` 是 `predictions.size()`，包含另一次 append 的活 sibling。`parity/speed` 的 `top1_matches==8` 是 replay，不能签 beam/check8 覆盖。

### P0-A｜严格读入与执行绑定

1. **单一证据链。** 受审核的 launcher/collector（不是目标 stdout 自证）冻结 `schema/run_id/case_id/nonce、source OID、target/safe/so/Python/validator、模型/tokenizer/template/gold 的 hash、owner/profile+epoch、实际 flags、host/boot_id、scope、HIP↔BDF、T0/clock、window、预期覆盖、真实退出码`。授权与本次 G 绑定，发布另批。load、round、样本、terminal、H 同一身份、确定基数与单调顺序；固化文件清单，拒别的 cell、旧 boot 或截出的 metrics。
2. **严格读而不回落。** `verify_recovery.py:16–37,94–109` 改一次解析有界 UTF‑8 JSONL；机器流与 stderr/人读日志分离。launcher 预签 `max_bytes/max_line_bytes/max_events`，三者均为正整数，实际文件/每行/事件数分别在 `[1,上限]`、序号逐个递增；超过预算、无法完整读入或读写失败都不继续判 PASS。拒重复键、未知 schema/type/event、非 object、截断、BOM/编码错误、额外/缺 terminal；禁止 NaN/Inf（含指数溢出）、bool 当 int、float/string 当计数。每 case 恰一 load/配置、一个 terminal、批准数量的 run summary；每个 round/append ID 唯一。release verifier 不用 `get(...,合法缺省)` 或 bench 的默认 `exit_code=0`；launcher 把真实退出码传入。legacy replay 保留独立入口，不替代现场。
3. **参数和 gold。** 校验实际 topology/KV/chunk/capacity/beam/leaf/cascade/fusion/load/graph/tail/precision/profile 和 owner，不能靠环境变量；`count` 是生成上限（测试 17），`capacity` 是实分配槽（短 CLI `max(512,prompt_len+count)`）。`post1` 与矩阵四格各自合法，按相同输入复算串行/投机 token 及共同 A0/off 锚和对应金标；跨 case 不能拷摘要。定位 `engine/target/main.cpp:319–337,346–369`、`control/recover_oak.sh:185–208`。

### P0-B｜逐轮几何、一次 K8 与活 leaf 分开签

- **新增见证，不扩宽执行。** 在 `engine/target/decode.hpp:181–241` 的主 append、条件 sibling append **成功等待且通过 exact finite 后**各落 `append_id, role(main|sibling), target_tail_bdf, pos, rows, epoch, status`；从这一对记录重建 `main_width`、sibling 行和成功状态，不从 budget 推出。拒错轮/陈旧包/重复 ID/请求退出异常。发布 parity 同精度、同 case 对照，双侧每元素 finite，Top‑1/Top‑5 set/ordered 全匹配，并验 `max_abs≤0.01`、`rel_l2≤5e-4`（如 manifest 更严则从严）；L18 compact 另做同一 head buffer host/check 对照、拒绝 suffix 同样验，不能只信 `finite_ok=true`。
- **每轮等式。** 令 `b=budget`、`s=leaf_slot`、`p=proposed_rows`、`c=pruned_rows`、`m=主 append 的实际行`、`h=sibling append 的实际行(0/1)`、`V=V_exec`。严格 `1≤V≤b≤min(8,remaining)`、`p=b-int(s>=0)`、`0≤c<p`、`m=p-c`、`V=m+h=len(target_ids)`、`leaf_hit==h`、`Q=V-1`。off 要 `c=0`、screen 行/字节皆零；cascade 正例要实际 screen 且指定病例实际 `c>0`，mask 每次 4 B 对账；非有限 proxy 的 invalid bit 不是正常裁宽。no-swap 要 `s=sibling=-1,h=0`。逐轮复算位置、anchor、ordered proposals/accept/commit、EOS/length；ID 在词表内且文本 draft 送验不含 EOS、pad、image sentinel；要求 `sum(commit)==len(tokens)-1`（首个 logit 生成的 pending anchor 不算已缓存输入）；每轮记录实际送入 ID、主/sibling 两份 argmax，不能从插入 sibling 后的数组反造主输出。
- **可直接实现的提交检查。** `remaining=count-len(output_before)`；`pos=prompt_len+len(output_before)-1`，`anchor=output_before[-1]`。取前 `m−1` 个实际送验候选与主 argmax 的最长相同前缀长度 `a`；`commit=1+a+h`。主 append 从 `pos` 开始，丢弃未接受行；若 `h=1`，sibling 只能在 `pos+1+a`、同一轮与正确历史版本 append 一行。发出的下段必须精确等于主 argmax 前 `1+a` 个、再接 sibling argmax（若有），最终 `target.length()==pos+commit`。逐 case 输出不得越过 EOS 或 count；任何 discarded row 不得计入 commit 或缓存发布。
- **单次 K8。** 指定用例至少一轮 `m=V=8`、主 append 完成且 `rows=8`、`Q=7`；要签 DFly 就同轮真实 DFly，不拿 suffix K8 或无 draft replay 代替。**7+1** 只签 `V_total=8` 和 leaf，不签一个 8-row head 或 64 B 单包；多个短轮累计≥8 不算。probe 不赋予未来 L18 设备默认。
- **活 sibling 的正反面。** B∈{2,4}、swap=1、`s∈{0,1}` 且 `s<b-2`、合法 sibling ID 不同于主 token。`s<m-1` 且每个 `j<s` 主候选都与 exact argmax 一致，slot `s` 为主路首错，才算 **reachable**。命中要 `argmax_main[s]==sibling`、rewind 到相同祖先、sibling exact append 一行、commit/epoch/续步与串行对拍；eligible miss 则 argmax 不等于 sibling、无 sibling append（固定非 EOS fixture）。要求 `h == int(reachable && argmax_main[s]==sibling)`（不可达时短路，不访问 s）；命中却 append 失败不得降报成 miss。更早拒绝、剪没 slot、主路已命中或未选 slot 都不计；producer 的 sibling 条件也必须显式加 `0≤s<m-1`，不能把被 screen 剪掉的 slot 当覆盖。分别固定 K8/hit/miss 的见证版输入，不在现场扩大样本到「碰巧通过」。未触发不可签覆盖；确定性必触发用例违约为 FAIL。

### P0-C｜物理 VRAM、整树 RAM、全 TID 和采样健康

- **逐卡物理上界。** G/READY/运行/H 冻结当次 HIP index→BDF→sysfs，恰两张且 BDF distinct；`T_d=sysfs.mem_info_vram_total>0`、`0≤used_d(t)≤T_d`、`0≤hip_free_d(t)≤hip_total_d(t)`，按同来源/卡/阶段重算 `peak_d=max(used_d(t))`，加载峰非零，`peak>T_d` 即拒。READY（Target、启用的 DFly/ViT workspace 后）逐卡 `min(T_d-used_d,hip_free_d)≥max(768 MiB,case reserve)`；批准为持续留量的阶段也套该合同，不把全程 peak 当 READY 单点或进程独占。历史总量仅当单测边界。`gpu_info` 单点已拒非法 used，但 Monitor 只累加 used，不绑定总量；独立故障位+时间戳+最大断档，迟到/坏样本不得被后续成功读数冲掉。`engine/core/tier_loader.cpp:638–650`、`engine/target/main.cpp:19–27,329–337`、`engine/target/measure.hpp:32–72`。
- **两层 57 GiB。** 分配 arena/pin 前 `0<charge≤configured_limit≤61,203,283,968 B`；`configured_limit` 对齐签收 case，caller 更低上限不可被抬高，reserve 不被布局覆盖。实查 cgroup 挂载/祖先有效 `memory.max/current` 与增量 charge；当次专用 scope 整树 `memory.peak≤effective_limit≤57 GiB`、有效 swap=0 且 swap.current=0，相关 scope/祖先 OOM/OOM‑kill delta=0；对于每个有限祖先，冻结当时 `memory.current + 本 case 尚待产生的增量 charge≤memory.max`（包含可并发兄弟占用，不重复计基线）；`MemAvailable≥2 GiB` 不能替代二者。A0/B25 都要查，额度含 loader/栈/页表/metadata/AIO/HH 或图服务和 C2/morph，阶段确证不重叠才取 max。拓扑与 AVX2 canary 在装载前，9 个批准物理核（旧候选 OS mask `0–8,12–20`，以本 boot CPU/core/SMT 映射验证，不把 18 个逻辑 CPU 当 18 核）、cpuset/TID 读回包括 Python/OpenMP/reader/AIO，10 核单签；控制器不可见不能按无限/健康处理。`engine/core/tier_loader.cpp:45–74,241–260`、`engine/target/layout.hpp:81–106`、`control/recover_oak.sh:73–106`。
- **时序。** 样本来自授权 boot，与 G 签的 `T0` 同时钟；每阶段有完整时间覆盖（包括起/末边界）且采样间隔≤签收 `max_gap`，不能仅 `samples>0`。温度、前/本 boot RAS、delta、退出/清理证据保留且新鲜。缺可信前提、未测或未证 drain 为 BLOCKED；有可信测量且违约为 FAIL，二者都不能发布。

### P0-D｜从 PS 到 H 的状态机与负例

`control/recover_and_verify.ps1:29–32,37–71,78–96` 现在只支持 L20/exp；`-PlanOnly` 在脏树检查前返回，正常是先 push 再远端 build/run。连接超时不是整流程截止；`-ReviewedPreviousBoot` 目前未绑定此次 G 的日志指纹。下一版先用已审预建件 **VerifyOnly**，继承 [八窗](R1-master-synthesis.md#4-授权现场900-秒恢复与验证) 的 `G 0–120 / A 120–230 / B 230–330 / C 330–455 / D 455–580 / E 580–695 / F 695–840 / H 840–900`（秒）；绝对 T0 不重置、不借窗；等锁/READY/运行/排空都受外层约束，30 s 仅锁内。E 窗 115 s，四个冷启动各用满 30 s 就要 120 s；无已签最坏耗时预算就拆出同 OID 的窗外验收，不能把未跑当 PASS。明确无 BOM UTF‑8 和真实退出码，H 由独立监督在失败及传输中断时也有界取证：停 admission、native ACK、AIO/HIP 真 drain、进程树、共享锁、两卡回 idle 与 RAS。一次未获授权或未取得 owner 的运行只证「从未取得」，不去停止别的 owner。现 shell 在 launcher/verifier 出错时会从 `set -e/pipefail` 提前离开；`finally Pop-Location` 和 `.release` RAM/VRAM 快照不是清理证明。 **H 未证保持 latch，拒下一 owner**；只有全必选 case 和 H PASS、同 OID 且原生与窗外必选项也 PASS、另获发布批准，才在窗外晋级（非强推 fast-forward、读回 SHA）。见 `control/recover_oak.sh:133–161,163–216`。

| 放在哪里 | 必加的负例与边界（每条与合法正例成对） | 断言 |
|---|---|---|
| `control/test_recovery.py` schema | 重复键（含嵌套）、非有限、bool 当计数、截最后行、重复终态、换 case/SHA/boot、旧结果置换。同合法低于 57 GiB 的 caller case 对照。 | 明确拒绝、无旧 PASS；只读保存失败字段和 case_id。 |
| 同文件覆盖 | V≤3 却总和≥8；budget=8 却 trim 到 2；7+1、only suffix 或 speed replay 冒充 K8；swap 没 slot、死祖先、被剪 slot、miss 错填 hit、wrong sibling/stale epoch；实际 K8/hit/eligible miss 各一正例。 | 检查实际 append 计数、位置和 rollback，逐轮再与 gold 对拍；不信 summary。 |
| 同文件资源门 | 缺牌、重复/对调 BDF、peak=T+1、负数/陈旧/断档、peak 不等样本最大；READY 768 MiB 恰过/少 1 B 拒。整树 cap 等号/超 1 B、有限祖先更低、控制器缺失、8/10 核冒称已批准 9 核、单 TID 出界、OOM 新增。 | 逐卡、整树与有效限制分别断言；资源放回但 READY 不合格也不能签前者。 |
| `control/test_recovery.ps1` 与 shell 桩 | 假时钟/传输/锁：G 拒、锁等待、target 先吐合法 JSON 再非零、judge 抛错、SSH 断、阶段迟到、H ACK/锁归还缺失、远端 ref 移动；完整绿灯与相同身份的正例。 | 断言副作用顺序，失败不 push/不授下一 owner；即使超时也进入有界 H 取证，确证未释放则锁存。 |
| F 与联版协议夹具 | 真签收 build 的 models/Chat 报文+SSE/Messages 报文+SSE/inline 图→首语言 token；假 worker 阴性覆盖 stop、length、坏 sibling、缺 done、断连等；C1、opt-in C2 分签。 | raw bytes 只在自然 EOS、完整批 schema/ID 与 native done 合法后成组发布工具，usage/终态同请求；缺权重或夹具不许 SDK 自跳过。 |

**复现入口。** 在按 Git 对象导出的隔离副本，`python -B -m unittest -v control.test_recovery.Recovery.test_{cap_and_telemetry,cascade,no_screen_or_proposal,order_only,matrix_cli}` 表示五个测试名（不是可粘贴的 PowerShell brace expansion）；每例 `python -B -m control.verify_recovery fixture.jsonl 9 check8 --beam <1|2> --swap <0|1>`。从 `paired()/telemetry()` 扩展，11 个 prompt ID、count=17、容量 512；正对照 K8 同轮 7 个 draft、sibling hit 走 7+1、miss 用 slot 0 首错而非 sibling。卡 0 取旧测试刻度 `T=17,095,983,104` B，唯一修改为 `17,095,983,105` B，不把旧 T 当现场总量。另将 L23 活树判定文件（字节 SHA‑256 `c0d059c37aa43c77e1f6d0a5fa91a0fe9e7d657745a3036b2695e01b1d563e8c`）放入同一隔离副本，只补它要求的 `greedy=check, overlap=1`；四个 check8 反例仍 exit 0、重复键仍接受。L23 新加的 `8*(120832*4+8)=3,866,688` B 只约束 `parity/speed` 的回读，不能补足 check8 见证（L23 活树 `control/verify_recovery.py:21–46,58–80`）。

## 3. 合流冲突地图（不是落地合并）

主线保留 `388e623` 已合 L19 `d741fc4` 与 `9c2eb6b` 已合 L20 `04c04c7` 的接口。最终矩阵比较 main `8665ee9`、L21 `ac8c22a`、L22 `0f31529`（这三个对象固定）；L23 只看未解索引和活树。覆盖 engine、bench、control、hotset、bin、deploy、根 README、归档看板及相关属性文件，按各 lane 相对它与 main 的 merge-base 取路径差，另加活树变动。初审还用过 L22 补丁与新增原字节的快照，那个结果另列。文本冲突用本机 Git `merge-tree --write-tree`，只写隔离对象库与索引。交集不是文本冲突的全集，特别是不同 fork point 带来的已继承改动。

| 比较 | lane 路径交集 / Git 文本冲突 | 精确冲突面（共同目录缩写） |
|---|---:|---|
| main × L21 `ac8c22a` | **22 / 11**（初捕 **21 / 10**；新增 `SCOREBOARD.md`） | `SCOREBOARD.md`；`engine/core/{Makefile,tier_loader.cpp,tier_loader.hpp,tier_loader.test.cc}`；`engine/prefill/engine.cpp`；`engine/server/{service.py,worker.hpp}`；`engine/target/{main.cpp,run.sh,test_decode.cpp}`。 |
| main × L22 `0f31529` | **12 / 10**（早期活树 **9 / 7**） | `GRAVEYARD.md`、`SCOREBOARD.md`、`engine/server/{__main__.py,backend.py,service.py}`、`engine/target/{main.cpp,memory.cpp,run.sh,target.cpp,target.hpp}`；另外两个仅同改路径是 `engine/target/{Makefile,runtime.hpp}`。 |
| L21 × L22 提交 | **10 / 7**（两次活树 **8 / 5**、**8 / 6**） | `SCOREBOARD.md`、`engine/core/Makefile`、`engine/server/{__main__.py,backend.py}`、`engine/target/{Makefile,main.cpp,run.sh}`。pair merge-base 会计入 L22 已继承的变动；非共同文本路径也可冲突。 |
| L23 的实际合并索引 | **15 未解** | `GRAVEYARD.md`、`SCOREBOARD.md`、`engine/runtime/{engram.cpp,engram.hpp}`、`engine/target/{Makefile,decode.hpp,main.cpp,memory.cpp,ops.hip,ops.hpp,routing.cpp,run.sh,runtime.hpp,state.hpp,target.cpp}`。 |

- **非文本接缝也交审。** main × L21 的其余 11 条：`engine/core/expert_plan.hpp`、`engine/prefill/engine.hpp`、`engine/server/{__main__.py,backend.py,test_http.py}`、`engine/target/{Makefile,layout.hpp,routing.cpp,runtime.hpp,target.cpp,target.hpp}`。L21 × L22 十个 lane 交集为 `SCOREBOARD.md`、`engine/server/{__main__.py,backend.py,service.py}` 与 `engine/target/{Makefile,main.cpp,run.sh,runtime.hpp,target.cpp,target.hpp}`。
- **对在途 L23，只报交集，不报模拟已解冲突数。** L21 共 12 路径：`SCOREBOARD.md`、`engine/core/{tier_loader.cpp,tier_loader.hpp,tier_loader.test.cc}`、`engine/target/{Makefile,main.cpp,routing.cpp,run.sh,runtime.hpp,target.cpp,target.hpp,test_decode.cpp}`。L22 共 10 路径：`GRAVEYARD.md`、`SCOREBOARD.md`、`engine/target/{Makefile,main.cpp,memory.cpp,run.sh,runtime.hpp,target.cpp,target.hpp}`，另有索引仍 unmerged 的 `engine/runtime/engram.cpp`（仅看 `diff HEAD` 文件内容会漏）。L23 自己的 partial-stripe loader 草案也须和 L21 的逐卡配额/权重 ID 对拍，不能两次解截断。
- **共同守卫先于新 feature。** L20 A0 布局可能覆盖更严 caller reserve，`available_commit()` 对不可见控制器可退到 `MemAvailable`，OpenMP 检查晚于 Model/Target，monitor 的故障与正常停止共用标志；不能把旧护栏称作§2 安装级守卫。保留 L19 的 image span/分阶段 owner 和 L20 layer‑0 poll 解法，参照 `engine/target/memory.cpp:44–115,119–202`、`engine/target/layout.hpp:81–106`、`engine/target/measure.hpp:32–72`。旧 service 或 Target 不能整文件拿 theirs。

### 3.1 L23：先 exact，再 overlap，包装最后签

1. **Exact 不是 4 B screen。** 先在保持原 `check8` 的 full logits/全行 finite 合同下，签 host→check→device，默认 host、overlap=0、cascade=0。L18 是每行 8 B（id/score），一次 K8 **64 B** 是只算 exact head 回包，不含 handoff、mask、logits 或 Engram；全 vocab 低 token ID 解 tie，折叠 signed zero，任一 ±Inf/NaN（含未获胜的值）拒绝。保留 L20 的 full-only trace 路也验 finite；L18 `readback.hpp` full-only 可绕过 `host_best`，不能原样顶替。A0 和 B25 按同一 logits/行与真 tail BDF 检查 ties、signed zero、坏非获胜元素、ordered Top‑5、多轮叶回滚。锚：`7225fe4:engine/target/greedy.hpp:9–35`、`7225fe4:engine/target/readback.hpp:16–42`。
2. **Overlap 与 IO 生命周期。** exact 签后独立引入 barrier/队列改动。保 DSA IndexPool epoch、DFly post-`model.norm` 与 5 tap 同 epoch、raw Engram prev2、失败 rewind 使 capture lease 失效。L19 四 site 一轮 prefetch/poll、分 owner 收集、图像窗口 fallback、bulk 独立；512 rows 可能 1,024 pages，不能由减少 submit 推出少读或被隐藏。负例含 partial/乱序读、B25 两桥错 owner、回滚重试、取消中在途 DMA/AIO；保两卡和页/信用按 H 真回收。历史 L7+fib 合并读 **7,828→7,828**，不是性能承诺。锚：`d741fc4:engine/core/engram.cpp:38–49,94–174`；L18 `7225fe4:engine/target/routing.cpp:141–224`。
3. **包装只认签收工件。** L23 活树有未跟踪的 `README.md`、`bin/hy4-engine`、`bin/hy4-server`、`control/launch.sh`、`control/oak_scope.sh` 和 disabled unit 模板；未进 main。包装只有预建 **30 s smoke**，server 草案没有 `--profile` 或 `--manifest`，unit 无 `[Install]`、`Restart=no`、要求 per-boot marker；不是 24×7 supervisor。L23 PS 改为无 BOM、绑 L23 exp、预检后仍先 push 再 build/run；scope 的单点文件读回不等于有效祖先、全 TID 或 H。结案需要同 OID 的原生 gfx1201 wave32 / gfx906 wave64 ROCm 10.2 链接和实际 ISA、loader 数值、协议、启动/拒绝/排空/复机签收，才更新包装入口和 README。锚（L23 活树）：`bin/hy4-server:1–29`、`control/launch.sh:9–30`、`control/oak_scope.sh:3–25`、`deploy/hy4-server.service:1–28`、`control/recover_and_verify.ps1:29–33,74–97`。

### 3.2 L21：静态资产可先验，热切不能隐式启用

- **入口区别。** main `f259959` 已跟踪 `tracks/hotset/profiles/{global,code,math,zh,en,chat,code-en,code-zh}.order`，每份 20,992 行专家 ID 排列，由 `HY4_EXPERT_ORDER` 在冷启选一份，不混 `HY4_EXPERT_MAP/HY4_RANKS`。L21 `88bd600` bank 是 **293,888 B**、7×20,992 小端 uint16；其 `code_zh` 是 70:30，不等于 main 的 `code-zh.order`。L21 `--profile` 或 `HY4_EXPERT_PROFILE` 解析 bank（`HY4_PROFILE_FILE` 或随目标可执行文件），不喂给旧 order 读取器。L21 台账主打 train-only；main 的实际 `engine.server --help` 已查 `--capacity` 有、`--profile` 无。
- **收益条件。** L5 留出 code 238 token、156,128 routes。A0 历史 1,066/4,141 槽 global→code **73,371→109,378（46.99413%→70.05662%）**，逻辑 W4 冷读少 **0.552138 GB/token**；B25 2,773/2,351 槽 **72,443→108,675（46.39975%→69.60635%）**，少 **0.555588 GB/token**。原 W4 panel **3,649,536 B**。不是现场槽数、总线实速、TTFT 或 tok/s。用实际同 KV、逐卡槽、未改 owner 的 global/code 冷起 A/B 重算；A0 global 截止和 B25 owner-local selection 分开，固定 `HY4_REINVEST=0` 时不偷加 Q8 槽。
- **热切事务。** `Model::bound_` 限单 profiled Target，不能与 C2 shared Model/卡上状态直接共用并开放。运行中无 morph：阻止 admission，等最后一个旧 epoch 的 session、pipe ACK、Engram/AIO、HIP 排空，再以有界 scratch 原 W4 panel 对换；保还在热集的卡 owner，A0 morph 不承诺等于冷启 canonical。新路由表/屏幕/可选 bulk view 和 CRC/逐 owner 账都成功、双卡 fence 后才发布 `profile+epoch`；部分 D2H/H2D 或 rebind 错误回滚，回滚或 ACK 不确定即废 worker/latch。现 L21 的管理 POST 只作为移植输入，不解释成管理员认证；`X-Hy-Session` 不是身份。拒同一 scope 中两 profile 冲突、超过瞬时 cap、过期 epoch、取消中热切。静态先签，动态端点默认关，与 L22 分签。锚：`88bd600:engine/core/expert_morph.hpp:10–45,58–134`、`88bd600:engine/core/tier_loader.cpp:426–489`、`88bd600:engine/target/target.cpp:351–374`、`88bd600:engine/server/service.py:166–202`；L21 `ac8c22a:control/ledger/L21-domain-hotset-profiles.json` 报 46/47 Python（1 图像权重跳过）、113 kernels/arch IR，未原生链接或真卡。

### 3.3 L22：不要用 v2 替换现有 Messages / Vision；C=2 必须实证

**独立复核（CPU 内存桩，未启动 socket 或原生 worker）：旧 v2 直并 FAIL。** 宽度 1、2 均复现 `tool delta → EOS → finish=tool_calls → [DONE] → end 0 1 → done 0 999`，随后关 worker 也收不回已发工具。第二次取消会取消裸等的 future，`done` 尚未确认时已 `free={0}, healthy=True`；随后正常 ACK 也可关闭 pump。main 合法 full-prefill 例 `remaining=9,chunk=128` 是 **0** 个空块，L22 等 **1**，桩拒为 `Premature prefill output`。后续观测桩打印配对 2 次／停一消费者 0 次，以及 main 对坏 done 无成功终态，但命令尾部超时，**不计完整通过**。在固定提交中仍可见裸等与提前 `[DONE]`；锚：`0f31529:engine/server/scheduler.py:16–39,60–108,120–133`、`0f31529:engine/server/service.py:120–159,185–205`；main 锚：`engine/server/backend.py:80–100,124–130`、`engine/server/service.py:162–183,204–235`、`engine/server/worker.hpp:19–64`。

| 接缝 | 集成选择与必须判别的病例 |
|---|---|
| **HTTP ↔ native** | main `begin/block/go|cancel/done` 带 image FP32 payload，L22 `start/step/end` 带 slot；`HY4_MAX_BATCH=1` 或 `HY4_PREFIX_MIB=0` 仍是 v2，不能当兼容。默认保留 main v1、Chat/Messages JSON/SSE、thinking budget、atomic tool row schema/ID 双射、usage 与 half-close；v2 单独协商。**先**核真实生成终界，**再**发布成功工具/终态；缓存提交在终界与本地 egress drain 后，合法 retire ACK 才复槽。丢 publish ACK 禁该 worker 复用，不算缓存已发；错槽/错 tip/断线/重复取消/坏 sibling 各在 C1/C2 验无假工具、无早复槽、不串扰。 |
| **Vision** | 保 main Chat/Messages inline PNG/JPEG → CPU tower → FP32 pipe → 冷首 token、`done 0`，T/H/W RoPE、Engram span 和物理容量。L19 HIP encoder 另签权重和数值，不替换 HTTP backend；禁止图片 prompt 走文本 radix 复用或悄悄降文本。L22 域从 `(session,effort,path)` 缩成 `(session,effort)` 不接受；文本 cache 必须再按经授权的 principal/isolation domain、模型/tokenizer/template、profile/epoch、容量/KV/layout 标记，不能以用户提交的 session 字符串当授权。 |
| **radix/SWA/历史** | L22 是 GPU 固定 64-token 页池的叶 LRU，分裂共享页、引用保祖先，命中是 D2D 恢复而非零拷贝；未发布页也占池，取消不发布新后缀但旧叶淘汰不回滚。保已读新版树归属、发布 token 复验和 restore rewind 下界。L20 持久长 SWA **512+8=520**，A0 bulk 的 **512+chunk**（常用 640）仅 staging；短容量线性、B25 owner-local tile≤8。按阶段保存最近 512 SWA、已封口 4-token DSA 组与 raw carry，缺 carry 则退至 seal 并重算最后一行；cache 不得固化 speculative 未提交行或跨 epoch。移植后 `chunk=1024` 若按 tile 后整段快照会读已被覆盖的行；改逐段已留存或预先禁组合。测双 branch pin/LRU、等长替换、跨 520/DSA seal、末行差一、cancel、坏页、换 profile 竞争。 |
| **真正 C=2** | 源码中两个 anchor 都 ready 才 `step 3 → append_pair → Run{k=2}`；单 Model/pipe/owner，prefill 仍逐槽。逐槽 KV/位置/RoPE、raw Engram last‑2，attention 按各上下文；重叠 expert job 的 shared panel 才是 `m=2`，不是同一历史 append 两行；`pair_ticks` 在回包验证前加，不能当成功。固定两不同历史（DSA 2048 边界两侧），与各自 K1 比 exact tokens/finite/Top‑5、逐槽 commit、四 site Engram、panel job union/bytes；暂停一个 SSE 消费者、取消其一、错 slot ACK，另一请求能继续且不记假 pair。假 Target 和 W4 panel fixture 不签真模型。 |
| **准入** | 草案只在 A0、`capacity≤4096`、`chunk=0`、无 DFly 才可宽度 2；B25/cascade/显式 DFly 保串行，降宽不自动恢复 DFly。这只是草案 admission，不能放松 main 的 57 GiB 和 READY **768 MiB/卡**（旧 L22 门 256 MiB）。L22 A0/4K FP32 约额外 Context **410.25 MiB**、256 MiB 配置 40 页 **255 MiB**，均在 GPU0；显存挤掉热槽会抬高 host W4。干跑可预先缩池/降宽，但若用例要求 C2，降宽就是未覆盖；实际分配、控制器、精确读回失败不重试放宽。 |

L22 固定对象补证：`0f31529:engine/runtime/prefix_tree.cpp:23–34,67–92,119–132,143–248`，`0f31529:engine/server/limits.hpp:35–68`，`0f31529:engine/server/sessions.hpp:21–62,124–151`，`0f31529:engine/target/target.cpp:226–250,395–423,467–475,506–521`，`0f31529:engine/runtime/engram.cpp:71–101`。main 侧 `engine/target/layout.hpp:26–29`、`engine/prefill/engine.cpp:128–143,166–168`、`engine/target/state.hpp:23–49`；保 full logits 全 finite，L22 旧 `best()` 只验胜值不够。最终验收按 v1 现状→文本 prefix/C1→opt-in C2 对拍；两个串行请求、两份模型或条件容量表都不能代替共享 panel。L22 自报 `0f31529:control/ledger/L22-prefix-tree-and-c2.json` 有 22/24 Python（2 跳过）、确定性 CPU target 10/10 tokens/3 个配对 tick、W4 合成 panel 对拍通过；未验同 owner 42 层真权重、原生链接或实峰。其历史 4K/FP32 C2 dry-run 只余 **3,907,584 B**，计费假设不同，不能取代 R2/L20 的共同门。

## 4. 57 GiB 与首启决策

| 已核证据 | 正确用法 |
|---|---|
| [L20 台账](../../control/ledger/L20-grand-unification-v2.json) 69–82：空置双 16 GiB 的合成 A0/4K/FP32 HTTP，charge **61,194,545,376 B**，距硬帽仅 **8,738,592 B（8.33 MiB）**。 | 这不是现场余量。若 L21 两个 W4 panel 请求 **7,299,072 B** 与该包络是独立共存量，则只余 **1,439,520 B**；不无条件加（要证明共存），也不默认可装 morph/C2/独立 worker。 |
| 同一 L20 空卡合成：B25 CLI 512 FP32、4K BF16/Q8_0 账面过帽；32K、128K 的 BF16/Q8_0 均拒。 | R2 改用历史逐卡余量和真头时，B25 4K W4 CLI 仍仅是计算过帽，HTTP 另加 2 GiB 不过；A0 4K HTTP W4 常驻 DFly 的各 KV 格亦不过。不开 DFly 逐轮扩宽不返还 `serve` 已载草稿。按较紧逐卡预算、划分 owner 和完整 host charge 复算，默认不启长窗。 |
| [R2 Wave 14](R2-wave14-domain-matrix-and-morph.md) 的 70.06% 与 [R2 Wave 15](R2-wave15-memory-envelope.md) 的条件计算不是同一布局/成本。后者在直接强塞历史 5,207 槽、4K FP32＋常驻 DFly 的真头模型中，空卡也要 **62,387,657,664 B**（超 **1,184,373,696 B**）。 | 不强塞历史槽；现场更低 VRAM 可再减热槽、增 RAM。R2 的无 DFly 文本 C2 共享工作区是设计包络，原 W4 FP32 不过、BF16/Q8_0 即使账面有空间也未签。单独保留 C2 的次请求状态、通讯、allocator 和 drain 成本。 |
| 压缩假设为独立面板 **2,379,008 B HYCB**，与 stock W4 **3,649,536 B** 不同；`HY4_COLD=cpu` 是执行位置，不是位宽。 | L18 低 `m` CPU/微基准结果与全模 W2/W3 有损数值/PPL、长窗、真实 resident 必须分签；未启用整模混位，不借规划余量打开功能。 |

**执行顺序不按时间硬推。** 先共同门和预建工件；现场获批才按 R2 首小时顺序：9 核 A0 原 W4/FP32 短 non-spec、再独立验修后 DFly 与同槽冷启 code、再短 B25 full-logits/cascade off，最后才上满足 4K 独立包络的单 owner Chat/Messages/Vision（或停在已签 CLI）。首个联合 owner 默认 A0、W4、B1、leaf/cascade off，host greedy、overlap off；只向有这些开关的已签 build 传对应 flag。H 未证不进下一阶段。900 s 分诊与出窗 A/B、长压、双卡链接、监控/复机和 24×7 生命周期分开；不得因为 07:50 到点跳过门槛。

## 5. 晨间交接索引

| 找什么 | 去哪里 / 下一位负责什么 |
|---|---|
| **操作台／启动边界** | [晨间命令卡](../MORNING-QUICKSTART.md)；[总手册 §4](R1-master-synthesis.md#4-授权现场900-秒恢复与验证) 八窗；[Wave 10 运维与客户端](R1-wave10-client-handoff-ops.md) 的前 boot/无凭据接线。现场责任人用控制台确认 `oak-ubuntu` 与脚本绑定的 `oak-direct` 是否同 boot、两 BDF、挂载、共享锁和精确目的地，不能依据主机名猜。 |
| **恢复负责人** | 本报告 §2 交给 [L25 任务书](../../control/briefs/L25-recovery-hardening-and-gate.md)（`bfc56c1` 只有 brief，不是修复）；[PS launcher](../../control/recover_and_verify.ps1)、[shell suite](../../control/recover_oak.sh)、[判定器](../../control/verify_recovery.py)、[bench decode](../../bench/decode.py)；先挂负例和诊断，再接真实 producer 与独立 H。旧 exp 入口不当 main 晋级或态势证明。 |
| **联版负责人/L23** | [Wave 13](R1-wave13-pre-unification-audit.md) 数值/协议负例、[Wave 14](R1-wave14-final-merge-plan.md) 的 L18 × v2 合并基线，`7225fe4:control/ledger/L18-device-greedy-and-overlap.json` 及 [L19 台账](../../control/ledger/L19-vit-wmma-and-engram-prefetch.json)、[L23 brief](../../control/briefs/L23-l18-merge-and-packaging.md)。先保 L20 57 GiB、9 核、520 和 L16 发布栅栏，再 exact、overlap、包装。 |
| **L21/R2** | [R2 Wave 14](R2-wave14-domain-matrix-and-morph.md)、[R2 Wave 15](R2-wave15-memory-envelope.md)、[文本 order 生产器](../../tracks/hotset/domain_profiles.py)、L21 `ac8c22a:control/ledger/L21-domain-hotset-profiles.json`；先签静态 profile，同槽对照，然后才签排空/回滚、管理信任边界。 |
| **L22/API** | [L22 brief](../../control/briefs/L22-prefix-tree-and-c2.md)、[主线服务](../../engine/server/service.py)、[主线 HTTP 测试](../../engine/server/test_http.py)；先修双栅栏/ACK 退役、v1 不回退，再签文本 C1 prefix，最后真 C2 与图像隔离。 |
| **签收档案** | 留完整 OID、工件 hash、原生 link/ISA、manifest/boot/BDF、逐 case 输出+退出码、A0/B25/SDK/inline 图日志和 H 读回；可审摘要去敏，不含鉴权头、真实未脱敏请求或凭据。现场未运行、ROCm 原生未验、真权重/真卡和 24×7 均 **BLOCKED**。 |

**本轮交付范围：** 仅本文与晨间卡；未把参考谓词写入生产、未合并/提交、未运行恢复、部署、SSH 或 GPU。旧 checker 的行为复现与活树合流风险是本机证据；新生产 gate、联合原生构建和现场 release 未通过验收，不得晋级。
