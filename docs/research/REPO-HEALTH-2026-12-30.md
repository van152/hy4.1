# 仓库与代码可维护性检查（2026-12-30 19:08）

## 结论

**局部改容易，系统性改动不容易。** 代码模块划分清楚、总量约 2.2 万行，有分模块 Makefile 与 CPU-check；但仓库卫生、文档基线、分支管理和自动化验收门禁不足，直接影响后续改动效率与安全性。

## 当前仓库状态

- 真实仓库：`<repo>`（Ubuntu `<repo>`）；`Z:\aiproject\hy4-infra` 是失效 Windows 链接。
- `main` = `96d11df`（含 L80b `0735185`）；只有一个 worktree，工作树在 I: 盘。
- `git status`：4 个 mode 变更（`bin/hy4-engine`、`bin/hy4-server`、`scripts/agent_bench.sh`、`scripts/fast_bench.sh` 从 100755→100644，NTFS 丢失可执行位）；`docs/research/` 6 份新报告未跟踪。
- 62 个本地分支（大量 `exp/L29..L81*` 和 `archive/windows/*`），远端只有 `origin/main`；多数实验分支未合入、未归档、父提交各不相同。
- `_archive/` 85 文件约 36.5MB（brief/研究/补丁/备份），已被本地 exclude，不在 git 跟踪内。
- 文档正文停在 L28：README/HANDOFF/SCOREBOARD 与当前 main L80b 脱节；README 引用的 `bench/`、`control/ledger/` 目录在当前 main 不存在；无顶层 Makefile。
- 构建入口分散：`engine/target/Makefile`（all/cpu-check/deps）、`engine/core/Makefile`（all/cpu-check/check-engram/check-mixedbit）、`tracks/hotset/Makefile`；`engine/target` 的 cpu-check 覆盖 profiles/decode/kv/greedy/overlap；无统一 `make check`。
- 归档里的 `cleanup-maintainability` WIP（顶层 Makefile、make check/check-native/check-shell/check-server、重写 README）曾离线检查通过但未合入 main。

## 代码规模与结构

- `engine/`：123 个源文件，约 22,031 行（cpp/hpp/cc/hip/py/sh/Makefile）。按 `core/ target/ kernels/ prefill/ runtime/ server/ vision/` 模块划分，边界总体清楚。
- 最大文件：`engine/core/tier_loader.cpp` 1,527 行/67KB；`engine/target/main.cpp` 986 行/52KB；`engine/target/target.cpp` 745 行；`engine/target/ops.hip` 784 行；`engine/kernels/a70r_pack.py` 661 行；`engine/kernels/cold_mixedbit.cpp` 614 行；`engine/target/routing.cpp` 541 行；`engine/prefill/engine.cpp` 501 行；`engine/runtime/dfly.hip` 511 行；`engine/target/decode.hpp` 507 行。
- 环境变量开关密度高：84 次 `getenv(`，80 个不同 `HY4_*` 开关；很多优化的启用/禁用/交互都靠环境变量，组合复杂，排查和复现成本高。
- 无 TODO/FIXME/HACK；注释较密，关键数值/守卫有说明。代码风格统一但高度特化、模板/宏/异步事件多，对新人/新会话阅读门槛高。
- 存在实验性并存代码：`a70r_pack.py`、`cold_mixedbit.*`、`sketch`、`PROMOTE_VII`/`ASYNC_VII` 等（部分默认关闭），增加理解与改动面。
- 单测/离线检查：有 `engine/*/cpu-check`、`tracks/hotset/profiles.py --check` 等，但缺顶层统一入口、缺服务端 HTTP/流式/工具契约自动测试进 main、缺端到端自动回归；历史成果/ledger/原始日志未随 main 保存。

## 后续改动的难易判断

### 容易的部分
- 改单个算子/kernel、增加受控实验开关、调槽位/绑核/环境变量：文件定位清晰，有现成 Makefile 和 cpu-check。
- 有 `scripts/fast_bench.sh`、`agent_bench.sh`、`telemetry_report.py` 和本机多份研究/审计报告可做对照。
- 总代码量不大（2.2 万行），理解成本可控；Windows 侧可编辑，Ubuntu 侧编译运行。

### 不容易/易踩坑的部分
- **无法在本机 Windows 直接验证**：编译依赖 Ubuntu + ROCm 10.2 + 双 AMD 卡 + 共享路径；当前 Ubuntu 离线，改代码后无法即时编译/验证。
- **缺统一自动化门禁**：没有顶层 `make check`/CI，也没有服务端契约测试；每次靠人工跑长基准（重载 20s+、单锁、波动大），回归风险高。
- **分支/文档/证据漂移**：62 分支、main 领先大量实验分支、README/HANDOFF 停在 L28；新人或后续 agent 极易基于错误基线或重复已淘汰路线。
- **环境变量耦合**：80 个 HY4_* 开关，存在隐式交互（如 `!accelerated` 使 HC-edge 失效、FP6 在 spec 下误开、LoRA 与 U-SS 时序）；改一个功能可能影响另一个。
- **大文件/长函数**：`tier_loader.cpp`、`main.cpp`、`ops.hip`、`routing.cpp` 兼具加载、规划、调度、内核与实验开关，系统级改动需要很熟内部状态机/事件所有权。
- **无锁定基线记录**：74.40/64.33 两轮差异、Agent 3/3 缺原始逐轮日志；改动后难以判断是改进还是噪声。

## 建议先做的整理（不耽误 Phase 1）

1. **恢复/忽略可执行位**：在 Ubuntu 侧 `chmod +x bin/hy4-engine bin/hy4-server scripts/*.sh`；若 NTFS 无法持久保存，改由显式 `bash` 调用或设置 git `core.filemode=false` 并在文档说明。
2. **把工作树弄干净**：把 `docs/research/` 6 份报告提交到 main（或明确移动到别处），不要长期留未跟踪；`_archive` 保留在 git 外并另做一次备份；`.gitignore` 补 `*.log`、`*.pid`、`.ref/`、`tmp` 等。
3. **分支收敛**：只保留 main + 当前正在跑的唯一实验分支；其余 60 个左右历史分支打 tag/归档后删除（或导出 bundle），避免选错父提交。
4. **合入 cleanup-maintainability 成果**：评审并落地顶层 Makefile、`make check/check-native/check-shell/check-server`、更新后的 README；先跑通离线检查再合，形成后续改动的安全网。
5. **文档对齐并锁定基线**：README/HANDOFF/SCOREBOARD 更新到 main 真实状态与 L80b 口径；清理不存在的 `bench/`、`control/ledger/` 引用；固定当前 main SHA、模型 hash、槽位/命令作为 Phase 1 基线。
6. **补最小回归套件**：parser/tool_choice/sampling 拒绝语义、固定短输出文本校验、bench 口径校验、Engram/Cold/Morph 的 CPU-check 一键脚本；每次改动先跑门禁再上 GPU。
7. **开关治理**：把 80 个环境变量按模块列一张默认值/互斥表；实验性开关集中到 `experiment flags` 结构并默认关闭；逐步删掉已淘汰实验代码（a70r/mixedbit 等若确认归档则移出主树）。

## 评分（主观工程判断）

- 仓库卫生：4/10（模式脏、62 分支、文档过期、未跟踪文档/归档、引用缺失）
- 代码组织：6.5/10（模块清楚、2.2 万行可控、有离线检查；但大文件长函数、80 开关、耦合高）
- 后续局部改动：7/10（熟悉后改 kernel/开关/参数容易）
- 后续系统性改动：4.5/10（缺统一门禁/端到端回归/稳定基线，Ubuntu 离线时无法验证）

**建议：Phase 1 开始前先花半天做第 1–5 项（低风险、不改算法），把基线锁定和门禁建立起来，否则后续改动即使思路对也容易再次陷入“半成品/无法验收/回归难归因”。**

## 维护完成记录（2026-12-30）

- 已把 7 份研究/审计/路线报告脱敏后提交到 `docs/research/`（去掉个人路径、主机名与内网地址），并增加 `docs/research/README.md` 索引与 `BRANCH-ARCHIVE.md`。
- 远端/本地历史实验分支已收敛：39 个已合入分支直接删除（提交仍在 main 祖先中）；21 个未合入分支尖端保留为 `archive/branches/<原分支名>` 标签并推送到远端；清理前全分支备份 bundle 保存在本地 `_archive`（不推送）。
- 新增顶层 `Makefile`：`make check` 执行 Python 语法（`scripts/check_python.py`，覆盖 33 个文件）与全部 shell 脚本 `bash -n` 检查；`make check-native` 转调现有 `engine/core`、`engine/target` 的 CPU 检查。已在笔记本端实际跑通 `check_python.py` 与全部 18 个 shell 文件的 `bash -n`。
- README/GRAVEYARD/HANDOFF/SCOREBOARD 已补当前 L80b 状态横幅、docs/research 索引、仓库检查命令与分支归档说明；`cleanup-maintainability` 的完整测试套件仍保留在本地归档，未合入（需 Ubuntu 工具链实际编译后再评审）。
- 桌面端 NTFS 克隆同步更新后设置 `core.filemode=false`（或显式 `bash` 调用）以消除可执行位 mode 变更；远程 Git 索引本身仍保持 `bin/*`、`scripts/fast_bench.sh`、`scripts/agent_bench.sh` 为 100755。
- 维护后仓库卫生：分支仅剩 `main`（+归档标签）；工作区无未跟踪源码/文档；历史资料保留在 `_archive` 与标签中；顶层离线检查可用。仍待做：`make check-native` 与端到端回归需 Linux/ROCm 环境，服务端契约测试需在 Ubuntu 恢复后补跑。
