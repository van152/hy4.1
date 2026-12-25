# Hy4 晨间 Quickstart · L28 Grand Unification v3

**离线候选，不是生产放行。** 仅使用 `exp/L28-final-unification-v3`：基线 `531c295` 加 L24 `4542b21`、L25 `12034ff`。见 [L28 证据](../control/ledger/L28-final-unification-v3.json) 与 [交接](../HANDOFF.md)。不重启、不部署、不更新 main。00:49 失联原因未定；不要假定 oak-ubuntu 与 oak-direct 为同一现场。07:50 到计划 08:00 关机不足 900 秒，不得开窗或压缩流程。

**1｜本地准备：仅离线。** 仓库根目录运行：

~~~powershell
python -B bench/offline_gate.py --no-write
pwsh -NoProfile -File control/recover_and_verify.ps1 -PlanOnly
~~~

本次代码 `0c1cfe7`：**32/32**，Python **127** 项通过，唯一跳过的是 `HY4_VIT_DEVICE` 真机测试，PowerShell **26/26**。两种架构各 155 个 IR 内核定义，153 个唯一符号。复跑时使用当前签收的完整 OID，不要把这里的短哈希当作 `$OID`。

第一条检查退出码、JSON 的 `status` 和每个 `checks`。保留 `--no-write`，否则会替换已提交的综合 ledger。第二条仅检查分支、origin、干净工作树和计划，不接触现场。需 Python ≥3.11、engine/server/requirements.txt、NumPy、Pillow、CPU torch、safetensors、openai、anthropic、pwsh ≥7.2、Bash（Windows 可指定 `HY4_TEST_BASH`）、AVX2/FMA、C++17 驱动（`CXX`，含 Zig）。32 项门禁涵盖 13 个原生测试、两库、13 组 Python、PowerShell、CPU canary、路由与内存预算。双架构 LLVM IR 另验，不等于 ROCm 最终链接。

- 全夹具复跑：`HY4_MODEL` 与 `HY4_TEST_MODEL` 指向锁定的 tokenizer/模板目录，`HY4_VIT` 指向 ViT 权重；`HY4_TEST_TENSORS`、`HY4_TEST_ORDER`、`HY4_TEST_EXPERTS` 分别指向审计 TSV、k1.order 及 L4 ID 1/510 的两对 W4+HYCB 二进制。未提供时明确区分外部跳过和合成数据；真机 HIP 不在本门禁内。非 Oak Linux 默认仅编译 affinity/loader，现场已核实拓扑才可设 `HY4_TEST_OAK=1`。不能用跳过的原生项签收。
- 默认 A0/W4、B1、host greedy，overlap/cascade/leaf swap 关闭。仅显式 `HY4_COLD_FORMAT=mixedbit` + `HY4_COLD_CACHE` + CPU 冷路径使用有损固定 HYCB。GPU 仍用原始 INT4；静态 `--profile code` 可用，热切只支持 W4。A0/B25 × 4K/32K/128K × BF16/Q8_0 的 12/12 是预算准入，不是实测 RSS、长文生成或质量认证。
- 现场授权者须在 T0 **之前**将同 OID 预建工件、模型、L0 金标和 Python 环境置于 `/mnt/z/aiproject/hy4-infra/wt/L28-final-unification-v3` 或脚本指定的固定外部路径。以 `control.recovery_guard.artifacts(stages)` 为准：k1.order、safe、target、test-affinity（OpenMP）、test-loader、test_kv、test_decode 和 measure；L19 另需 libhy4_vit.so，L21 另需 target 旁的 profiles.bin，L24 另需同模型的 `engine/core/build/cold.hycb`（49,956,257,792 B；G/H 全文件 SHA 计入预算）。现场不补建、不重置 T0。
- 停止接单，核实旧 owner、进程、AIO、两卡和锁均已归还。须人工审核前一 boot 的 MCE/APIC/Bank/STATUS，重验 SMT/L3；隔离 9/11 与 21/23，首轮仅 `0-8,12-20`。核实 systemd 有效约束及更严祖先限制：MemoryHigh 56 GiB、Max 57 GiB、swap 关闭。每卡锁前与锁内均需 <3072 MiB、≤30% busy；READY 每卡 ≥768 MiB，主机可用 ≥2 GiB。缺证据即停。

**2｜Windows 工作站：一次受控验证。** `$OID` 是已审的 40 位小写提交 ID，`$SITE` 为站点签收的 UTF-8 JSON 路径（不要放入受跟踪源码）。本地门禁先跑且不改 ledger；核准控制台回到现场时固定 T0，在脚本读清单前就绪。门禁可能比 G 更长：建议预先以尚不存在的清单路径加 `-SiteWaitSeconds 600` 启动；本地通过后最多等 600 秒，此时再由现场原子放入已签收清单。若 T0 已确定，等待也计入原有 900 秒，不得重设。脚本不自动生成、续签或信任新 T0。

~~~powershell
pwsh -NoProfile -File control/recover_and_verify.ps1 -ExpectedOid $OID -Manifest $SITE
~~~

清单是受信任的操作员输入，不是脚本签发的凭证。只接受以下字段（最多 8192 字节）：

- `oid`、`boot_id`（现场 /proc/sys/kernel/random/boot_id）、`t0`（现场 CLOCK_BOOTTIME 的正整数秒，不是 UTC 或 Windows 时间）、`temp_limit_mc`（站点温度上限，毫摄氏度）。
- `previous_sha256`：`LANG=C.UTF-8 journalctl -k -b -1 --no-pager -o short-monotonic` 审核过的原始输出摘要；`lock_file`：已存在的共享锁文件绝对路径；`lock_sha256`：审核过的 gpu_lock.py 摘要。锁内须在 /proc/locks 看到该 inode 的 WRITE owner 且为锁脚本祖先进程。协议不符拒跑。
- `artifacts`：相对仓库路径到小写 SHA-256 的完整映射；`stages`：默认 `[]`，按下表顺序列出启用的 ID，并在命令行加同样开关。不能把未合并后端、仅设环境变量或模拟输出算 PASS。

| ID | 开关 | 必须实测 |
|---|---|---|
| L18 | `-DeviceGreedy` | 同头 check、device K8 64 B，逐 ID 对齐 host |
| L19 | `-WmmaEngram` | 四站点 Engram 页/提交/轮数与 64×96 fp16x2 WMMA 对 CPU |
| L21 | `-CodeProfile` | 冷启 `--profile code`、epoch 与输出一致性 |
| L22 | `-PrefixC2` | 两会话冷/热页复用、成对 tick、C=1 对照和 ACK |
| L24 | `-MixedBit` | `HY4_COLD_FORMAT=mixedbit`、压缩字节及实际混位工作；不签 PPL |

判定链：PowerShell → `recover_oak.sh start` → `control.recovery_guard suite` → `Suite.target` → `verify_recovery.check`。必须预置新版 target：逐轮 `appends` 记录实际主包和可选 sibling 的输入、独立 argmax、尾卡 BDF、位置和 epoch；旧版只有合并 `width` 的日志拒签。每个 `check8` 都须有一次完整 DFly 主包 8 行；7+1 只能作叶命中证据。E 窗 swap 另须一次可达命中和一次同 slot 主路首错、非 EOS、未中 sibling 的有效 miss；可分轮，不得借别的 case 或现场放宽。

绝对窗（秒）：**G 0–120 / A 120–230 / B 230–330 / C 330–455 / D 455–580 / E 580–695 / F 695–840 / H 840–900**。无 build/fetch/push、借窗或重入锁。每次入锁前至少留 40 秒，等锁至多 5 秒，锁内至多 30 秒；F 只开临时 loopback。失败直接做紧急 H，保留 `build/recovery/<run-id>/` 下的清单、原生输出、锁、RAS、窗口和排空证据。遇到 `build/recovery/NEEDS-REVIEW`，**不得自动重试或删除锁**；由管理员查清进程树、AIO、两卡、温度/内核日志、RAM 及锁归还后人工处理。成功也等 T0+900 才给回执。默认不发布；仅另有批准才加 `-Publish`，验证完全成功后仅可非强推该实验 ref 并读回 OID。

**3｜接口与独立实验。** F 窗只开临时 loopback。OpenAI Chat 与 Anthropic Messages 均需核对 JSON/SSE、工具批次、终态、usage 和 inline 图像；不得外露监听或执行工具。L22 是额外的实验协议，不给单序列版本签 C=2。已实现的 `bin/hy4-engine`、`bin/hy4-server` 仅供另行授权的 30 秒守锁 smoke（含加载），不在恢复锁内调用。查看参数用 `--help`；没有 `--manifest` 服务入口或 `-Mode VerifyAndPromoteMain`。保持 unit 禁用。

窗外 A/B 从 `python -B -m bench.ab_runner presets` 和 `python -B -m bench.ab_runner plan config.json` 开始。ABBA/BAAB 需要独立授权的适配器、同一 boot/OID、冻结用例和实发槽位、完整排空与质量审查；不把模拟结果当成加速。A70R 1.70× 是独立自适应打包实验，**不能**用作固定 1.534× HYCB 侧车。
