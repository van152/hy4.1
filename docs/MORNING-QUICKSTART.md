# Hy4 晨间 Quickstart（L25 实验分支）

**生产发布仍为 BLOCKED。** 以下验证只支持 `exp/L25-recovery-hardening-and-gate` 和 `oak-direct`，不重启、不部署、不更新 main。不要假定 oak-ubuntu 与它是同一机器或 boot。参见 [Wave 14 合并计划](research/R1-wave14-final-merge-plan.md)。第 3、4 节仅为另行签收的生产合约和窗外实验，不属于本次 smoke。

**1｜准备窗：本地离线，预建工件。** 在仓库根目录、干净候选上运行：

~~~powershell
python -B bench/offline_gate.py
pwsh -NoProfile -File control/recover_and_verify.ps1 -PlanOnly
~~~

第一条以退出码和 JSON 给出结果，并原子写入 `control/ledger/L25-recovery-hardening-and-gate.json`；仅验不写加 `--no-write`。需要 Python ≥3.11、engine/server/requirements.txt、NumPy、Pillow、CPU torch、safetensors、pwsh ≥7.2、Bash（Windows 可用 Git Bash 或指定 `HY4_TEST_BASH`）、AVX2/FMA 和支持 C++17 的 GCC/Clang/Zig 驱动（可设 `CXX`，也识别 ziglang wheel）。SDK 对拍使用 openai 和 anthropic。外部模型 `HY4_MODEL`、`HY4_TEST_MODEL`、`HY4_VIT` 未提供或需设备时，跳过项单列；这不是设备验证。Linux 只有在已核实 Oak 拓扑的主机设置 `HY4_TEST_OAK=1` 才实跑物理绑核及 loader，其他 Linux 只编译这两项。第二条只审查分支、origin、工作树和显示计划，不联系现场。

现场授权者须在 T0 **之前**将同 OID 已链接工件、模型、L0 金标和 Python 环境置于已核准位置，停止接单并核实旧 owner、设备、AIO 与锁均退。Oak 工作树固定为 `/mnt/z/aiproject/hy4-infra/wt/L25-recovery-hardening-and-gate`。准确的预建件清单由 `control.recovery_guard.artifacts(stages)` 定义，含 k1.order、safe、target、test-affinity（OpenMP）、loader（CPU mock）、test_kv、test_decode 和 measure；L19 还需 libhy4_vit.so，L21 还需 profiles.bin，L24 还需同模型预建的 `engine/core/build/cold.hycb`（49,956,257,792 字节；作为 `HY4_COLD_CACHE`，G/H 整文件验 SHA 也计入预算）。确认 journal 可读、前一 boot 的 MCE/APIC/Bank/STATUS 已人工审核，systemd 用户 scope 支持 CPU、memory 和 swap 控制器。没有权限、证据或同一 SHA 的后端就停，不在窗内补建或重置 T0。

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

**3｜入站服务：同一发布件，仅 loopback。** GPU 锁与整树守卫由签收 supervisor 持有；不可用裸 Python 替代。以下为 **v3 CLI 合约**，只接受签收的 code profile 与 Vision backend：

~~~bash
"$HY4_SERVER" --manifest "$SITE_MANIFEST" --model "$MODEL" --target "$TARGET" --port 8080 --capacity 4096 --profile code
~~~

在观察终端确认 READY、`/v1/models`，用签收夹具对 `/v1/chat/completions`（JSON/SSE）、`/v1/messages`（JSON/SSE）和一张 inline PNG/JPEG 查完整终态、usage 及真图首 token；不暴露监听、不执行工具。只签 release manifest 声明且实测的子集；URL 不是 inline 图。当前真实的静态入口是 `python -B -m engine.server --help` 与 `python -B -m bench --help`。

**4｜A/B：服务停止并证实排空后，出窗、逐条运行。** 在已约束的站点子树中，`r1_locked` 取 [总手册](research/R1-master-synthesis.md#4-授权现场900-秒恢复与验证) 的单锁函数；`SAFE`、`TARGET` 是同候选的预建 launcher/target，`CODE_IDS` 是签收的同一代码 prompt ID 数组；`GLOBAL_ORDER`、`CODE_ORDER` 是审核的 ASCII order，`A0_SLOTS`、`B25_SLOTS` 按站点分别签收，格式为 `G0,VII`。脚本只收短样本，长测另约。

~~~bash
hy4_ab() {
  r1_locked env -u HY4_EXPERT_MAP -u HY4_RANKS -u HY4_EXPERT_PROFILE HY4_SAFE_CORES=9 HY4_TOPOLOGY="$2" \
    HY4_BASE_SLOTS="$3" HY4_EXPERT_ORDER="$5" HY4_REINVEST=0 HY4_KV=bf16 HY4_COLD=cpu \
    HY4_CHUNK=0 HY4_GRAPH=0 HY4_PRE_NORM=0 HY4_VRAM_CASCADE=0 HY4_LC_BEAM="$4" HY4_LC_LEAF_SWAP=0 \
    HY4_GREEDY=host HY4_OVERLAP=0 "$SAFE" "$TARGET" "$MODEL" check8 17 "${CODE_IDS[@]}" >"$LOG/$1.jsonl"
}
hy4_ab A0-global-B1  A0  "$A0_SLOTS"  1 "$GLOBAL_ORDER"
hy4_ab B25-global-B1 B25 "$B25_SLOTS" 1 "$GLOBAL_ORDER"
hy4_ab A0-global-B2  A0  "$A0_SLOTS"  2 "$GLOBAL_ORDER"
hy4_ab A0-global-B4  A0  "$A0_SLOTS"  4 "$GLOBAL_ORDER"
hy4_ab A0-code-B1    A0  "$A0_SLOTS"  1 "$CODE_ORDER"
OMP_NUM_THREADS=9 "$MIXED_TEST" --bench >"$LOG/w4-vs-hycb.csv"
~~~

前三组用实发 slots、serial/greedy、实际 `V_exec`、提交 tok/s、冷 bytes 与峰值判定；不同拓扑若不能同槽预算，标为「拓扑＋布局」对照。global/code 要同实际逐卡槽，**冷重启换表，不热切**。最后一条是预建 L18 `HY4_PAIRED` 的 **CPU 合成 W4 vs W2/3/4 微基准**，须独立空机 9 核，与 GPU 流量无关；整模冷压缩对照暂为 **BLOCKED**，`HY4_COLD=cpu` 不是位宽开关。每项等进程树、设备和锁回收后才跑下一条。
