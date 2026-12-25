# Hy4 晨间 Quickstart（Wave 15，待现场签收）

**不要运行旧的一键恢复，也不要启用 unit。** [Wave 15 审计](research/R1-wave15-verdict-and-final-audit.md) 已实证旧 checker 漏掉实际 K8、活 leaf 和逐卡物理越界。已合 L19/L20 的 main 仍仅有未包装的单序列 Chat/Messages＋CPU inline Vision；两个 **v3 CLI 合约**均未在主线实现。下列现场命令仅供签收使用，不整页粘贴、不以 07:50 替代门槛。

**1｜先证排空，再从授权控制台复机。** 准备同一 OID 的已原生链接工件、模型/金标、boot/RAS 采集和 scope 守卫。复机操作针对 `oak-ubuntu`；恢复 PS 指向 `oak-direct`；不假定它们同 boot、两 BDF、挂载、锁或发布目的地。停止 admission，证明旧进程树、设备/AIO 与锁已归还且保留日志，获管理员批准后才 `sudo systemctl reboot`。回到授权控制台固定单调 T0；以下为 G 窗，`$LOG` 为已准备的证据目录。

~~~bash
hostnamectl --static; cat /proc/sys/kernel/random/boot_id
sudo journalctl --list-boots --no-pager
sudo journalctl -k -b -1 --no-pager >"$LOG/kernel-prev.txt" &&
sudo journalctl -k -b 0 --no-pager >"$LOG/kernel-this.txt" &&
test -s "$LOG/kernel-prev.txt" && test -s "$LOG/kernel-this.txt"
grep -Ein 'mce|machine check|hardware error|edac|ras:|aer:|amdgpu.*(reset|ras|fault|error)' "$LOG/kernel-prev.txt" "$LOG/kernel-this.txt"
~~~

审核前/本 boot 的 MCE APIC/Bank/STATUS、RAS delta 和温度。无 grep 命中不等于 PASS；G 先签 HIP↔distinct BDF、逐卡预算、有效 9 核/全 TID、整树 ≤57 GiB、swap=0、挂载和锁；后续各用例 READY 再读回每卡实余量 ≥768 MiB（或 manifest 更严下限）。缺日志/控制器、故障或未证排空都不进 GPU 窗。

**2｜Windows 工作站：一键命令是合约，当前 BLOCKED。** `$V3_SHA` 是已审核的完整候选 OID，`$V3_MANIFEST` 绑定二进制/模型/金标、现场证据与目的地。主线 `recover_and_verify.ps1` 仍只认 L20 exp（先 push 再 build/smoke），`-PlanOnly` 不是安全认证。**不要对它执行拟议参数：**

~~~powershell
pwsh -NoProfile -File .\control\recover_and_verify.ps1 -Mode VerifyAndPromoteMain -ExpectedOid $V3_SHA -Manifest $V3_MANIFEST
~~~

沿用同一 T0：**G 0–120 / A 120–230 / B 230–330 / C 330–455 / D 455–580 / E 580–695 / F 695–840 / H 840–900**（秒）。只用预建工件，不 build/fetch/push、不借窗或重入 GPU 锁，H 只排空；未证锁/设备/全树归还则锁存。全部必选项与 H、窗外原生和生命周期签收后，另获批准才窗外精确 OID fast-forward main 并读回。见 [总手册 §4](research/R1-master-synthesis.md#4-授权现场900-秒恢复与验证)。

**3｜入站服务：包装/命名 profile 仍 BLOCKED。** 下列仍是 **v3 合约**，不是 L23 活树 30 s smoke 或 24×7 入口。

~~~bash
"$HY4_SERVER" --manifest "$SITE_MANIFEST" --model "$MODEL" --target "$TARGET" --port 8080 --capacity 4096 --profile code
~~~

当前只检查 `python -B -m engine.server --help` 与 `python -B -m bench --help`；已有 `--capacity`、无 `--profile`、无主线 `bin/hy4-server`。签收后由同一受监督 loopback owner 验 `/v1/models`、Chat 与 Messages JSON/SSE、inline PNG/JPEG→首 token、完整终态/usage；工具先验 native done＋全批 schema，不实际执行工具。不加 C2、不热切、不对公网监听；CPU 图像通路不因 L19 入库变成 HIP。

**4｜优先级与 A/B（出窗，逐病例签收）。** 按 [R2 Wave 15](research/R2-wave15-memory-envelope.md)：9 核 A0 W4/FP32 短 non-spec → 修后 DFly → 同槽静态 global/code → 短 B25 full logits/cascade off → 4K 单 owner 服务。长窗、C2、热切、HYCB 各自签。L20 空卡 A0/4K FP32 HTTP 账面仅余 **8.33 MiB**；换成 R2 的历史逐卡余量，4K A0 W4＋常驻 DFly HTTP 各 KV 格均不过、B25 4K 仅 CLI 账面过。未签 4K 服务就停在 CLI。R2 的 **70.06%** 是 coding 留出 1,066/4,141 槽对照，不是本机命中或 tok/s；该 5,207 槽强塞 R2 的 4K FP32＋DFly 包络超帽 **1,184,373,696 B**。先用本 boot 真实逐卡槽、固定精度和输入重算，禁止照抄历史槽或偷换压缩。

服务停止且已证排空后，在获批 scope 内使用 [总手册 §4](research/R1-master-synthesis.md#4-授权现场900-秒恢复与验证) 的**单锁** `r1_locked`（外层绝对截止、READY/H 守卫另有，不嵌套 `run.sh` 或包装）。`SAFE`、`TARGET` 是同一候选预建件，`CODE_IDS` 是共同的短 prompt ID 数组；`A0_SLOTS`、`B25_SLOTS` 已按本 boot 分别签收，格式 `G0,VII`。从 repo 根取已提交的 ASCII 工件：

~~~bash
GLOBAL_ORDER="$(pwd -P)/tracks/hotset/profiles/global.order"
CODE_ORDER="$(pwd -P)/tracks/hotset/profiles/code.order"
hy4_ab() {
  r1_locked env -u HY4_EXPERT_MAP -u HY4_RANKS -u HY4_EXPERT_PROFILE -u HOT \
    HY4_SAFE_CORES=9 HY4_TOPOLOGY="$2" HY4_BASE_SLOTS="$3" HY4_EXPERT_ORDER="$5" \
    HY4_REINVEST=0 HY4_KV=fp32 HY4_COLD=cpu HY4_CHUNK=0 HY4_GRAPH=0 HY4_PRE_NORM=0 \
    HY4_VRAM_CASCADE=0 HY4_LC_BEAM="$4" HY4_LC_LEAF_SWAP=0 \
    "$SAFE" "$TARGET" "$MODEL" check8 17 "${CODE_IDS[@]}" >"$LOG/$1.jsonl"
}
hy4_ab A0-global-B1  A0  "$A0_SLOTS"  1 "$GLOBAL_ORDER"
hy4_ab B25-global-B1 B25 "$B25_SLOTS" 1 "$GLOBAL_ORDER"
hy4_ab A0-global-B2  A0  "$A0_SLOTS"  2 "$GLOBAL_ORDER"
hy4_ab A0-global-B4  A0  "$A0_SLOTS"  4 "$GLOBAL_ORDER"
hy4_ab A0-code-B1    A0  "$A0_SLOTS"  1 "$CODE_ORDER"
env HY4_SAFE_CORES=9 "$SAFE" "$MIXED_TEST" --bench >"$LOG/w4-vs-hycb.csv"
~~~

每项独立启动，H 查完才开始下一项。在签收支持的候选上另固定 `HY4_GREEDY=host HY4_OVERLAP=0`；不是 stock main 的功能开关。实际槽不同则标为「拓扑＋布局」，global/code 必须**冷启换表、同逐卡槽**；`HY4_EXPERT_ORDER` 不是 L21 `profiles.bin`。用共同串行/金标、唯一主 append 的实际 V、commit tok/s、冷 bytes 和峰值判定。末条是预建 L18 `HY4_PAIRED` 的 W4 vs W2/3/4 **CPU 合成**微基准，仅在独立批准 9 核 scope 跑；整模混位仍 BLOCKED，`HY4_COLD=cpu` 不设置位宽。
