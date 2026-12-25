# Hy4 晨间 Quickstart（v3 草案，待签收）

**先别运行旧恢复脚本。** 已合 L19/L20 的 `main` 仍没有可用的 v3 一键晋级入口或 `hy4-server --profile code`；下列两个 **v3 合约命令**在实际 `--help`／参数、预建工件及守卫全部签收前为 **BLOCKED**。其余命令也只在获批准现场逐项执行，不整页粘贴。见 [Wave 14 合并计划](research/R1-wave14-final-merge-plan.md)。

**1｜授权控制台，准备后才重启。** 预先放好同一 SHA 的已链接工件、模型/短输入/金标、站点 manifest 和只读守卫。核准目标确为 `oak-ubuntu`，且它确实对应所测两卡、模型挂载、ROCm 与共享锁；**不假定它与 `oak-direct` 是同一 boot、设备或发布目的地**。先停接单并确认旧 owner、AIO/GPU、进程树和锁都退出，保留前 boot 日志；管理员批准后才运行 `sudo systemctl reboot`。回到现场授权控制台即固定单调 T0，以下属 G 窗；`$LOG` 是站点已准备的记录目录。

~~~bash
hostnamectl --static; cat /proc/sys/kernel/random/boot_id
sudo journalctl --list-boots --no-pager
sudo journalctl -k -b -1 --no-pager >"$LOG/kernel-prev.txt" &&
sudo journalctl -k -b 0 --no-pager >"$LOG/kernel-this.txt" &&
test -s "$LOG/kernel-prev.txt" && test -s "$LOG/kernel-this.txt"
grep -Ein 'mce|machine check|hardware error|edac|ras:|aer:|amdgpu.*(reset|ras|fault|error)' "$LOG/kernel-prev.txt" "$LOG/kernel-this.txt"
~~~

审核 MCE 的 APIC/Bank/STATUS 及 RAS 事件；旧日志缺失、boot/BDF 不符、活动故障或未排空，不进 GPU 窗。无 grep 命中不等于 G 通过；还要签有效 9 核/全 TID、cgroup 57 GiB、双卡余量/温度和挂载。

**2｜Windows 发布工作站：验证并晋级，一次调用。** `$V3_SHA` 是本地 `main` 上已审核的完整提交 ID，`$V3_MANIFEST` 是预置件、现场 boot/T0 证据和目标远端的签收文件。**拟议参数，不适用于 L15/L20 现有脚本。**

~~~powershell
pwsh -NoProfile -File .\control\recover_and_verify.ps1 -Mode VerifyAndPromoteMain -ExpectedOid $V3_SHA -Manifest $V3_MANIFEST
~~~

继承同一 T0：**G 0–120 / A 120–230 / B 230–330 / C 330–455 / D 455–580 / E 580–695 / F 695–840 / H 840–900**（秒）。只用预建件；900 秒内不 build/fetch/push、不借窗、不重入 GPU 锁。**必选项和 H 都 PASS，且另有发布批准，才在窗外把该 OID fast-forward 推送至已审核的 `refs/heads/main`，读回 SHA。** 缺工件/证据或 fail 时不推、不启动。详见 [总手册 §4](research/R1-master-synthesis.md#4-授权现场900-秒恢复与验证)。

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
