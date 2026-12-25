# R1 Wave 8：3900X 核心隔离、DFly2.1 AL 审计与冷装流水

基线：本地 `main@4e0a4b2`，结合 [章程][charter]、[Scoreboard][score]、[Graveyard][grave] 和对应实验分支。机器是 Ryzen 9 3900X、约 60 GiB 双通道 DDR4、RX 9070 XT 16 GiB（GPU0）、Radeon VII 16 GiB（GPU1），模型为 Hy4.1-flash-INT4。**本轮只用 Windows 工作区、公开源码和台账；零 SSH、零 GPU，也未运行模型、Linux 诊断或磁盘基准。** 以下区分历史实测、源码结论、离线重放和待上机验证。

| 决策 | 证据与边界 |
|---|---|
| **复机先取证，再用 10 物理核隔离；同 L3 有异常或需保守恢复就退到 9 核。** | L8 颠倒 worker 后，首差仍跟两颗 CPU 走；这足以隔离，不足以宣布 CPU 硅损坏、MCE 或解释宕机。双通道不因少几个核而失效；9/10 核能否维持 46.44 GB/s 和 MoE 吞吐要分别测。 |
| **L7 不是只有“prompt 太短”。先修 target→DFly hidden 语义，再分离 policy 与 workload。** | L7 把 final RMSNorm **前**的行送给 drafter；固定 SGLang 与本地 L0 oracle 都用 **后**的行。另有真实首槽错误和策略抑制；从台账不能给 hidden 修复的 AL 增益，也不能把 2.85–3.52 当同一测试的目标区间。 |
| **先给当前 loader 补上 57 GiB 硬守卫，再解耦读盘、RAM scatter、两卡 H2D。** | 主线已有连续 chunk 读取，未解耦同步复制；L7 target 入口没有设置 57 GiB。若两盘实读等份，L1 全量仅链路下限 **11.27 s**；**13 s 有条件可做，12 s 接近慢盘上限**，都不是本轮成绩。 |

## 1. 3900X：复机取证、隔离和 DDR4/AVX2 判断

### 1.1 L8 证明了什么

L8 尚未合入这份主线：用 `git show a110ad5:control/ledger/L8-hotset-and-panel-gemm.json` 复查；台账记录内核代码 `613016064b152c177983b76e24da6f41cda4ef08`。真实 packed weights、16 个共同专家、固定输入 `m=8`，12 个物理核上，新内核 **12/240**、旧内核 **25/240** 重复不一致，首个不同的中间 stripe 在 worker **9/11**；反转 places 后新内核 **28/240**，坏 stripe 改在 worker **2/0**，仍落回同两颗核。旧路径也出错，且错误随亲和映射而非 worker 编号移动，因此不能只归咎于新 panel 实现。没有证据排除特定地址、线程布局、温度、供电、内存/Fabric 或固件；另外记录的退出 245 和 SSH 中断没有建立因果。L8 `20.396 s` 是旧 padded CPU 的 hot-only pilot，**不是**新 panel 的 E2E 或 L0 parity。

[Wave 2 的历史实机拓扑][w2] 是单 NUMA node、下列四组 16 MiB L3：`0-2,12-14`、`3-5,15-17`、`6-8,18-20`、`9-11,21-23`；`i` 与 `i+12` 是当时的 SMT sibling。AMD 的 [3900X 规格][amd3900] 给出 12 cores、64 MB L3、2 个内存通道。这里的“CCX3”只是第四个已观测的 L3 共享组；**Linux CPU ID、socket/core 对、APIC ID 和 OpenMP worker ID 都不能互换**。以下掩码只在复机重新核对该映射后才可用。

### 1.2 复机顺序：先留上一启动的证据

以下为恢复后由现场人员执行的 Linux **只读**命令；本轮未执行。先保存完整日志再按模式筛选，避免只看到匹配的最后一行；权限不足用现场批准的只读权限，不先重启、清日志或改 BIOS。

```bash
journalctl --list-boots --no-pager
journalctl -k -b -1 -o short-monotonic --no-pager
journalctl -k -b  0 -o short-monotonic --no-pager
journalctl -b -1 -n 200 -o short-precise --no-pager
dmesg --time-format=iso
journalctl -k -b -1 --no-pager |
  grep -Ei 'hardware error|machine.check|mce|smca|edac|ecc|ghes|umc|ipid|synd|aer:|pcie|nvme|amdgpu|watchdog|lockup|thermal|microcode'
# 当前/已归档的 panic/console 记录（若启用了 backend，可能为空）：
ls -la /sys/fs/pstore /var/lib/systemd/pstore
# 已安装、启用或构建了相应记录支持时：
systemctl status rasdaemon --no-pager
ras-mc-ctl --status
ras-mc-ctl --error-count
ras-mc-ctl --summary
ras-mc-ctl --errors
for f in /sys/devices/system/edac/mc/mc*/{ce_count,ue_count,ce_noinfo_count,ue_noinfo_count} \
         /sys/devices/system/edac/mc/mc*/dimm*/dimm_{ce_count,ue_count}; do
  [ -r "$f" ] && printf '%s: %s\n' "$f" "$(cat "$f")"
done

uname -a
lscpu -e=CPU,SOCKET,CORE,NODE,CACHE,ONLINE
for d in /sys/devices/system/cpu/cpu[0-9]*; do
  [ -r "$d/topology/thread_siblings_list" ] || continue
  for l in "$d"/cache/index*; do
    [ "$(cat "$l/level" 2>/dev/null)" = 3 ] || continue
    printf '%s socket=%s core=%s smt=%s L3=%s\n' "${d##*/}" \
      "$(cat "$d/topology/physical_package_id")" "$(cat "$d/topology/core_id")" \
      "$(cat "$d/topology/thread_siblings_list")" "$(cat "$l/shared_cpu_list")"
  done
done
awk -F ': *' '
  /^processor[ \t]*:/      { cpu=$2 }
  /^apicid[ \t]*:/         { apic=$2 }
  /^initial apicid[ \t]*:/ { printf "cpu=%s apicid=%s initial_apicid=%s\n", cpu,apic,$2 }
' /proc/cpuinfo
grep -E '^microcode' /proc/cpuinfo | sort -u
```

- `dmesg` 是**当前**启动的 ring buffer，找上一启动用 [journalctl][journal] 和 [pstore/ramoops][pstore]。若 `--list-boots` 没有旧 boot，或冻结前来不及写盘，标“证据未保留”；别把空输出当“无 MCE”。仅在完成取证后讨论下一次开启 [持久 journal][journald] / RAS 记录。rasdaemon 的数据库依赖实际记录与构建，当前 EDAC 计数也不是上一启动的归档；无 ECC、驱动未暴露或无目录都不能排除 RAM 故障。[Linux RAS][ras] · [EDAC][edac] · [ras-mc-ctl(8)][rasctl]
- 若有记录，保存 boot ID、时间、CPU/APIC、Bank、完整 `STATUS/IPID`、可用的 `ADDR/MISC/SYND`、纠错/不可纠错及上下文标记（如 UC/PCC）。Zen 2 用 SMCA：类型由 [AMD 内核解码的 IPID HWID/MCATYPE][smca] 判定，**Bank 数字不是 core/CCX 号**。重复出现同 APIC 的 core-local bank + 固定输入首差，才强化局部核路径；UMC/EDAC、Fabric、PCIe AER/NVMe/GPU reset 或校验同时受多个 CPU 影响，优先查相应共享路径。保留 BIOS/AGESA、微码、PBO/boost、内存频率/时序（XMP/DOCP）、是否 ECC、温度与电源事件；不以调压或禁用 RAS 掩盖证据。若保守的 9 核上仍有数值错、不可纠正 RAS 或再挂起，**停止业务，不继续用黑名单兜底**。

### 1.3 隔离部署：cpuset 负责边界，线程 pin 负责分工

| 模式（按历史映射） | 排除 Linux CPU ID，含两个 SMT thread | 外层健康 CPU allowlist | 每物理核一个 worker |
|---|---|---|---|
| **10 核**，9/11 隔离，仍用第四个 L3 的 10/22 | `9,11,21,23` | `0-8,10,12-20,22` | `0-8,10`（4 L3 组，3+3+3+1） |
| **9 核**，整组隔离 | `9,10,11,21,22,23` | `0-8,12-20` | `0-8`（3 L3 组，3+3+3） |

对要上线的服务，用 cgroup v2 [`AllowedCPUs=`][cpuset] 或等价容器 cpuset 包住**整个**进程树；用 `systemctl show <unit> -p AllowedCPUs -p EffectiveCPUs -p ControlGroup` 和该 cgroup 的 `cpuset.cpus.effective` 确认父级交集。不要首先全局 offline 核，也不要把这当作硬件故障已修复。以下为一次性 CPU 夹具的启动示例（`taskset` 只设继承 affinity，不是硬围栏）；生产配置先外层 cgroup 再启动。默认使用 singleton places 保证每 worker 固定在一个指定 sibling：

```bash
# 已核对 CPU 映射后，任选一组；替换 ./cpu-fixture 为固定输入的 CPU-only 测试入口。
env -u GOMP_CPU_AFFINITY OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread OMP_NUM_THREADS=10 \
  OMP_PLACES='{0},{1},{2},{3},{4},{5},{6},{7},{8},{10}' \
  taskset --cpu-list 0-8,10,12-20,22 ./cpu-fixture

env -u GOMP_CPU_AFFINITY OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread OMP_NUM_THREADS=9 \
  OMP_PLACES='{0},{1},{2},{3},{4},{5},{6},{7},{8}' \
  taskset --cpu-list 0-8,12-20 ./cpu-fixture
```

若要完全复现 L8 的备选设置，10 核可用 `OMP_PLACES='{0,12},{1,13},{2,14},{3,15},{4,16},{5,17},{6,18},{7,19},{8,20},{10,22}'`；9 核删除末尾 `,{10,22}`。这仍是 10/9 places，**不是** 20/18 workers；每个 place 可在同一物理核的两个 siblings 间迁移。用 `close` 复现旧基线，拿 `spread` 对照；满队一个 place/worker 时二者通常覆盖同一批核，只有子队、嵌套或 place 顺序变化才有明显不同。空载 DDR 梯度先轮转各 L3/两 CCD 的 places，再和同 CCX 集中的子集对照。[GCC OMP_PLACES][omp] · [Linux affinity][aff] · [Linux topology][topo]

代码接线：不只设 `OMP_PLACES=cores`。启动器按 SMT sibling + L3 建健康 allowlist，并和 online、外层有效 cpuset 相交；保留独立的 `health_cpus`，不要仅从已被 libgomp 收窄的 main thread mask 推导。[`LoadAffinity`][main-cpu] 当前把 initial 与所有 OpenMP places 求并集再启动 reader，改成 **并集 ∩ 健康 allowlist**，为空或恢复时包含坏核就报错。对显式创建的 loader、copy workers、网络/IO helper 逐线程用 `sched_setaffinity(0,...)`，核对 `sched_getaffinity` 的返回 mask（内核能悄悄与 cpuset 相交）；线程起始及工作点记 `gettid / omp_get_thread_num / sched_getcpu`。负载下检查每个 `/proc/<pid>/task/<tid>/status` 的 `Cpus_allowed_list` 和 `ps -L -o tid,psr,comm -p <pid>`；后者是采样，不替代外层围栏。把 allowed set、SMT/L3 映射与首差 stripe 放同一份台账。

### 1.4 能不能维持 46.44 GB/s？

**能否饱和有希望，但现在不能回答“9/10 核无损”。** Zen 2 的 DDR4 控制器在 I/O die；隔离 10 或 9 核仍跨两颗 CCD，占四个或三个 L3，未移除 DDR 通道，也不是 NUMA bind 到另一个节点。变化的是并行 outstanding loads、各核频率/AVX 占用、L3 容量与 stripe/归约的布局。按 AMD 规格的 3200 MT/s × 8 B × 2 是 51.2 GB/s 理论值，不代表本机 BIOS 档位；性能基准是 [L1][l1] 12 核、768 MiB/pass、8 passes 的 **46.4443 GB/s 纯读**和 **20.2017 GB/s 单向 memcpy payload**。46.44 是共享上限附近的样本，不能把 `46.4443/12` 直接当独立每核可提供的上限。

| 场景，不是实测或置信区间 | 10 核 | 9 核 |
|---|---:|---:|
| 若仍打满 L1 46.4443 GB/s，需要平均每核 | 4.644 GB/s | 5.160 GB/s |
| 若共享内存已饱和且剩下核有足够并行度：流读平台假设 | 46.444 GB/s | 46.444 GB/s |
| 若随物理核数线性缩放：流读情景 | 38.704 GB/s | 34.833 GB/s |
| 若高复用/计算段线性缩放：L2 K8/U16 W4A8 的逻辑带宽情景 | 17.147 GB/s | 15.432 GB/s |

[L2][l2] 的 W4A8 AVX2 样本（U 是唯一专家数，GB/s 按一遍逻辑权重，不是内存控制器计数）：K1/U16 **43.140 GB/s / 1.353569 ms**，K8/U16 **20.576 / 2.837877 ms**，K8/U115 **42.807 / 9.804300 ms**。低 K 或较大 union 比较贴近 DDR 上限；K8/U16 即使流读打满也可能损失整数解包、FMA、激活和调度吞吐。反过来，减少线程可能降低争用、提高频率；不能把线性场景当下界。K 是一次的 position 数，L8 的每专家重用行数 `m` 是另一个变量。

**最小复机对照，先正确性后吞吐：**

1. 先在维护窗口运行固定输入 CPU-only 夹具：相同已校验 packed weights/scales、seed、编译器与指令路径，标量参考 + 同版同输入重复 checksum，分别保存 `mid`、`part`、输出的首差及线程/CPU；同编译版本重复比 bitwise，跨编译/纯标量用 L2 容差。至少复现原尺度（每个候选 mask/实现在可比负载下 240 次，零不匹配才进入性能测试，并不等于永不失败）。[当前 AVX2 核][moe] 按 `static,4` 分 64-row stripes，最终按固定 route 顺序归约；给每个 worker **同一 disjoint stripe**做单核对照，再换输入/输出页、反转 places、改变 m/温度，排查“总是同一数据 stripe/worker”而非“跟 CPU 走”。优先对照 9、10 核和健康单核；9/11 只在保留日志的独立故障定位窗口重试，不回生产 12 核试运气。复测仍错则在批准后按默认 CPU 功耗/boost、JEDEC 内存、固件版本逐项 A/B，不能一轮同时改几项。
2. 用同 L1 线程数梯度（1/3/6/9/10）、足够大且相同的无 LLC 命中流读/复制数组、固定 first-touch/页策略与温控，至少交替 5 次，报中位、P95 耗时、有效频率、RAS 增量和跨 L3 布局。**建议门槛**：流读中位 ≥ L1 的 95% 即 **44.12 GB/s** 称“接近饱和”；仍需分别对照 memcpy 和 MoE。无可信 12 核同构正确性基线时，L1/L2 只作历史参照。
3. 同一安全版本用 L2 K1/U16、K8/U16、K8/U115，加 L8 实际稀疏 `m=1…8` 直方图跑 CPU-only，记 p50/p95、各 stripe/barrier、CPU 活跃时钟和逻辑 bytes。只有每项零首差且 MoE p50/p95 各自不劣于可信基线约 5% 才称“无明显损失”；否则报告哪类慢。10 核正确且更快就保留 10/22；若 9 核同等吞吐，或 10/22 不稳定，留 9 核。没有证据之前不选 SMT 过订阅。

## 2. L7 低接受长度：可定位的接线偏差，不是单一模板归因

### 2.1 重放同一段历史，不重跑模型

依据 [L7 台账][l7]：最终四条采用 `build=mla`、`4b0de37b222545bdb6e5c35b2428b3df42c78a2b`。本地 `git show exp/L7-spec-e2e-and-sync-kill:engine/runtime/dfly.hip`，并核对测量提交与分支尖端的相关五个源码文件无差异；**不是**将今天 main 的 L6 drafter 当作历史运行。每例生成 17 枚，含 prefill 给的第一枚；64 个 decode commits 不含该枚。离线用真实 prompt IDs、paired serial IDs、逐轮 draft IDs/confidence、target argmax、cold bytes 重建 anchor/position、EWMA/width/cooldown、接受前缀与下一轮状态；EWMA 从日志首轮的 pressure 开始（prefill 按最多 8 行分块，未保存逐块 cold jobs）。**39/39** 与台账一致；让提交越过首错或忽略 cooldown 的两个负对照均被抓住。

| 例 | Prompt IDs 数 | 轮 / 提交 | 实发 draft | 正确草稿 / verify rows | 原始首槽命中 | AL（全轮） | `1 + 正确草稿数 / 实发轮数` | 未发 draft：冷却 / 尾部 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code3 | 20 | 10 / 16 | 6 | 6 / 20 | 3/6 | 1.600 | 2.000 | 4 / 0 |
| math3 | 18 | 13 / 16 | 6 | 3 / 23 | 2/6 | 1.231 | 1.500 | 6 / 1 |
| zh3 | 9 | 7 / 16 | 7 | 9 / 24 | 7/7 | 2.286 | 2.286 | 0 / 0 |
| en3 | 11 | 9 / 16 | 8 | 7 / 25 | 5/8 | 1.778 | 1.875 | 0 / 1 |
| **合计** |  | **39 / 64** | **27** | **25 / 92** | **17/27** | **1.641** | **1.926** | **10 / 2** |

- `AL = 64/39`，一次 target verify 至少提交一枚 correction/bonus；正确草稿数是 `64−39=25`。正确草稿/实发轮的列是另一个分母，不能称完整生成 AL。还有 **1** 次 code 已发 draft、却被 confidence 压到 width=1，因此实际送验的首槽是 **17/26**。目标模型逐 token **68/68** 一致，表示 verifier/rollback 保住了 greedy 输出，**不证明 drafter 的输入或 logits 正确**。加两条易猜 fib/count 的 **110/110** 不能外推。四主样本 adaptive **17.232 vs 17.713 tok/s**，逻辑 cold bytes **79.958 vs 68.086 GB**；不是“AL>1 必然加速”。
- [本地 policy][spec] 起始 width cap 4，全中加 2 到 8，失败收为 `commit+1`；连续两次观察到首槽拒绝后跳过 4 次 draft，另用 cold pressure EWMA 和逐槽置信门槛。math3 第一轮 target next **29206**、draft **1162**、confidence **0.9783847332**，是真实高置信首错，不是阈值挡了正确候选。zh3 第一槽 7/7，但第二槽在有连续机会的 **6** 轮只中 **1**。放开门槛并不会让这些候选突然正确。
- **仅同 anchor 的离线机会**：对已发的 27 个 proposal，以 paired serial 算原始连续命中，保留最后 bonus 容量且最多 7 个草稿，可见 **32** 个吻合，真实提交 25；差 **7** 均是 en3 的 adaptive window（如英文第 2 个轮次 width=2 却有连续 4 hit）。机会指标 `1+32/27=2.185185`（仅 en3 为 **2.75**），不是关闭 policy 后的 AL：改 width 会改变未来 anchor，冷却 10 轮也没有候选可补算。需要真 A/B，而非对缺样本外推。

### 2.2 同一算法 contract 的确认与分歧

| 信号 | 本地 / 上游的证据 | 判断 |
|---|---|---|
| **target hidden 给 fusion** | L7 [`spec.cpp:57–64`][spec-capture] 取 `c.collapsed+(c.k-1)*width`；[`target.cpp:282–301,346–354`][target-forward] 明示 `collapsed=a.mix`，`hidden=a.branch` 是经过 checkpoint `model.norm`、供 target lm_head 的行。历史 `dfly.hip:234–244` 对前者转 BF16，再做已训练的 `hnorm`。 | **实际接线不符合上游和本地 oracle**，不是推定由模板导致。两个 RMSNorm 不是可以互换的标量变换：后一个 `hnorm` 不会一般性消掉前一个 target `gamma` 的逐通道作用；相差的位宽/舍入也应分开控制。 |
| 上游接受行 / 张量是谁 | 固定 SGLang Day‑0 [PR #61121][sgpr] 参考 `fcde9ef1921cc97766d78ec0750712a6bb995dc8`：[flash target][sgtarget] 的 fused HC 传 norm（[实现][sghc]）且传给 [LogitsProcessor][sglogits] 的是 post-norm，没传显式 `hidden_states_before_norm`。[`dfly_worker_v2`][sgworker] prefill 用 LAST、verify 用 FULL，按 accepted `source_rows` gather，再由 [Flash DFly][sgdraft] 读 `state.hidden`。本地 [L0 run][oracle-run] 与 [extensions][oracle-dfly] 更直接：`out["hidden"]=model.norm(out["collapsed"])`，fusion `hnorm(out["hidden"][-1:])`。 | 选择的是 **已提交的最后输入行**，不是下一 pending anchor 的行、未接受的尾行或 pre-norm 行。这里固定的是查询时尚未合入的 Day‑0 PR head；benchmark 容器 digest 与该 SHA 的逐位对应未证实。 |
| 短文 prefix、slot、scale | [checkpoint config][hfconfig]、[AngelSpec DFlash][angel]、[AngelSpec MLA][angelmla]、[SGLang fusion/LC][sgbase] 与历史 `dfly.hip:13–16,184–209`：tap **[25,29,33,37,41]**，`fuse012`，7 个 queries = `[anchor, mask×6]`，prefix 终结在 pending anchor 之前；最多 8 个 target verify rows；slot0 不偏移，LC previous 吃前槽 **修正后 argmax**，按连续前缀接受。历史 `draft_mla.hpp:85–123` 的 `1/16` 对应 `1/sqrt(192+64)`，不是对 latent 576 维做除法；包含 sink 与因果 mask。 | 未见这些短文结构/score scale 的简单错位。四条最大 `pos+width=36`，没有触发长前缀 `>2048` 的 DSA 选择、512 SWA 越界或视觉 mRoPE；不能拿长路径问题解释现有四样本。这里只是源码结构核对，不是每层数值 parity。 |
| dtype、动态量化与策略 | L7 历史 `quant.hpp:26–41,43–100`、`dfly.hip` 和 [config][hfconfig] 能对应大体粒度：主草稿动态 E4M3FN whole-tensor（相关投影含 7 行）、private head g128、INT4 LC per-token 动态 FP8，再经 FP32 累积与 BF16 边界。SGLang Flash 生成路径未向 LC 提供 `confidence_out` 作这一套接受前截断；L7 还有主机 MoE 代价 policy。 | 不等于两边逐位等价。BF16/FP32 边界、clip/round、scale 定义与实测 target W4A16/W4A8 路径仍须同张量对拍；暂不称“另有 scaling bug”，也不先改 QDQ/精度门槛。 |

### 2.3 公开 AL 数字的实际比较对象

| [SGLang 官方表][sgcook] | 条件 | 与 L7 差异 |
|---|---|---|
| **2.85**（BF16 与 INT4 DFly 行均为 2.85） | Day‑0 4×B300/TP4，8 条技术提示，greedy / temperature 0，max 256；Blackwell INT4 路径回退 Triton **W4A16** | 不是 GSM8K 分数，不是 L7 同一批 IDs，也不是所称 H200 W4A8。 |
| **3.52**（同组 BF16 **3.57**） | 8×H200/TP8，INT4 W4A8 + EP2，GSM8K 前 200，sgl-eval 并发 32，temp 0，max 2048 | 长得多的预算、不同模型后端和题分布，直接拿来归因“模板”不成立。 |

上游 [metrics][sgmetrics] 的 request 字段 `spec_accept_length=completion_tokens/verify_ct`，与草稿正确率、候选数是不同指标；公开表没交代每条技术 prompt、聊天模板、token 边界、是否含 prefill 首枚或汇总的加权方式。L7 是 **9–20 个原始 token IDs、16 个 decode commits 的 raw completion**，没有服务端聊天模板/长 reasoning 上下文。长度、领域、模板、target 数值路径和 policy 都是混杂变量；“只是短 prompt”与“只修 capture 就能到 3.52”目前都与证据不符。

### 2.4 修复与对拍次序

1. **在 `4b0de37` 口径上做最小 A/B**：让 prefix 接收命名明确的 `AcceptedPostNorm`（现有 `c.hidden+(c.k-1)*width`），留原 `c.collapsed` 做控制；仍保留 drafter 训练的 `hnorm`，**不要**再做一次 target final norm。保留同权重、prefix、draft positions、FP32→BF16 cast、target 串行和 adaptive policy。断言 `accepted_row = k-1` 属于本次 append/rewind 的有效 epoch，行绝对位置 `T-1`、下一 pending anchor 在 `T`；prefill 分块、首槽拒绝、部分接受、全中、EOS、连续两次 rewind 做成组边界。
2. **逐张量先对、接受率后看**：用同 exact IDs/canonical weights 固定 post-norm hidden + 五层 accepted KV 的短 fixture，对 SGLang/AngelSpec/L0 先比较 hidden 与 fusion、各层 q/rope/选行/logsumexp+sink、private base logits、LC delta/校正后 top-k、置信度及 target margin。给 LC 提供同样 previous token 的 teacher-forced 夹具来定位第一处差异，再放开成 autoregressive。保留 pre-norm 负对照，记录 FP32/BF16、FP8 tensor/head/LC 的独立差；先固定 width/关闭 adaptive 作诊断，然后恢复 adaptive 并比相同 workload 的 AL、matching/verify rows、cold bytes 和净 tok/s。最后才做 raw vs template × 短/长 × 代码/数学/中英的控制，公布同 IDs 和 micro/macro 口径；若换模板，单独记录模板/hash 或 renderer 版本、BOS/角色/推理 token 差异。target greedy 必须无任何回归，AL 不设跨硬件必达 2.85。
3. **再接 main 的 L6 Cache，而非只改一根指针**：[`dfly.hpp:21–36`][l6-api] 已要求 device BF16 + `Cache`（注释还写 pre-norm），main [target 调用][spec] 仍传旧 `TargetPrefix`；本轮未构建，静态接口没接通。先明确 Cache 生命周期、accepted epoch 和 visibility，改正注释及 call type，保留异步 event。特别是历史 L7 的 null selection 意为 `[0,end)`，L6 [`compact`][l6-compact] 的 null 会产生全 `-1`；短全前缀应显式表示/填入合法 IDs，不能让移植静默丢整个历史。该风险不是历史低 AL 的解释。另按 511/512、2047/2048/2049 和撤回后跨 block 验证，不以 L6 单体合成 **7/7** 代替真实 target coupling。

## 3. tier_loader 冷装：保持 57 GiB，先证明流水和盘能力

### 3.1 当前路径与物理上限

| 历史口径 | Payload / 实读 | 时间和边界 |
|---|---:|---|
| [L1 full][l1]（含 resident 视觉/DFly，不装 SSD Engram 表） | **88,670,319,684 B** resident；`proc_read_bytes=88,764,579,840` B | **21.7059 s / 4.085 GB/s** payload；不是就绪端到端时间。 |
| [L7][l7] text-only / spec | **86,459,351,124 / 87,737,060,964 B**，后者含 DFly 不含 ViT | 四主样本同一 spec footprint，**21.23065–21.26714 s**；`load_s` 从 Catalog、Monitor 后到 Model 构造完成，未含 Target/DFly runtime 初始化。 |
| L8 hot-only pilot | L8 的旧 padded CPU/热集布局 | **20.39559 s**，不是 panel、流水或正式 guard 下的结果。 |

[Wave 3/6 只读拓扑][w6]：`/mnt/z` 是 NTFS3 / LDM device-mapper；KIOXIA 直连 Gen4×4，ZHITAI 经 X570 Gen3×4，GPU0 同经 X570（Gen4×4），GPU1 直连 Gen3×16。mapper 精确 stripe table 之前未获权限，**两盘实际字节份额未知**。记实际读量 `R`（含对齐扩张），慢盘份额 `f`，合载持续速率 `B_fast, B_slow`；理想流水：
```text
T_store  >= max(R*(1-f)/B_fast, R*f/B_slow)
T_ready  >= T_fixed + max(T_store, T_scatter, T_H2D0, T_H2D1)
```
`T_fixed` 是**未被掩盖**的目录/分配/启动/排空等，不把可重叠的组件或嵌套计时硬相加。DDR、X570，以及同一 staging 的等待会使实际更长。NVMe→RAM 多为上行，RAM→GPU0 为下行，不直接从同方向带宽相减，但争用 fabric/DDR/事务与调度仍需实测。Gen3×4 编码后 **3.93846 GB/s**，不含协议/介质/FS；若 `f=0.5`，阵列≤ **7.87692 GB/s**，仅 L1 payload **11.257 s**、按实读 **11.269 s**。L7 spec payload 的同条件理论最小是 **11.138 s**，实读只会更多。L1 的独立 pinned H2D **6.506/14.175 GB/s**；按 L1 落点 **15.950/15.113/57.608 GB**，对应单独 H2D **2.452/1.066 s**、纯 RAM memcpy **2.852 s**（20.202 GB/s）。这些可以在流水中隐藏大量时间，但互相并不独立。全 staged 时修正后的逻辑 DDR 流量约 **235.043 GB**（L1 实读 staging 一次写 + GPU payload 一次读 + RAM payload 一读一写，未算初次清零、写分配等），12 s 平均约 **19.59 GB/s 混合流量**，不能拿纯读 46.44 直接当余量。

| L1 全量实读，`f=0.5` 的预算 | 12 s | 13 s |
|---|---:|---:|
| 假设零启动/收尾，阵列至少 | 7.397 GB/s | 6.828 GB/s |
| **留 0.5 s**，阵列/每盘至少 | **7.719 / 3.859 GB/s** | **7.101 / 3.551 GB/s** |
| **留 1.0 s**，阵列/每盘至少 | **8.070 / 4.035 GB/s**，超过慢盘链路 | **7.397 / 3.699 GB/s** |

在等份、留 0.5 s 且其余都能掩盖时，慢盘 **3.3 / 3.5 / 3.7 / 3.8 GB/s** 对应 L1 下限 **13.95 / 13.18 / 12.50 / 12.18 s**。L7 spec 即使按 payload、不算对齐，0.5 s 余量也需 **7.629 / 7.019 GB/s**（12/13 s）。因此把 **13 s 当有测量门槛的目标**，12 s 作为优化上限；若每盘速率/份额不同，以公式重算。不能拿两盘标称相加、L8 pilot 或缓存命中声称达标。

### 3.2 精确改动次序（蓝图，未修改 engine）

**A — 先加显式 RAM guard 和计时，不改变落点。** [`tier_loader.hpp:102–113`][loader-h] 默认 8 readers、2 GiB reserve、`host_limit=SIZE_MAX`；[`target/main.cpp:279–305`][main-load] L7/当前入口将 readers 设 12，未设 cap。不能把 loader 的 live `MemAvailable` check 当 57 GiB cap；[L3 `RuntimeBudget::loader`][cacheguard] 才显式设置 57 GiB，历史 reserve 为 1536 MiB。生产 target 路径强制 `budget.host_limit=57*GiB`（**61,203,283,968 B**），保持该 target 2 GiB reserve；L3 的 reserve 不改。统一调用 preflight，先构建 dry plan，再按实际 arena/pool bytes 复核，不以 estimate 的 payload 判是否可承诺：

```text
host_charge = page_rounded_host_arenas_with_layout_padding
            + actual_pinned_ring_and_alignment_slack
            + job/span/queue/event/worker/runtime_host_highwater
            + estimated_or_measured_page_tables_and_nonoverlapping_lookahead
host_charge + configured_host_reserve <= 57 GiB
live MemAvailable >= remaining_incremental_host_commitment + live_reserve
```

用 checked add/mul；`Pinned` 的 HIP 分配、对齐的额外空间和池的全部 slots 在创建前计入。同一最终 arena 的提前触页和就位 RAM 字节**不重复计**；已经 fault-in 的 resident、进程已分配内存与 `MemAvailable` 再检查也不能重复减。若发布服务还会在 load 后分配独立的常驻 CPU 工作区，分阶段预约、按同时存活峰值核，而不是让 `Target` 初始化后越限。有 cgroup 时另看 `memory.current/peak/events` 等有效预算，不拿全系统可用内存替代。GPU 继续守 live HIP/物理 VRAM 的 min + reserve/overhead。守卫失败停止投件、排空后析构，**不**换到无限制 RAM、全文件页缓存或 swap，不改变专家归属凑时间。举例：历史 L7 spec RAM payload **53.233 GiB**，2 GiB reserve + 16×(4 MiB+4 KiB) 后账面约 **1,744.84 MiB**，未扣上述其它项；L3 128 Ki 的历史实载是 **291.08 MiB**（8 slots），同样 payload/reserve 换 16 slots 只剩 **259.05 MiB**。不照抄高深度队列到长上下文。

**B — 把现有 `stream()` 从“每 reader 同步复制”改成有 credits 的三路消费者。** [`tier_loader.cpp:253–315`][loader-plan] 已把每 tensor 分成 4 MiB 连续 chunks，再按 shard/file offset 排序；rank permutation 只改 scatter 目的，不是每 expert/scale 做一次 `pread`。实际瓶颈候选在 [`stream():147–188`][loader-stream]：同一个 reader/stage 同步 `pread → memcpy 或 hipMemcpy`，跨 tier job 还会切 HIP device；慢 GPU/缺页 hold 住 stage 和 reader。这一步保持原来的 Shard API、job 顺序和 checkpoint bytes，便于只测重叠收益：

1. 在 `Job` 旁构造不可变 `CopySpan{tier,dst,src_in_slot,len}` runs；校验 `src/dst` 范围、无重叠目的写、总 `len` 与 job payload 一致，合并相邻 **src/dst 同步连续**且同 tier 的 span。跨 tier 同一个 IO job 发给各自队列，不为了拆 tier 重读一个 chunk。保留 expert 逻辑 ID、W4 与 scales 同 owner、Engram 不 resident、`view()/weight()` 语义。
2. 用固定 page-aligned portable pinned ring（替代每 reader 的私有缓冲），例如先 **16 slots / 64.06 MiB**，对照 12 与 24 slots；`Free→Reading→Ready→Retiring→Free`，slot 带 generation 和消费者 refcount。以 **8 个 `pread` 并发、1–2 个 RAM scatter workers、两卡各 1 个 owner** 起步，并试 4/6/8/12 读并发；这是调参起点，不等同给 9 核绑 16 个忙线程。读 worker 是阻塞式的，RAM/owner 不轮询烧核，绑在 §1 的有效集合里；若高并发造成干扰降 QD。8 不是实际每盘硬件 QD，128 KiB block limit 会拆分 syscall。
3. 每个 GPU owner 只 `hipSetDevice(d)` 一次；一条 `hipStreamNonBlocking` 用 `hipMemcpyAsync(H2D)` 读 pinned slot，最后一个该 tier 的 span 后 record event（按 slot/设备池化）；只有 event 完成才归还该 GPU 引用，RAM `memcpy` 完成归还 RAM 引用，所有引用清零后才可复用 slot。不同设备同时 DMA 同一私有 immutable pinned 源，仅保到两方完成，无需跨设备等待；不能只按 API enqueue 完成就复用。先确认两卡异步能力与合载收益 [HIP async 文档][hipasync]，不改变 SDMA 设置；小 ranked spans 先量提交和队列开销，不为合并而引入未计费的第二份大 staging。
4. 入队前一次预约 slot 与所有目标 tier credits，锁内成功或整体不取，**不占满 ring 后等待另一个队列的 credit**。用每 tier 的有界队列、保留能继续送另一卡/RAM 的 slots，必要时在同 shard 小范围 lookahead 内吃不依赖拥塞 tier 的 job（记录 read 合并/乱序代价）。不做磁盘级随机拾取。错误先停新读并唤醒队列，再等待已投的 `pread` 与 GPU work 终止/同步；就算某个 `hipMemcpyAsync` 后 record 失败也由 owner drain 已提交 stream，再释放 pinned/arena；若设备故障无法证明 DMA 已停止，该进程失败退出，不在同进程回收槽重试。不能发布半装载的 Model，首错保留。用 flag 保留原同步路径作同 footprint A/B 和回退；I/O/数据校验失败不偷偷切换路径继续消费损坏数据。

**C — 在流水的记录能证明瓶颈后，再调 DIO 与触页。** [`Shard::read`][shard] 是 `O_DIRECT`、当前按 4 KiB 向外对齐、有 EINTR/short read 校验和文件边界。给它拆出 `DirectRange{file_off, read_bytes, payload_skip}` 以及带实际 alignment 的 `read_aligned()`，保留验证；第一版只合并相邻同 shard payload 到可配置 2/4/8 MiB（同一合并请求覆盖的 ranges 成对映射），绝不跨排除的 Engram 大区或读越 EOF，extents 与 overlap bytes 单独计。用 §3.3 证据决定是否再换有界 `io_uring` + fixed files/buffers；保留相同 jobs、credits、错误/取消协议，异步提交可省 CPU 开销，不能放大盘峰值。

- **RAM direct only 可选、按布局 dry-run。** 读取 [`statx(STATX_DIOALIGN)`][statx]（注意 `stx_mask`、内存/offset/读 alignment 可能不同），未知先小样实测、否则走原 staged。仅当可找到满足 `(file_off+skip)%A_off==0`、`(dst_addr+skip)%A_mem==0` 的共同 `skip`，且中段长度符合读 alignment 时才 `pread` 到最终 RAM；两者都是 4 KiB 时即等 residue。用 `Arena` 设计时的 padding 保留原有 256 B tensor alignment / pack-scale 语义，头尾 staged，不能向邻接 tensor 写对齐扩张部分。不向 GPU 指针直接 DIO；在 [O_DIRECT 的私有缓冲][odirect] 有 in-flight 时禁止 fork。Wave 6 是**旧** L1/L3 的实际头 dry-run：原布局 4096/512 对齐均 0 B 可 direct，改 residue 才有 **38.405 / 39.502 GB** 候选；当前 rank scatter 布局、实际 NTFS3 支持与收益尚无结论。
- `Arena::allocate` 的 `mmap+MADV_HUGEPAGE` 不是已触页。若 RAM worker 日志显示主要耗在 minor faults/compaction，比较 current first-touch vs 1–2 workers 小 lookahead（32–128 MiB，从已计费 arena 内挑页，属于可调上限）`MADV_POPULATE_WRITE`；记录 fault、THP、compaction、合载吞吐和失败。不要抢 I/O 开始前清零整个 53+ GiB；不要改全局 THP 策略。相关接口和历史风险见 [Wave 6][w6]。

### 3.3 验收与停手标准

1. **复机先健康，盘能力先于异步代码宣称。** 经授权再核 mapper striped table 或用两块物理 NVMe 的读扇区增量量出 `f`；同 payload、同 O_DIRECT、同 shard/offset 分布、无其它盘用户，先做 bounded read-only 纯读与 stage 并发 sweep，不绕过 NTFS3 去拼裸盘。记录 logical requested/aligned/read bytes、每盘实际 sectors/秒、读 P50/P95、block QD、CPU、分 tier copy 完成 bytes、各队列/stage idle/credit-wait、两卡 H2D event 时间、MemAvailable/RSS/PSS/锁页/页表及 VRAM。分开 `catalog/init`、`load_s`、整进程 `ready_s` 和首请求；若纯读预算达不到表中门槛，**先报告新的物理下限，不把 22→13 当工程必达**。
2. **然后 A/B**：同 commit、同布局（full 和 text/spec 单列）、同 CPU mask 与 GPU reserves 对照原同步 → bounded async（只改复制队列）→ 按证据单独加 alignment/预触页/io_uring。没有 O_DIRECT 证据、冷/热混跑、payload 或 GPU 落点不同的样本不合并。每组至少 5 次交替，报所有 `load_s/ready_s`、p50 与最慢次；小样本不承诺 P95。时间能达标也要证明是三路消费与 IO 有重叠而非缺读，并明确 12–13 s 指的哪只时钟。
3. **合约是硬门槛**：同一字节 coverage、同 GPU/host ownership/专家 packed+scales、原 L1 checks（抽查 shard windows、端点、两卡 roundtrip）、L0 fixtures 和 target greedy；故障注入 short read/EINTR、队列堵塞、单卡复制失败、RAM/VRAM 压力与取消，确认 drain 无 use-after-free、Model 不发布、回退能工作。报告实际 host charge/内存峰值≤57 GiB、reserve 未耗尽、无 OOM/swap 增量；拿不到 gate 就不能进入服务测试。所有这些上机实验均**非本轮结果**。

---

## 证据入口

本地历史：[章程][charter] · [Scoreboard][score] · [Graveyard][grave] · [Wave 2（CPU 拓扑）][w2] · [Wave 6（装载与服务）][w6] · [L1][l1] · [L2][l2] · [L3][l3] · [L7][l7] · L8 `git show a110ad5:control/ledger/L8-hotset-and-panel-gemm.json`。本轮只有文档、固定上游源码对照与数值/逐轮离线复核；复机 RAS、9/10 核带宽、post-norm 实际收益、每盘实读与流水 E2E 都尚未测。

外部 Sources（直接证据与接口参考）：

- AMD / Linux：[3900X 产品规格][amd3900]、[CPU topology][topo]、[sched_setaffinity(2)][aff]、[GCC OMP_PLACES][omp]、[systemd AllowedCPUs][cpuset]、[journalctl][journal]、[journald.conf][journald]、[pstore/ramoops][pstore]、[Linux RAS][ras]、[EDAC][edac]、[AMD SMCA 解码][smca]、[ras-mc-ctl(8)][rasctl]。
- Tencent / SGLang：[INT4 固定 config][hfconfig]、[AngelSpec DFlash][angel]、[AngelSpec MLA][angelmla]、[官方 SGLang 表][sgcook]、[Day‑0 PR][sgpr]、[Flash target][sgtarget]、[HC 实现][sghc]、[LogitsProcessor][sglogits]、[worker][sgworker]、[Flash DFly][sgdraft]、[fusion/LC][sgbase]、[接受指标][sgmetrics]。
- 装载接口：[HIP async][hipasync]、[Linux O_DIRECT][odirect]、[statx DIOALIGN][statx]。

[charter]: ../../CHARTER.md
[score]: ../../SCOREBOARD.md
[grave]: ../../GRAVEYARD.md
[w2]: R1-wave2-systems.md
[w6]: R1-wave6-serving-and-load.md
[l1]: ../../control/ledger/L1-memory-tier-loader.json
[l2]: ../../control/ledger/L2-core-kernels.json
[l3]: ../../control/ledger/L3-kv-engram-dfly.json
[l7]: ../../control/ledger/L7-spec-e2e-and-sync-kill.json
[main-cpu]: ../../engine/target/main.cpp#L20-L38
[main-load]: ../../engine/target/main.cpp#L279-L305
[moe]: ../../engine/kernels/moe_avx2.cpp#L96-L141
[spec]: ../../engine/target/spec.cpp#L15-L124
[spec-capture]: ../../engine/target/spec.cpp#L57-L64
[target-forward]: ../../engine/target/target.cpp#L282-L354
[oracle-run]: ../../oracle/run.py#L53-L63
[oracle-dfly]: ../../oracle/extensions.py#L9-L41
[l6-api]: ../../engine/runtime/dfly.hpp#L21-L36
[l6-compact]: ../../engine/runtime/draft_mla.hpp#L45-L68
[loader-h]: ../../engine/core/tier_loader.hpp#L102-L113
[loader-plan]: ../../engine/core/tier_loader.cpp#L253-L315
[loader-stream]: ../../engine/core/tier_loader.cpp#L147-L188
[cacheguard]: ../../engine/runtime/cache.cpp#L29-L42
[shard]: ../../engine/core/safetensors.cpp#L222-L247

[amd3900]: https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-3000-series/amd-ryzen-9-3900x.html
[topo]: https://docs.kernel.org/admin-guide/cputopology.html
[aff]: https://man7.org/linux/man-pages/man2/sched_setaffinity.2.html
[omp]: https://gcc.gnu.org/onlinedocs/libgomp/OMP_005fPLACES.html
[cpuset]: https://man7.org/linux/man-pages/man5/systemd.resource-control.5.html
[journal]: https://www.freedesktop.org/software/systemd/man/latest/journalctl.html
[journald]: https://www.freedesktop.org/software/systemd/man/latest/journald.conf.html
[pstore]: https://docs.kernel.org/admin-guide/ramoops.html
[ras]: https://docs.kernel.org/admin-guide/RAS/main.html
[edac]: https://docs.kernel.org/driver-api/edac.html
[smca]: https://raw.githubusercontent.com/torvalds/linux/master/arch/x86/kernel/cpu/mce/amd.c
[rasctl]: https://manpages.debian.org/trixie/rasdaemon/ras-mc-ctl.8.en.html
[hfconfig]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/config.json
[angel]: https://raw.githubusercontent.com/Tencent/AngelSpec/a82c5bd89cdff9f984692b93e90fb1ebf5777af5/angelspec/models/draft/dflash.py
[angelmla]: https://raw.githubusercontent.com/Tencent/AngelSpec/a82c5bd89cdff9f984692b93e90fb1ebf5777af5/angelspec/models/draft/hy4_mla.py#L232-L260
[sgcook]: https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash.md
[sgpr]: https://api.github.com/repos/sgl-project/sglang/pulls/61121
[sgtarget]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_flash.py#L1906-L2040
[sghc]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4.py#L453-L498
[sglogits]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/layers/logits_processor.py#L1290-L1341
[sgworker]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/speculative/dfly_worker_v2.py
[sgdraft]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_flash_dfly.py#L329-L450
[sgbase]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_dfly.py
[sgmetrics]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/speculative/spec_decoding_metrics.py#L28-L64
[hipasync]: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html
[odirect]: https://man7.org/linux/man-pages/man2/open.2.html
[statx]: https://man7.org/linux/man-pages/man2/statx.2.html
