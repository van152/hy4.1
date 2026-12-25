# R2 Wave 15 — 57 GiB 内存包络与复机首小时顺序

**口径。** `main@f259959`，L20 合入 `9c2eb6b`、代码 `08cd210`、台账 `04c04c7`。交付核对到 `7f7eae8`，相关引擎、L5 工件、台账及恢复入口未变。对象为 Hy4.1-flash-INT4，RX 9070 XT G0 + Radeon VII G1、Ryzen 3900X / 60 GiB RAM、NVMe SSD。本轮零 GPU、零 SSH、未运行恢复脚本、只读公开 safetensors 头（不是权重 payload）。字节全部整数；MiB/GiB 以 2 的幂计。以下 `PASS` 若未特别标注只指**规划算式通过**，不指实际装载、峰值或质量。

1. **8.33 MiB 是 L20 合成干跑的硬帽差。** 四个台账 host 数逐字节复现；换成历史逐卡余量和真实张量头，当下 A0 4K HTTP 常驻 DFly 的 W4 行都过不了 57 GiB（包括 Q8_0）。B25 4K W4 **CLI** 可过；同配置 **HTTP** 另加 2 GiB 后不过。32K/128K B25 W4 两种 KV 均拒绝。
2. **冷混位可解除 host 容量瓶颈，不会增加 VRAM。** B25 4K BF16 裸 cold 约 **53.93 → 35.16 GiB**。固定 **2,379,008 B/panel**、控制装载峰值且没有 W4 影子副本时，覆盖的 64 个装箱行全过 57 GiB；最坏全栈规划 **44,285,140,064 B**，还余约 **15.76 GiB**。这是条件装箱，当前主线 stock target 不会装这个混位 arena。
3. **C=2 仍不是可运行功能。** 两路独立 4K 的共享 Model 设计，原 W4/FP32 在历史余量下过不了帽；BF16/Q8_0 的无草稿方案可在纸面过帽，但只有几百 MiB 余量。不要用两个 server 各载一次模型。
4. **首小时先 9 核 A0 原 W4/FP32 CLI 保真，再过 DFly 容量门和同槽 coding 对照，再做短 B25。** 64 B 尚未合入联合主线，且旧恢复入口先 push 再做 hardware smoke；都不能直接跑成“发布前验证”。最末可做已预打包 HYCB 的 CPU 拒绝性筛查，真 128K 放行在其后。

## 1. 主线事实与场景

- [L20](../../control/ledger/L20-grand-unification-v2.json) 已让 **A0 与 B25 都执行 `57*GiB=61,203,283,968 B` 硬帽**，两路都走有信用上限的异步 loader，`HY4_LOAD_SYNC=1` 仅作显式对照。旧总览的 “A0 默认无限制 / 未回接 pipeline” 在这个切点已过期。L20 125 kernels/arch 的 IR、68 Python、C++ mock、7 个 loader fault drain，不等于 native ROCm link、健康 CPU 核、两卡原模型或 SSD 实测。
- [当前 target 入口](../../engine/target/main.cpp) 始终 `omit_vision=true`；HTTP 图像走宿主侧塔及 FP32 feature pipe。服务 `serve` 总装草稿；`decode`、`parity`、`speed` 等非 speculative CLI 才实际 omit。不开 draft 的逐轮选宽，不会返还已驻留 DFly 权重。A0 “D=0 HTTP” 是保持 HTTP 安全费的 **no-draft worker 设计行**，不是当前开关。CPU ViT 关闭或启用并不改变 L20 的固定服务 envelope；实际 RSS 取决于图像尺寸、Torch/allocator/pipe，不能把该 envelope 当峰值。矩阵的 “V=1” 显式指 **假想 GPU 塔与 target 共驻**，书面预留原塔权重加 [L19](../../control/ledger/L19-vit-wmma-and-engram-prefetch.json) 2K encoder scratch，不是将现有 CPU HTTP 塔改成 GPU 的命令。
- L18 的 64 B 设备 greedy 和低 `m` HYCB 优化在独立分支；[L23](../../control/briefs/L23-l18-merge-and-packaging.md) 在此切点是合并工单。主线当前 exact 路仍有 full logits 回读；[L17 cascade](../../control/ledger/L17-vram-cascade-and-b25.json) 的 4 B screen mask 是近似筛选，不是 64 B exact 回包。无公开证据表明 stock target 可将真实 cold expert 从 checkpoint 装入 HYCB arena 后直接 dispatch。**冷混位列是集成后的条件装箱。**
- 主线 [service.py](../../engine/server/service.py) 仍严格单活动序列，第二请求 429；[L22](../../control/briefs/L22-prefix-tree-and-c2.md) 的 C=2/radix prefix 不能在该主线配置上实跑。容量表不借前缀命中，也不把两个各自加载全模型的进程叫“共享 C=2”。
- GPU 准入以 [L1](../../control/ledger/L1-memory-tier-loader.json) 历史 total/used **17,095,983,104 / 60,018,688 B** 与 **17,163,091,968 / 892,379,136 B** 作参考，得到 `F=(17,035,964,416,16,270,712,832) B`。矩阵假设 HIP 不比这组 sysfs 余量更紧；真机 `F_d=min(HIP_free,sysfs_total-sysfs_used)`。无两卡池化、无 P2P 预算优惠。L20 anchor 另用 **空置 2×16 GiB**，不能把 8.33 MiB 直接带到这组历史余量。
- 依据 [L0](../../control/ledger/L0-oracle-and-spec.json) 与实际 layout，42 层是 **12 DSA / 30 SWA**，第 0 层 dense、41×512=20,992 个 MoE panels；B25 为 0…24 / 25…41，DSA、SWA 分别为 7/18 和 5/12，唯一 E/head/DFly 在尾 VII。四张 Engram 表 **126,721,231,872 B** 留 SSD；L19 预取缓冲和 native AIO 改变短时工作区及读法，不让表进 RAM。

## 2. Solver 按字节怎么算

### VRAM：物理余量 → 逐卡槽 → 实际 arena 请求与安全费

[Layout](../../engine/target/layout.hpp) 与 [expert_plan](../../engine/core/expert_plan.hpp) 的合同：

- 每个热 panel 保持原 INT4-g128 payload+BF16 scales，`B=3,649,536 B`。热固定权重 A0 G0 **11,126,001,252 B**（含 DFly，非 ViT），VII 0；B25 **5,124,006,312 / 6,001,994,940 B**。omit DFly 从所属设备扣 **1,277,709,840 B**。GPU-ViT 另加 **933,258,720 B** 权重及 **344,145,920 B** 的 2048² scratch 合同，不从另一卡收支。L19 CPU/IR 不能验证 GPU 2K 峰值。
- DSA/SWA stride 为 FP32 **2,304/2,304 B**、BF16 **1,152/1,152 B**、Q8_0 **672/1,152 B**。设 context 上限 `n`、`g=ceil(n/4)`，DSA 常驻 n，SWA 常驻 `s=n` 若 `n≤4096`，否则 **520**，每 DSA 层还加 `512*(g+r)`（`r=n` 或 **12**）。每活跃设备独立加 angles `256*(2*n+g)`。B25 不是把 A0 KV 总字节按 25/17 比例拆。128K Q8 比 BF16 只减少 DSA **754,974,720 B（720 MiB）**；不压 SWA、IndexPool 和 angles。
- A0 G0 reserve 为 `448 MiB + cache + bulk`，默认 `chunk=0`（4K）或 **128**（32K/128K）。bulk 为 `112 MiB + chunk*768 KiB + stage`；`chunk>8` 时 `stage=(512+chunk)*SWA_stride`，128 的 **640** 是 staging，不是 640 个常驻 SWA KV 行。VII reserve 为 `max(768 MiB, 384 MiB + chunk*224 KiB)`。两卡再扣 L20 `gpu_overhead=512 MiB`。A0 `.order` 先从 G0 真实 room 扣回 Q8 credit 算 BF16 基础槽，默认再 reinvest 整 panel；固定 `.map` 和旧按 41 层等列的 policy 不共享这条增量规则。
- B25 先算 S+ compact `slot_cap[d]`（含各卡固定 footprint、历史 baseline、384/256 MiB workspace、768 MiB reserve、尾 DFly 的 40 MiB、512 MiB overhead），再在真实 live room 上扣 `extra + max(compact+workspace, cache+64 MiB)` 并取本卡较紧额度。默认 reinvest 时 Q8 分别入两卡 compact/真实 cache，**不**再加 A0 credit。层 owner 先过滤再扣 quota。
- `plan_placement` 用未垫 GPU payload 选槽；[实际 Model](../../engine/core/tier_loader.cpp) 按 **(设备, shard)** 开 arena，每个 slice 起点 256 B 对齐，host 另末尾 4 KiB 对齐。表的 GPU charge 是**垫后 arena 请求字节 + Layout reserve + 512 MiB 规划费**（单列另列 KV 及零件）；历史其他进程占用已经从 `F_d` 扣除。512 MiB 内有运行/驱动规划空间，不可声称它等于一个实分配。外行判断先验 `charge≤F_d`，Model 还会复查 post-load reserve，READY 再查每卡 **≥768 MiB** 和系统 MemAvailable **≥2 GiB**。不得看到某卡剩 0.2 GiB 就挪去补另一卡。

**真实形状来源。** 从[固定 revision 的公开索引](https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/model.safetensors.index.json) 枚举 132 shards；每个文件仅收两段严格 HTTP 206：8 B 长度和紧接的 JSON 头，合计 **261,968 B**，没有读 tensor data。逐文件核对 `Content-Range`、连续 data_offsets、名字→shard、总长度与 dtype/shape 字段；索引 SHA-256 `4521c936396e13e5a8a681cb42ee20471b7a83f7c8cca2398816829a1f4533a1`，checkpoint payload **215,391,551,556 B**。以下是充分统计量（Engram 四表不进入 resident jobs）。

| 分类 | 张量数 | payload (B) | 4 MiB jobs |
|---|---:|---:|---:|
| text front（0…24） | 894 | 5,124,006,312 | 1,919 |
| text tail（不含草稿） | 579 | 4,724,285,100 | 1,570 |
| DFly | 131 | 1,277,709,840 | 397 |
| ViT | 441 | 933,258,720 | 574 |
| routed experts | 164 | 76,611,059,712 | 18,286 |
| SSD Engram | 4 | 126,721,231,872 | 不计 |
| 总计 | 2,213 | 215,391,551,556 | — |

每 shard/device 的 expert slice 长度均为 256 B 整倍数。热 tensor 贡献 `(-bytes) mod 256`，除非它是 arena 最后一个，末尾不再对齐。按 Catalog 字典顺序核对，最后一个非对齐热 tensor 后没有需参与该卡的 expert slice。故 padded G0/G1 相对 payload 的精确请求差是 A0 **45,252 / 0 B**、B25 **27,240 / 18,012 B**；DFly 给其 owner **+4,336 B**、GPU ViT 给 G0 **+2,592 B**。八种拓扑/草稿/ViT 组合逐分片直接累积 slice 对齐独立对拍一致；不猜 HIP allocator 内部 rounding。

### Host cap：加载峰值规划费，不是 RSS

[preflight](../../engine/core/tier_loader.cpp) 的计费在 Catalog / shape / slab 阶段重查。令 `C=20992-S0-S1`，`a=round_4KiB(C*b)`（四个真实 W4 expert stride 都是 4 KiB 整倍数；固定 HYCB panel 是 256 B 整倍数），`b=B` 或 `X=2,379,008 B`。HYCB 每 panel 比 W4 少 **1,270,528 B**，不是用四舍五入的 1.534 除出有理小数。其 GPU 原件不变。

```text
pin8 = round_4KiB(8*(4 MiB+4 KiB) + 4 KiB-1) = 33,591,296 B
PT(a+pin): 反复 4 层，y ← 4096*(1+floor(y/(512*4096)))，累加 y
entry   = 4096*tensors + 32*slices
vectors = 48*read_jobs + 32*(read_jobs+slices)
H = a + pin8 + PT(a+pin8) + workers*stack + entry + vectors
    + 16 MiB + runtime + host_reserve + HYCB_directory
```

- **Read job (J)** 为所有驻留 tensor 的 `ceil(bytes/4 MiB)` 和；**slice (S)** 含热 tensor 各一，加每层四个 expert tensor 各自的连续同 owner run 数。`global.order` / `code.order` 即使槽一样也可能改变 S 和 GPU 末 padding。(J+S) 是向量容量上界，不是实际 DMA span。4 KiB/tensor、四层 base page tables（不赌 THP）和 16 MiB queue/event/driver 是实现的计费上界，非实测 allocator RSS。
- 默认 async 是 **readers + 2 个 GPU uploader + 2 个 RAM scatter**；9/10 reader 因此 **13/14 线程**，用 `max(8 MiB,RLIMIT_STACK)`。本表 8 MiB/线程，9 readers。改成 10 多 **8,388,608 B**，同步 A/B 只省 4 线程的栈计费、不自动取消 ring。pipeline 完成后 staging、工作队列与线程回收，不能永久当 resident，亦不能为装载省账。
- 两种拓扑目标固定 **192 MiB** runtime；HTTP 再记 **2 GiB**（含 CPU ViT/pipe）。A0 为同一个 **4 GiB** 包络：CLI 为 reserve 4 GiB，HTTP 为 reserve 2 GiB + HTTP 2 GiB；长窗 bulk 再加 **128 MiB + chunk*320 KiB** 主机预算。B25 reserve **2.5 GiB**，HTTP 的 2 GiB 是额外的，不是从该 2.5 拆出。
- HYCB 是 **L12 固定混位样例** `2,379,008 B`（含 panel 内部结构），用同一 W4 shape/ring/worker charge 作上限，另为压缩目录预留 **两个 64-bit 字段 × cold expert，向上到页**。真实加载器须证明其 job/slice 容量、解包、检验与元数据不超过这些费，或额外显式扣除。不能先驻留完整 W4 cold 模型再在 RAM 留一个 HYCB 镜像，也不能从 W2/W3 补回原 W4 hot panel；从 SSD 读原件或预打包 cold，确保 resident 单份。
- `H ≤ 57 GiB` 允许等号；plan 同时必须满足启动时 `min(MemAvailable, 所有可见祖先的 memory.max-memory.current)`，`entries_built` 重查不将已建 entry 重复扣可用余量。runtime 仍应监控祖先 cgroup/current 和总 RSS；READY 的 RAM 2 GiB 检查自身只读 MemAvailable，不等同于祖先余量持续通过。低于这组历史免费显存时原 L20 会减 hot slot、增加 W4/混位 host cold，要按实际 `F` 重新求解。

### 复现 L20 冻结干跑（非现场实测）

固定合成张量边界，空置 2×16 GiB，旧连续 prefix/stripe，W4，8 credits，8 MiB 栈；A0 10 readers，B25 9。由 [夹具](../../engine/core/tier_loader.test.cc) 的 1,604 热 tensor（不含 ViT）、**21,494** 总 read jobs 独立复算，四个已记录的 `host_charge` 逐字节相同；长 B25 当时只测拒绝，下面的负 slack 是求解器展开。

| 拓扑 | n | KV | G0 / VII 热槽 | 主机 H (B) | 57 GiB slack (B) | slack (MiB) | 判定 |
|---|---:|---|---:|---:|---:|---:|---|
| A0 | 4096 | fp32 | 1230 / 4305 | 61194545376 | 8738592 | 8.334 | PASS |
| B25 | 512 | fp32 | 2777 / 2355 | 61049176032 | 154107936 | 146.969 | PASS |
| B25 | 4096 | bf16 | 2773 / 2351 | 61078429664 | 124854304 | 119.070 | PASS |
| B25 | 4096 | q8_0 | 2777 / 2354 | 61052829664 | 150454304 | 143.484 | PASS |
| B25 | 32768 | bf16 | 2706 / 2304 | 61495291872 | -292007904 | -278.480 | RAM cap |
| B25 | 32768 | q8_0 | 2736 / 2325 | 61308800992 | -105517024 | -100.629 | RAM cap |
| B25 | 131072 | bf16 | 2477 / 2140 | 62932365280 | -1729081312 | -1648.980 | RAM cap |
| B25 | 131072 | q8_0 | 2597 / 2226 | 62179086304 | -975802336 | -930.598 | RAM cap |

A0 4K anchor 的 **8,738,592 B = 8.3337708 MiB** 是上述条件的硬帽差，不是空闲主存。它的逐项账：cold arena **56,410,877,952**、pin **33,591,296**、PT **110,469,120**、14 栈 **117,440,512**、entry **7,308,800**、vectors **1,786,592**、16 MiB **16,777,216**、runtime+HTTP **2,348,810,240**、reserve **2,147,483,648 B**。把 A0 再多加一份 HTTP 2 GiB 是错的，B25 CLI 反而要记服务入口的额外 2 GiB。

## 3. 历史较紧 VRAM 场景的全栈矩阵

统一使用真实张量头、[global.order](../../tracks/hotset/profiles/global.order)、9 readers/8 credits/8 MiB 栈、默认 reinvest 和上述 `F_d`。两列 GPU 是 **padded arena + Layout reserve + 512 MiB** 的预算请求，**两种 cold 格式相同**；不含历史其它占用（已经从 `F_d` 扣掉）。两列 host 是完整硬帽 charge，不是仅 cold 权重。负号意味着连规划硬帽都不通过。ViT=1 为显式假想 co-resident GPU 塔（+权重与 2K scratch），不是 main 的 CPU 图像入口；ViT=0 的 **HTTP** 2 GiB 扣费仍保留。4K=4,096，32K=32,768，128K=131,072。

### A0：HTTP 包络（D=DFly 权重驻留，V=GPU ViT；24 个组合）

| 容量 | KV | D | V | G0/VII 热槽 | G0 charge (B) | VII charge (B) | W4 host (B) | HYCB host (B) | W4 slack (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | bf16 | 0 | 0 | 1,630/4,090 | 17,035,710,744 | 16,268,779,520 | 60,511,406,320 | 41,070,180,592 | 659.83 |
| 4K | bf16 | 0 | 1 | 1,280/4,090 | 17,035,780,376 | 16,268,779,520 | 61,793,009,040 | 41,906,232,720 | -562.41 |
| 4K | bf16 | 1 | 0 | 1,279/4,090 | 17,032,437,784 | 16,268,779,520 | 61,795,362,496 | 41,907,312,320 | -564.65 |
| 4K | bf16 | 1 | 1 | 929/4,090 | 17,032,507,416 | 16,268,779,520 | 63,076,950,368 | 42,743,353,696 | -1786.87 |
| 4K | q8_0 | 0 | 0 | 1,636/4,090 | 17,034,015,000 | 16,268,779,520 | 60,489,469,936 | 41,055,879,152 | 680.75 |
| 4K | q8_0 | 0 | 1 | 1,286/4,090 | 17,034,084,632 | 16,268,779,520 | 61,771,073,168 | 41,891,927,696 | -541.49 |
| 4K | q8_0 | 1 | 0 | 1,285/4,090 | 17,030,742,040 | 16,268,779,520 | 61,773,426,624 | 41,893,011,392 | -543.73 |
| 4K | q8_0 | 1 | 1 | 935/4,090 | 17,030,811,672 | 16,268,779,520 | 63,055,014,240 | 42,729,052,512 | -1765.95 |
| 32K | bf16 | 0 | 0 | 1,485/4,090 | 17,033,607,448 | 16,268,779,520 | 61,217,741,808 | 41,591,933,936 | -13.79 |
| 32K | bf16 | 0 | 1 | 1,135/4,090 | 17,033,677,080 | 16,268,779,520 | 62,499,335,824 | 42,427,973,264 | -1236.01 |
| 32K | bf16 | 1 | 0 | 1,135/4,090 | 17,033,984,024 | 16,268,779,520 | 62,498,032,064 | 42,426,669,504 | -1234.77 |
| 32K | bf16 | 1 | 1 | 785/4,090 | 17,034,053,656 | 16,268,779,520 | 63,779,622,752 | 43,262,713,696 | -2456.99 |
| 32K | q8_0 | 0 | 0 | 1,536/4,090 | 17,030,990,104 | 16,268,779,520 | 61,031,268,848 | 41,470,382,576 | 164.05 |
| 32K | q8_0 | 0 | 1 | 1,186/4,090 | 17,031,059,736 | 16,268,779,520 | 62,312,862,864 | 42,306,426,000 | -1058.18 |
| 32K | q8_0 | 1 | 0 | 1,186/4,090 | 17,031,366,680 | 16,268,779,520 | 62,311,559,104 | 42,305,122,240 | -1056.93 |
| 32K | q8_0 | 1 | 1 | 836/4,090 | 17,031,436,312 | 16,268,779,520 | 63,593,151,328 | 43,141,163,872 | -2279.16 |
| 128K | bf16 | 0 | 0 | 1,056/4,090 | 17,034,529,048 | 16,268,779,520 | 62,786,300,656 | 42,614,373,104 | -1509.68 |
| 128K | bf16 | 0 | 1 | 706/4,090 | 17,034,598,680 | 16,268,779,520 | 64,067,895,696 | 43,450,417,552 | -2731.91 |
| 128K | bf16 | 1 | 0 | 706/4,090 | 17,034,905,624 | 16,268,779,520 | 64,066,591,936 | 43,449,113,792 | -2730.66 |
| 128K | bf16 | 1 | 1 | 356/4,090 | 17,034,975,256 | 16,268,779,520 | 65,348,168,800 | 44,285,140,064 | -3952.87 |
| 128K | q8_0 | 0 | 0 | 1,262/4,090 | 17,031,358,744 | 16,268,779,520 | 62,033,102,320 | 42,123,412,976 | -791.38 |
| 128K | q8_0 | 0 | 1 | 912/4,090 | 17,031,428,376 | 16,268,779,520 | 63,314,699,664 | 42,959,459,728 | -2013.60 |
| 128K | q8_0 | 1 | 0 | 912/4,090 | 17,031,735,320 | 16,268,779,520 | 63,313,395,904 | 42,958,155,968 | -2012.36 |
| 128K | q8_0 | 1 | 1 | 562/4,090 | 17,031,804,952 | 16,268,779,520 | 64,594,975,840 | 43,794,189,408 | -3234.57 |

同口径补 4K **FP32**（V=0），把保真控制与 BF16/Q8 分开：

| D | G0/VII 热槽 | G0 charge (B) | VII charge (B) | W4 host (B) | HYCB host (B) | W4 slack (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,575/4,090 | 17,033,167,128 | 16,268,779,520 | 60,712,509,680 | 41,201,262,832 | 468.04 |
| 1 | 1,225/4,090 | 17,033,543,704 | 16,268,779,520 | 61,992,799,936 | 42,036,006,592 | -752.94 |

- 原 W4 的 24 格只过 **3 格**：4K BF16/Q8_0 的 D=V=0、32K Q8_0 的 D=V=0。32K BF16 D=V=0 还差 **14,457,840 B**；128K 即使不驻草稿、不开 GPU ViT 也不过。FP32 4K 的 D=0 是可算而非现有 HTTP 模式，D=1 仍失败。以上是历史余量上的静态结果，不主张其它实机状态必失败。
- 卸载 DFly 后 G0 多约 350 槽；但 GPU ViT 权重 + scratch 合 **1,277,404,640 B**，与 DFly 权重只差 **305,200 B**。不能期待两者交换以后有一大笔新的热余量。纯 CPU ViT 的业务支出和常驻 GPU tower 是两个问题。

### B25：标准 tail DFly、无 GPU ViT；CLI 与 HTTP 对照

| 容量 | KV | G0/VII 热槽 | G0 charge (B) | VII charge (B) | CLI W4 host (B) | CLI HYCB host (B) | CLI W4 slack (MiB) | HTTP W4 host (B) | HTTP HYCB host (B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | bf16 | 2,773/2,351 | 17,034,696,720 | 16,267,108,360 | 61,080,446,912 | 40,880,510,912 | 117.15 | 63,227,930,560 | 43,027,994,560 |
| 4K | q8_0 | 2,777/2,354 | 17,035,532,304 | 16,268,226,568 | 61,054,848,448 | 40,863,829,440 | 141.56 | 63,202,332,096 | 43,011,313,088 |
| 32K | bf16 | 2,706/2,304 | 17,034,233,872 | 16,269,905,928 | 61,497,276,352 | 41,152,219,072 | -280.37 | 63,644,760,000 | 43,299,702,720 |
| 32K | q8_0 | 2,736/2,325 | 17,033,619,472 | 16,267,902,984 | 61,310,797,760 | 41,030,666,176 | -102.53 | 63,458,281,408 | 43,178,149,824 |
| 128K | bf16 | 2,477/2,140 | 17,035,253,776 | 16,269,070,344 | 62,934,231,488 | 42,088,884,672 | -1650.76 | 65,081,715,136 | 44,236,368,320 |
| 128K | q8_0 | 2,597/2,226 | 17,032,796,176 | 16,268,357,640 | 62,181,013,184 | 41,597,912,768 | -932.44 | 64,328,496,832 | 43,745,396,416 |

- 原 W4 仅 **4K 的两个 CLI 格**过帽，HTTP 六格都不过（每格另外 **2,147,483,648 B**）。32K Q8_0 CLI 仍差 **107,513,792 B**，不能根据裸 cold payload 或相减 720 MiB 误签。128K Q8_0 CLI 原 W4 要 **62,181,013,184 B**；固定 HYCB 条件下为 **41,597,912,768 B**（余 **19,605,371,200 B**）。B25 的 4K BF16 裸 cold 从 **57,910,837,248 → 37,750,098,944 B**（约 53.93→35.16 GiB），省 **20,160,738,304 B**；两端允许的 hot 槽和 GPU charge 不变。
- B25 cap 用历史固定费用定义 soft ceiling，即使有更空的 VII 也不自动把 G0 的层迁去 VII，不用两卡合计数字签物理容量。短用例选 FP32 或 BF16 另作对照；`HY4_REINVEST=0` 固定 BF16-equivalent quota 时，不拿 Q8 的释放量再买热 panel。

### C=2：A0，每路完整 4K、不共享前缀、纯文本且不装 DFly

一个 Model/Catalog/owner map、一个 loader、一次 8-slot pin charge。每路保留独立 KV/SWA、DSA raw 与组、高水位/history、Engram 最近两 token、pending 和取消状态；交错复用 reader 必须 drain outstanding round。可复用工作区不意味着两个请求可用 `append(2)`（那仍是**同一条历史**）。新 C2 adapter 必须实现分请求的 history/dispatch/commit；此表不签吞吐或 429 已解除。

| KV | C2 模型 | G0/VII 热槽 | G0 charge (B) | VII charge (B) | W4 host (B) | HYCB host (B) | W4 slack (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | 共享执行工作区 | 1,457/4,090 | 17,032,700,424 | 16,268,779,520 | 61,345,279,216 | 41,683,827,952 | -135.42 |
| fp32 | 各一套完整 Target | 1,444/4,089 | 17,034,239,120 | 16,267,494,912 | 61,396,469,488 | 41,717,192,432 | -184.24 |
| bf16 | 共享执行工作区 | 1,566/4,090 | 17,034,138,120 | 16,268,779,520 | 60,946,743,280 | 41,424,044,016 | 244.66 |
| bf16 | 各一套完整 Target | 1,553/4,089 | 17,035,676,816 | 16,267,494,912 | 60,997,930,480 | 41,457,409,520 | 195.84 |
| q8_0 | 共享执行工作区 | 1,578/4,090 | 17,030,746,632 | 16,268,779,520 | 60,902,868,208 | 41,395,438,832 | 286.50 |
| q8_0 | 各一套完整 Target | 1,565/4,089 | 17,032,285,328 | 16,267,494,912 | 60,954,054,640 | 41,428,811,760 | 237.68 |

相对一个 target：
- 独立 `Context` 增 G0 **430,178,544 / 231,997,680 / 208,404,720 B**（FP32/BF16/Q8_0），VII 0；包含 `Layout.cache()` 未列的 **240 B** 占位。只读角表未来可省 2,359,296 B，本表没借该优惠。若不是共享工作区而是共 Model 的两个完整 Target，另加 **48,982,664 B G0 / 2,364,928 B VII** 明确缓冲；HIP 分配/graph 额外量仍需现场证据。[Target](../../engine/target/target.cpp) / [Context](../../engine/target/context.hpp) / [Routing](../../engine/target/routing.cpp) / [Engram](../../engine/core/engram.cpp)。
- 上表在 L20 共同额度之外给第二路预留 **192 MiB** host 非重合 runtime 费（设计值，不是实测）；例如 4K history 只 **16,384 B**，SuffixIndex 若保留另 **163,844 B**，不能拿这些字段替代完整 allocator/HTTP/Engram 预算。两路满窗下先过这个按字节门。两个独立 server 会重复权重与 staging，连 2× 裸 HYCB cold 都超过 57 GiB，不是替代方案。
- 原 W4 FP32 两格都不过，BF16/Q8_0 四格账面通过但薄；不能用来启用未实现的服务。另作反例：保留 DFly 的空卡 L20 legacy FP32 C2，即使只加第二套 cache，热槽从 **1230/4305→1107/4305**，主机 **61,644,314,848 B + H₂**（不含额外第二路 host 已超 **441,030,880 B**）。设置 `HY4_MAX_BATCH=2` 的本地假 Worker 测试仍 **429**，取消排空后才恢复 200。

### 逐项交叉检查（设备 B，不把 KV 再加到已经含它的 reserve）

| 代表配置 | 未垫 GPU payload G0 / VII | 256 B padding G0 / VII | 逻辑 cache G0 / VII | Layout reserve G0 / VII | slices | jobs |
|---|---:|---:|---:|---:|---:|---:|
| B25 128K Q8_0，CLI | 14,601,851,304 / 14,125,862,076 | 27,240 / 22,348 | 820,326,400 / 607,004,672 | 1,894,046,720 / 1,605,602,304 | 31,192 | 22,172 |
| A0 512 FP32 原 W4 CLI 预算 | 15,972,212,820 / 14,926,602,240 | 45,252 / 0 | 53,772,288 / 0 | 523,534,336 / 805,306,368 | 37,337 | 21,775 |
| A0 4K FP32 D1，HTTP | 15,596,682,852 / 14,926,602,240 | 49,588 / 0 | 430,178,304 / 0 | 899,940,352 / 805,306,368 | 35,192 | 22,172 |
| C=2 BF16，共享执行工作区 | 15,563,464,788 / 14,926,602,240 | 45,252 / 0 | 463,995,120 / 0 | 933,757,168 / 805,306,368 | 36,909 | 21,775 |

## 4. 可安全宣称的包络与 70.06% 的容量条件

**确切结论是条件准入。** 对以上和附录附加的共 **64** 行，原 W4 有拒绝；固定 `X=2,379,008 B` 的 HYCB 条件模型在本场景 **零行超过 57 GiB、零行超过逐卡规划 F**。最坏是 A0 128K BF16 D=V=1，主机 **44,285,140,064 B**，57 GiB 下余 **15.7562 GiB**。保持同一份 metadata、目录和目录页，均一压缩后 panel（256 B 步进）的**全行通过上界**是 **3,399,424 B**（所需比率至少 **1.0736×**）；再留额外 1 GiB margin，上界为 **3,334,656 B**。变长格式用实际对目标 owner 的 **各 cold 大小之和及各自对齐**，不能用未加权的全模型均值发准入；这里没把 gzip、SSD 文件尺寸或解包 API 当作物理 resident。

更强的 host-only 上界：即使全部 20,992 个专家都留 host，固定 HYCB 只要 **49,940,135,936 B** 裸载荷。给 **22,746** jobs、**2,209** tensor、最坏 **86,013** slices（每层每 ID 成 run 的上界加所有 hot tensors）、14×8 MiB 栈、8 pin credits、4.5 GiB 服务+系统 envelope、384 MiB runtime 和目录，charge **55,456,953,184 B**，还余 **5.3517 GiB**。这不是“可用 0 VRAM”：固定权重、KV、workspace、margin 仍须各卡放得下；也不是承诺每个 boot 的实际 `MemAvailable`/cgroup 都能通过。

**70.06% 不作为生产默认承诺。** [Wave 14](R2-wave14-domain-matrix-and-morph.md) 精确是在 **1,066/4,141=5,207** 槽的 coding 留出，73,371→109,378 / 156,128，逻辑冷读 **1.269011→0.716873 GB/token**。以该槽数、4K FP32、常驻草稿和 `code.order`，即使空置双 16 GiB，L20 这套真实 header charge 仍要 **62,387,657,664 B**，超 **1,184,373,696 B**。在 L1 历史 VII 余量下，VII 的 4,141 槽也过规划费，实际 capped/裁后至多 **4,090**，不能复用旧命中分子。应按 live planner 的实际 slot 复算，且对照同容量的 global/code；基线先用能确认过帽的无 DFly CLI。别为了塞 5,207 而绕过 guard、改层 owner，或将不同 KV 格式串成“同一 exact target”。

原 NPZ 的补充对拍：A0 4K FP32/D1 若按拟议的 1225/4090 槽，global→code 是 74326→110204 / 156,128（47.606%→70.586%），但同槽原 W4 的主存门仍失败。B25 128K Q8 的 2597/2226 槽按层 owner 过滤，global→code 为 69289→106273 / 156,128（44.380%→68.068%）；这只是在冻结 W4 路由上评估 placement，混位不能沿用为真实路由命中率。

## 5. 复机首 60 分钟：按证据放行，不按时钟强闯

**执行前置，而不是本轮动作。** 由操作者预置同一候选 SHA 的 ROCm 10.2 **已原生链接**工件、冻结提示/金标、W4/FP32 对照、模型 revision 和日志盘。明确授权后才做站点 GPU 验收，沿用共享锁；不同布局必须等旧 owner、AIO、DMA 和锁排空才重载。60 分钟不是编译、打包或 128K prefill 的承诺。

**不直接把 L20 一键恢复当成首小时入口。** [recover_and_verify.ps1](../../control/recover_and_verify.ps1) 固定的是 `exp/L20-grand-unification-v2`，不是带 L19 的联合 main；正常流程本机准备、现场 preflight 后会 **实际 git push --atomic，早于远端构建和 smoke**。 `-PlanOnly` 不是现场健康检查。当前 `run.sh` 会先 make、默认 10 核，30 s 锁内 timeout 只含锁内动作/装载，不含等锁、编译、锁外验收和整树清理。用预建的同 SHA 工件、显式 9 核、独立绝对截止与读回；推送/发布另获授权且应后于验收。

| 自现场同一 boot 的 T0 | 排序及动作 | 硬门 |
|---|---|---|
| **00–10 min** | **P0：健康与容量。** 看前一 boot 内核日志、当前 RAS、挂载与模型/金标；核 BDF→HIP、两卡较紧余量、MemAvailable、所有有效祖先 cgroup/current/events 和 cpuset。候选外层 CPUS 0–8/12–20，OpenMP singleton 0–8，禁旧映射问题核/SMT 9/11/21/23；以本 boot 拓扑和逐 TID 读回为准。无 swap，已有 scope 核对 `0 < memory.high < memory.max ≤ 57 GiB`；锁前/锁内均查闲。 | 用本 boot 的 `F_d`、真实 owner/padded arenas、stack/credits 和余量重算；无法确定硬件或出现 RAS 就停。不因刚重启而打开 10 核或放松 reserve。 |
| **10–22 min** | **P1：9 核 A0 原 W4 / FP32，CLI non-spec。** 用已建的 SAFE/TARGET 入口依次 parity 与固定 prompt normal K1；先 512 容量、少量提交。设 `HY4_SAFE_CORES=9 HY4_TOPOLOGY=A0 HY4_KV=fp32 HY4_CHUNK=0 HY4_VRAM_CASCADE=0 HY4_GRAPH=0`。无图像、无草稿、无 cohort，锁外对同一金标验收。 | 全有限、提交 ID、Top‑1/有序 Top‑5/集合，`max_abs≤0.01`、`rel_l2≤5e-4`；记 async load 完整 B、credits/峰值、cgroup 低水位。短 CLI 小样通过不签 4K worker。 |
| **22–36 min** | **P2：修后 DFly，再同槽 coding 表。** 先确认常驻 DFly 的本 boot 装箱；不够就 **BLOCKED**，不得挪掉 guard 或偷换 Q8。固定 `HY4_PRE_NORM=0 HY4_LC_BEAM=1 HY4_LC_LEAF_SWAP=0`。先用 [recover_oak.sh](../../control/recover_oak.sh) 冻结的 11 IDs 做 `audit 17` 同 anchor 对照，再 `check8 17` 验证并证明实际 V8/拒绝/回滚覆盖。核最后**已提交输入**的 post-`model.norm` 与五 tap 同 epoch，再做 `global.order → code.order` 两个冷启动、同实际逐卡槽、同 KV/输入，不得同时设 `HY4_RANKS/HY4_EXPERT_MAP/HOT=1`。 | [L6](../../control/ledger/L6-dfly-sub3ms.json) **3.93070 ms** 是 G0 h64 七槽 A8 独立 eager p50（h2048 **4.72571 ms**），不是联合窗口时延或修后 AL。用 normal 外层 decode 的总 commits/墙钟，逐 V 记送验行、连续接受、paid-V1、冷 bytes、p50/p95；TTFT 单列。 |
| **36–49 min** | **P3：先短 B25 原 W4 CLI / full-logit / cascade off。** P1 真保真后可做，固定同精度和输入，核两桥、尾卡 owner、handoff、exact token 与 ordered Top‑5。**64 B 当前 BLOCKED**；有联合签收 SHA 才按移植后等价的 `HY4_GREEDY=host → check → device`，先 `HY4_OVERLAP=0` 和 cascade off，同一 logits 对拍且确认由 VII 回包。 | VII h64 L6 draft p50 **8.49886 ms**，h2048 **9.86832 ms**；不借 G0 3.93 ms。V8/leaf/check/swap 不能只靠命令名当覆盖证据。full audit、finite、tie、回滚和桥接不偏，再做 overlap/cascade 单变量。 |
| **49–56 min** | **P4：冷混位拒绝性筛查。** GPU、锁、AIO 已退，且有预打包候选、原 W4 identity stamp 与同 owner manifest，才跑一次独立 CPU `screen`。不在此窗现场 pack；主线不支持 packed loader 的话只记录 dry 容量。 | 小样本通过后再做独立 held-out PPL、生成一致性及长文/needle。先对照原 W4 且同 KV 以隔离量化；Q8 格式用另一路 A/B。真实放行 **32K → 128K** 分窗、逐卡与 cgroup 重验，不由首小时的一次 screen 签发。 |
| **56–60 min** | **退出门。** 所有进程树、AIO/DMA、GPU owner 与锁已排空，复查内核/RAS、cgroup 和双卡物理余量，封存首差和低水位。 | 失败也要证排空。不证清理不启动下一 owner，不发布，不给 128K/C=2 签字。 |

停止条件：RAS/驱动/挂载异常、出圈 TID、余量或 cgroup 违约、75/124、非有限、首个 token/排序/索引/rewind/ACK 偏差均停候选。单纯 P2 准入不足可记 blocked，P1 通过时允许独立 P3 短 W4 CLI；健康或正确性失败不越级。加载、等锁、比较、排空各有截止，不重置 T0。 **N=512 的 CLI 没有验证 32K/128K，也不是免查真实 host/cgroup 的理由。**

### 64 B 与 HYCB 的保真边界

- 固定 L18 `7225fe4`（代码 `689a751`）仍做 120,832 列 FP32 head 投影，两级归约把 K8 **3,866,624 B → 64 B**（K1 **483,328→8 B**）；check 同 logits 双回传 K8 **3,866,688 B**。少传的 **3,866,560 B** 用 [L1](../../control/ledger/L1-memory-tier-loader.json) D2H 单流折合 G0/VII **0.589199/0.270845 ms**，未扣归约、事件和小包开销，非净提速。L18 原 launcher 硬选 G0/10 核；其 full-only、无 predictions 非 check 可绕过整行 finite 检查，联合代码要加回所有送验行（含拒绝 suffix、bulk tip）的 nonfinite 硬门。保持最低 ID ties、±0 等价、NaN/±Inf 失败、全 logits parity/trace/采样回退。故不能把 L18 原分支当 B25/VII 候选。[L18 brief](../../control/briefs/L18-device-greedy-and-overlap.md) / [L23 brief](../../control/briefs/L23-l18-merge-and-packaging.md)。即使 exact 回包缩小，K8 两座 B25 host bridge 仍分别有 **49,152 B/leg** 和 **393,216 B/leg**；[L17](../../control/ledger/L17-vram-cascade-and-b25.json) 的 164→86 是全触达模拟 legs，非墙钟。
- [HYCB 工具](../../engine/kernels/cold_mixedbit.py) 的 `pack`、`identity`、`screen` 是三步：旧 pack 用 ranks/固定 GPU 列，**不**自动匹配 Wave 14 的非均匀 owner；要冻结正确的 cold IDs 和原 W4 hot 来源。screen 是 CPU 42 层、4 线程、L0 固定 5 token teacher 对照，**604,160 logits / 4 个 next-token 标签**。任一非有限、任一 Top‑1 flip 或平均 ΔNLL `>ln(1.01)` 拒绝；60 s 包含 imports/I/O/forward/score，不含 pack/identity，退出 124 是未验证。具备预置工件的操作者可用 `python -B engine/kernels/cold_mixedbit.py screen "$HYCB_PREPACK_DIR" --model "$MODEL" --lib "$HYCB_LIB" --teacher "$FULL_NPZ"`；本轮未执行。真实分域 PPL、长文质量、Zen 2 解包时延都不来自这个小筛查。L18 报告的低 m 优化只在 Windows 合成，U128 对 W4 无优势。**容量解锁不是吞吐或精度解锁**；`HY4_COLD=cpu` 只选调度，不选 HYCB。

## 6. 离线复算

从仓库根目录调用（只读两份 .order，不重读网络，不需 GPU/numpy），打印精确字节 JSON。验证四个 L20 anchor、四个长窗拒绝、双拓扑 HTTP 扣费差、逐卡 padded budget、混位总帽及 256 B 阈值边界。JSON 每个主要组合的短记录列序是 `[n, kv, s0, s1, G0 charge, VII charge, H_W4, H_HYCB]`；顺序与正文一致，`test` 另在最前加 topology。A0 的物理 guard 与 cap 不会自动冒充原生执行测试。

```powershell
python -B -c "from pathlib import Path; f=chr(96)*3; s=Path('docs/research/R2-wave15-memory-envelope.md').read_text(encoding='utf-8'); exec(s.split(f+'python\n# wave15_solver\n',1)[1].split('\n'+f,1)[0])"
```

```python
# wave15_solver
from collections import defaultdict
from itertools import product
from pathlib import Path
import json

KiB, MiB, GiB, P = 2**10, 2**20, 2**30, 4096
B, X, N, LIMIT = 3649536, 2379008, 20992, 57*GiB
TOTAL = (17095983104,17163091968)
USED = (60018688,892379136)
FREE = tuple(a-b for a,b in zip(TOTAL,USED))
EMPTY = (16*GiB,16*GiB)
FRONT, TAIL, DRAFT, VIT = 5124006312,6001994940,1277709840,933258720
VISION_TILE = 344145920
REAL = (1473,3489,131,397,441,574)
EXP_STRIDE = (2359296,73728,1179648,36864)
J_EXP = 41*sum((512*v+4*MiB-1)//(4*MiB) for v in EXP_STRIDE)
assert sum(EXP_STRIDE)==B and all(v%P==0 for v in EXP_STRIDE) and J_EXP==18286

def ceil(x,y): return (x+y-1)//y
def up(x,y=P): return ceil(x,y)*y

def pages(a):
    tot=0
    for _ in range(4):
        a=P*(1+a//(512*P))
        tot+=a
    return tot

def layout(n,fmt,top,draft,http,*,c=1,duplicate_work=False,vit_stage=0,
           chunk=None,reinvest=True):
    if chunk is None:
        chunk = 128 if n>4096 else 0
    def strides(q):
        return {"fp32":(2304,2304),"bf16":(1152,1152),"q8_0":(672,1152)}[q]
    def cache(l,d,q):
        ds,ws=strides(q)
        return (d*n*ds+(l-d)*(n if n<=4096 else 520)*ws+
                256*(2*n+ceil(n,4))+d*512*(ceil(n,4)+(n if n<=4096 else 12)))
    cred=0
    caps=(N,N)
    if top=="A0":
        ds,ws=strides(fmt)
        bulk = (112*MiB+chunk*768*KiB+((512+chunk)*ws if chunk>8 else 0)
                if chunk else 0)
        assert c in (1,2) and (c==1 or (n==4096 and chunk==0 and not draft))
        cache_delta=240 if c==2 else 0
        k=(c*cache(42,12,fmt)+cache_delta,0)
        r=[448*MiB+bulk+k[0]+vit_stage,max(768*MiB,384*MiB+chunk*224*KiB)]
        if c==2 and duplicate_work:
            r[0]+=48982664
            r[1]+=2364928
        if fmt=="q8_0":
            cred=c*12*n*(1152-ds)
        hr=(2 if http else 4)*GiB+(128*MiB+chunk*320*KiB if chunk else 0)
    else:
        assert top=="B25" and c==1 and not vit_stage
        q="bf16" if fmt=="q8_0" and not reinvest else fmt
        ds,ws=strides(q)
        k=tuple(cache(l,d,fmt) for l,d in ((25,7),(17,5)))
        a=[];u=[]
        for i,(l,d) in enumerate(((25,7),(17,5))):
            comp=d*(n*ds+256*(ceil(n,4)+12))+(l-d)*min(n,520)*ws
            if i and draft:
                comp+=5*9*2048*4
            w=(256 if i else 384)*MiB
            ex=(808 if i and draft else 768)*MiB
            fixed=(TAIL-(0 if draft else DRAFT)) if i else FRONT
            y=TOTAL[i]-USED[i]-fixed-comp-ex-w-512*MiB
            assert y>=0
            a.append(y//B)
            u.append(ex+max(comp+w,cache(l,d,q)+64*MiB))
        caps=tuple(a)
        r=u
        hr=2*GiB+512*MiB
    return dict(cache=k,reserve=tuple(r),host_reserve=hr,cap=caps,credit=cred,chunk=chunk)

def owners(q,top,order):
    dest=[-1]*N
    if top=="B25":
        left=list(q)
        for e in order if order is not None else (l*512+r for r in range(512) for l in range(41)):
            d=int(e>=24*512)
            if left[d]:
                dest[e]=d
                left[d]-=1
        assert left==[0,0]
    elif order is None:
        assert all(x%41==0 for x in q)
        p,z=(x//41 for x in q)
        dest=([0]*p+[1]*z+[-1]*(512-p-z))*41
    else:
        a,z,bonus=q
        groups=[[] for _ in range(41)]
        for e in order[:a+z]:
            groups[e//512].append(e)
            dest[e]=1
        inter=(groups[l][r] for r in range(512) for l in range(41) if r<len(groups[l]))
        for _ in range(a):
            dest[next(inter)]=0
        for e in order[a+z:a+z+bonus]:
            dest[e]=0
    return dest

def host_cost(cold,t,j,s,ro,b,reserve,*,credit_count=8,stack=8*MiB,
              async_load=True,scatter=2,extra=192*MiB,directory=False):
    aria=up(cold*b)
    pin=up(credit_count*(4*MiB+P)+P-1)
    workers=ro+(2+scatter if async_load else 0)
    # LP64: Slice=32, ReadJob=48, CopySpan=32.
    d=dict(cold=cold*b,arena=aria,pin=pin,pt=pages(aria+pin),
           stack=workers*stack,worker_count=workers,entry=4096*t+32*s,
           vector=48*j+32*(j+s),slack16=16*MiB,runtime=extra,
           reserve=reserve,directory=up(cold*16) if directory else 0)
    return {**d,"charge":sum(v for k,v in d.items() if k not in ("cold","worker_count"))}

def solve(n,fmt,top,*,m=REAL,draft=True,vision=False,http=True,order=None,free=FREE,
          ro=9,chunk=None,c=1,duplicate_work=False,cap_hot=None,reinvest=True,extra_host=0,
          vision_tile=None):
    # m = (base_n,base_jobs,dfly_n,dfly_jobs,vit_n,vit_jobs)
    b,bd,d,dj,v,vj=m
    if vision_tile is None:
        vision_tile=VISION_TILE if vision else 0
    L=layout(n,fmt,top,draft,http,c=c,duplicate_work=duplicate_work,
             vit_stage=vision_tile,chunk=chunk,reinvest=reinvest)
    h=(FRONT+TAIL-(0 if draft else DRAFT)+(VIT if vision else 0),0) if top=="A0" else (
        FRONT+(VIT if vision else 0),TAIL-(0 if draft else DRAFT))
    rooms=tuple(f-q-512*MiB-r for f,q,r in zip(free,h,L["reserve"]))
    assert min(rooms)>=0,(top,n,fmt,"fixed VRAM",rooms)
    if cap_hot is None:
        cap_hot=(N,N)
    if top=="B25":
        q=tuple(min(x//B,y,z) for x,y,z in zip(rooms,L["cap"],cap_hot))
    elif order is None:
        q=tuple(41*min(x//(41*B),y//41) for x,y in zip(rooms,cap_hot))
    else:
        assert rooms[0]>=L["credit"]
        q=(min((rooms[0]-L["credit"])//B,cap_hot[0]),
           min(rooms[1]//B,cap_hot[1]),
           L["credit"]//B if reinvest else 0)
    dst=owners(q,top,order)
    slots=(dst.count(0),dst.count(1))
    assert all(x*B<=y for x,y in zip(slots,rooms))
    counts=b+d*int(draft)+v*int(vision)
    t=164+counts
    j=J_EXP+bd+dj*int(draft)+vj*int(vision)
    runs=41+sum(dst[k]!=dst[k-1] for k in range(1,N) if k%512)
    s=4*runs+counts
    cold=N-sum(slots)
    overhead=192*MiB+extra_host+(2*GiB if http else 0)
    raw=host_cost(cold,t,j,s,ro,B,L["host_reserve"],extra=overhead)
    mixed=host_cost(cold,t,j,s,ro,X,L["host_reserve"],extra=overhead,directory=True)
    payload=tuple(a+y*B for a,y in zip(h,slots))
    # Fixed public headers: GPU request padding, not HIP driver page rounding.
    pad=(0,0) if m!=REAL else (
        (45252+4336*int(draft)+2592*int(vision),0) if top=="A0" else
        (27240+2592*int(vision),18012+4336*int(draft)))
    arenas=tuple(a+b for a,b in zip(payload,pad))
    gpu=tuple(a+b+512*MiB for a,b in zip(arenas,L["reserve"]))
    return dict(n=n,kv=fmt,top=top,slots=slots,cold=cold,slices=s,jobs=j,
                tensors=t,payload=payload,gpu=gpu,free=free,raw=raw,mix=mixed,
                L=L,padding=pad,arenas=arenas,vr=tuple(a-b for a,b in zip(free,gpu)))

def read_order(name):
    q=list(map(int,(Path("tracks/hotset/profiles")/(name+".order")).read_bytes().split()))
    assert sorted(q)==list(range(N))
    return q

def score_limit(z, reserve=0):
    c, m=z["cold"], z["mix"]
    fixed=m["charge"]-m["arena"]-m["pt"]
    def fits(k):
        a=up(c*256*k)
        return a+pages(a+m["pin"])+fixed+reserve<=LIMIT
    a,b=0,ceil(LIMIT//c,256)+1
    assert fits(a) and not fits(b)
    while b-a>1:
        x=(a+b)//2
        if fits(x): a=x
        else: b=x
    assert fits(a) and not fits(a+1)
    return a*256

def lean(z):
    return [z["n"],z["kv"],*z["slots"],*z["gpu"],z["raw"]["charge"],z["mix"]["charge"]]

def matrix():
    syn=(1604,3208,0,0,1,ceil(VIT,4*MiB))
    test=[]
    for t,n,k,h,r,ch,expected in (
        ("A0",4096,"fp32",True,10,0,61194545376),
        ("B25",512,"fp32",False,9,3,61049176032),
        ("B25",4096,"bf16",False,9,0,61078429664),
        ("B25",4096,"q8_0",False,9,0,61052829664),
        *[("B25",n,k,False,9,128,0) for n,k in product((32768,131072),("bf16","q8_0"))]):
        z=solve(n,k,t,m=syn,http=h,ro=r,chunk=ch,free=EMPTY)
        if expected: assert z["raw"]["charge"]==expected
        else: assert z["raw"]["charge"]>LIMIT
        test.append([t,*lean(z)])
    o=read_order("global");code=read_order("code")
    ns=(4096,32768,131072);ks=("bf16","q8_0")
    a0=[solve(n,k,"A0",order=o,draft=d,vision=v) for n,k,d,v in product(ns,ks,(False,True),(False,True))]
    b25=[solve(n,k,"B25",order=o,http=False) for n,k in product(ns,ks)]
    http=[solve(n,k,"B25",order=o,http=True) for n,k in product(ns,ks)]
    for a,b in zip(b25,http):
        assert b["gpu"]==a["gpu"]
        assert b["raw"]["charge"]-a["raw"]["charge"]==2*GiB
        assert b["mix"]["charge"]-a["mix"]["charge"]==2*GiB
    fp=[solve(4096,"fp32","A0",draft=d,order=o) for d in (False,True)]
    c2=[solve(4096,k,"A0",draft=False,order=o,c=2,duplicate_work=w,extra_host=192*MiB)
        for k,w in product(("fp32",*ks),(False,True))]
    ex=[solve(n,k,"A0",order=code,http=False,draft=d)
        for n,k,d in ((512,"fp32",False),(512,"fp32",True),(4096,"fp32",False),
                      (4096,"fp32",True),(4096,"bf16",True),(4096,"q8_0",True))]
    fixed=[solve(4096,k,"A0",order=code,free=f,cap_hot=(1066,4141),reinvest=False)
           for k,f in (("fp32",EMPTY),("bf16",FREE))]
    legacy=[solve(n,k,"A0",draft=d) for n,k,d in product(ns,ks,(False,True))]
    cases=[*a0,*b25,*http,*fp,*c2,*ex,*fixed,*legacy]
    assert all(z["mix"]["charge"]<=LIMIT and min(z["vr"])>=0
               for z in cases),[lean(z) for z in cases if z["mix"]["charge"]>LIMIT or min(z["vr"])<0]
    worst=max(cases,key=lambda o:o["mix"]["charge"])
    any_slots=host_cost(N,2209,22746,4*N+2045,10,X,4*GiB+512*MiB,
                        extra=384*MiB,directory=True)
    assert any_slots["charge"]<LIMIT
    guard=dict(worst=lean(worst),top=worst["top"],max_panel=min(score_limit(z) for z in cases),
               margin1=min(score_limit(z,GiB) for z in cases),all_cold=any_slots,len=len(cases))
    selected={"b25_long_q8":b25[5],"baseline":ex[0],"fp32_d1":fp[1],"c2_bf16_shared":c2[2]}
    return dict(a0=list(map(lean,a0)),b25=list(map(lean,b25)),http=list(map(lean,http)),
        fp=list(map(lean,fp)),c2=list(map(lean,c2)),ex=list(map(lean,ex)),fixed=list(map(lean,fixed)),
        legacy=list(map(lean,legacy)),test=test,guard=guard,selected=selected)

if __name__=="__main__":
    print(json.dumps(matrix(),separators=(",",":")))
```

版本和范围：[CHARTER](../../CHARTER.md)、[SCOREBOARD](../../SCOREBOARD.md)、[GRAVEYARD](../../GRAVEYARD.md)、[L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json)、[L19](../../control/ledger/L19-vit-wmma-and-engram-prefetch.json)、[L20](../../control/ledger/L20-grand-unification-v2.json)、[Wave 13](R2-wave13-domain-profiles-and-batching.md)、[Wave 14](R2-wave14-domain-matrix-and-morph.md)。本波不更新 scoreboard、不修改 runtime 或恢复脚本、不提交或发布。

**公开数据源：** [固定 checkpoint 索引](https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/model.safetensors.index.json)；[固定 revision API](https://huggingface.co/api/models/tencent/Hy4.1-flash-INT4/revision/511b3709fccd1889fbc2f5abb8b957fbdbaf1872)。

