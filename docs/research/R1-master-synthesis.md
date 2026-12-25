# R1 总手册：Hy4.1-flash-INT4、L14 WMMA 与 oak-direct 复机

**2026-12-26 · 封稿代码切点 `main@47f1e1a`**（含 L13；`f29394d` 在本轮合入 L17，L19 仍是 brief）。L14 取 `f7d34e6`（代码 `c959fec`），L15 取 `aff22bd`（代码 `b8a971c`）；两者未纳入该主线。本文只交付设计与操作规程；**本轮零 GPU、零 SSH、零部署**。沿用 [Wave 11 固定时间窗](R1-wave11-anthropic-and-coldaudit.md)，不把独立 lane 的 PASS 拼成同一构建的联合 PASS。

## 1. 先决策，再开机

- **当前可核：** 主线有 L13 的同一 native Context（bulk prefill→尾行 append→verify）及 L17 可选 B25/cascade；默认仍是 **A0 / cascade=0**。没有已上线的 Messages、HTTP Vision 或“工具整批提交”闸。L14 有独立 inline Chat/Vision 接线，L15 有独立 beam 与比较器修复，两者的台账均无 GPU 实机通过。L16 在本切点仍为 brief；合并、CPU/IR 通过、现场链接、真权重 parity、吞吐与 24/7 是不同证据。
- **首要发布闸：** 先证 CPU/RAS、整进程树内存/亲和、两卡空闲及物理余量；再证同一构建的 post-norm、rollback/greedy、工具事务和真实图像。只用签收工件与唯一共享锁；缺任一前提即 `BLOCKED`。不要先调 beam、晋升、混合位宽或扩上下文碰运气。
- **2K 不是换指令就到 200–250 ms。** 47.19 TFLOP 在 195 TFLOP/s 稠密矩阵峰值也要 242 ms；最小 d72→80 半精度方案反而有 **261 ms** 算术下限。1K 暖态才有 **<80 ms** 的预算；现路径每图上传 933 MB，仅链路就超时。保持 FP32 数值对照，不为追数字缩图、裁注意力、放宽 parity 或突破 VRAM/RAM。

## 2. 不可变合同与可变部署

### 模型和生成状态

| 关口 | 必须一致的合同 |
|---|---|
| **checkpoint / 层图** | 132 shards、2,213 tensors、215,391,551,556 B payload；以实际 index/header 为准而非 Charter 的旧 10/32。42 层，0-based DSA **0,1,5,9,13,17,21,25,29,33,37,41**；其余 30 层 SWA，只有 L0 dense，L1–41 共 512 专家/层、top‑16 + shared。D=3072、4 路 iHC；DSA compressed index 选最多 511 个严格过去的完整 4-token 组，再加当前组的因果尾，至多 2048 keys。Engram 四大表 126,721,231,872 B 留 SSD，专家含 scales 76,611,059,712 B 做单 owner 分层。 `docs/model_spec.md:3–9,93–159` |
| **INT4 / FP8** | `q=((uint32(P[k/8])>>(4*(k%8)))&15)-8`，低 nibble 先、**offset binary**，每输出行每 128 个 K 元素乘对应 BF16 scale，无另一个 zero tensor。F8_E4M3 为 **E4M3FN**，不是 FNUZ：max finite 448、0x01=2⁻⁹、e=15/m=7 为 NaN；权重解码后乘 BF16 128×128 block scale。显式 A8 QDQ 与 widen 到 FP32 是两套 profile；不要把缩放前后、batch shape 或同名量化混作金标。 `docs/model_spec.md:65–91`、`GRAVEYARD.md:18–24` |
| **Engram** | config 2/12/22/32 → **1/11/21/31**。取当前及前两 committed IDs，缺历史用 pad；lookup 映射后，以 `10007*config_layer` 的固定 odd multipliers 对 2/3-gram 乘积做 XOR，再模每阶八个头的 prime；加扁平头区间的独占前缀偏移。16×96 BF16/192 B 每行，校验 table row IDs、显式 QDQ 及 Engram RMS eps=2⁻²³；pad/媒体 pad 不注入。回退恢复两 token 历史，不从拒绝分支猜 hash。 `docs/model_spec.md:161–184` |
| **DFly2.1 7Q/8V** | anchor + 6 masks 是 7 个 draft query；最大 verify 是 anchor + 7 proposals = 8 个 target 行，非 8 个 draft logits。fusion 取 target **post-`model.norm`** hidden；5 个 DSA taps **25/29/33/37/41**，选中 normalized latent+rotated key，短前缀的 null selection 表示全部因果前缀，选行先物化成 BF16 scratch 而非重解释指针。未提交的草稿不得进 target history。 `docs/model_spec.md:186–215`、`docs/research/R1-wave9-code-audit.md:13–26` |
| **SWA / Q8_0 / state** | 模型窗口仍 **512**；逐 token K=8 verify 的环至少 **520** 行，不是只配 512。L13 容量 ≤4096 走线性；长 SWA 分配 `512+max(chunk,8)`（chunk=128→**640**），线性 DSA、FP32 IndexPool+近期 raw keys 与同一 Context 的已提交游标一起交接。Q8_0 只量化 DSA latent，单行 672 B vs BF16 1152 B，64 维旋转分量仍 BF16，SWA/Engram/Index 不量化。用相同 placement 比 FP32→BF16→Q8，之后才允许 reinvest；合成误差/离线环测试不是 32K recall。 `9f8ccd0:engine/target/context.hpp:9–106`、`9f8ccd0:engine/target/layout.hpp:13–48`、`control/ledger/L13-grand-unification-v1.json:8–30` |
| **ViT / 位置** | 单图 raster CHW 16×16 patch，pos 表跳 row 0，FP32 双线性 `(h+0.1,w+0.1)/128`、align_corners=False，无 CLS；27 层、D=1152、16×72 非因果 attention，MLP 4304 + exact GELU。2×2 merger 固定顺序，加每行 newline，2048² 由 16,384 patches→4096 merged→**4160 feature + 2 外边界**。只替换 image pad 的 embedding，先 scatter 再四路 iHC；三轴是位置、不是 KV 行。4096 不够；L14 fixture 4184 prompt + 128 reserve 需 ≥4312 行（4608 只是几何放行，非实机 fit）。 `docs/model_spec.md:217–237`、`f7d34e6:control/ledger/L14-hip-vit-sub200ms.json:102–153` |
| **hy_v4 / 工具** | 用 checkpoint `chat_template.jinja`，不二次加 BOS：start/middle/end/pad=120000/120001/120025/120002；think 120029/120030 不标 special，`high/no_think` 必须同值驱动模板和 parser。Hy4 工具用带 `:opensource` 的 `tool_calls/tool_call/arg_key/arg_value`，**无 `<tool_sep>`**；arguments 在渲染前须是对象，调用/结果 ID 严格双射。路由层限制 user 才可带媒体（不能借模板守卫）。目标合约：两协议共一事务，visible text 的 stop 与分片无关；完整工具全批 + natural EOS + native `done` 前 **不发任何 tool start/ID/args**；断流不执行，取消/失败不发布 tip。Messages 版本、签名回放、URL allowlist 见 Wave 11；参考 SDK 通过不等于原生入口。 `docs/research/R1-wave2-systems.md:104–131`、`docs/research/R1-wave11-anthropic-and-coldaudit.md:17–75` |

### oak-direct 的隔离与预算

| 关口 | 现场执行规则 |
|---|---|
| **PCIe / 两卡** | RX 9070 XT 16 GiB（gfx1201/Wave32），板卡接口规格不是本机链路：历史 **Gen4×4**，H2D/D2H **6.5056/6.5624 GB/s**；Radeon VII 16 GiB（gfx906/Wave64）历史 **Gen3×16**，**14.1751/14.2759 GB/s**。L1 单卡、单方向 64 MiB pinned 同步复制，非并发带宽；无已证直连 P2P，继续把 RAM 冷专家留 AVX2。历史 BDF `0000:25:00.0` / `0000:2f:00.0` 只供对照；核实 negotiated speed/width、BDF↔HIP/角色，不固定 ordinal、不改 BIOS/BAR。 `control/ledger/L1-memory-tier-loader.json:23–31,45–48`、`docs/research/R1-wave3-pcie-and-serving.md:13–42` |
| **3900X / RAS** | 12C/24T、4×16 MiB L3；历史 SMT 为 `i↔i+12`。固定真实 W4 输入的分歧随核心 9/11 对应逻辑 CPU（含 21/23）而非 worker 编号，**不是已诊断硅坏或 MCE 因果**。重核本 boot 在线集合、APIC/SMT/L3，恢复默认候选 **9 物理核** `0-8,12-20`；签收后才试 10 核 `0-8,10,12-20,22`。外层 cpuset 约束 loader、monitor、OMP、HTTP/native **全部 TID**；再设实际 9/10 OMP places/threads。记录前一 boot 与本 boot RAS（APIC、Bank/STATUS/IPID/ADDR/SYND、EDAC/AER/NVMe/GPU reset），缺日志不判无错；有未解释 MCE/UE、9 核仍错、硬件 latch 或遥测不全则停止，不降级全核/自动解锁。 `docs/research/R1-wave8-core911-and-al-audit.md:15–71` |
| **60 GiB RAM / 57 GiB cap** | **57 GiB=61,203,283,968 B 是上限，不是许可额度。** 预先用实际 MemAvailable−OS margin、所有祖先 `memory.max-current` 和本树限额的最小值扣完整增量峰值；包括 aligned arena、页表/栈、pinned IO/DMA、KV、路由、DFly、HTTP/Vision。读回有效 cgroup `cpuset.cpus.effective`、`memory.current/peak/events`；`MemoryHigh<MemoryMax≤57 GiB`、无 swap，压力先拒绝/排空，硬限是末道不是 fit 证明。L12 `9462a9f` 有 57 GiB charge 和异步 credit ring；主线 **A0** target 仍用默认 `host_limit=SIZE_MAX`、同步切片 loader，无旧 cgroup/异步 A/B 闸。新 **B25** `reserve_split` 另设 57 GiB cap、≥2.5 GiB host reserve，READY 前复查双卡 ≥768 MiB、RAM available ≥2 GiB；**不是 A0 已修**，也不是整树上限。L15 独立 target 的 57 GiB+192 MiB runtime charge 同样不能借给 A0。没有经实测核准的外层预算/隔离，主线冷装 **BLOCKED**。 `47f1e1a:engine/core/tier_loader.hpp:109–118`、`47f1e1a:engine/target/layout.hpp:62–94`、`47f1e1a:engine/target/main.cpp:235–270,290–304`、`aff22bd:engine/target/main.cpp:299–307` |
| **VRAM / 温度 / 唯一 owner** | 两卡都以 `min(HIP free, sysfs total−used)` 扣每卡 reserve/运行时工作区，load 后与 READY 前再核；300 多 MiB arena 不等于整进程峰值。温度按 BDF→hwmon label 读 edge/junction/显存可用通道、报警与毫摄氏单位，使用现场签收阈值与驱动 crit 更保守者；起步采样建议 1 s、5 s 新鲜度、连续 60 s 回落才接单，不编造板卡 °C 上限。唯一锁用 Charter 的 `/mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py`，锁前/锁内各查两卡 idle（现脚本恰好两卡、各 <3072 MiB、busy ≤30%），**idle 不是温度/RAS 或充足 VRAM 证明**。锁内 30 s 包括装载，外层另限等待与排空；停不下来先 latch，不开下一 owner。 `CHARTER.md:25`、`engine/core/gpu_idle.sh:1–23`、`docs/research/R1-wave10-client-handoff-ops.md:226–229` |
| **NVMe / OS** | /mnt/z RAID0，历史 no swap；先查挂载/设备/运行时 ABI（项目 ROCm 路径 `/mnt/z/aiproject/qwen4-infra2/rocm102`，不是离线 HIP headers 所证明的原生链接）。保持 Engram O_DIRECT 小读与 guard：L1 64 rows p50 611 µs（另一有盘活动的复测约 3.22 ms），冷装 88.765 GB/21.706 s 也只是 L1 旧布局。用实际 read bytes、峰值/RAS 分辨争用，不在计时窗扫全表或重哈整份模型，不用恢复脚本写配置/强推。 `CHARTER.md:6–14`、`control/ledger/L1-memory-tier-loader.json:14–48` |

**L17 刚合入，不改变这张恢复表的控制组。** B25 的 0–24 层在 GPU0、25–41 层在 VII；owner-local hot + CPU cold，独立的 tail embedding/head/DFly。可选 cascade 只屏蔽验证候选，最终 exact 路径才提交 token/状态。台账的 **164→86 data legs** 与 proxy **4 B D2H mask** 来自 host 模拟（不是物理 DMA bytes/吞吐，4 B 也不是整轮流量）。B25/cascade 另签 A0/B25 × off/on 的同输入对拍、实际驻留/两卡余量与完整墙时，900 秒内不顺手启用。 `47f1e1a:control/ledger/L17-vram-cascade-and-b25.json:7–39`。

## 3. L14：保留 FP32 的最小 gfx1201 WMMA 路径

### 3.1 先把 80/250 ms 的账算清

用 L14 实际算子，不借语言主干 FLOP。封稿时 `47f1e1a:control/briefs/L19-vit-wmma-and-engram-prefetch.md` 只立项，未交付 WMMA 或 Engram 预取效果。设 `N=(side/16)^2, D=1152, I=4304, L=27, H=16, d=72`，FMA=2 FLOP：

- patch / projector：`2N(768D) + 2(N/4)(4D×4608 + 4608×3072)`；层内线性：`2LN(4D²+2DI)`。
- 每张图全注意力 QK 和 PV：`4LN²Hd`。首版 WMMA 的 head 轴补至 80：QK 的 K 和 PV 的输出通道均按 80 算，**缩放仍是 1/√72**。头 padding 不改变 patch/词元数；两规格的 N 可整分 16，不计其他 tile 尾、归约、拷贝、驱动/调度。
- 用 AMD 的**稠密 FP16 矩阵 195 TFLOP/s**作为半精度乐观的预算（不是本机 BF16 实测）；向量 FP32 48.7 TFLOP/s；389 TFLOP/s 的 FP16 项需结构化稀疏，不能给稠密 ViT。同一规格的原生 dense FP8 矩阵峰是另一条路径，不能当作 BF16。

| 输入 | patches / 交给语言的媒体特征 | 有效 / d80 执行 TFLOP | FP32 向量 / 理想无 padding 的 WMMA 下限 | d80 稠密 WMMA 下限 / 假定 80% 峰的纯算术 |
|---|---:|---:|---:|---:|
| 1024² | 4096 / 1056 | 5.535 / 5.766 | 113.65 / 28.38 ms | **29.57 / 36.96 ms** |
| 2048² | 16384 / 4160 | 47.187 / 50.897 | 968.92 / 241.98 ms | **261.01 / 326.27 ms** |

**2K：** 原有效算术 200/250 ms 分别要 **235.93/188.75 TFLOP/s**；即使去掉 padding，250 ms 仍须约 **97%** 峰值并只剩 8 ms 给其他开销。d80 在 250 ms 要 **203.59 TFLOP/s**，已经超峰。发布不许以该半精度方案承诺 200–250 ms。若 250 ms 是硬需求，另立精度与质量项目：例如仅让 attention 走有缩放的 FP8 WMMA、线性保留 16-bit，理想相加约 `13.79/195 + 37.11/389 ≈ 166 ms`，仍没算转换、softmax、驻留与实机效率，**也没有 FP8 parity**；不能默开 2:4 裁权重或用局部 attention 伪装原模型。

**1K：** 纯算术达 80 ms 需 d80 **72.08 TFLOP/s**；若给其他阶段 15 ms，矩阵需 ≥88.72 TFLOP/s（规划值）。但 L14 每个 encode 上传 **933,258,720 B**：embedding 39,522,816 + 27×30,479,008 + 两 projector 42,478,848/28,323,840，和固定台账相等。9070 XT 上约 **143.45 ms**（Gen4×4 线速也要 **118.48 ms**）；copy/compute 再重叠也不可能小于上传本身。先用单设备**预驻留**的暖态 profile 争取 80 ms：约 0.869 GiB 权重需单独预约、按 checkpoint/精度/设备及 epoch 管理，约相当于 256 个专家 slot 的 payload，不能无预算从文本常驻挪出或重复记两套权重。部分驻留若沿用实测速率，仅让 upload 低于 80 ms 就须省上传 >412.8 MB，尚未计首尾不可重叠。资源闸不通过就保留慢的 bounded banks/明确拒绝 SLA；**不隐式降分辨率**。

**记三段时间**：设备区间（含 bank event 等待）→ encoder wall（实际 CPU pack/冷或暖 H2D、patch 与 feature copy、同步/销毁）→ HTTP 首可见 token（另含模板、iHC、语言 prefill）。现在 2K 的 FP32 patches H2D 与 merged D2H **各 50,331,648 B**，按隔离速率约 **7.74/7.67 ms**；newline 在 host 加入后是 51,118,080 B，若再回 GPU0 scatter 也要计。device-resident scatter 是后续 ABI 优化，不是首版实现或现有 RTT。物理平均吞吐不是这些时间之和的实测。证据：`f7d34e6:control/ledger/L14-hip-vit-sub200ms.json:102–153`、`c959fec:engine/vision/vit_schedule.hpp:42–129`、`c959fec:engine/vision/vit_hip.hip:207–280`、[AMD 规格][sku]。

### 3.2 改三个算子点，不改模型合同

1. **先接线性。** 在 `c959fec:engine/vision/vit_hip.hip:13–61,260–265` 的 `Device::linear` 加显式模式 `f32`（默认）/`wmma_bf16`/`wmma_f16`，不改首次公开 Request ABI；不满足选卡、编译 wave32 或 profile 闸就保留 scalar FP32，gfx906 仍走原路径。先用 16×16×16 单 wave tile 做对照；正确后 4 waves/CTA（128 lanes），CTA 64×64 with Kstep=32、每 wave 32×32 四个 accumulator fragments；两组 A/B LDS ping-pong 原始约 16 KiB（另算 skew/对齐）。A=`x[M,K]`，B 的物理存储使用现有 `W[N,K]`，按 K 连续矢量读，无需先全局转置权重；完整 wave 参与，边缘 load 置 0，store mask 不写越界。保留 FP32 accumulate、bias、residual、exact GELU 和 norm；先融合已有 add/GELU epilogue，不重写调度或做 split-K atomic。patch 768→1152、Q/K/V/O 1152→1152、MLP 1152↔4304、projector 4608→4608→3072 都可用这条模板。仅换线性不能消掉 FP32 attention 的 ~33.40 TFLOP。Kstep=32 的 4304 尾部只剩 16，LDS 零补并跳过第二个全空 K fragment；保留 checkpoint 的物理 stride 和 ≤16 B 对齐的已证加载，不能把 down 权重原位扩为 K=4320：奇数 bank 只余 96 B，单 down 就会多 36,864 B。
2. **64/72/80 不能混。** 在现 `sdpa`（`c959fec:engine/vision/vit_hip.hip:129–202,279–281`）旁加 half QK/PV 流式内核：最小原型每 wave 16 queries×32 keys，两 16-key score tile；16 头独立，用旧图全局有效位置集合。K,V 由 FP32 linear epilogue 直接写半精度布局 `[head][pos][80]`（stride 80、全局 pos 含当前 tile 起点），d≥72 字面 +0；Q 只 cast 当前 tile。保留现两遍原输入 LN 的顺序：必须先为**所有行**写完 K/V，才允许按行块算 Q 和覆盖残差。K 连续加载；PV 的 V 作为 `V[key,channel]`，在 LDS 转置成按 key 连续的 B fragment，不能把物理 row stride 当成 WMMA 寄存器布局。score 在小 LDS tile 或寄存器，padding key mask **−∞**（不能仅写零 logits）；invalid query 不 store，所有 lane 到 barrier。每 tile 用 FP32：
   `m'=max(m,max(s)); a=exp(m-m'); p=exp(s-m'); l'=a·l+sum(p); O'=a·O+P16·V16`，最后 `O/l`。初始 `m=-∞,l=0,O=0`；全屏蔽 tile 跳过，本行无有效 keys 不归一化。只为第二次 WMMA 将**未归一化**的 p 做 RNE pack；分母、max、旧 O 重标定与 accumulator 保持 FP32，分母不用被舍入的 p，记录偏差而不是声称位相等。不全局物化 score/P（2K 全 FP32 logits 单层就 16 GiB）。保留 FP32 LayerNorm mean/var（eps 1e-5）、perceive RMS、pos 插值和 exact GELU；不要引入 FTZ/fast-math 作为通过条件。
3. **不加整图临时副本。** 保留现 `vit_schedule.hpp` 的两 bank、单 owner/两 stream 和 `tile=2048`。2K 旧 arena **344,145,920 B = 328.203 MiB**：bank 42,478,848 + 30,479,104（256 B 对齐），x/K/V 226,492,416，tile 44,695,552；1024² 的同公式 arena 是 **174,276,608 B**。另有 72,957,952 B host pinned banks，服务还需读盘 bounce、驱动、语言与另一张卡。K/V 可在原两个 FP32 span 内写 packed `N×16×80×2`（2K 每份 41,943,040 B）；**不立即缩短两个 span**，projector 后续各自重用 `(N/4)×4608` 个 float。Q/激活转换优先走 tile/LDS，不同时养 FP32 与 half 的整图 K/V，不分配 score 矩阵。新增 layout 有不同别名/stride 时重算 bytes 与 live reserve，先检 ≤350 MiB arena 再分配；不能拿理论净省显存直接加专家。bank 的 H2D `ready` 与 compute `retired` 仍保护 host 和 device reuse；在安全边界响应取消，stream/event 无法证明排空时退休 worker 且停止新 owner，不能继续复用 pinned 指针。暖态常驻权重是另开模式，保持单 owner 与按 epoch 失效。 `c959fec:engine/vision/vit_hip.hpp:10–37`、`c959fec:engine/vision/vit_schedule.hpp:42–129`、`c959fec:engine/vision/vit_hip.hip:207–249`。

**gfx12 片段，按数学坐标写（不搬 RDNA3 interleaved store）：**

```text
lane = 0..31; c = lane & 15; h = 8*(lane >> 4); e = 0..7
Afrag[e] = A[m0+c, k0+h+e]
Bfrag[e] = W[n0+c, k0+h+e]                 # 数学 B[K,N] 的转置存储
acc = wmma_f32_16x16x16_*_w32_gfx12(Afrag, Bfrag, acc)
D[m0+h+e, n0+c] = epilogue_FP32(acc[e])
```

用 `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`（Clang 19.1.7 的 `v8short,v8short,v8float→v8float`，BF16 位容器而非数值 short 转换）或 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`（`v8half,v8half,v8float→v8float`）。沿用已有 `engine/runtime/draft_wmma.hpp:80–112` 的 gfx1201 编译隔离、但补全 ViT 的 16 行/store mask。锁定实际 HIP/Clang 签名、wave32/code object，反汇编验证 `v_wmma_f32_16x16x16_{bf16,f16}` 与无静默 FP32 fallback；不要用 FP16 accumulator 示例或 `cvt_pkrtz` 替代 RNE。BF16 权重原位打包；FP16 另作明确的 RNE 转换和有限/范围/次正规对照，不能把 BF16 bits 当 half。 [AMD 片段与内建][builtins] · [GPUOpen][wmma] · [固定 Clang 声明][clang]。

### 3.3 通过门：先数值，再预算，然后才测时

- **离线**：本轮复算 L14 账本的 FLOP、BF16 字节和 256 B bank 对齐；非对称 A/B、非零 C、m/n 尾块和 d72 padding 的 3 个 CPU 片段镜像精确通过，3 个 RDNA3 式错误 store 对照都被检出。FP64 验证带 37 keys/16-key tile 的在线公式（max abs 3.89e−16），并未证实际 FP32 WMMA 精度。下一步在签收工具链编译两个 arch、看 ISA/寄存器 spill/LDS/实际 wave32。这不是本轮已做的 native link。
- **数值**：原 FP32 仍跑 L0/L11 同 profile；逐单 op 的 cast 后 CPU GEMM（含 bias/尾块）对照，再做 64×96、256×288、1024²、2048² 的 patch/pos、V0、V26、features/newline、iHC、M‑RoPE、首/后续语言 logits；校验 finite、逐元素 abs/逐行 rel‑L2，数值近零和 ordered top‑k 各有门。L14 默认 HIP gate **max abs ≤1e−2 / max row rel‑L2 ≤2e−4**，确切 hash 用同环境 FP32 strict fixture；半精度 cast 后不保证 bitwise。不得放宽阈值把换精度宣告通过；任一阶段/shape 失败，保持/回退该 profile 到 FP32、再查首差或单独审查 FP16 方案。给非常量色图、矩形、真实模型输出、padding/极值/取消负对照。 `c959fec:engine/vision/test_hip.py:248–293`。
- **性能**：签收同 checkpoint、几何与数值 profile 后，在 9070 XT 的冷态与暖态分别记 wall p50/p95、每阶段 GPU events、H2D/page-read bytes、实测频率、spill、physical/HIP 双卡峰及 RAM/cgroup；建议出窗 ≥30 个独立 turns、无一次异常，1K 暖态用 **p95<80 ms** 作为待验门。两卡 parity 分开签，VII 不跑 gfx12。2K 先据测得的矩阵/带宽定位差距，不提交“实测 200–250 ms”；大图语义、FP8 及跨卡放置另审批。

## 4. 授权现场：900 秒恢复与验证

**这是分诊，不是全量认证。** T0 是本次复机首次拿到授权控制台的单调时间。严格按表推进；前一 owner 确认排空可提前前进，不借后续时间，T0+840 后只清理。挂载/驱动不就绪也不重置 T0。没有任何一行要求现场 build、fetch、推送或修改驱动/BIOS。

**T0 之前预置的 manifest**：每个 case 固定 source SHA、bin/.so SHA 与 **已链接**的 ROCm ABI、可执行绝对路径/对应 Python tree、合格的 CPU mask 与控制器、checkpoint/index/tokenizer/template、唯一 owner map、短输入、同 profile 金标、可判定输出和阶段 wall/cleanup 预算；签收预置路径和输出目录。先在离线核大权重，不在窗口重哈 200 GiB。以下大写变量是这些**已签收工件**，不是建议猜造的文件；`SITE_CHECK` 是现场预先审查的只读检查入口（成功才返回 0），至少验证 cgroup/cpuset、物理热/RAS 新鲜度、预算和维护锁存，不是仓库现成工具。外层 supervisor 必须有**绝对阶段 deadline**，能管进程树、锁等待、READY 和排空。没有它或脚本无法证明余下时间够，整项 BLOCKED。

| 自 T0 起 | 按顺序调用下方命令 | 只有得到这些结果才签 PASS |
|---|---|---|
| **0–120 s** | **G**：收本/前一 boot RAS、CPU/SMT/L3、BDF/PCIe、RAM/cgroup、温度、挂载、manifest，确认上一 owner 排空。 | 仅在站点守卫和管理员审阅都通过后启动；未知/失效即停在 G，不默认为健康。 |
| **120–230 s** | **A / L12+L10**：一次短 W4 cold load + `check 9` serial/adaptive。另一次 L12 sync A/B 仅在固定版同布局、工件和时间都齐时。只有 main/L13 工件则先经外部 cap 闸，只报切片 loader 与 L10。 | 完整逐 token greedies、verify counters、有限 logits/峰值；没发生 K>1 不算 K8。L12 的 charge/async 与 main 的 payload/load_s 分开记，不把请求对齐字节当 SSD 物理读量。 |
| **230–330 s** | **B / L8+L12**：签收的真实权重 L8 parity、panel m=1/multi fixture；可选单独跑 L12 CPU correctness。 | 原专家唯一 owner、无 padding 重算、有限/确定且 gold/ordered Top‑5；未覆盖 panel 就标 BLOCKED，不能依赖旧 hot-only pilot。L12 的真实大 U/质量/并发性能不在这次合成 smoke 签过。 |
| **330–455 s** | **C / L9+L13**：预建小 L9 独立 prefill 比尾行；L13 在同 Context 真走 FP32 bulk→append→`check8`。环/多精度只用另外预建的小工件和受控预算。 | L9 实际 chunk、尾 logits；L13 post‑norm、tap/Index/Engram、verify 与实际 rollback 对拍；短容量线性不能代报环。长环必须 capacity>4096、跨 640 物理行及见证拒绝；未跨槽即未覆盖。128K/4962 slots 离线最低 MemAvailable **63,015,174,144 B**，不得放宽 57 GiB 硬闸。 |
| **455–580 s** | **D / L11+L14**：CPU 64×96 对同 profile 金标，然后 9070 XT HIP small（VII 仅另一次可安全运行）。 | 几何、阶段数值、newline、首语言 token 要分别签；CPU-only 或 hip 编译不算设备 parity。记真实 peak/时间；不塞 1K/2K SLA 和 VQA。 |
| **580–695 s** | **E / L15**：固定 B1/K1 对照→同输入预算 B2/B4；仅有命中/拒绝用例和余量才加 leaf swap。 | 实际 K8/greedy parity 及在线每轮 `budget/V_exec/commit/leaf_hit`；finite/ordered Top‑5 负例先过。等 V 不保同 MoE route；分别记有效 cold jobs/bytes、AL 和耗时，缺数据不填 0。 |
| **695–840 s** | **F / HTTP**：签收服务短 loopback Chat，条件具备才跑独立 inline 图与已实现的 Messages/HTTPS；截断/断线走确定性假 worker。 | 真 usage/成功终态与工具结果 ID，原始流错误/截断前不露工具事件、掉线不执行。当前 main Messages/图/URL 是 BLOCKED；manifest 声称支持却 404/丢图是 FAIL。 |
| **840–900 s** | **H / 排空**：停 admission，等 native ACK/drain，查看剩余进程、队列、两卡、共享锁和 RAS delta。 | 只在设备工作确实终止且进程/cgroup、锁、显存回到核准 idle 后签清理 PASS。超时且无法证明排空则维持维护锁存，不启动任何下一 owner。 |

### 命令卡（逐项放行，不顺手整块执行）

**G：在获授权的 `oak-direct` 控制台取证**。 `LOG`、`CGROUP` 是 manifest 内已创建的记录目录与有效 cgroup 路径；还要核对其祖先、所有 TID 和显卡 hwmon/RAS，不能只看这个示例的三项记录。没有保留的前一 boot 日志，记录“缺失”而不是“无错”。

~~~bash
python3 -B -c 'import time; print(time.monotonic_ns())' > "$LOG/t0_ns"
date --iso-8601=seconds > "$LOG/t0_wall"
cat /proc/sys/kernel/random/boot_id
journalctl --list-boots
journalctl -k -b -1 --no-pager
journalctl -k -b 0 --no-pager
lscpu -e=CPU,CORE,SOCKET,NODE,CACHE,ONLINE
cat /proc/meminfo /proc/swaps
for bdf in "$PCI_9070" "$PCI_VII"; do
  dev="/sys/bus/pci/devices/$bdf"
  for a in current_link_speed current_link_width mem_info_vram_total mem_info_vram_used; do
    printf '%s/%s: ' "$bdf" "$a"; cat "$dev/$a"
  done
done
for a in cpuset.cpus.effective memory.max memory.current memory.peak memory.events memory.swap.max; do
  printf '%s: ' "$a"; cat "$CGROUP/$a"
done
"$SITE_CHECK"
~~~

**唯一锁入口**（已有生产 supervisor 的受控子树内；下式检查 2 次 idle/站点 gate，单次锁内 30 s，从等待到回收由外层监督，不能嵌套 `bench.decode.live` 或 `run.sh` 的同一把锁）。 `LOCK`、`IDLE` 是实际共享 `gpu_lock.py` 与项目 `engine/core/gpu_idle.sh` 的固定绝对路径，PATH/LD_LIBRARY_PATH、OMP places 也由 manifest 提供；确认进程树和设备身份，不用一个 `taskset` 假装隔离。最新主线基线显式设 `HY4_TOPOLOGY=A0 HY4_VRAM_CASCADE=0` 并读回 load 事件，防止继承实验环境变量。退出 75/缺证是拒绝；锁内 watchdog 124 不算 PASS，必须先证明排空。

~~~bash
r1_locked() {
  "$SITE_CHECK" && ( source "$IDLE" && idle ) || return 75
  python3 "$LOCK" --owner R1-wave12 -- timeout 30s bash -c '
    "$1" || exit 75
    source "$2" && idle || exit 75
    shift 2
    exec "$@"
  ' r1-locked "$SITE_CHECK" "$IDLE" "$@"
}
~~~

**A–E**：每条只在对应窗口单独调用。 `IDS`（≤64 IDs）、`BULK_IDS`（签收的 >128 IDs）、`LC_IDS` 是已核对的 unpadded ASCII 整数数组，按 argv 展开，不 `eval`；预置输出目录与 gold，不在线做模型/金标构建。

~~~bash
# A：TEXT_TARGET 为已放行的固定 L12 或 main L13。只有固定 L12 可启下面的 sync 对照。
r1_locked env HY4_TOPOLOGY=A0 HY4_VRAM_CASCADE=0 "$TEXT_TARGET" "$MODEL" check 9 "${IDS[@]}" > "$LOG/l10.jsonl" &&
  "$PY" -B -c 'import json,sys; from pathlib import Path; from bench.decode import parse; print(json.dumps(parse(Path(sys.argv[1]).read_text(encoding="utf-8").splitlines(),int(sys.argv[2]),9,0),allow_nan=False))' "$LOG/l10.jsonl" "${#IDS[@]}"
# 固定 L12，异步默认与 sync 必须完全同布局/同输入；TRACE 也用于对照的异步 run。
r1_locked env HY4_LOAD_SYNC=1 HY4_LOAD_TRACE=1 "$L12_TARGET" "$MODEL" check 9 "${IDS[@]}" > "$LOG/l12-sync.jsonl"

# B：L8 自带定长 5-token full fixture；同 profile 已预建 raw trace 部署件。
r1_locked env HY4_EXPERT_MAP="$L8_OWNER_FILE" "$L8_TARGET" "$MODEL" parity "$L8_OUT"
"$PY" -B "$L8_TREE/engine/target/compare.py" "$L8_OUT" "$L0_FULL_NPZ" &&
  "$PY" -B -c 'import json,sys; from pathlib import Path; d=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")); assert all(d[k]["top5_ordered"]*120832==d[k]["n"] for k in ("logits","incremental","verify_vs_greedy"))' "$L8_OUT/comparison.json"
# 可选：独立 CPU correctness，不传 --bench，也不与模型进程并存。
"$L12_COLD_TEST"

# C：L9_OUT/ids.txt 有签收的 5 IDs；3+2 两块，audit=1。比 prefill.f32 尾 logits。
r1_locked "$L9_PREFILL" "$MODEL" prefill "$L9_OUT" 3 0 42 split 1 &&
  "$PY" -B -c 'import sys,numpy as n; a=n.fromfile(sys.argv[1],dtype="<f4"); b=n.load(sys.argv[2],allow_pickle=False)["logits"][-1]; assert a.shape==b.shape==(120832,) and n.isfinite([a,b]).all(); d=a.astype("f8")-b; assert n.max(n.abs(d))<=1e-2 and n.linalg.norm(d)<=5e-4*max(n.linalg.norm(b.astype("f8")),1e-30) and n.array_equal(n.argsort(-a,kind="stable")[:5],n.argsort(-b,kind="stable")[:5])' "$L9_OUT/prefill.f32" "$L9_GOLD"
r1_locked env HY4_KV=fp32 HY4_CHUNK=128 HY4_REINVEST=0 "$L13_TARGET" "$MODEL" check8 9 "${BULK_IDS[@]}" > "$LOG/l13.jsonl"

# D：L11 CPU fixture 与 .npz 对照。不把 L11 的 NPZ 直接作 L14 的参考元数据。
"$PY" -B -m engine.vision --model "$MODEL" --fixture --out "$L11_OUT/vit.npz"
"$PY" -B -m bench --out "$L11_REPORT" parity "$L0_GOLD_DIR" --case vit --candidate "$L11_OUT"
( cd "$L14_TREE" && r1_locked env HY4_VIT="$VIT_MODEL" HY4_VIT_DEVICE=0 HY4_VIT_REFERENCE="$L14_REF_NPZ" "$PY" -B -m unittest -v engine.vision.test_hip.Native.test_small )

# E：按 B1、B2、B4 顺序分别置 b，只在窗内能安全完成时调用。swap 独立见下一条。
r1_locked env HY4_LC_BEAM="$b" HY4_LC_LEAF_SWAP=0 "$L15_TARGET" "$MODEL" check8 17 "${LC_IDS[@]}" > "$LOG/l15-b$b.jsonl"
r1_locked env HY4_LC_BEAM=2 HY4_LC_LEAF_SWAP=1 "$L15_TARGET" "$MODEL" check8 17 "${LC_IDS[@]}" > "$LOG/l15-swap.jsonl"
~~~

- **输出判定**：A 用固定树的 `bench.decode.parse(lines,len(IDS),9,exit_status)` 校验计数、serial tokens 和逐轮 commit，另取有限性及峰值。B 旧 compare 只强制 Top‑5 集合，**另验两侧 finite、稳定有序 Top‑5**，以及真实 panel 的每路输出，不以日志成功替代。C 对 `prefill.f32` 的 little-endian FP32 尾行与 `gold["logits"][-1]` 同形比较（全部 finite、稳定有序 Top‑5、获签阈值）；只准同一层段对照，不把旧 `[0,4)` probe 当 42 层 logits。L13 map/order 是实际文件路径；做环另用已预置 `target MODEL serve CAPACITY` + trace fixture，不在本轮临时写工具。 `bench/decode.py:44–121,185–217`、`a110ad5:engine/target/main.cpp:203–250`、`634370b:engine/prefill/main.cpp:39–105`。
- **D/E 配置**：L14 从其 pinned tree/cwd 运行（避免 import 主线同名模块）；预建 `libhy4_vit.so` 与 **L14 CPU 格式** `L14_REF_NPZ`（`metadata.hip_device=null`、同权重、27L、64×96）须在窗前准备。VII 改签收的真实 device 选择并重核 BDF，不当成 gfx12。L15 只有同一 fixture 的 greedy 对照才为 V 的定价基线；leaf swap 必须见实际候选命中/拒绝，记录 `V_exec≤budget` 与恢复历史，未触发就另记未验。 `f7d34e6:engine/vision/test_hip.py:111–120,258–292`、`aff22bd:bench/decode.py:79–126`、`aff22bd:control/recover_oak.sh:117–155`。

**F：先由 supervisor 启动单个签收服务**（在锁与生命周期内检查 READY、限时和排空），**另一个观察终端**才向其 loopback 地址发夹具。此处 Chat 为本机 no-tools smoke；包含两个工具的正/负例在确定性回环夹具单独验，不执行工具。图片变体只能在其独立签收的源码树加 `--vision-device 0`；仅对声称实现 Messages 的构建发双版本请求，授权测试凭证通过受保护配置提供，不在命令或日志回显。断流证据用 Wave 11 的原始 bytes 判据。

~~~bash
# 服务：TEXT_SERVER_TARGET、容量和 Python path 必须来自同一联合 build。
r1_locked env HY4_TOPOLOGY=A0 HY4_VRAM_CASCADE=0 "$PY" -B -m engine.server --model "$MODEL" --target "$TEXT_SERVER_TARGET" --capacity 4096
# 观察终端：BASE 必须为本机已获准的动态 HTTP 地址。
curl -sS --noproxy '*' --max-time "$HTTP_S" -D "$LOG/models.hdr" "$BASE/v1/models" > "$LOG/models.json"
curl -sS -N --noproxy '*' --max-time "$HTTP_S" -D "$LOG/chat.hdr" \
    -H 'Content-Type: application/json' --data-binary "@$CHAT_JSON" "$BASE/v1/chat/completions" > "$LOG/chat.sse"
# 只对签收的 Messages 适配器；PROFILE 取 2023-06-01、2026-10-21 各一轮。
curl -sS -N --noproxy '*' --max-time "$HTTP_S" -D "$LOG/messages.hdr" \
    -H 'Content-Type: application/json' -H "anthropic-version: $PROFILE" \
    --header "@$MESSAGES_AUTH_HEADER" --data-binary "@$MESSAGES_JSON" "$BASE/v1/messages" > "$LOG/messages.sse"
~~~

**H：** supervisor 停接并等 ACK/drain、回收 worker/锁后，复跑 G 的双卡与 cgroup 采样，读 `cat "$CGROUP/cgroup.procs"`，并留 `journalctl -k -b 0 --since="$(< "$LOG/t0_wall")" --no-pager`。wall 只过滤日志，窗口仍用单调时钟；cgroup 已销毁时由 supervisor 证明整树已回收。每行写 `boot_id/t0_elapsed/source+binary_sha/profile/input_digest/cpu_mask/bdf/peak/first_diff/status`：PASS=该场景证据满足，FAIL=实际违背，BLOCKED=门或工件不足。明知还占 GPU/未排空不是“等待下次再试”。**不执行**会 build 的 `target/run.sh`、L9 `bench.py`、L14 `run.sh`，也不把 L15 `recover_and_verify.ps1` 默认（SSH/atomic push/远程构建）写入计时序列；`-PlanOnly` 只供另行审阅，不代替实际守卫。 `aff22bd:control/recover_and_verify.ps1:35–92`、`docs/research/R1-wave11-anthropic-and-coldaudit.md:133–181`。

**出窗后再签**：同一不可变 build 的 FP32/greedy/K8 与 L13 跨环/32K recall；L12 同 placement 真 NVMe、DMA 故障和真权重 PPL；L14 1K/2K、两卡峰值/图→语义；L15 B1/B2/B4/leaf 的 AL、cost/token、真实冷 bytes；双协议+URL→Vision→state 合流、半关闭/慢读/签名/工具回放及 24/7 值守。**优先级是安全闸恢复 → 联合数值和状态 → QoS/吞吐**，不可用历史 pilot 顶替任何一项。

## 5. 十二波留下的决定

| 波 | 以后遇到同类问题，按这条决策走 |
|---|---|
| 1 · [模型与系统](R1-web-systems.md) | 先从实际配置/布局导出 12 DSA/30 SWA 与互斥字节预算；外部框架路径和 roofline 不是真权重 oracle。 |
| 2 · [Zen 2 / Vision / 模板](R1-wave2-systems.md) | canonical g128 优先，再谈重排；视频和单图位置不同。模板不能代替媒体 admission。 |
| 3 · [PCIe 与服务](R1-wave3-pcie-and-serving.md) | 9070 XT Gen4×4 是物理约束；大 BAR 或软件开关不变通道数。别用公开 AL 定本机宽度。 |
| 4 · [prefill / HIP graph](R1-wave4-prefill-and-hipgraph.md) | 小批 AVX2，先实测 VII 的大 chunk/高复用分流；理论交叉点不做阈值，graph 先限单卡固定段。 |
| 5 · [KV / 晋升](R1-wave5-kvquant-and-promotion.md) | DSA-only Q8 和分级验证，晋升只做 RAM-backed 且尚未完成仍走 CPU；Index/Engram 不跟着压。 |
| 6 · [服务 / 冷装](R1-wave6-serving-and-load.md) | 先单请求 text wire；L1 21.706 s 与 10–13 s 目标不是同类。Engram O_DIRECT，比较同布局物理 bytes。 |
| 7 · [DFly 与 agent](R1-wave7-dfly2ms-and-agent-ux.md) | 先修完整端到端路径；历史 GPU0 H2048 draft p50 4.726 ms，不把少算宽度说成七槽达到 2.5 ms。 |
| 8 · [9/11 隔离 / AL](R1-wave8-core911-and-al-audit.md) | 异常跟 CPU 位置、先隔离再诊断。历史 L7 四例全轮 AL=64/39，不是修 post-norm 后的新值；AL 不是 tok/s。 |
| 9 · [代码审计](R1-wave9-code-audit.md) | 512 裸环、partial NaN 与仅 set Top‑5 都需负例；L10 修 post-norm/短选行，不能从源码修复推出新 AL。 |
| 10 · [handoff / ops](R1-wave10-client-handoff-ops.md) | 同 owner 的 StateLease、限流/锁存与真正端到端 wire；旧 57 GiB loader 不等于整树，且 L13 合并改变主线 loader。 |
| 11 · [双协议 / 冷专家](R1-wave11-anthropic-and-coldaudit.md) | 整批工具只在 native 成功后出；L12 合成大 U 回退先验证低 m 解包，不冒称 cache 定因；900 秒只分诊。 |
| 12 · 本手册 | gfx12 精确片段/FP32 归约；权重驻留是 1K SLA 前提、2K 超过稠密半精度路径预算；同 SHA 阶段签收才变更默认。 |

**本轮实际验证**：`907d3fa` 与 L17 合入后的 `47f1e1a` 都复跑了本地 loopback/CPU 服务 **14 通过、2 跳过**（真 tokenizer/编译 native CPU double），选定 bench **18 通过**；L14 FLOP/权重/arena 与原始台账核对，CPU 片段/在线公式如 §3.3。命令卡 Bash 语法通过，锁前拒绝、锁内 guard 拒绝、锁内 idle 拒绝和正常进入的 4 个 mock 均有判别性。L14/L15 历史独立离线证据不算本轮运行，WMMA 未 native 编译/上机，本次没有复机、仓库提交或现场改动。

## Sources

- [AMD Radeon RX 9070 XT 官方规格][sku]：时钟和密集/稀疏的不同峰值；不是现场持续性能。
- [AMD ROCm RDNA4 dense WMMA builtins][builtins]、[GPUOpen RDNA4 matrix cores][wmma]、[LLVM 19.1.7 BuiltinsAMDGPU.def][clang]：片段映射、指令与半精度容器。
- [AMD RDNA FP16 GEMM 优化文章][amdgemm]：其公开比较用 FP16 accumulator，不是本蓝图的 FP32 accumulate 性能数据。
- 本地一级证据：[L0 数值规范](../model_spec.md)、[L1 现场台账](../../control/ledger/L1-memory-tier-loader.json)、[L13 台账](../../control/ledger/L13-grand-unification-v1.json)、L14 与 L15 的固定 Git 对象和各节所列行号。现场恢复与发布边界沿用 Wave 9–11，不能跨主机套用 Wave 10 的服务配置。

[sku]: https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html
[builtins]: https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html
[wmma]: https://gpuopen.com/learn/using_matrix_core_amd_rdna4/
[clang]: https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-19.1.7/clang/include/clang/Basic/BuiltinsAMDGPU.def
[amdgemm]: https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html
