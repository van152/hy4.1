# R1 Wave 4 · Prefill 冷专家交叉点、HIP Graph 与本地验收

> 基线 `hy4-infra main@1a22a02`，含 L0–L3。只读 SSH 核对 Qwen 参考仓与 ROCm 头文件；不运行 GPU 命令、远端构建、DMA、推理或服务，不改远端。文中区分已有实测、解析/数值复算、条件推算和未来验收。GPU0 = RX 9070 XT / gfx1201；GPU1 = Radeon VII / gfx906，推算沿用 Wave 3 查实的物理槽位。

| 决策 | 依据 |
|---|---|
| **小批继续 AVX2；先用 512/1024 token/chunk 验 VII 的高复用专家，不默认全流式。** | 按 L2 m=1/8 的 W4A8 拟合和 L1 孤立 14.1751 GB/s，VII 全流的均匀模型交叉是 **B=450**；降到约 11.8 GB/s 则是 **575**。更快的 CPU 形状可把交叉推到约 **622–747**。双链理想 **254** 几乎无裕量；9070 XT 单链理想 **1183** 不在本轮 64–1024 范围。**没有本机实测 B\***。 |
| **先搭 per-device eager + pinned/event；Graph 只包单卡稳定计算段。** | Qwen 实证的是两张卡各自捕获、靠 mailbox 协调；并非跨卡 capture 通用。BLAS 预热和显式 workspace 必须先做；还要隔离可能有内部 split-K 状态的句柄。 |
| **bench 首版守正确性与可归因，不承诺性能或质量大榜。** | L3 已验证 128 Ki 装载/缓存分配与单独 draft，但不是 128 Ki TTFT，也没有本机 AL。先用 L0 同精度对拍，再跑真实四类 decode、长上下文 needle、SSE 和单图 QA。 |

## 1. Prefill 交叉：把“多少 token”拆成每专家复用与输送价格

### 1.1 先对齐证据和精度

[Wave 3](R1-wave3-pcie-and-serving.md#1-pcie65-gbs-已由物理路径解释) 已确定 9070 XT 的 Gen4×4 主机路径；[L1][l1] 的十进制 H2D/D2H 分别为 **6.5056/6.5624**、**14.1751/14.2759 GB/s**，来自 64 MiB pinned buffer、每方向 16 次同步 copy。DDR4 独立顺序读 **46.4443 GB/s**、memcpy 单向 payload **20.2017 GB/s**。这不是双卡同跑、CPU+DMA 混载或大 prefill 的带宽。单 expert `W=3,649,536 B`：3,538,944 B offset-binary INT4 + 110,592 B BF16 g128 scales；三个 1536×1536 矩阵每路 `F=2×3×1536²=14,155,776` 逻辑 FLOP，不含 QDQ、SwiGLU、scale、router、归约或同步。

| [L2 W4A8][l2]，已有单层合成 route | AVX2 in place | GPU0 串行 copy + compute | GPU1 串行 copy + compute |
|---|---:|---:|---:|
| K=1, U=16，m=1 | 1.354 ms | 9.209 ms（6.80×） | 5.281 ms（3.90×） |
| K=8, U=115，低重合 | 9.804 ms | 67.694 ms（6.90×） | 36.671 ms（3.74×） |
| K=8, U=16，全部重合 m=8 | 2.838 ms | 9.470 ms（3.34×） | 6.592 ms（2.32×） |

因此 “6–10×” 不能套两张卡或所有路由。L2 的 GPU 路径 **copy 与计算在同一 stream**，每唯一 expert 上传一次；用的是对专家数组 `hipHostRegisterDefault`。L1 独立 DMA 用的是 `hipHostMallocPortable`。同为 W4A8 口径：动态 E4M3FN activation QDQ、FP32 accumulate；[CPU dot 与 dispatch](../../engine/kernels/moe_avx2.cpp#L52-L106) 和 [GPU dot 与 dispatch](../../engine/kernels/moe.hip#L8-L79) 都用 1/2/4/8 微块，3 与 5–7 会实际计算 padding 路由；[Plan](../../engine/kernels/moe.hpp#L9-L46) **拒绝 B>8**。没有 m>8 实测，也没有现成 WMMA/高-m grouped GEMM。不能靠把 512 行切成 64 次全层 K=8 复刻所需的 expert 复用。[L2 测速路径](../../engine/kernels/bench_moe.cpp#L79-L153)

**算力的口径要改。** AMD 发布资料给 Radeon VII 3840 SP、最高 1.8 GHz；`3840×2×1.75 GHz` 得约 **13.44 TFLOP/s FP32 向量**（按厂商 up-to 1.8 GHz 则 13.82），不是已核实的 FP16 GEMM 吞吐。gfx906 的 [ISA 文档][vegaisa] 有 `v_dot2_f32_f16`，可探索 FP16 配对乘、FP32 累加；无 gfx1201 的 WMMA 路径，不能套其 tile。RX 9070 XT [AMD 标称][rx] **48.7 TFLOP/s FP32/FP16 向量、195 TFLOP/s dense FP16 matrix**；不要用结构稀疏峰值或 INT4 峰值代表此混精度路径。以下 13.4 若代入只作**假设有效算力**，不是实机数据。FP16 GEMM 若要走快路，仍只搬 packed+scale；可试将 INT4 code 和未缩放的 E4M3FN code 分别以 FP16 精确表达，分组用 FP32 accumulate，再按参考施加输入/权重 scale。改缩放或舍入顺序可能改 logits，必须单列对拍；不能把用 INT8 Q8 的近似版冒充同一 W4A8，也不把 FP16 展开后再跨 PCIe（权重 payload 变 **13.5 MiB/expert**，约 3.88×）。[Radeon VII 发布资料][viicard]

### 1.2 交叉式与可复算数值

设 `B` 为一次按层聚合的 prefill token 数，`m_e` 为 expert e 收到的行数，`U_c=Σ 1[m_e>0]`、`N_c=Σm_e` 只统计 **RAM 冷专家**。相同专家一次读取前提下，冷字节为 `W·U_c`，算术为 `F·N_c`，强度 **3.8788·m_e FLOP/B**。均匀独立 token、每 token 16/512 不放回选专家时，固定专家 `m_e ~ Binomial(B,1/32)`。令 `q_B=1−(31/32)^B`；C 个冷专家的 `E[U_c]=C q_B`；已触及条件均值 `m̄=(B/32)/q_B`，不是所有已触及专家都有这个 m。实际按 `hist(m_e)` 下单：例如 C=396 的均匀示例，B=256 仍预期约 **6.2** 个冷专家有 m≥15，在 B=512 则约 **251.6** 个；这两个数字不是真实路由。

1. **CPU 拟合**（非单核时间）：从 L2 `1353.569/16`（m=1）和 `2837.877/16`（m=8），得归一化 `c(m)=a+s·m`，`a=71.3453125 µs`、`s=13.25275 µs/route`。成组 `T_CPU=a·U_c+s·N_c`。这已含权重/核心/量化等，**不再另加 DDR read**。m>8 仅外推；整 expert 超出单核 cache，应按同一 CCX 的 packed stripe 复用，确认没有每 8 行重读。作为更快 CPU 对照，用 `max(W/(1000·46.4443),s·m)`（DDR 78.58 µs，并假定更多重叠），也不是实测。更慢 CPU、重复 DDR 或较快 panel 会重写交叉点。[R2 已核实的 m≤8 拟合与挡位](R2-wave3-topology-and-spec.md#22-同口径-l2-w4a8-拟合m18)
2. **双缓冲 GPU 模型**：`p_g=W/(1000·R_g) µs`，其中 `R_g` 是有效十进制 H2D GB/s；`γ_g=F/(10^6·P_g) µs/route`，`P_g` 是计入 dequant、QDQ/SwiGLU、局部归约与 padding 的逻辑有效 TFLOP/s（或直接记录实测计算时间）。均一 m、足够 panel 稳态成本 `g_g(m)=δ_g+max(p_g,γ_g·m)`；`δ_g` 是尚未隐藏的 overhead 的每 expert 折算。对分配到 g 的不同 m，先分别加 copy 与 compute 工作，再用下节的队列，而不是每个 expert 独立加两个串行时间。用独立 DMA 假设的 `δ=0` 是乐观下界，不是实时速率。
3. **解不等式**：GPU 胜过 CPU 需要同时满足 `m > (p_g+δ_g−a)/s` 和 `(s−γ_g)·m > δ_g−a`（GPU 若极慢，第二式可变成 *m 的上限*，甚至没有任何交叉）。在纯 copy 约束、均匀模型下，`B*_model=min{B∈正整数: m̄(B)>(p_g+δ_g−a)/s}`。双卡只有在**分派不重叠专家、独立拷贝、GPU compute 足够、无额外同步**时才可用名义 `R0+R1=20.6807`、VII:9070 按 **68.5:31.5** 的 bytes 分摊作为同层流量下限，不是实测合带宽。真实 B* 必须对同一批已知路由、同等精度和背景负载完成 A/B；若 1024 内都不赢，明确记 “>1024 或在此配置无交叉”，不要插值出一个实机常数。

| 假设的 copy 路径（δ=0，GPU 计算不暴露） | µs/冷 expert | 仿射 CPU：m 严格大于 | 均匀模型首个 B（仿射 / 快 CPU） | 在规定 grid 上先试 |
|---|---:|---:|---:|---|
| VII 独跑 14.1751 GB/s | 257.46 | 14.04 | **450 / 622** | 512 / 1024 |
| 9070 XT 独跑 6.5056 GB/s | 560.98 | 36.95 | **1183 / 1355** | 无全流胜点；1024 内只看实测高 m 尾或并行余量 |
| 两卡独跑速率之和 20.6807 GB/s | 176.47 | 7.93 | **254 / 427** | 256 是极限对照；512 才有实测价值 |
| VII 若只有 11.8 GB/s | 309.28 | 17.95 | **575 / 747** | 1024 |
| 双卡若合计 18.07 GB/s | 201.97 | 9.86 | **316 / 488** | 512 |

11.8 / 18.07 是敏感性输入：L2 K8/U115 用“同设备串行 copy+compute 减 resident compute”的差额反推 **约 11.81 / 6.27 GB/s**，只作代理（两段测量的驻留、计时重复等不同），**不是**本机已测 copy-only 或并发带宽。

| chunk B | 预计触及 / 全部 512 | 已触及 m̄ | 仿射 CPU µs/冷 expert | C=396 时 CPU / VII copy floor / 双卡 copy floor，ms/层 | VII / 9070 要到 copy-bound 的有效 TFLOP/s |
|---|---:|---:|---:|---:|---:|
| 64 | 444.88 | 2.30 | 101.85 | 35.05 / 88.59 / 60.72 | 0.13 / 0.06 |
| 128 | 503.20 | 4.07 | 125.28 | 48.76 / 100.20 / 68.68 | 0.22 / 0.10 |
| 256 | 511.85 | 8.00 | 177.40 | 70.23 / 101.92 / 69.86 | 0.44 / 0.20 |
| 512 | 512.00 | 16.00 | 283.39 | 112.22 / 101.95 / 69.88 | 0.88 / 0.40 |
| 1024 | 512.00 | 32.00 | 495.43 | 196.19 / 101.95 / 69.88 | 1.76 / 0.81 |

表用的是期望阶段负载，不是随机 makespan 的期望；C=396 来自 **L3 128 Ki** 规划，只比较同一冷集，不计 resident expert、shared FFN 或其它层段。B=512 时 VII 需至少约 **12.88 GB/s** 才能在不计其它费用时赢此 CPU 拟合，空载只给 **25.93 µs/expert** 的余量。B=256 双卡乐观余量约 **0.93 µs/expert**，不要上线常开。举例：VII 若有效 `P=13.4`，m=16/32 计算只需 **16.90/33.80 µs**；若 P=1.0，则 **226.49/452.98 µs**，m=32 已 compute-bound；若 P=0.8，则 m=32 **566.23 µs**，反而输给 CPU 拟合。FP16 峰值再高也不会降低单卡的 `W/R_g`。

### 1.3 执行计划与判胜实验

- **按专家在层上排，而不是按 chunk 硬切所有 RAM expert。** 冷专家默认 Zen 2 CCX 亲和、stripe 一次，加速 m=8→16/32 的真实重用；resident 先做。拿 real route 的每 expert `m_e`、`bytes`、`t_compute` 和各站 backlog，优先试 VII 高 m 的一部分，GPU0 只吃实测有余量的 tail（与 owner 的 attention/shared/常驻 MoE 竞争同一算力）。每个专家整个 packed panel 给一个执行站，勿复制给两卡。比较的是 `max(CPU, GPU0 既有+新增, GPU1 既有+新增, 其它就绪时间)` 加真实 merge 和依赖，**不是**“每个 m 未跨阈值便绝不能 offload”：用空闲 station 分担可降低整层尾。冻结 local/peer placement 与 route 比一遍，再单独比较各自最优 placement。
- **两套 host/device slot、两个 stream、按事件流转。** copy stream 用槽 i%2 上传第 i 组 packed expert，record `upload_done(i)`；compute stream wait 后执行对应 experts（只对有效 routes 做 QDQ、gate/up→down），`consume_done(i)` 后才可覆盖该 VRAM weight slot；CPU host 槽可在其 DMA 完成后复用，结果缓冲另做 lease。设 `R_i` 为实际 router、staging 和相关输入就绪时刻，`H_i,G_i` 是每组 DMA/计算耗时：`finishH_i=H_i+max(R_i,finishH_(i−1),finishG_(i−2))`，`finishG_i=G_i+max(finishH_i,finishG_(i−1))`（空前驱为 0，输入若分开就绪另加依赖）。等长 n 组为 `H+G+(n−1)max(H,G)`，不是 0 fill/drain；与 resident work、返回和共享 DDR 必须加边或测混载。主机 RAM 若走 CPU bounce，有源读、pinned 写、DMA 读三个物理方向的内存流；不可注册几十 GiB 内存换曲线，也不假定 CPU 打包一定能喂满两链。少量长期 pinned arena，批量连续 2/4/8 expert 起测，比较真实 scatter/gather 与直接注册小有界窗口。
- **核算出入与容量。** 单个 `2 slots × 4 experts` 的 packed arena **27.84 MiB/device**（host buffers 另计）。B=1024 若沿 L2 对全量 route 同时留 FP32 mid+part，`2×B×16×1536×4` 已 **192 MiB/device**；不要三站全复制。用 compact route list、按 expert/wave 切 scratch；只向所需设备发送每个 latent token 一次，按 slot 记回写，再做固定可对拍的归约；归约次序改变需重过 logits/parity。以完整 FP32 latent batch 的往返为例，B=512、无 P2P 的四段 PCIe 有效线速合约 **1.41 ms/层**，未含路由和调度；实际按去重后的 `bytes` 计。L3 128 Ki 实载后剩余物理约 **684 / 651 MiB**、可用 RAM **2296 MiB**，原规划 workspace **384 / 256 MiB**，不把已预留与剩余重复消费；Graph、ViT、并发和 staging 都要纳入同一峰值。[L3 容量与 KV][l3]
- **Engram AIO 利用已知 prompt，MoE 不猜下一层 router。** L3 已有四个独立 worker 与 hash 通过；64 行 hash→ready p50 **488 µs**，含四站 residual **1.23 ms** 是既有短样本，不可乘 B。L3 `Worker` 仅一个 result/future，下一次 `prefetch` 会等旧 worker；`apply` 还在 host 等旧 staging event 并共用 device scratch（[提交/读取](../../engine/runtime/engram.cpp#L125-L150) · [residual](../../engine/runtime/residual.hip#L83-L105)）。长 prefill 需把 request/chunk/layer/epoch 的 slot 和 deadline 显式化：CPU 先按 token 与末两 ID 预计算 1/11/21/31 的页，去重 `(file, aligned page)`，限在途字节/页，各站 ready 后一次上传。AIO completion 与 CPU hash 不进 Graph；取消后停止投新页，让已提交 IO/DMA 排空再回收。测试纯 DMA/CPU vs AIO 混跑：模型盘一条 NVMe 与 9070 共用 X570，上行及 DDR 都可能改变优先级；若临近 Engram deadline，先压或暂停冷权重 copy，不做无界投机预读。
- **不靠 MoE 覆盖其它长前缀瓶颈。** 必须另有 causal prefill writer：当前 L3 cache 短事务和 SWA 仅 `512+8` 行、不是 B=1024 暂存。按 MLA/SWA query tile 读旧窗加本段因果前缀；只让严格较早、各含 4 token 的完整组参与 IndexPool 排名，保留 0..3 tail；用有界 score tile，不预写 512 环踩历史。L3 **实际已完成 128 Ki 分配/装载**（Wave 3 的 L1 空余不足不再等于“不能分配”），但未跑 128 Ki prefill。若每层每 chunk 都全流其触及的冷集，均匀 B=512、32/128 Ki 规划对应 **3.70/15.17 TB** H2D；即使两链持续达假想 **20.68 GB/s**，纯 copy 约 **179/733 s**（无跨 chunk 权重复用、不含其它阶段；不是本机 TTFT）。要减少长提示重扫，应把 **exact prefix 命中、热点常驻、CPU grouped 复用** 与有界 streaming 联合验证，不承诺单靠双缓冲把 128 Ki 变成秒级。
- **下一次 GPU 获准再验**：先用同层真实 packed 专家、真实或冻结 route，扫 B=64/128/256/512/1024 和固定 m=1/4/8/16/32/64；A=分块 CPU，一次权重读；B=单 VII 复制+算，单流与双缓冲；C=双卡+CPU 负载均衡；同精度、同输入、同 U/N，先独占后叠 Engram；记录 per-stage wall、同卡 event、fill/drain、各路 bytes、host memcpy/DDR proxy、`hist(m_e)`、route/gate/down 与 logits parity。最好用 AB/BA 和有限重复，只有关键路径和实机 TTFT 真下降且无 P95 ITL/容量退步才晋级。当前阈值用来**选实验**，不作为默认调度配置。

## 2. HIP Graph：先装好资源，再捕获单卡稳定段

### 2.1 源码和版本告诉我们什么

`oak-direct` 的只读头文件是 `/mnt/z/aiproject/qwen4-infra2/rocm102/include/hip/hip_version.h:6–8`（HIP **7.17.26434**，`.info/version` **10.2.0**）；下列 HIP/BLAS 7.0 文档用来说明 API 和已知行为，**不能代替**该 build/架构上的运行检查。实机头 `hip_runtime_api.h:914–936,3313–3339,8893–8939` 有 external event capture flags、可禁用 system fence 的 flag、EndCapture 错误；有符号不等于跨卡执行或者内存可见性已验证。

| 风险 | 执行合同 |
|---|---|
| **Capture 的隐式同步和 Lazy init** | 使用专属 non-blocking stream；在 begin 之前创建 stream/event、分配 device scratch 与 pinned 页/注册窗口、加载 kernel、绑定 descriptors/BLAS handle、按路径和实际 shape 预热。同步 `hipMalloc/hipFree/hipMemcpy`、`hipDeviceSynchronize`、等待捕获 stream/event、隐式 legacy default stream、冷库查表/选算法/首次 handle 不在 capture 内。HIP 文档有 async alloc/copy 例子，但 API 合法性依版本、节点/池与指针寿命；V1 不在图中分配或迁移。单线程 begin/end 同一 origin stream；`ThreadLocal`、`Global` 与 `Relaxed` 是检查范围，不是放开危险 API。遇 capture 错误终结 capture、拒绝 null/invalid graph、不安装坏 exec；未执行时可退 eager，已执行/可能写状态时先 abort/回收事务、再安全重算。[HIP 图文档][hipgraph] · [错误与捕获模式][hiphead] |
| **多流不等于多设备 capture** | 同卡需要并行分支时用事件 **fork**（主 record、支 wait）及 **join**（支 record、主 wait），全部汇回 origin，再 end。V1 跨设备只在图外走 `src graph/compute → src D2H to pinned → src 完成 → dst H2D → dst 完成 → dst graph/compute`；每次显式 device/stream，不用 default 隐序。source event 的 host query/sync 在图外，使用带 generation 的 lease；unrecorded event 的“完成”不视为数据就绪。HIP 的 `hipStreamWaitEvent` 外部事件节点与普通跨设备 wait **不能推导**两台设备可组成可重放图；要用本版本、此拓扑、两个方向做独立试验，包含重复 epoch 和 visibility 比对。需要 host/multi-agent 可见性的事件不用 `hipEventDisableSystemFence`；`hipEventDisableTiming` 不等于禁用 fence。日志用 host monotonic 或同 device event，不相减两卡时钟。[同卡 fork/join 教程][hiptutorial] · [HIP event/wait][hiphead] |
| **Pinned DMA 与 mapped polling 是两个机制** | `hipHostMalloc(Portable)` 作可复用 DMA 槽；`hipHostRegister` 为已有的 bounded 页面注册，文档指出部分平台并不实际 pin；注册和释放必须在图外，使用结束后 unregister。测试两者 H2D/D2H payload 带宽/时延和生命周期，不把 L2 注册大数组实现搬成长期 pin 整个专家库。mapped 消息需 `hipHostGetDevicePointer` 分设备确认，不能当 host VA 恒等；仅对小控制字段试 **fine-grained mapped+coherent**、同一协议的 system-scope acquire/release、cache-line 隔离、payload 完成再发布 epoch，失败有上界与退路。默认 flags 或 `volatile` 不保证 CPU/GPU 可见性；粗粒度 memory 可以 DMA 后显式同步，但不靠轮询读到。7.0 coherence 文档中的 release flags 要与实际 7.17 头核对；不能禁用 system fence 后仍把 event 当发布屏障。[注册内存 API][hiphead] · [HIP coherence][hipcoh] |
| **BLAS workspace 与并行重放** | rocBLAS 的 arena 常按 handle 管理，增长可能同步 free/alloc。创建前配置足够的 `ROCBLAS_DEVICE_MEMORY_SIZE` 或用 `rocblas_set_workspace` 绑定用户分配工作区，先验证每个设备+形状+解法所需字节、固定算法和 stream。hipBLASLt 的 `hipblasLtMatmul` 有显式 device workspace 指针+大小（7.0 头规定 **16 B 对齐**），按所选算法的目录和实测定大小，不等于前一 env 项。工作区/handle 在整个 graph exec 生命周期内有效；不同在途图/流不共用 arena 或有内部状态的 handle，尤其不能跨流并发 replay+eager 共用 split-K handle。优先禁用有争议的 split-K 解法或串行重放，按实际选解验证，别把“预分配了 workspace”当隔离证明。gfx906 自定义 Wave64/普通 GEMM 退路单列；编得过 `--offload-arch` 不代表当前 BLAS 包有该 ISA 代码对象/支持该 shape。[rocBLAS workspace][rocblas] / [绑定实现 L595][rocimpl] · [hipBLASLt API][ltapi] |
| **Graph 槽、指针与矩阵尺寸变化** | 第一版图只包同卡、同 shape 的驻留 compute（例如 L6 的 DFly 7-slot kernels）。放在 capture 外的：路由计划、Engram future、跨设备交接、申请/释放 KV、CPU sampler、发 SSE。用固定地址 staging 输入，队列中用 `live_rows`、position、路由/tail descriptors；不能把上一轮临时 host 指针或栈变量写死。图 key 含 BDF/arch、code/allocator generation、shape bucket、数值路径、slot/stream/BLAS backend；改地址需可证明的 update 或重捕获，不能边跑边改 exec/销毁。限制 graph/arena 容量，Graph 只是减少 launch 开销，不减少 W、AIO 或强依赖；冷 TTFT 要记 capture/instantiate。达到 `replays·(t_eager−t_graph)>t_build+额外预热` 才收回冷成本。 |

**两条公开故障是行动依据，不当作本机复现。** SGLang [PR #35427][sgpr] 在 ROCm 7.2.0 CI 记录首次 fallback BLAS 路径在 capture 内触发 internal/capture error；提出先预热 handle，PR 已关、**未合并**。PyTorch [#203474][blis]（2026-11-04，读取时 open）报告某些 hipBLASLt single-kernel split-K 用 **handle 自有 synchronizer** 而不是传入 workspace，重叠可能挂起或产生错误；报告提到 ROCm 7.0 在 gfx1201 等可能从 rocBLAS 进入该路径，不证明我们的 10.2 build、任一 gfx906 解法或所有 m 形状受影响。只在同 GPU 上分别验证预热、解法/Workspace、graph-only 和 graph+eager 并发，对照独立 handle 或无 split-K；不拿成功 instantiate 证明正确。

**L6 的最小切点。** [现行 `DFly::run`](../../engine/runtime/dfly.hip#L175-L205) 有逐槽 device 依赖，最后把 `Proposal` 拷至 host 并立即 `hipStreamSynchronize`。先保留 eager 对照，只捕获 fuse→5 层→LM head→7 槽 LC/argmax，cache view/最后已提交 hidden/recall 与 anchor position 按次绑定到稳定 descriptor；尾 D2H 到预分配 pinned 结构和 host wait 留在外面。不要捕获整个同步封装、不要为 Graph 去掉逐槽 logits 修正，不拿少算一个 draft slot 作为提速。单卡通过后再做两卡 segment；对 rank 互等、坏 epoch、取消/重复使用和并发 workspace 测 watchdog/输出。如失败而没有安全 drain，不自动进入同资源的下一次请求。

### 2.2 参考仓：该抄的边界与已经失败的方向

只读 `oak-direct:/mnt/z/aiproject/qwen4-infra2/main@69bc2b04ee8c5342b1a8de47e929290e55370ca1`，核对了 **HEAD=main**，`GRAVEYARD.md` blob `97bf07d9178d90b104f9b35dddca2fe66801ec5f`；下面行号是**参考仓**，不是本仓。只借机制，不移植 Qwen 的 FP16 平面、EP76/EP8、PE/Engram 语义或直接拷源码（Wave 2 未见仓级复制许可）。

| 只读证据 | 对 Hy4.1 的含义 |
|---|---|
| **确实能跑的路径**：`control/ledger/L34-ep-route-first-overlap.json:4–7,35–46` 为 PASS，ROCm 10.2、gfx1201+gfx906、T8 真实 Mix 专家单层 paired graphs。源码 `engine/runtime/model_state.cpp:283–310,662–730` 是每卡各建/实例化 graph，RAM 一段、SSD 切成两段；`engine/core/tp2_comm.hip:40–79,332–350,395–442` 用 coherent mapped pinned mailbox、相对 epoch、poll timeout、finish 后才能重写 base。 | graph 内 GPU/GPU 依赖由自有协议实现，不是 HIP 自动跨卡；可借 per-device graph/分段/生命周期。mapped 不是首版大块 weight transport；不让一个设备占满 CU 空转等另一边尚未排队的生产者。 |
| **小包可赢，大包不一定**：参考 L1 `control/ledger/L1-hw-probe-p2p.json:6–9,33–62` 两方向 P2P 不可用（初始 HIP 7.2.53210），32 KiB×40 的 mapped allreduce p50 **0.837 ms** vs pinned bounce **3.414 ms**；256 KiB 单次 mapped **153.912 µs** vs bounce **144.471 µs**。另 `engine/runtime/model_state.cpp:628–659` 在独立 draft head 线路用 graph 外的 cross-device event + pinned 回程，和双图 mailbox 不同。 | 小控制包与专家 DMA 必须分开量；这是参考仓特定路径证据，不是 `hipHostRegister` mapped polling 的通过/失败对照。固定树中未找到这两个 allocator 的轮询 A/B，也未找到具体 “HIP 7.17 跨设备 graph capture” 的验证。 |
| **实际淘汰**：`GRAVEYARD.md:21–22` 同步细粒度 TP-2 让单卡 **13.89 → 39.87 ms**，FP32 dequant inner loop 在 gfx906 只有 **104 GB/s**，host-staged EP 合并多 **5.58 ms**；`GRAVEYARD.md:28` L34 的 73.20/87.88 µs 等待并非全是空泡，传输全免费只省 **47.12/47.08 µs**。 | 先删不必要的中间拆分、打包和主机等待；远端 expert compute、dequant、route 是真成本。别把 H2D overlap 当“所有等待可去掉”。 |
| **不算赢的证据**：`GRAVEYARD.md:10,13` 图复用与 SSD 等待变化可混淆吞吐，短窗口被捕获成本淹没。L25 `control/ledger/L25-ram-engram-singlegraph-policy.json:4,212–259,271–272` 最终 **BLOCKED**；部分校准宽度成功，不是正式 RAM/SSD 端到端结论。参考 `engine/prefill/pipeline.hip:88–100` 双 pinned 槽让后续 I/O 与当前计算重叠，仍有 finish/drain。 | 报 graph 冷建图与稳态分列，固定 SSD/cache、队列与形状后才比较；保留 timeout/无回执即 fail，不将局部 replay 记作整机通过。 |

## 3. `bench/` 最小验收合同（设计；不新增框架文件）

落地只需一份 `bench/cases.jsonl`（例 ID、输入/seed 或 fixture ref、expected、caps）、一个 runner（`oracle/parity`、`direct decode`、`http client` 适配）和 `bench/out/<run-id>/` 的结果/精简 trace。**仅命名未来接口**；当前 `main` 的 L4 target、L5 真 route/AL 和 server 还未交付，不把下表当已跑或当可从现状直接调用的 CLI。三档：`quick` 选两三个短金样/协议 stub；`local` 含 12 条实 prompt 与单图两次对照；`long` 独立批准窗口跑 32/128 Ki 和冷/热对照。GPU/长锁按项目政策；超过现有 watchdog 就登记 BLOCKED 或约足够的独占时窗，不删 watchdog、不把截断当 TTFT/成功完成。

| 项 | 固定输入和最小规模 | 验收和记录 |
|---|---|---|
| **A. L0 parity** | 原样重放 `oracle/golden.json`：`two/smoke/a8`（定位前层）、`full` 五个固定 IDs 的 42 层 logits、`draft` 七个 teacher-forced slots、`vit`。取已有 NPZ 或用 [L0 命令](../model_spec.md#reproduce) 原环境按 `--check` 生成，使用 `allow_pickle=False`。 | CPU 固定 profile 的 hash 必须一致。HIP 按 **同 activation QDQ、cache dtype、RoPE/归约契约**另比，不用三层 `probe_logits` 代表 42 层，也不拿三层 `a8` 等同 full A8。L2 算子级验收先守 `rel_L2 ≤ 2e−5` 的既有门槛；端到端同 dtype 初始 guard（需试验前冻结、不是既有通过线）`rel_L2 ≤ 2e−4`（逐 logit 行的 L2 误差 / `max(参照 L2, 1e−12)`），`max_abs ≤ 1e−2`，非预期 NaN/Inf 即 fail；L0 字节/IndexPool IDs/route sets、同精度 full last top-1/top-5 和固定 greedy 流严格核对，top-k tie 采用既定规则，另报 margin 与首差位置。Full QDQ/BF16-cache 没有对照时先生成匹配 reference fixture，标未验证，不用扩大阈值过关。 |
| **B. 真实 decode & DFly2.1** | **12 个冻结提示**：3 coding（函数修复、补全、读代码+边界），3 多步数学/推理，3 中文（问答/摘要/多轮），3 英文（同类不同题）；每类含短和 1–4 Ki prompt。T=0、固定模板/effort、输出 cap 96 或 128，每题基线与 DFly 同 cap、同提示、同 tier；前置 warmup 分列。可从 [EvalPlus][evalplus] / [GSM8K][gsm] 风格取小样，不称榜单分数。 | 对同精度 baseline，DFly 逐 **token ID** 比对到 EOS/max length（含不可见 token，不比较仅表面正文）；记录首差、轮次和空草稿对照。逐轮记 Q、V_exec、accepted draft A、实际新提交 C、拒绝位/EOF、draft/verify/sync 及 route `U_l,m_e`。报 `ΣC/verify_rounds`、`ΣA/ΣQ` 和 A 直方图、target-only/fallback 轮的独立计数，不等权平均请求 AL、不把 7/7 teacher-forced 当 AL；统计 C、V 含义同 [Wave 3](R1-wave3-pcie-and-serving.md#22-把三个计数分别记账)。报纯 decode 的 `(out_tokens−1)/(t_last_target−t_first_target)`，单 token 请求无该指标；另报 wall/rps、首模型 token/首可见正文、ITL p50/p95。所有长度截断、失败/超时留结果，不为了快而删题或删 EOS。 |
| **C. 32/128 Ki needle & TTFT** | 各 **3 个深度（10%、50%、90%）**，用固定 seed 的真实可读 filler/distractor 与独特 key/value，答案只在目标记录，query 不含答案。最终**渲染后的** ID 长度 32,768 / 131,072；给续写另留 ≥32 个 KV slot，若 cap 恰为 131072 就不能把 131072 prompt + output 标为通过。记录实际 token depth、ID digest；同一 warm prefix 再跑 exact hit 与改一 token 的负例，另做 needle absent。只借 [RULER][ruler] retrieval 设计，不称整个长上下文能力。 | 正例需在输出区 exact-match（只允许去首尾空白/约定格式）且不是 echo prompt；absent 的 gold 为 `NOT_FOUND`，无模型能力时报告失败不改评分。冷/热及 chunk B 不同的同精度首 logits / emitted IDs、IndexPool tail、Engram 历史须对拍；修改共享前缀应截短命中，不能错误复用完整前缀。报 prefill/queue、**t0→首模型 token** 与 **客户端 t0→首正文** 分列；记录 cache 实际省算 tokens、首步 replay、每段 P95、IO 读页与峰值。启动/加载另计，不把 APC hit 当冷 prefill。 |
| **D. `hy_v4` wire** | stub 喂固定 marker IDs/text，含 high/no_think、UTF-8 中文/emoji、两工具 args（字符串/数字/bool/null）、tool result 续轮；合成同帧多 call、两个 choice、每字节切流、半关闭 tag、malformed/schema、length、slow cancel、include_usage on/off。实机再跑至少一条 thinking 和一次可重复工具回合，工具只交给无副作用 stub。 | 按 Wave 2/3 版本合同：role 先出、reasoning/content 正确分流，按 choice/tool index 合并 arguments，未闭合/取消/length 不能伪装工具成功；普通成功只有一个 finish，usage 可选最后 `choices:[]`，再 `[DONE]`；断开不保证终止 frames。验证实际 server 释放 lease、不让拒绝草稿进入线，也不把只发 tool name 视为成功。禁止用 stub 结果替代 live transport，禁止按 TCP chunk 直接 decode。[Wave 2][wave2] · [Wave 3][wave3] |
| **E. 单图 ViT QA** | L0 **64×96 gradient** 只查数值，不是 QA。另生成一张 **128×192 (H×W)** RGB PNG：中性色背景、左/右一实色方块（红/蓝），问“左边方块什么颜色？只回 RED 或 BLUE”。第二个请求交换颜色、其它输入相同；每次均只有一图。固定原始 bytes、模板与 processor，禁止外部不稳定媒体。 | 模板先一组 IMG_START/PAD/END，processor 后 grid `[1,8,12]`、96 patches、**28 features（含每合并行 newline）**；核对视觉前后 hidden/logits tolerance、位置和 pad 对齐，gold **RED→BLUE**，swap 不能复用旧 embedding/prefix。无图/坏图、错误 grid/pad 的路径不算答对。量 image decode/processor、ViT、TTFT 单独耗时；一组图只验证链路，不是视觉排行榜。 |

**运行与报告格式。** manifest 固定 model/config/tokenizer/template/processor、engine/git/kernel rev、两个 BDF 和 ROCm/HIP/BLAS 版本、V/K/B/slots、路由快照、cache 与 context 上限、线程 affinity、频率/负载状态（允许读取时）、seed/输入 digest；不写用户消息或认证数据。每行结果至少 `case_id, mode, metrics, output_ids_digest, first_diff, stop, error, state(PASS|FAIL|BLOCKED)`，重现实验可留受控 fixture IDs。统计汇总区分 **warm model vs cold prefix**、是否启用 Graph、低并发 vs 背景 AIO、resident vs uploaded；相同 prompt 配对 AB/BA，报告测量数量和原始时间，小样本 P95 不宣称 SLA。如要宣布提速，先固定质量/正确性门槛，建议以同分布的 cold TTFT 或 steady decode wall **至少 10%** 的改善、无 P95 ITL/内存退步作为晋级门槛（明确是提案）。L3 类似 128 Ki cache 与 Q=7 drafter 现有数据可用于预算：A8 **10.59/14.05 ms**（64/2048 history，含同步 D2H），**尚无本机 AL**。先产出 target-only，才开 adaptive DFly、Graph 与双卡 prefill 的逐一消融。[L4 任务](../../control/briefs/L4-e2e-target-engine.md) · [L5 任务](../../control/briefs/L5-expert-trace-and-hotset.md) · [L6 任务](../../control/briefs/L6-dfly-sub3ms.md)

**本轮已验证与未决。** 从 L1/L2/L3 原 JSON 程序化复算了字节、交叉点、显存用量与 staging 容量；只读核对 Qwen GRAVEYARD、已跑 ledger 与 HIP 头。CPU 内存夹具通过 **356 个**双缓冲时序用例；未等 GPU 消费就回写第三组会覆盖第一个槽，负例被拦住。用[固定模板][chattmpl]与[固定 tokenizer][tokenizer]实跑 **6 个** 32/128 Ki needle 输入的渲染和编码，实际答案起点分别 **3270/16390/29490** 与 **13110/65530/117970**，均在目标深度 ±1 个百分点内；验证了单图模板占位三元组和 28 个 feature 的几何计数。**未跑生成**，不把 fixture 构造、事件算式或旧台账当作新 GPU 测试。未验证：专家 m>8 的真实 grouped compute、H2D 重叠与本机 B*、HIP Graph replay/跨卡 event/BLAS、实机 32/128 Ki TTFT 和 recall、本机真实 AL、真实 SSE 及 ViT QA。

## Sources

- 本仓首要依据：[L0][l0] / [L1][l1] / [L2][l2] / [L3][l3] 台账，[L0 金样][gold]、[模型规范][spec]、[Wave 2][wave2] / [Wave 3][wave3]。远端参考仓的固定提交、GRAVEYARD 和 ledger 路径见 §2.2。
- 算力与 ISA：[AMD Radeon VII][viicard] · [RX 9070 XT][rx] · [gfx906 ISA][vegaisa]。
- HIP Graph 与 BLAS：[HIP 7.0 Graph][hipgraph] · [图教程][hiptutorial] · [HIP 7.0 header][hiphead] · [coherence][hipcoh] · [rocBLAS][rocblas] · [hipBLASLt][ltapi] · [SGLang #35427][sgpr] · [PyTorch #203474][blis]。
- 评测设计：[EvalPlus][evalplus] · [GSM8K][gsm] · [RULER][ruler]。

[l0]: ../../control/ledger/L0-oracle-and-spec.json
[l1]: ../../control/ledger/L1-memory-tier-loader.json
[l2]: ../../control/ledger/L2-core-kernels.json
[l3]: ../../control/ledger/L3-kv-engram-dfly.json
[gold]: ../../oracle/golden.json
[spec]: ../model_spec.md
[wave2]: R1-wave2-systems.md
[wave3]: R1-wave3-pcie-and-serving.md
[viicard]: https://ir.amd.com/news-events/press-releases/detail/871/amd-unveils-worlds-first-7nm-gaming-gpu-delivering
[rx]: https://www.amd.com/zh-cn/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html
[vegaisa]: https://rocm.docs.amd.com/projects/llvm-project/en/docs-7.2.1/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX906.html
[hipgraph]: https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.0/how-to/hip_runtime_api/hipgraph.html
[hiptutorial]: https://rocm.docs.amd.com/projects/HIP/en/latest/tutorial/graph_api.html
[hiphead]: https://raw.githubusercontent.com/ROCm/HIP/rocm-7.0.0/include/hip/hip_runtime_api.h
[hipcoh]: https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.0/how-to/hip_runtime_api/memory_management/coherence_control.html
[rocblas]: https://rocm.docs.amd.com/projects/rocBLAS/en/docs-7.0.0/reference/memory-alloc.html
[rocimpl]: https://raw.githubusercontent.com/ROCm/rocBLAS/rocm-7.0.0/library/src/handle.cpp
[ltapi]: https://raw.githubusercontent.com/ROCm/hipBLASLt/rocm-7.0.0/library/include/hipblaslt/hipblaslt.h
[sgpr]: https://api.github.com/repos/sgl-project/sglang/pulls/35427
[blis]: https://api.github.com/repos/pytorch/pytorch/issues/203474
[evalplus]: https://raw.githubusercontent.com/evalplus/evalplus/master/README.md
[gsm]: https://raw.githubusercontent.com/openai/grade-school-math/master/README.md
[ruler]: https://arxiv.org/abs/2404.06654
[chattmpl]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/chat_template.jinja
[tokenizer]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/tokenizer.json