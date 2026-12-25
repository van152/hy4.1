# R1 Wave 5 — MLA KV 量化、Radeon VII 后台专家晋升、Engram 页布局

基线：本轮取证时的 `main@3a1df5b`、[L0][l0]–[L3][l3] 台账，Ryzen 3900X / 约 60 GiB RAM / RX 9070 XT 16 GiB（GPU0，X570 Gen4×4）/ Radeon VII 16 GiB（GPU1，CPU 直连 Gen3×16）/ `/mnt/z` NVMe，模型 Hy4.1-flash-INT4。[拓扑与既有 serving 约束][wave3]。本轮零 GPU：只读本仓、上游、远端模型头与稀疏行样本；未运行推理或硬件基准、未改远端。交付前复核了新并入 `main@7451632` 的 [L4][l4]：已有真实短上下文 target decode；下文长上下文容量仍是 **L3 BF16 cache**，不是 L4 现行 target 的 FP32 布局。

| 决策 | 根据 |
|---|---|
| **先做 DSA-only Q8_0：量化归一化的 `c_512`，`k_rot_64` 仍为 BF16。** | 128 Ki 可释放 GPU0 **720 MiB**（仅按省下的 payload：206 个分层专家槽，或当前 loader 的 5 个完整专家列）；FP8-g128 多省 **24 MiB**，仍是 5 列。保留 IndexPool、SWA 和 draft 私有状态。**1 Mi 仍装不下**当前 GPU0 热权重 + cache。 |
| **VII 先保留静态驻留与 AVX2，后台晋升只从 RAM-backed 专家择优。** | L1 的 14.1751 GB/s 是孤立 64 MiB pinned H2D，3,649,536 B/专家折算 **257.46 µs**，不是实测单专家 245 µs。未 READY 永远走 AVX2；复制、回收、DDR 争用不是零成本。 |
| **Engram 保留原 BF16，先做原表页去重和读调度。** | 原表均匀冷读只有约 **4.69%** 的行跨页，64 行约 **67 → 64 个 4 KiB 页**；不等于 IOPS 或延迟减半。若实测有收益，先选无损页重排；Q8_0 只作为独立的容量/热页密度可选项。 |

## 1. 量化 MLA latent KV

### 1.1 该量化什么，哪些实现不能照搬

Hy4.1 在 KV 投影后只对 512 维 latent 做 RMSNorm，64 维键走 RoPE。每头的吸收查询记作 `q_c = q_nope W_K`，对位置 i 的 logit 是 `(q_c · c_i + q_rot · k_rot_i)/16`；attention 聚合的是 `Σ p_i c_i`，再用 `W_V` 投影（sink 只参与分母）。**同一份 c 同时影响 K score 和 V 聚合；k_rot 只进 score。** 这是压缩态读写，不应写出逐头 K/V 或展开整个上下文。参见[本机模型规范][spec]、[target score / mix][target-kernel]、[DeepSeek-V3 absorb 参考实现][ds-v3]。

| 实践 | 源码证据与可用范围 |
|---|---|
| **GGML Q8_0** | [固定版块定义][ggml-block] 与 [reference quant/dequant][ggml-quant]：每 32 项存 FP16 `d` + 32 个有符号 INT8，共 **34 B**。参考写入 `s=max(abs(c))/127`（FP32）、`q=roundf(c/s)`（源码用乘倒数，ties away）、`d=FP16(s)`；读 `float(d)*q`；全零块无倒数。Hy split 需 **16×34 + 128 = 672 B/行**，是本仓拟定的复合 ABI，不是一个 GGML 576 维 Q8 tensor。另定非有限值、FP16 scale 下溢/上溢的拒绝或回退策略，不允许静默 NaN 或本应非零的块变全零。 |
| **FlashMLA V3.2 的 FP8 split** | [旧版固定 ABI][flash-old] 与 [量化脚本][flash-quant]：NoPE 512 个 E4M3FN，g128 × 4 个 FP32 dequant scale，RoPE 64 个未量化 BF16，**656 B/token**。标称 `s=amax/448`；旧版测试的 dense/sparse 两条 V3.2 路径均将 `s` 用 `2^ceil(log2(max(s,1e-4)))` 向上舍入，再除并 cast 到 E4M3FN；scale 存储仍为 FP32，不是每组 1 B。Sparse 行是 `[512 codes, 16 scale bytes, 128 RoPE bytes]`，测试有额外 stride；dense 是分平面重排，并非逐行字节兼容。[新版 FlashMLA][flash-new] 已声明 2026-09-30 起不兼容；V4.1 的 FP8 **528 B**（512 维含已量化 RoPE + 16 个 E8M0 scale）与 FP4 **288 B** 都不适用于 Hy 的 576 维。 |
| **SGLang** | [固定版 KV pool][sg-pool] L5593–5604/L6096–6107：`use_dsa && E4M3FN && override_kv_cache_dim` 走 packed 路径，`[NoPE FP8 + g128 FP32 scales]` 与原 BF16 RoPE 分别写，pow2 scale 由版本/参数决定；L6082–6095 还有不带 per-block scale 的 HIP TileLang cast 路径，不能用同一 ABI 解码。Hy4.1 [官方配方][sg-hy]有专用镜像、HiCache 和模型精度对照；它们不证明该 INT4 模型在本机可开 packed FP8，BF16/INT4/NVFP4 权重分档也不是 KV-only A/B。 |
| **vLLM** | [固定 FlashMLA Sparse 源码][vl-sparse]明确 V3.2 656 B、g128 FP32 scales + BF16 RoPE。[Hy4.1 官方配方][vl-hy]的 NVIDIA 部署可同时传 `--kv-cache-dtype fp8 --attention_config.indexer_kv_dtype fp8`，两项状态分别控制。上一代 Hy4-flash [PR #68365][vl-pr]在 FLASHMLA_SPARSE 把 `fp8`/`fp8_e4m3` 映射到 `fp8_ds_mla`；不是所有后端、也不是所有 Hy4.1 镜像都执行这个映射。通用 [FP8 KV 文档][vl-quant]有逐 tensor/部分后端逐 head scale，不能直接拿来算 packed MLA。 |
| **stock llama.cpp（固定 `54fa0652`）** | 有 [Hy-V4-Flash 模型分支][ll-hy]：L450–498 传入统一 cache type，L894–949 将归一化 latent 与**旋转后**的 RoPE 拼接成 K；DSA `cpy_k` 写整行，V 是前 512 维 view。按 [DSA/SWA 构造][ll-iswa]、[K tensor 与 set_rows][ll-kv]，若此路径成功使用 Q8_0，**18×34=612 B 的整行连 RoPE 一起量化**，不是 672 B split；[DSA indexer][ll-dsa]也收到同一 type，Hy 池缓存的是每 token value/gate，不能把实验视为只改 MLA。[-ctk/-ctv 分别设值][ll-cli]，[context guard][ll-ctx] L5002–5024 要求 MLA 的 K/V 类型相等，且拒绝通用 FP8 cache；因此单设 `-ctk q8_0` 而 V 保持 BF16/FP16 并非捷径。以上是 GGUF 架构的静态路径，不是该 safetensors、ROCm 后端或实际运行支持证明。 |
| **ik_llama.cpp** | 历史 [PR #235][ik-235]：`-mla 1` 有单独的转置 latent V，不能量化；`-mla 2` 复用整行 K 并在 V 读取时转置，作者同时注明当时的量化转置不可用，Q8 数字是条件计算。未证实当前 fork 对 Hy4.1 有可运行的 split-Q8 路径。 |

本机 **先 Q8_0、后 FP8**：16 个小组降低单个离群值对其它通道的绝对量化步长；E4M3FN 的指数对大动态范围有益，但 g128、舍入与小值归零的误差谱不同，不能由 bit 数判胜。记录每层/组的 scale、非有限值、饱和、归零、相对 L2 和高分位误差；E4M3FN 与 E4M3FNUZ 编码不可互换。VII 的 [gfx906 ISA][gfx906]无原生 FP8；即使数据存于 GPU0，也不能把 NVIDIA TMA/WGMMA 的 FP8 性能外推到双卡。可借 [SnapMLA][snap] 的 tile 级 load+dequant 和保留 RoPE，不借它的加速比。

### 1.2 字节账与可换的专家槽

本机 [cache.cpp][cache] / [cache.hpp][cache-h]：42 层中 **12 个 DSA 全历史、30 个 SWA**。设 `T` 为配置上限，`N=12*T+30*min(T,512+8)`。BF16 是 `1152*N`；DSA-only 为 `12*T*row_bytes + 30*min(T,520)*1152`。独立 BF16 IndexPool 等为 `12*ceil(T/4)*256 + 12*(4+8)*256 + 5*(8+1)*2048*4`，含 pooled keys、尾部和 DFly recall IDs，不含 draft scratch/其它 workspace。下表 GiB=2³⁰ B，128 Ki=131,072、1 Mi=1,048,576 tokens，均为**紧凑 payload**，不含分配器开销。新 [L4 target][l4-cache] 在 42 层用 FP32 线性 cache（含 SWA 全前缀以支持 rewind），最大 4096；实测配置 512 时仅 latent 为 **47.25 MiB**（`42*512*576*4`），不具备 32/128 Ki 环形 cache 或 DFly 绑定。对 L4 做实验必须区分 FP32→BF16 的影响与 BF16→Q8/FP8 的影响。

| 窗口、布局 | MLA bytes（GiB） | 含上述其它 cache（GiB） | 相对 BF16 释放 bytes（GiB） | 分层专家槽 / 完整专家列 |
|---|---:|---:|---:|---:|
| 128 Ki BF16 | 1,829,910,528 (1.7042) | 1.7984 | — | — |
| 128 Ki Q8_0 DSA-only | 1,074,935,808 (1.0011) | 1.0952 | 754,974,720 (0.7031) | 206 / 5 |
| 128 Ki FP8-g128 DSA-only | 1,049,769,984 (0.9777) | 1.0718 | 780,140,544 (0.7266) | 213 / 5 |
| 128 Ki Q8_0 / FP8 全部（仅理论） | 1,067,447,808 (0.9941) / 1,042,032,384 (0.9705) | 1.0883 / 1.0646 | 762,462,720 (0.7101) / 787,878,144 (0.7338) | 208 / 5；215 / 5 |
| 1 Mi BF16 | 14,513,485,824 (13.5167) | 14.2671 | — | — |
| 1 Mi Q8_0 DSA-only | 8,473,688,064 (7.8917) | 8.6421 | 6,039,797,760 (5.6250) | 1,654 / 40 |
| 1 Mi FP8-g128 DSA-only | 8,272,361,472 (7.7042) | 8.4546 | 6,241,124,352 (5.8125) | 1,710 / 41 |
| 1 Mi Q8_0 / FP8 全部（仅理论） | 8,466,200,064 (7.8848) / 8,264,623,872 (7.6970) | 8.6351 / 8.4474 | 6,047,285,760 (5.6320) / 6,248,861,952 (5.8197) | 1,657 / 40；1,712 / 41 |

- [L1][l1] 的 MoE weight+scale 总量 `76,611,059,712/(41*512)=3,649,536 B`/分层专家，完整列是同一个 expert ID 跨 41 层，**149,630,976 B（142.699 MiB）**。[loader][loader]按完整列分配；表按 `floor(节省 / 单位)`，不混用剩余碎片或预留。128 Ki 的 Q8 省下的钱付完 5 列只余 **6,819,840 B**；按层细粒度放置才能用到“206 个可独立选择”这一上界。32 Ki 交叉核对：BF16 MLA **470,956,032 B**；只量化 DSA 省 **180/186 MiB**（Q8/FP8），分别是 51/53 个槽或 1 列。
- **对齐不能藏在数字里。** 可用 256-token slab，每 slab 的 codes、scales、RoPE 分平面各自 4 KiB 对齐：Q8 分别是 **32+2+8=42** 页、FP8 **32+1+8=41** 页；表中 DSA 容量整除 256。Q8 AoS 或平面布局应有不同 ABI tag；其它 T 要计最后 partial slab，SWA 理论全量行没算尾页填充。若按行 pad 到 64 B 对齐导致两者都变 **704 B**，128 Ki DSA 只省 **672 MiB / 4 列**；按 128 B（**768 B**）则 **576 MiB / 4 列**。不要同时采用 padding 和紧凑收益。
- **显存不会跨卡转账。** [L3][l3] 128 Ki 实载仅验证分配与装载 smoke：当前 GPU0/VII/host 是 **13/103/396 列**，smoke 后可用 **716,984,320 / 682,954,752 / 2,407,628,800 B**。保持现有预算，5 列是可由这项节约支付的 GPU0 规划量，不是 GPU1 新增容量；预留、碎片、graph/workspace 或输出驻留变化需重跑 planner。1 Mi 不能把 40–41 列写作本机收益：GPU0 的全部 hot（含 DFly）已 **12,059,259,972 B**，加 1 Mi Q8/FP8 DSA cache 得 **21,338,659,908 / 21,137,333,316 B**，即使不放一个专家且不计 reserve，也超过 L1 报告的 GPU0 物理 **17,095,983,104 B**。需另行重分热权重/缓存或做分级存储；本轮不作 1 Mi 可用承诺。

### 1.3 实现和质量门

1. **写入一次，读取同一版本。** 从已经归一化并经过现有 BF16 舍入的 c 写码与 scale；RoPE 尾部原样保存。给 [append/view/commit][cache] 增加类型化描述符（format/version、pos/slot、plane strides、capacity、有效范围），不能只把 `LayerView::row` 的 BF 指针强转。沿 L4 集成时，现有 [Target::capture()][l4-capture] 暴露 FP32 指针，也要换为受同一 epoch 约束的类型化描述符；先验证 FP32/线性→BF16/分层几何，再单独切换 DSA 精度。先在启动时二选一分配，避免同时保留整份 BF16 影子。不能复用旧 format 的 prefix、graph 或 draft 指针；未提交行不会因量化写完而变可见。
2. **吸收后只解码选中的 tile。** target 的 score 和 value mix 都要走同一个 decode 语义，保持 FP32 accumulate；Q8 先试 32 lane 取码 + block scale 广播，FP8 先软件解码（或实测有支持才用指令）。可在 LDS/寄存器复用同一 tile；[draft gather][draft]可先在现有的选中行 buffer 中 QDQ，避免给 7 个 query × 32 头各自追索/解码，draft 私有追加行仍 BF16。选满 2,048 行时一次唯一读取的 payload 为 **2.25 / 1.3125 / 1.28125 MiB**（BF16/Q8/FP8），不是实测 VRAM traffic；测两次 pass、LDS/寄存器占用、稀疏 gather 合并和 scale 载入。IndexPool 排名扫描、SWA、MoE 与 Engram 都不会随这些比率加速。
3. **先验证同算法，再量化 A/B。** 在真实 cache 行及极端夹具，核对 scale/字节、FP16 次正规、全零、RoPE 位相与 BF16 bits、GPU 相对同精度 CPU QDQ reference 的 score/mix。用 [L3][l3] 的 0..7 接受、4-token 封组、回滚和 SWA wrap 矩阵验证 target+DFly，包含空稀疏 split、重复/越界 IDs、pos 2/3/4、最大页尾、序列切换。定住 hidden、indexer 输入和选择，排名、strictly historical groups、causal tail 与 pad mask 应不变；全模型继续运行时隐藏态改变可使后续 indexer 排名改变，须分别记录。
4. **长文风险不能由短榜消掉。** 在同一选中集内，`|Δscore_i| ≤ ||q_c||₂·||Δc_i||₂/16`。needle 与干扰位置的分差接近误差时，排序/softmax 会被改写，value 本身也变；共享 target 的 5 个 DSA 层全受影响，DFly acceptance/拒绝位置可漂移。[NVIDIA 对照][nv]在 DeepSeek-R1/Kimi-K3 上的 FP8 MLA 九项均值分别落后 BF16 **0.06/0.33 个百分点**，含 128K RULER/MRCR；同源还报告特殊 NVFP4 下误差易集中于 RoPE。它们不是 Hy4.1 证据。旧 Hy4-flash PR 的 8×H200 AIME 2024 **29/30→29/30**、max ctx 32K，也不能代表 needle；本轮未找到 Hy4.1 INT4 仅改 MLA cache 的可信长文质量对照。
5. **晋级闸门（获准实机后）。** 先用 [Wave 4][wave4] 固定 tokenizer/模板的 32/128 Ki 夹具，做同 placement、相同权重/激活格式、同 Engram 的成对 BF16→Q8→FP8；补多 seed、10/50/90% 深度、单/多 needle 和近似干扰，逐深度报 baseline-pass/sample counts，不准新增已通过 smoke 的 miss。报告 top-1/logit margin、DFly accept histogram 与 AL（同一口径）和实际每提交 token 墙钟、TTFT/ITL p50/p95、真实分配峰值。先隔离量化本身，再单独比较花掉省下显存的新 placement；有质量劣化或尾延迟回归不默认启用。保留 BF16 回退、L4 的原 FP32 对照及跨版本 cache 拒绝。L4 短序列 **11.27 tok/s**（24 个 K1 token）/ **26.50 pos/s**（K8 已知位置验证）是 target 基线，不是 AL、长文 recall 或 speculative tok/s。

## 2. Radeon VII：让前台不等权重，不是假定复制免费

### 2.1 带宽与正确的对照

- **既有测量**：[L1][l1] 孤立 pinned H2D GPU0/VII **6.5056/14.1751 GB/s**，D2H **6.5624/14.2759 GB/s**；DDR4 独立顺序读 **46.4443 GB/s**，单向 memcpy **20.2017 GB/s payload**。3.4805 MiB 在 VII 的纯传输估算 **257.46 µs**（245 µs 需约 14.896 GB/s）；拷到 pinned 再 DMA，按隔离速率计算串行约 **180.65+257.46=438.12 µs**，未计启动、poll、拆块或争用，非时延实测。双缓冲重叠的是两个不同专家的 staging/H2D，同一个专家须在各段完成后才发布。
- **既有测量**：[L2][l2] W4A8 K=1/U=16 约 **1.354 ms**（AVX2 就地）、**0.153 ms**（VII 已驻留）、**5.281 ms**（VII 串行 copy+compute）。这些是单层整批的对照，不是 41 层 decode 或逐专家计时。复制出现在关键路径时 AVX2 胜，不否定独立流能把以后会命中的权重提前准备；但 GPU1 固有排队/activation 往返和 CPU/GPU 汇合决定净收益，不能用两个单路 kernel median 直接定收益。新 [L4][l4] 的短文本真实 placement 为 **38/100/374** 列（不装 ViT/DFly）；profile 下 K1 CPU MoE nested span **42.33 ms/token**，显式 PCIe/sync **18.95 ms/token**，profile 本身只有 **8.38 tok/s**；不要把这些 span 与无额外栅栏的 11.27 tok/s 作减法，也不能假定晋升能消掉 activation 往返。
- **外部机制**：[ProMoE §5][promoe]分块可在复制块边界调度，已经开始的 CUDA chunk 不抢占；不能将其事件/优先级保证套给 HIP/SDMA。[MoE-Infinity][moeinf]实测单请求局部性不等于全局热度，[Bevy][bevy]的异模型轨迹模拟显示静态热集吸走容易预测项后，剩余 miss 更难猜。[Fiddler][fiddler]以 CPU 小批执行为反事实。现有参考仓 `qwen4-infra2/main@69bc2b04ee8c5342b1a8de47e929290e55370ca1` 只借双槽/epoch 和 cancel 思路；有限搜索未定位可直接复用的 promotion cache，[Wave 2][wave2]未见仓级复制许可。

### 2.2 双缓冲与发布/回收合同

**前台硬约束：**路由只尝试拿已完成 DMA 的 READY lease；miss、未 READY、slot 不够、版本不符、队列满，一律从原 RAM 权重执行当前 MoE。前台不做 event wait/sync、pin/unpin、alloc/free、SSD 读取或等待后台锁。GPU 已驻留路径原有的 activation join 仍在，所谓“无等待”只指**晋升不新增权重就绪依赖**。L4 已有 [RouteFn / PlacementFn][l4-route-h]：用 RouteFn 记录 `(layer,pos,ids,gains)`，但不要在 callback 写盘阻塞；PlacementFn 只在 [routing ctor][l4-route] 建表/上传时调用，**不是** live migration hook。运行时应在构造各 tier Plan 前解析 lease，按本批紧凑 job binding 刷新 GPU1 descriptor；不得原地覆盖正在被别的 launch 读的全量指针表。

| 部件 | 设计 |
|---|---|
| **Backing 与 ID** | 保留当前静态 GPU0/VII 段不动，只晋升 `Model::view/weight` 指向 RAM 的专家。key=`(model_generation,layer,expert_id)`，槽另有单调 `slot_epoch`；整专家描述符一次发布 gate/up/down 的 packed INT4 **和**对应 scales、编码及 offsets。RAM 原件不可变，淘汰镜像无需 D2H。逐次分散读取现有视图，不能假定原 loader 中一个专家的所有 tensor 天然连成一段。 |
| **工作槽** | 预分配 2 个 portable pinned host 槽 A/B（**6.961 MiB** payload）+ VII 上 `N_ready+1` 个定长槽，最后一个作为 shadow；一份进 DMA 时可填另一份。仅一个晋升 copy stream、一个已提交 copy chunk，owner 固定 GPU1；请求/图不捕获 host 分配或复制控制。试 `N_ready=16/32/64` **全模型**槽，连 shadow 占约 **59.17/114.86/226.23 MiB**，另计对齐、队列与 GPU scratch。通过 VII 的 loader reserve 明确付费；必要时从静态列让位，检查对应 host cap，不把 smoke 后 free 或 GPU0 节约再花一次。满额且没有合格 victim，或无 FREE shadow，即丢弃/延后。 |
| **填充、完成、发布** | `FREE → FILLING → COPYING → READY`。只在同卡 nonblocking stream 发 `hipMemcpyAsync`；按切片检查取消与前台压力。最终 `hipEventRecord` 必须成功绑定本次 slot epoch，后台才在 GPU1 `hipEventQuery`；未 record 或旧 epoch 的成功不能算完成。确认全部 payload 已完成且 model generation 仍匹配，才把 `{key,slot,epoch,ptrs}` 以 release 发布。树/表的不可变快照或单调度线程串行化“换入 + 摘掉 victim”；读侧 acquire，必须把 READY/epoch 核对与 lease 获取原子化，冲突有限重试后 fallback。禁止用映射 host flags 轮询或跨卡 event 来替代这条证明。[HIP pinned 内存][hipmem] · [HIP event][hipev] |
| **淘汰与取消** | `READY → RETIRED → FREE`。先从表摘除，禁止新 lease；已经进入本层 batch/graph 的 lease 真正完成最后一次 GPU 读（同卡 compute-completion event）才释放，不能在 kernel 提交/host 返回时释放。旧槽尚有 reader 时 shadow 被占，后台等待或停、前台不停。取消/热切话题停止发后续 chunk，已发 copy 和 lease 先 drain；copy error quarantine，禁晋升并保留原 RAM，不提前复用 pinned/VRAM。request epoch 只隔离旧排队任务，不把仍有效的 model-global 权重强制失效。graph 采用稳定 arena + 有 lease 的 per-launch descriptor，不能硬编码会换内容的 slot。 |

首版不把 60 GiB RAM 注册为 pinned，也不在 decode 时调用 `hipHostRegister`。若以后有真正可重复使用、边界清楚的 host 页，再 A/B 和 staged 版本；**登记现有页是否真 pin、能否并行都需实测**。建议先试 256/512 KiB 与 1 MiB 的可分派 copy chunk（按孤立带宽约 **18.49/36.99/73.97 µs** 的 payload 时间），不预排整个队列，也不假设 AMD stream priority 能抢占已经提交的复制。给前台 activation、现有 Engram AIO 和 H2D 留出余量。

### 2.3 控制带宽、阻断抖动、跑公平 A/B

- **DDR 的三份逻辑数据流。** staged 晋升每 W 字节要读 RAM 原件、写 pinned、由 DMA 再读 pinned，计 **3W** 逻辑流量（cache 命中/写分配/回写会改变物理 DDR 流量）；直接从已 pin backing DMA 才只有 W 的源读。若以 VII 独立峰值提交，staged 等效约 **42.53 GB/s** 的读写总量，不是可直接相加的 DDR 预算，足以与 L2 高冷负载、AIO scatter 竞争。起步 token bucket 斜率取 **≤1 expert/4 ms**（约 **0.912 GB/s** payload、**2.737 GB/s** staged 逻辑流量），burst 1 个专家、受限 slice 队列；遇到 DDR/AVX2 p95 上升、Engram deadline 或前台 H2D 积压，先降速/暂停。在真实混载下重测，而非由 DDR 峰值定硬阈值。
- **准入按未来复用，不按最新一次 miss。** 从 (request, layer, expert) 的 committed target route 更新衰减统计，区分已知 prompt 重复与投机预测；不得把 reject/replay 当多次命中。先离线重放固定真实 trace：静态 LFU/hotset、无准入 LRU、带 probation 的晋升。试起点：最近 16 个提交 token 中 ≥2 次 miss，候选衰减频率超过 victim 的 1.25 倍；预计 READY **之后**至少 2 次复用，试 16–32 个 token 的最短驻留和约 25% probation 槽。参数用长同题→短异题→回旧题、多请求交错、均匀/突发路由扫描；提交拥塞、低置信或剩余工作过短则仅 CPU。用实测临界路径 `预计后续 hits × avoided_critical_us − victim 回流代价 − 混载干扰` 排序，不用“245 µs 较短”做准入规则。
- **验收**：先以 CPU 夹具检查 copy 半途、pin slot 复用、旧 epoch、取消、不够槽、长 lease、跨 topic；后续 GPU 获准再在真正的 stream/event 上注入延迟和错误、断言 request 不等 pending，检查最终 expert 输出/固定归约与原 packed bytes parity。跑同 VRAM/RAM 预算的 **静态热集（可用到 shadow 同样的容量）+ AVX2** vs **dynamic+同 AVX2**，扣掉 shadow、pinned、worker 核及任何 activation 复制；有同路由的按需串行 copy 对照但不默认启用。AB/BA 同输入，报 target ITL p50/p95/p99、CPU 与 Engram p95、GPU1 H2D/compute overlap、issued/stalled/cancelled bytes、READY 命中、复制后零命中、驱逐后回流、p95 ready lead time、最低余量。先过硬正确性/不等待；混载下真实 ITL/吞吐无稳定改善或尾延迟退化就保持静态。

## 3. SSD Engram：容量、页数和算子开销分开

### 3.1 真表 I/O 几何

**本轮只读核对**模型 safetensors index 与四个表头：0-based layers **1/11/21/31**（shards 00102/00072/00040/00001 of 00132），BF16 `[N,96]`，各基址都为 `8+144=152 B`。行数 **164,994,380 / 164,999,008 / 165,004,086 / 165,008,942**，合计 **660,006,416** 行、**126,721,231,872 B（118.018 GiB）** payload，和 [L1][l1] 一致。[model_spec][spec] 与 [runtime hash][engram-runtime]定义层、vocab map、历史、16 个 head 的模数和 prefix sum。**重排不得改逻辑 ID**：`r=head_start[h]+row`。

原 [O_DIRECT 与 AIO gather][engram-reader] 每 lookup 提交一个对齐 read，长度 4 KiB 或 8 KiB；后者也是一条 AIO 记录，设备可以拆分。在 `off=152+192*r` 下，`off%4096` 每 64 行循环，**3/64** 在页尾跨 4 KiB；四表共有 **30,937,799** 跨页行（有限尾部计入）。若对原表只补齐首地址、不在页间加空隙，仍是 **2/64** 跨页，不能消掉跨界。均匀冷行、无去重时平均 **4,288 B/read**，相当于读取有用 BF16 字节的 **22.33×**；64 行约 **274,432 B（67 页）**，不跨页时 **262,144 B（64 页）**，只少 **4.48%** 的请求字节。L1 的 64 行读量实测均值 **67.051 页/批**，与几何一致；页量不是设备 IOPS、读时延或 TTFT 替代值。

| 布局 | 4 KiB 页内行数 / 余量 | 四表文件合计 | 冷行与收益 |
|---|---:|---:|---|
| 原 BF16 safetensors | 紧密连续 | **118.018 GiB** payload | 无转换；4.69% 行跨页。按物理页去重不要求改文件。 |
| 无损 BF16 paged | 21 / 64 B | **128,732,704,768 B（119.892 GiB）** | 每行至多一页；纯布局成本约 **+1.59%**，原表保留时是额外约 120 GiB。 |
| 紧密 Q8_0 | 102 B/行 | **67,320,654,432 B（62.697 GiB）** payload | 3×g32 的标准块，无 2 B 填充；首行 4 KiB 对齐仍约 **2.44%** 跨页。 |
| Q8_0 paged（首选 Q8 试验） | 40 / 16 B | **67,584,684,032 B（62.943 GiB）** | 每行至多一页，同页可带入 40 行；有解码和质量成本。 |
| 104 B 紧密 / paged | `102+2 B`，paged 为 39 / 40 B | **63.927 GiB** payload / **69,317,619,712 B（64.557 GiB）** 文件 | 104 B **是行填充不是 Q8_0 定义**；紧密版首行对齐后仍 **12/512 ≈ 2.34%** 跨页。若确有 8 B stride 实现收益才选 104。 |

分页文件各有 4 KiB header、各自末页填满，不计额外 manifest：`fileBytes=4096*(1+ceil(N/P))`，`offset=4096*(1+r/P)+(r%P)*rowStride`，整数除法、64-bit。与 shard raw offset 分开。纯随机且无复用时压缩了整表，**一个冷 lookup 仍要 4096 B**；Q8 paged 的潜在收益是顺序 build/read 量、同样 page cache 可容更多 ID、实际相关请求的同页碰撞，不是 192→104 就减少 46% 读延迟。原表+BF16 sidecar 合计约 **237.91 GiB**；原表+102 B paged sidecar 约 **180.96 GiB**。只读快照 `/mnt/z` 可用 **703,312,793,600 B**（655.01 GiB），不是长期空间保证或写入授权。

### 3.2 Q8 重建的证据与 MVP 门

1. **实测粒度**：[L1][l1] 模型驻留、随机 64 行 p50/p95 **611.153/711.834 µs**；另一轮观测 **3.222/6.646 ms**，随后见 RAID activity，不是受控争用实验。[L3][l3] 64 行 hash→ready **488.487/590.379 µs**，hash+四站 residual p50 **1.228 ms**，不同路径不可直接相减。新 [L4][l4] 当前在 target 内逐站同步 `io.gather`，profile K1 的四站 Engram I/O 约 **1.802 ms/token**（24 token 总 43,242.819 µs）；不能假定 L3 异步 prefetch 已接入。**优先不改磁盘格式**：重放真实 prompt/decode hash trace，先对 `(fd,aligned_page)` 去重，合并有需求的相邻页、fan-out 回原 `(layer,token,head)`；孤立跨页仍可用一条 8 KiB op，别拆成两条后宣称 IOPS 下降。限制在途页和老 epoch，按站/消费 deadline 提交，不等无关的投机页。若重复/近页不显著，收益自然受限。
2. **真实行小样（本轮测量，不是模型对照）**：Python 标准库固定 seed 20261226，每层每 head 随机 4 行，合计 256 行、24,576 个 BF16 值。按对称 g32 的 Q8_0 风格写半精度 scale、反量化再 BF16 RN-even，四层 rel-L2 **0.0056818 / 0.0056526 / 0.0057067 / 0.0057455**，各层 max abs **0.015625**，BF16 bit 值变化 **4598/4561/4610/4679**（每层 6,144 项）；未见 scale 下溢。不是 ggml 编码逐位对拍，也没有经 lookup RMSNorm、五个 K/V 投影、gate/residual 或端到端。小误差可能被范数、投影及 gate 非线性放大。
3. **把精度基线分开。** [L3 native BF16 residual][engram-residual]不做 table FP8 QDQ；[L4 target][l4-engram]在 CPU 对原 BF16 做逐 96 维 E4M3FN QDQ `e+(Q(e)−e)` 与 lookup RMSNorm，再上传 FP32 feature。两路都以自己的原始 BF16 文件为对照：Q8 reader 只做 `INT8×FP16 scale→BF16` 到同一 Row 接口；L3 不误加 QAT，L4 **仍保留**已有 QDQ（此路径实际变成 Q8_0→BF16→E4M3FN QDQ）。比较 lookup feature、四支 key/一支 value、gate 和 logits，不能把 Q8 当模型训练量化。64 行含 6,144 次逻辑 scale 乘法（可 SIMD），写回 **12,288 B** BF16；按各自既有路径的后续 H2D 体积不变。不测解码/线程时钟，就不能叫“零开销”。
4. **可选 sidecar 的合同。** 后续批准才建：四表分文件，记录模型/分片指纹、层/行数、head starts、dtype、endian、scale 规则、page/stride、格式版本和长度及校验；流式读写，不整表缓存在 RAM，写临时文件校验后原子发布，旧进程保留旧 fd。Linux [O_DIRECT][dio] 的 buffer/offset/length 对齐通过 `STATX_DIOALIGN`（若支持）或受控读验证，4 KiB 文件几何不能替代设备约束。边界、坏头/错 checkpoint、short read/EINTR、末页、重复页、并发取消后不得串批；不静默解码错误。保留 raw 可独立回退。无损版要求逐字节一致和同批 residual parity。
5. **只在 trace 上有净收益才维护。** 同一 seed、层/头 row ID 和 AIO 队列，比较 **raw 原样 / raw 页去重+合并 / BF16-paged / Q8-paged**。分别跑 uniform cold、真实重复 hash、并行 long prefill 和 MoE H2D+AVX2 混载，报告 unique pages、应用 4/8 KiB bytes、实际 block I/O、decode CPU 时间、hash→ready p50/p95/p99、TTFT/ITL。BF16-paged 要比优化后的 raw 有可复现的尾延迟收益才值得多存约 120 GiB；Q8-paged 要容量/热页密度收益足以抵消转换，并独立过 residual/logits、长文 recall 和 DFly AL。不能以与 MLA 量化同时开启的结果代替 Engram 的单因素 A/B。

## 推进顺序与本轮核验

1. **优先**：冻结 L4 的短 FP32 target 基线和 L3 的长 BF16 分配/事务基线，先建立可回归的 32/128 Ki BF16 target 读写，再做 typed DSA Q8 写入 + target/draft 读对拍；保持 SWA/IndexPool/Engram 精度不动。再比较 g128 E4M3FN，额外 24 MiB 不足以优先赌内核和精度。
2. **并行但解耦**：给 AVX2+静态 hotset 加 trace，先离线模拟 VII 准入，算 per-device reserve；给 raw Engram 做页去重/调度的 trace 评估，不预生成副本。
3. **已核验**：用真实表头和台账独立复算 BF16 cache、专家大小、页几何；CPU 内存夹具通过 **2,520** 个页映射/末页检查、**840** 种 READY/lease 交错与 1 个取消 drain。提前发布、忽略 lease、旧 epoch 三个负对照均失败。夹具只验证抽象状态机，不是 HIP、真实 fs 或线上代码验收。**未验证**：量化 kernel/实载峰值、真正 DMA overlap 与 DDR 混载、KV-only 长文质量/AL、sidecar 真实 IOPS/尾延迟；未执行 GPU、构建或新性能测试。

## Sources

- 本机：[L0][l0]、[L1][l1]、[L2][l2]、[L3][l3]、[L4][l4]、[模型规范][spec]；代码引用在正文。此前：[Wave 2][wave2]、[Wave 3][wave3]、[Wave 4][wave4]。
- 量化：[DeepSeek-V3][ds-v3]、[FlashMLA 旧 ABI][flash-old] / [旧量化脚本][flash-quant] / [新 ABI][flash-new]、[GGML block][ggml-block] / [reference][ggml-quant]、[stock Hy-V4-Flash][ll-hy]、[ik_llama.cpp #235][ik-235]、[SGLang pool][sg-pool] / [配方][sg-hy]、[vLLM FlashMLA][vl-sparse] / [配方][vl-hy] / [#68365][vl-pr]、[NVIDIA 质量对照][nv]、[SnapMLA][snap]。
- 调度/I/O：[ProMoE][promoe]、[MoE-Infinity][moeinf]、[Bevy][bevy]、[Fiddler][fiddler]、[HIP host memory][hipmem] / [event][hipev]、[Linux open(2)][dio]。

[l0]: ../../control/ledger/L0-oracle-and-spec.json
[l1]: ../../control/ledger/L1-memory-tier-loader.json
[l2]: ../../control/ledger/L2-core-kernels.json
[l3]: ../../control/ledger/L3-kv-engram-dfly.json
[l4]: ../../control/ledger/L4-e2e-target-engine.json
[l4-cache]: ../../engine/target/target.cpp#L24-L44
[l4-capture]: ../../engine/target/target.cpp#L277-L281
[l4-route-h]: ../../engine/target/target.hpp#L8-L14
[l4-route]: ../../engine/target/routing.cpp#L95-L136
[l4-engram]: ../../engine/target/memory.cpp#L18-L105
[wave2]: R1-wave2-systems.md
[wave3]: R1-wave3-pcie-and-serving.md
[wave4]: R1-wave4-prefill-and-hipgraph.md
[spec]: ../model_spec.md
[cache]: ../../engine/runtime/cache.cpp
[cache-h]: ../../engine/runtime/cache.hpp
[target-kernel]: ../../engine/kernels/mla.hip#L13-L78
[draft]: ../../engine/runtime/draft_mla.hpp#L61-L67
[loader]: ../../engine/core/tier_loader.cpp
[engram-reader]: ../../engine/core/engram.cpp#L39-L79
[engram-runtime]: ../../engine/runtime/engram.cpp#L113-L150
[engram-residual]: ../../engine/runtime/residual.hip#L16-L47
[gfx906]: https://rocm.docs.amd.com/projects/llvm-project/en/docs-7.2.1/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX906.html
[ds-v3]: https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py
[flash-old]: https://raw.githubusercontent.com/deepseek-ai/FlashMLA/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md
[flash-quant]: https://raw.githubusercontent.com/deepseek-ai/FlashMLA/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/tests/quant.py
[flash-new]: https://raw.githubusercontent.com/deepseek-ai/FlashMLA/98cea9223f942d0dac14e19a7151da860207d169/README.md
[ggml-block]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/ggml/src/ggml-common.h
[ggml-quant]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/ggml/src/ggml-quants.c
[ll-hy]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/src/models/hy-v4-flash.cpp
[ll-iswa]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/src/llama-kv-cache-dsa-iswa.cpp
[ll-kv]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/src/llama-kv-cache.cpp
[ll-dsa]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/src/llama-kv-cache-dsa.cpp
[ll-ctx]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/src/llama-context.cpp
[ll-cli]: https://raw.githubusercontent.com/ggml-org/llama.cpp/54fa06524ec8853ea2cc82958872346e0e01a293/common/arg.cpp
[ik-235]: https://github.com/ikawrakow/ik_llama.cpp/pull/235
[sg-pool]: https://raw.githubusercontent.com/sgl-project/sglang/03ed041519f9e76c91552e88c4ee124085e101aa/python/sglang/srt/mem_cache/memory_pool.py
[sg-hy]: https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash.md
[vl-hy]: https://recipes.vllm.ai/tencent/Hy4.1-flash
[vl-pr]: https://github.com/vllm-project/vllm/pull/68365
[vl-quant]: https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/
[vl-sparse]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/v1/attention/backends/mla/flashmla_sparse.py
[nv]: https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog33_NVFP4_MLA_Unified_4bit_KV_Cache_Storage_and_Attention_Compute_in_TensorRT-LLM.html
[snap]: https://arxiv.org/html/2602.10718v3
[promoe]: https://arxiv.org/html/2410.22134v1#S5
[moeinf]: https://arxiv.org/html/2401.14361v3#S4
[bevy]: https://arxiv.org/html/2611.04794v1#S2.SS4
[fiddler]: https://arxiv.org/html/2402.07033
[hipmem]: https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.0/how-to/hip_runtime_api/memory_management/host_memory.html
[hipev]: https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.0/doxygen/html/group___event.html
[dio]: https://man7.org/linux/man-pages/man2/open.2.html
