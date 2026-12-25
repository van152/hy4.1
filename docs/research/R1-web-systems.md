# R1 · Hy4.1-flash-INT4 Web & Systems Scout

> Wave 1 · 2026-12-25（CST）· 适用机器：`oak-direct`（RX 9070 XT 16 GiB + Radeon VII 16 GiB、Ryzen 9 3900X AVX2、约 57 GiB 可用 RAM、NVMe RAID0）。**本轮只读本机/上游元数据与代码，零 GPU、零构建，未测 tok/s 或数值推理 parity。** `SCOREBOARD.md` 为 baseline pending；`GRAVEYARD.md` 暂无条目，`control/ledger/` 未发现 lane 文件。本文的 roofline 是实验假设，不是 ledger 结果。

## 1. Wave 1 先改哪三个假设

1. **42 层是 12 DSA + 30 SWA，不是 10/32。** 0-based DSA = `[0,1,5,9,13,17,21,25,29,33,37,41]`；Engram 的 **1-based 配置** `[2,12,22,32]` → **0-based 权重** `[1,11,21,31]`。两种索引都对，不能拿前者直接索引 KV/层数组。[INT4 config][cfg] · [权重索引][index] · [Transformers PR 及实现][hfpr]
2. **容量按互斥原始字节算。** 精确预算：**71.350 GiB 路由专家 + 118.018 GiB SSD 大表 + 11.231 GiB 其余张量 = 200.599 GiB**。包括 Engram 投影等小张量的 Engram 类别才是 118.196 GiB；不能再把这一数与含这些小张量的常驻预算相加。32 GiB VRAM 不是一个内存池，热权重、两个设备的 workspace 和长上下文 KV 都要单独保留。
3. **别把任一公开框架当作本机即插即用 oracle。** 固定 Transformers PR 忽略 DFly，且 Engram BF16 查表仍过 FP8 QDQ；固定 SGLang/vLLM 的原生 BF16 Engram 路径按 BF16 行直接归一化。精确哈希/权重解析应共用，但数值 oracle 要固定实现和版本，不能混比。vLLM 已核对的原生 AMD MLA/DFly 守卫要求 `gfx950`；即便 MI300 的在审补丁也不支持 `gfx1201` 或 `gfx906`。[HF modeling][hfcode] · [SGLang Engram kernel][sgengops] · [vLLM Engram kernel][vengops] · [ROCm guard][vamd]

### 固定工件与只读验证

- 线上主参照：腾讯 `tencent/Hy4.1-flash-INT4@511b3709fccd1889fbc2f5abb8b957fbdbaf1872`，HF API 的 `lastModified=2026-12-24T08:06:46Z`。本机路径 `/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4` 的 `config.json`、`model.safetensors.index.json`、`chat_template.jinja`、`generation_config.json` 与这版公开文件 **SHA-256 逐个一致**。前两者分别为 `2b8f40a51f6e9aae56e5671d1d53a2728609e44a147ab1ed74e885b19b8af001`、`4521c936396e13e5a8a681cb42ee20471b7a83f7c8cca2398816829a1f4533a1`。未做全量 weight payload 校验，不能把 metadata 一致写成全权重逐字节一致。[发布元数据][api] · [固定 config][cfg] · [固定 index][index]
- 配置识别：`HYV4FlashForConditionalGeneration` / `hy_v4_flash`，文本宽 3072、词表 120,832、模型最大位置 1,048,576；视觉是 27 层 SigLIP2 改造塔（width 1152、16×16 patch、2×2 merge）投影到 3072。与普通 Hy4-flash、BF16、FP8、GGUF 不混用 manifest。[INT4 config][cfg] · [模型卡][card]
- SSH 用标准库读完 **132 个文件头 / 2,213 个张量**：索引与 shard/键一一对应；记录的形状 × dtype 宽度与长度一致；payload 连续、无重复或越界；文件合计 **215,391,813,524 B**，其中头部 261,968 B，payload **215,391,551,556 B** 与索引一致。只读了少量指定 weight/scale 字节和四个 120,818 元素的 Engram vocab map；未映射或流式读完整大表。

| 互斥原始张量桶 | 字节 | GiB | 初始候选 |
|---|---:|---:|---|
| Engram 四张 BF16 大表 | 126,721,231,872 | 118.018 | SSD，按行读 |
| 41 层路由专家 packed + scales | 76,611,059,712 | 71.350 | GPU 热集 + RAM 专家，预算不足时显式 SSD 冷集 |
| 文本注意力（含 IndexPool） | 5,819,880,448 | 5.420 | 层所在 GPU |
| 文本 dense/shared/router/latent | 2,318,743,552 | 2.159 | 层所在 GPU |
| 目标 token embed + LM head | 1,484,783,616 | 1.383 | 热路径 |
| DFly2.1 | 1,277,709,840 | 1.190 | target-only 基线不加载；均在 shard 00132 |
| ViT / 投影 | 933,258,720 | 0.869 | text-only 不必驻 GPU；启用视觉再计入 |
| Engram 小张量 / iHC 和其余 norm | 224,883,796 | 0.209 | map 常驻主机；小投影跟层 |
| **其余张量小计**（第 3–8 行） | **12,059,259,972** | **11.231** | **还不含 KV、临时反量化、工作区或 runtime** |

## 2. 落盘格式：L0/L1 loader 合同

**INT4-g128：offset binary，不是用裸 nibble 当有符号补码。** `compressed-tensors` 对每个逻辑 `[out,in]` 行沿 K 打 8 weights / 32-bit word，小端；用无符号移位或移位后掩码。对列 `k`：

`q = ((uint32(word[k/8]) >> (4*(k%8))) & 15) - 8`；`W[o,k] = float(q) * float(BF16_scale[o,k/128])`。

`0x0 → -8`、`0x8 → 0`、`0xf → +7`；本份权重无 zero-point tensor。每个 MoE 层不是 512×3 个命名线性层，而是四个物理张量：[CT helpers][ctpack] 给出位布局，[CT block/group dequant][ctdequant] 给出乘法方向。融合顺序为 gate 在前、up 在后，由 [CT MoE packer][ctmoe] 与 [HF experts][hfcode] 交叉确认。

| `model.layers.L.mlp.experts.` 后缀 | 物理 dtype/shape | 每专家逻辑矩阵 |
|---|---|---|
| `gate_up_proj_packed` / `gate_up_proj_scale` | I32 `[512,3072,192]` / BF16 `[512,3072,12]` | `[3072,1536]`，先 gate 1536 行再 up 1536 行 |
| `down_proj_packed` / `down_proj_scale` | I32 `[512,1536,192]` / BF16 `[512,1536,12]` | `[1536,1536]` |

每专家 **3,649,536 B（3.4805 MiB）**，权重和 scale 同一 expert ID 各取一次。分片文件 offset 用 64 bit：`8 + header_len + data_offsets[0] + tensor_local_offset`。真实最小夹具：`model.layers.1.mlp.experts.gate_up_proj_packed[0,0,0]` = `0xd762889a` ⇒ `[2,1,0,0,-6,-2,-1,5]`；对应 BF16 scale bit pattern `0x383e`（`0.000045299530029296875`）。错用二补码立即失败。Draft LC 是**非 MoE**的同类存储：`weight_packed / weight_scale / weight_shape`，后者 I64 `[2]`；形状见下文。

**FP8-block128：磁盘 `F8_E4M3` 是 PyTorch `float8_e4m3fn`，不是 `E4M3FNUZ`。** 对逻辑矩阵 `[N,K]`，`W[n,k] = decode_E4M3FN(bytes[n,k]) * float(scale[n/128,k/128])`；scale 网格是 `[ceil(N/128),ceil(K/128)]`，实际 BF16、不是 inverse scale。FN：当 `e=0` 按 `(-1)^s·2^-6·(m/8)`；其它有限数按 `(-1)^s·2^(e-7)·(1+m/8)`；`e=15,m=7` 是 NaN，最大有限值 448。文件头可区分 FN / FNUZ；后者 bias、零与 NaN 编码不同，不能只换 dtype 标签。[Safetensors 类型][stypes] · [Python dtype mapping][stmap] · [HIP FP8][fp8]

- 真实 FP8 夹具：`layers.1.self_attn.q_b_proj.weight[0,0:8]` 十六进制 `e6 e6 d5 62 75 68 ea e2`，解码 `[-56,-56,-13,40,208,64,-80,-40]`；`weight_scale[0,0]` = BF16 `0x3977`，`q_b_proj` 的权重与 scale shapes 是 `[8192,1024] / [64,8]`。SWA 同层型矩阵有 64 heads，例如第 2 层是 `[16384,1024] / [128,8]`。第 0 层 `linear_gate/o_proj/q_b_proj` 的实际落盘是 BF16、无 FP8 scales；不能仅凭名称/regex 推断所有层同 dtype。
- **激活合同与存储分开。** JSON 声明：主干 FP8 的激活动态 FP8 group128，routed MoE INT4 声明动态 FP8 per-token，draft block-FP8 linears 声明 per-tensor，private FP8 head 声明 group128，INT4 LC 声明 per-token；后两组嵌在 `draft_fp8_block_dfly` 内，不能忽略。与 [SGLang 配置展开][sgconf] 对照。SGLang 源码本身还区分 CUTLASS W4A8、Triton W4A16 专家回退、Marlin W4A16 LC；**tuple 一样不等于运行的 QDQ、舍入链或 logits 一样**。先做权重解码 + FP32 accumulate 参考；用选定 serving 后端做激活 QDQ/每层 compare，显式记录 backend 和容差，不把 W4A16 自动标成 W4A8 parity。不要为常驻全部专家反量化；只在 kernel tile/短生命周期 scratch 中展开。[SGLang MoE][sgmoe4] · [SGLang LC linear][sglc4]

## 3. 主干数学：L0/L2 先比中间量

**Latent MoE。** 输入 `x∈R^3072`；`s=sigmoid(W_router x)`，用 FP32 `top16(s + e_score_correction_bias)` 选专家，**混合权重使用未加 bias 的 `s`**：`a_e=3.998 * s_e/(Σ_selected s + 1e-20)`。本模型 `n_group=topk_group=1`。令 `z=W_pre x∈R^1536`；`(g,u)=split(W_gate_up z)`；专家输出 `W_down [SiLU(min(g,10)) ⊙ clamp(u,-10,10)]`。先在 latent 维加权求和，再 `W_post` 投回 3072，加 full-width shared expert，之后 sandwich RMSNorm。第 0 层是 13824 中间维的 dense FFN，不能把 routed 的 clamp 套到它和 shared expert 上。[HF experts/MoE][hfcode]（L155–286） · [SGLang Flash model][sgmodel]（L1490–1616）

**Gated MLA、sink、RoPE。** 文本 RMS epsilon `1e-5`。`q_a→RMSNorm→q_b`（rank 1024）；`kv_a x=[c_raw(512), k_rot(64)]`，只 norm `c_raw` 得 `c`。展开参考 `k_nope,h=W_K,h c`、`v_h=W_V,h c`；每头 logit `ℓ_j=(q_nope,h·k_nope,h,j + q_rope,h·k_rope,j)/sqrt(256)`。DSA 32 heads / θ=10⁷；SWA 64 heads / θ=10⁴，因果 `[t-511,t]`。两者 192 NoPE + 64 RoPE，value/head 256。位置是 interleaved 3-axis MRoPE `[12,10,10]`，文本三轴相同；测试 mm 位置三轴不同、chunk/prefix 续跑。每头的学习 `sink_h` 是 softmax 分母中的**附加 logit，value 为 0**：

`a_h = Σ_j exp(ℓ_j−m)·v_j / (exp(sink_h−m) + Σ_j exp(ℓ_j−m))`，`m=max(sink_h,max_j ℓ_j)`。
先 `a_h ⊙ sigmoid(linear_gate(x)_h)`，后展开并 `o_proj`，再走 attention post-norm；gate 不是 Q/K/softmax 参数。Split-K 合并时 sink 只加一次。MLA 可等价用 `(W_K,hᵀ q_nope)·c` + RoPE，并把 `W_V,h` 移到对 `c` 加权求和之后；不能把逐 head 的 sigmoid gate 移到 `W_O` 后。以显式展开版验收 coefficient/axis 再做吸收低秩版。[HF rotary/attention][hfcode]（L77–152、618–810、1042–1064） · [AMD Flash attention][vamd]

**iHC = identity residual，四路，不是 mHC/Sinkhorn。** `X=[4,3072]`；对 attention 和 FFN 分别用自己的一套 FP32 参数。`u=(F·flatten(X))/sqrt(mean(flatten(X)^2)+1e-5)`，`F=[8,12288]`，前、后各 4 logits。`p=σ(s_pre u_pre+b_pre)+1e-6`，`r=2·σ(s_post u_post+b_post)+1e-6`；`x=Σ_i p_i X_i`，`X_i′=cast(X_i+r_i·Sublayer(x))`，FP32 更新后回模型 dtype。Norm 的次序是先子层输入 norm，再子层结果的 sandwich norm，再分到各分支。Engram 先加到四流原状态；末尾还有独立 4 路 pre-style `hc_head` collapse 后进最终 RMSNorm、目标 BF16 LM head（按配置 FP32 logits 路径）。不是 4 个独立 token/KV；不要删掉任一路或对 `p` 做 softmax。[HF iHC/decoder/head][hfcode]（L950–1090） · [SGLang iHC kernel][sgihc]（CUDA SM90/100/103，只借运算/舍入次序，不直接移植 CTA cluster）

**IndexPool（compressed_indexer）不是逐 token 细筛，也不压掉主 MLA KV。**

1. 参考把 causal 有效 token 按 4 个一组，`k_i=RMSNorm(W_token x_i)∈R^128`。对每维 `d` 做 `P_d=Σ_i softmax_i((W_gate k_i)_d+APE[i,d])·(W_value k_i)_d`，FP32 pool（配置 `gated`），之后 RMSNorm，尾 64 维用**组首**位置旋转。查询 `q=W_query q_a_norm` → 16×128，用自己的位置旋转尾 64。`score_g=Σ_h (W_head x)_h·ReLU(q_h·K_g)/sqrt(16·128)`；无对组的 softmax。[HF IndexPool][hfcode]（L289–421、L466–603）
2. `skip_fine_select=true`、group top-k=512、token cap=2048。具体参考路径是 **至多 511 个严格更早的完整组 + 预留 4 槽放当前组的因果前缀**，不是 512 个历史组再附当前组。无效槽为 -1，逻辑 token rank 转实际 KV page slot。不要读未来 token，不要重复当前组，不要在 prefill chunk/cached prefix 边界重置分组。FP32 ties 可单测；后端 `topk` 并列顺序未必保证一致。优先验序列 `t=0,3,4,511,512,2047,2048`、ragged/left-pad、packed 序列、prefill 与 decode 一致性。PR 描述与后续实现可能不同，以固定代码 + fixture 为准。[HF reference selector][hfcode]（L324–381） · [SGLang expand kernel][sgidx]（L1065–1164）
3. 部署参考和 FP32 参考不能混成一份金样；SGLang 路径 RoPE 后做 Hadamard + FP8 E4M3FN，`scale=2^ceil(log2(max(maxabs,1e-4)/448))`；cache 是 128 B key + FP32 scale，归属组首 slot。能抄页表/展组合同，不能拿这个 activation 的 power-of-two scale 代替模型权重 BF16 scale；生产 index mask 需逐 token 对照 upstream。（按低精度打分发生近并列时，记录分数 margin 和具体索引。）[SGLang IndexPool][sgidx]（L1–65）

## 4. Engram：确定的 hash/offset 与有分歧的数值语义

- **字节与哈希可定死。** 四张表按配置每层 16 个 prime-sized bucket 切片（前 8 bigram，后 8 trigram），每行 96×BF16 = **192 B**；每阶拼出 768 维，两阶合计 1536 维。四份冻结 I32 `lookup_table[120818]` 的字节哈希相同，`max=92619`（压缩词表 92,620），`map[120002]=91804`。不能对原 tokenizer 重做 Unicode 归一化代替这张表。
- **整数合同。** 输入 `u=(map(t),map(t−1),map(t−2))`，缺前文用映射后的 pad，按逻辑序列边界而不是本批 chunk 边界补。对配置层号 `L∈{2,12,22,32}`，用 `default_rng(engram_seed+10007·L)`，从 `[0,max(1,INT64_MAX//92620//2))` 取 3 个 I64，再 `m=2·draw+1`。`x_i=u_i*m_i`，`h_2=x_0 xor x_1`，`h_3=h_2 xor x_2`。用该阶第 `j` 个模数 `p_j` 取 `h_order mod p_j`，加跨两阶顺排的 `Σ_{k<j}p_k` 得平坦行号。图像/视频占位及 padding **当前位置**屏蔽残差；不等同于任意删除其对后续合法文本的历史作用。越过 120818 的 vocab padding ID：HF/vLLM 用映射 pad，SGLang #61121 head 用 identity 扩展；把这种输入单列为 backend 差异用例，不拿它判断合法文本 hash 是否匹配。[HF Engram/hash][hfcode]（L813–947、L1312–1325、L1722–1735） · [vLLM Engram][veng]（L35–89） · [SGLang hasher][sgmodel]（L973–1153）
- **本机真实查表夹具。** 取 `(当前,前一,前二)=(120000,120002,120002)`，映射 `[91802,91804,91804]`；用已有 NumPy 2.5.5 与实际 map/max/prime 重算，以下行与原 shard 指定字节核读。第 2 个配置层的 3 个乘子是 `[81853575799317,39690085502883,24229915018165]`；head 8（第一 trigram head）的平坦行 `91716212` 是第二阶切片校验。

| 配置层 / 0-based 张量层 | 第 0 head 平坦行 | shard 序号 / 文件起始 byte offset | 该行前四个 BF16 位型 |
|---|---:|---|---|
| 2 / 1 | 4,258,903 | 00102 / 817,709,528 | `3e2a bf59 bd92 3f8b` |
| 12 / 11 | 8,690,649 | 00072 / 1,668,604,760 | `3ecf bfe4 3f91 bf1d` |
| 22 / 21 | 2,399,484 | 00040 / 460,701,080 | `3f0d bd6d 3a59 3e84` |
| 32 / 31 | 6,924,139 | 00001 / 1,329,434,840 | `bdcf bdff be6c be44` |

- **残差合同。** 各 96 维以自己的 `lookup_gamma` RMSNorm，再拼 `e∈R^1536`。四套 `k_i=RMSNorm(W_Ki e+b_Ki)`，`u_i=RMSNorm(X_i)`，`a_i=k_i·u_i/sqrt(3072)`，`g_i=σ(sign(a_i)·sqrt(max(|a_i|,1e-6)))`；共享 `v=γ_pre⊙RMSNorm_no_affine(W_V e+b_V)`，加到 `X_i` 的量是 `(g_i+γ_i)⊙v`（注意 cast/相加顺序）。SGLang kernel 的 row/value norm eps 是 FP32 machine epsilon，key/query norm eps 是 BF16 machine epsilon；不能套 text RMS epsilon。该 kernel 在无 scale 的 BF16 路径无额外 FP8 QDQ；HF PR 明确无条件执行 per-row E4M3FN QDQ（即使 JSON `engram_fp8_embedding=false`），且等价公式也可能有不同的中间 rounding。**先以两个原生 serving 路径对照 BF16 bytes→row norm→残差，再保留 HF QDQ 作为单独参考模式；这里未跑上游引擎，不能宣称最后一位 parity。**[SGLang Engram][sgengops]（L21–50、L92–148） · [vLLM Engram ops][vengops] · [HF QDQ][hfcode]（L852–857、L923–947）
- **实际 SSD 读。** 本机四张大表文件头后 payload 起点均 `152` B。基线 `pread` 按 byte offset、循环短读，固定大小行缓存、cold/warm 分别计数，`POSIX_FADV_RANDOM` 仅作 hint。若做 direct，对每个文件查 `statx(STATX_DIOALIGN)` 的 mask、内存对齐、读 offset/len 对齐；未报告是未知，已报告为 0 表示不支持。按覆盖 `[offset,offset+192)` 的对齐窗口读后切片，同页去重，跨页/EOF 单独验；`O_DIRECT` 和 `io_uring` 正交，前者有的 FS 对不对齐请求可能退回 buffered。先测同步 buffered，再测 direct + 有界队列/注册缓冲，不能凭吞吐声明绕过了 page cache。[pread(2)][pread] · [open(2)][open] · [statx(2)][statx] · [io_uring_enter(2)][uring]
- 64 行/目标 token ⇒ **12 KiB 有效数据**。若是 4 KiB 对齐、无命中/合并，基线每行一页即 256 KiB；当前 `152+192r` 布局在 64 个可能页内起点里有 3 个跨页，均匀模型约 **268 KiB/token**，不是实际 NVMe 流量/时延。先按所有层 row IDs 提前发 I/O、按页合并，按序列共享只读行缓存；验收 P50/P95/P99、平均请求/行、缓存命中、读取放大、RSS 与 I/O 队列。实际就绪时限是该层开算前，不能让最晚一笔同步阻塞全 token。避免把 118 GiB mmap 当作有界缓存；不要全局 drop caches。可对照 `qwen4-infra2/main@69bc2b0:engine/core/engram_ssd_q8.cpp:108` 与 `:177` 的 pread/hint，但参考的 136 B/Q8 布局不是本模型 192 B/BF16。

## 5. DFly2.1：真实 draft 图与验收

- 5 层 dense MLA（32 heads，FFN 9216），不走主干 iHC；复用 0-based target KV **及** index 层 `[25,29,33,37,41]`，index cap 2048。前一轮 target 生成 anchor 时捕获 hidden 和稀疏选择；不为 drafter 再维护整个 1M KV 或单做 index 打分。临时 draft slots 与持久目标 KV 不是一回事。`dfly_block_size=8`、`dfly_sample_from_anchor=true`、`mask_id=120009`：**V=8** 验证行是 anchor + 7 proposals；**Q=7** draft queries 是 anchor + 6 masks，7 个 logits 位置从 anchor 开始。不要把通用论文里 anchor+γ masks 的老约定套给这个 2.1 工件。[INT4 config][cfg] · [DFly2 论文][dfpaper] 第 3 节 · [AngelSpec 2.1 recipe][ange] · [SGLang draft code][sgdraft]（L329–424）
- **fuse012**：`f=W_eh·concat(RMSNorm_e(E(anchor)),RMSNorm_h(h_target))`；同一个 `f` 乘三组**学习的逐通道 gate**分别加到 slots 0、1、2，顺序是 `[embed,hidden]`，不是另跑三份投影或对 gate 再套 sigmoid。目标捕获点必须接固定引擎的前置 final hidden（AngelSpec recipe 有 pre-norm capture parity）。Draft 最终 norm 后，用另一个 FP8-block 私有 head 算 `z_s=W_draft h_s`；不是 target `lm_head`，也不是普通 MTP 层。[SGLang fusion][sgcommon]（L471–524） · [AngelSpec capture recipe][ange]
- **Logit correction 及置信头。** Slot `s=0..6` 的前一 token 起始为 anchor，之后为刚提议的 token。`x_s=concat(RMSNorm_h(h_s),RMSNorm_e(E(prev_s)))`，`r_s=slot_scale[s]·W_down[SiLU(W_gate x_s)⊙W_up x_s]∈R^128`，`z'_s=z_s+W_out r_s`。四个 LC INT4-g128 逻辑形状实读 `[3072,6144]` gate/up、`[128,3072]` down、`[120832,128]` out；`slot_scale[7]`。置信度 `σ(w_conf·[h_s;r_s]+b_conf)`，权重 BF16 `[1,3200]`。**跨 slot 有离散 token 依赖**，MLA 可以 block-parallel，但 LC 的最终采样/argmax 不能假装 7 槽完全独立。先不要把 confidence 当接受概率或改写目标 logits 的信号。[SGLang LC/confidence/提议循环][sgcommon]（L565–673、L709–718、L823–911） · [AngelSpec released-shape test][anT]
- **只让目标模型决定已提交 token。** Greedy 按连续匹配前缀接受；第一个不匹配处输出 target token，全匹配再附目标 bonus。强制 0–7 各种接受长度，比对 token、下一步 logits、事务后的 KV 长度/页表、IndexPool tail、Engram 前两 token 状态。候选 index/rows 可预取但只有接受前缀才能提交。先保留 target-only；本机无完整 draft parity。非贪心若未来实现 exact speculative rejection，必须以真正抽样的逐槽 `q`（含 LC、同一历史与相应采样过滤）接受 `min(1,p(y)/q(y))`、拒绝时从归一化 `[p−q]_+` 采样，不能“first mismatch + greedy”。SGLang 配方要求 greedy（`temperature=0` 或 `top_k=1`），且非贪心、grammar/strict tools 关闭 DFly。[SGLang cookbook][sgr] · [speculative decoding 论文][spec]
- **性能否决条件。** 每轮记 accepted prefix 分布、draft/verify/copy/dequant 时间、target-only 与 per-accepted-token 的实际 DDR/PCIe 字节。固定 7 提议时，每轮期望输出 `1+Σ_{i=1..7}Pr(accepted_prefix≥i)`，除以整轮时长，不能用 verify 宽度 8 当收益。已发布 NVIDIA 吞吐与 paper 里的多卡、并发/上下文不同，不用作本机目标或“必然加速”。

## 6. 三层内存与 MoE 执行：先测少搬权重，再做复杂策略

| 外部证据 | 借鉴的机制 | 不可照抄的前提 |
|---|---|---|
| [Fiddler v3][fiddler] · [PoC][fiddlercode] | 按每专家实际 token 数选择 CPU 执行移动 activation vs GPU 执行移动权重。 | PoC 的 CPU/PyTorch 与 RTX/L4 基准不是本机 AVX2 INT4 数。 |
| [KTransformers / KT-Kernel AVX2][kt] | AVX2+FMA 无 AMX/AVX512 路径；参考 pack/dequant 和 CPU 专家 worker 的分工。 | 其教程是 Linux + NVIDIA，要求模型能容纳于主机内存；不是 Radeon backend 或本模型 CT 格式的兼容声明。 |
| [ik_llama.cpp][ik] | CPU AVX2 量化 matvec/GEMM、专家在不同 backend 上的轮廓。 | README 仅承诺 CPU/CUDA 完整高性能；`-rtr` 在 mixed MoE 可让某些重排张量固定在 CPU，需分开测 prefill。GGUF packing 不是 CT INT4。 |
| [MoE-Infinity][moeinf] · [仓库][moeinfcode] | 单请求层/专家访问轨迹；以 trace A/B 比静态热集、LRU 与预测预取。 | 论文版和开源仓不同；预取是**搬权重**，错误带宽/污染可能盖过收益。必须与 CPU resident 对照。 |
| [PowerInfer][pi] · [PowerInfer-2][pi2] · [FastDecode][fastdec] | 前两者借热点驻留/分段异步 I/O 与流水；FastDecode 借“算子靠近状态”。 | 神经元热点 ≠ 专家热点，手机 UFS/CPU/NPU ≠ NVMe/HIP；FastDecode 主要卸载 **KV-attention**，不是 MoE 权重算法。 |

**L1 先解容量不等式。** 分 GPU 写 `free_i = usable_i − hot_i − KV_i − graph/workspace_i − margin_i`；RAM 账要另列进程/COW、pinned、I/O/cache 等。装 16 / 18 GiB 专家到 VRAM，剩 **55.35 / 53.35 GiB** 专家在 RAM；约 57 GiB 可用时只剩 1.65 / 3.65 GiB 给其它主机常驻，不能盲 pin 所有 expert DRAM，也不能再放 118 GiB host Engram。若两个约束不能同时满足，先启用有界 SSD 冷专家层并记录 miss，或缩短 context/关闭 ViT、DFly，不能寄希望于匿名页不触碰或 swap。避免 RAM/VRAM 同时留两份热专家与转换副本；预留迁移所需 scratch 的峰值。

- **KV 基线**（显式设计，不是上游 allocator 占用）：BF16 latent+rotary `1152 B/token/layer`，`12·1152·T + 30·1152·min(T,512)`；另假设自实现只给每组存一条 BF16 index key：`12·ceil(T/4)·128·2`。128K 时分别约 **1.704 GiB KV + 0.094 GiB index**，1M 时 **13.516 GiB KV + 0.750 GiB index**，再加 tails、页粒度、映射、draft 临时态等；特定 SGLang cache 按 slot 分配，不能套该压缩 key 理论容量。**把 1M 写成规格上限，不是部署默认。** 已装 18 GiB 专家 + 全热权重 + BF16 1M KV/Index 已超过 32 GiB，尚未计 workspace。
- **单请求 decode 的单位经济性。** 全不命中需要遍历 `41×16×3,649,536 = 2,394,095,616 B/目标 token`（仅 routed packed+scale；约 2.23 GiB）。以路由均匀、GPU 放 18 GiB，假设 DDR 有效带宽 40 GB/s 且其余专家全部 RAM，纯 DDR 上界约 **22.3 tok/s**；未计同步、计算、NVMe 或 PCIe，也没有实测 40 GB/s。一个 RAM 专家搬 BF16 latent 输入/输出是 `2×1536×2 = 6144 B`（按 expert 计，分派 metadata 另计）；搬 packed 专家约 `3.48 MiB`。按 token+设备合并分派/回收还能少传；共享 FFN 和 latent pre/post 尽量留在层所在 GPU。PCIe Gen3×16 的线路上界约 15.75 **GB/s**（非实测，实际 negotiated 宽度待测），单 expert 理想 H2D 下界约 232 µs，尚未计提交/同步。K=1 先测 CPU AVX2 tile 解码/GEMV + GPU 热专家并行，避免默认每个 miss 都流到 VII。
- **K=8 / prefill**：对每层按 expert ID 聚合 token 后选择路径；记录 unique experts `U(K)` 和 multiplicity。均匀独立参照 `E[U(K)]=512·[1−(1−16/512)^K]`，K=8 约 **114.84** 而不是只读 16 个；真正复用看路由热点和 DFly 接受长度。沿 RTX/AMD 分别评估端到端 `T_cpu = dispatch + AVX2 + gather` vs `T_stream = uncovered_H2D + GPU + sync`，并以 bytes、P95 和覆盖率确定阈值。DDR/PCIe/SSD 同时运行会竞争主机带宽，要测 overlap，不以单独跑的 GB/s 相加。
- **缓存 A/B 顺序**：先固定 trace 比较每层静态热点与普通 LRU；再试有界的高频保护 + probation（防长 prefill 淘汰 decode 热集）。键含 model revision/layer/expert/格式/设备；合并并发 miss，热 set 只收对本设备有用的重用。精确 route 只在本层 router 后才可用；预测下一层只能做低优先级候选，统计 useful/issued、pollution、late、eviction 与 H2D 真实字节。先给 Engram 读设 I/O 预算，别让 speculative weight prefetch 把 SSD 随机读 P99 打爆。SGLang 的 [Engram host-placement PR][sgcpu] 是把整张表留 CPU pinned，cookbook 的 [HiCache][sgr] 是 KV/IndexPool/prefix 状态分层；两者都不是能在 57 GiB RAM 上工作的 118 GiB SSD 表 loader。

## 7. 双 AMD 上线边界

- AMD 兼容矩阵的 10.2 / HIP 7.17 与本项目标注一致；RX 9070 XT `gfx1201` 在公开选择范围，**Radeon VII/gfx906 不在相同发布版的受验证 GPU 列表**。私有 `rocm102` 的“双目标可编译”不等于其 CK、rocBLAS/Tensile code objects、hipBLASLt 和 AITER 全覆盖。固定运行时路径/版本，显式打包两套 ISA；验证目标库二进制与每个形状、dtype 的 dispatch，而非成功链接就算通过。vLLM [#73233][v73233]/[#73237][v73237] 在审扩展的是 **gfx942**（MI300/325），不是这两卡；不要绕守卫假装日零支持。[ROCm 矩阵][roc] · [ROCm LLVM][llvm] · [Tensile 参数][tensile] · [vLLM AMD gate][vamd] · [vLLM DFly guard][vdfcfg]
- 以 wave32 / wave64 分派专门化 kernel，使用各自宽度与能装 64 位 lane mask 的类型；测试跨 wave、尾块不整齐、active mask 和逐层选择顺序；不要把 CUDA `0xffffffff`、warp 内隐式同步或 shuffle width=32 直接搬到 wave64。先让 `gfx906` 用软件 FN→FP16/BF16（必要处保 FP32）与 FP32 累加；查表/位运算先验 256 个码（±0、subnormal、448、NaN），乘 block scale 后再验转换精度。`gfx1201` 的 FP8 数据类型支持 ≠ 所需 FP8 gemm/tile 的硬件加速已确认。两卡首轮都可用同一软件数值基线，分开标注性能路径。[HIP FP8][fp8] · [hipBLASLt solution predicates][hiplt]
- **无 P2P 的保守基线**：先压缩成小 activation；同一锁定 HIP runtime 中按 device 分 stream，`GPU A D2H → 源事件完成（主机等待/报错） → GPU B H2D → 目标事件完成后消费/复用缓冲`。有界的双/三缓冲 `hipHostMalloc`，每槽有生命周期；不把 mapped 指针当直接 P2P，跨设备 event wait 不在正确性基线内。验证方向、时延分布、大小/对齐、循环复用和真实 overlap，再评估优化。单个 BF16 iHC 层边界是 24 KiB/token；比较“少数整层交界”与“9070XT 持热状态 + VII resident-expert island”的同步次数与传输字节，**不建议**先做无 P2P 的逐层同步 TP2。参考 `qwen4-infra2/main@69bc2b0:engine/core/tp2_comm.hip:338` 的 mapped mailbox 可作为候选，不替代正确性基线。[HIP host memory][hiphost] · [HIP async][hipasync]

## 8. 服务与应用验收

- 腾讯 [固定模型卡][card] 的日零生产入口是专用镜像：`vllm/vllm-openai:hy41-flash` / `lmsysorg/sglang:hy4.1-flash`；vLLM recipe 的验证硬件是 8×H200 或 4×GB200，默认 Engram 约 127 GB host RAM，该配方测试最长 131,072 tokens。SGLang 的 INT4 cookbook 覆盖 8×H200、4×B300/GB300，不对本机成立。vLLM KV/DFly 的 FlashMLA、AITER 各有限制；SGLang [日零 PR #61121][sgpr] 仍在审，cookbook 与镜像的源码版本可能不同。上线记录 checkpoint SHA、镜像 digest、runner/backend 与所有选项，优先用能运行的专用镜像做外部数值/行为参照，不要求本机兼容它。HF [#50903][hfpr] 截至复核仍 open，目标原是 Hy4-flash，明确忽略 `dfly_layers`，不能据它承诺 4.1 INT4/DFly end-to-end。
- **最小 UX 先做文本 target-only + OpenAI SSE。** `/v1/models` 验实际 ID，别把镜像示例 ID 和 `--served-model-name hy4.1-flash` 混用。固定 [模板][chat]、[生成参数][gen]：模板只收 `high`/`no_think`，默认 `high`；快速回复传 `chat_template_kwargs.reasoning_effort="no_think"`，不是通用 `reasoning=false`。官方推荐的 `temperature=0.9,top_p=1` 不等价 SGLang DFly greedy；用请求路由/显式互斥做区分。视觉用 `image_url` content part，模板拒绝 system 消息携图；先单图片与文本，不能从视频 marker 推断每个端点已支持视频。
- **客户端可见指标与契约。** 记录 TTFT、首个非空 **正文**时间（排除 reasoning/tool delta）、总时长/中间 chunk 间隔、截断、工具调用成功率、cancel 后资源归还；按 `high/no_think`、上下文阶梯、cold/warm、并发、有/无 DFly 报 p50/p95/p99。启用 Hy 专用 parser（vLLM `hy_v4`；SGLang recipe `auto`）并分开收正文、reasoning、逐 index 拼接的工具调用参数；测多 tool、历史 `function.arguments` JSON 如何解码、断开/usage 缺失不计零。目标应用先做文档变更（回读未修改区）、表格变更（公式重算）、前端生成（实际渲染）三个任务完成基准，而不只测输出 tok/s。 [vLLM recipe][vrecipe] · [SGLang cookbook][sgr] · [vLLM per-request metrics][vmetrics]（latest 文档字段需在固定镜像验证）。
- **GGUF 只作另一路选型。** [AngelSlim][gguf] 的量化来自 BF16，不是本份 CT INT4；其 README 引用的 llama.cpp [#32517 状态][ggpr] 已关闭未合并，不能用旧说明概括当前主线。[AtomicChat 工件][atom] 发布者报告 llama.cpp b13681 的文本/工具小样验证（4K、无 projector、无 DFly）。这不证明本份权重、视图模型、SSD Engram 或 Radeon VII 可用；本轮没运行 GGUF。

## 9. 下一次验证入口（不占用本轮 GPU）

| 先后 | 责任 | 先做、过关后再优化 |
|---|---|---|
| P0 | L0 | Fixture 固定 checkpoint SHA：逐 bit 检查 INT4 nibble、FP8 字节、g128/128×128 scale、Engram 四处 raw row；DSA/SWA 层位、IndexPool 因果/真实 slot；分别比 native BF16 lookup 与 HF QDQ 路径，不混用。 |
| P0 | L1 | 从上方互斥字节账生成两卡及 host 的峰值预算；SSD buffered 基线与 direct/io_uring A/B；显式记录工作集、read amplification、tail latency、短读/fallback 与 RSS。 |
| P1 | L2 | 先 BF16/FP32 MLA+sink/iHC 与 INT4-slice compare；然后两卡分开验证 wave/BLAS fallback，做 K=1/8 的 CPU vs staged-GPU 对照。真 GPU 测试由执行 lane 走 `gpu_lock.py` 并写 ledger。 |
| P1 | Serving / R2 | 4K → 32K → 128K 测目标单路、启闭 ViT 与 DFly 的内存/时延。DFly 先过 0–7 接受/拒绝事务与 greedy 文本一致性，再用实测 accepted/token 与 CPU/SSD 字节判速度收益。 |
| 下轮复核 | R1 | 跟踪 Transformers #50903、SGLang #61121/#61207、vLLM AMD 守卫和 GGUF 真实版本；仅在有新发布、可重现 parity 或 lane ledger 时更新档案。 |

## Sources

- 工件：[HF API][api] · [INT4 config][cfg] · [safetensors index][index] · [发布模型卡][card] · [chat template][chat] · [generation config][gen]。
- 参考代码：[Transformers #50903][hfpr] / [modeling][hfcode] · [CT pack][ctpack] / [dequant][ctdequant] / [MoE packer][ctmoe] · [Safetensors Rust][stypes] / [Python binding][stmap]。
- 原生 runner：[SGLang #61121][sgpr] / [Flash model][sgmodel] / [IndexPool][sgidx] / [iHC][sgihc] / [Engram kernel][sgengops] / [DFly config][sgconf] / [draft][sgdraft] / [logit correction][sgcommon] / [W4AFP8 MoE][sgmoe4] / [W4AFP8 linear][sglc4] · [vLLM Engram][veng] / [lookup kernel][vengops] / [AMD attention][vamd] / [DFly guard][vdfcfg]。
- 研究：[DFly2][dfpaper] / [AngelSpec 2.1][ange] / [2.1 tests][anT] · [Speculative Decoding][spec] · [Fiddler][fiddler] · [KT-Kernel AVX2][kt] · [ik_llama.cpp][ik] · [MoE-Infinity][moeinf] · [PowerInfer][pi] / [PowerInfer-2][pi2] · [FastDecode][fastdec]。
- 平台：[pread][pread] · [open][open] · [statx][statx] · [io_uring_enter][uring] · [ROCm 矩阵][roc] · [ROCm LLVM][llvm] · [FP8][fp8] · [Tensile][tensile] · [hipBLASLt][hiplt] · [HIP host memory][hiphost] / [async][hipasync]。
- 服务及 PR：[vLLM recipe][vrecipe] / [metrics][vmetrics] / [#73233][v73233] / [#73237][v73237] · [SGLang cookbook][sgr] / [Engram placement #61207][sgcpu] · [AngelSlim][gguf] / [llama.cpp #32517][ggpr] / [AtomicChat][atom]。

[api]: https://huggingface.co/api/models/tencent/Hy4.1-flash-INT4
[cfg]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/config.json
[index]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/model.safetensors.index.json
[card]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/README.md
[chat]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/chat_template.jinja
[gen]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/generation_config.json
[hfpr]: https://github.com/huggingface/transformers/pull/50903
[hfcode]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py
[ctpack]: https://raw.githubusercontent.com/vllm-project/compressed-tensors/c5128863a2cbd301f02905a0a5e7b241d78f9b38/src/compressed_tensors/compressors/pack_quantized/helpers.py
[ctdequant]: https://raw.githubusercontent.com/vllm-project/compressed-tensors/c5128863a2cbd301f02905a0a5e7b241d78f9b38/src/compressed_tensors/quantization/lifecycle/forward_helpers.py
[ctmoe]: https://raw.githubusercontent.com/vllm-project/compressed-tensors/c5128863a2cbd301f02905a0a5e7b241d78f9b38/src/compressed_tensors/entrypoints/convert/converters/moe_expert_packer.py
[stypes]: https://raw.githubusercontent.com/huggingface/safetensors/main/safetensors/src/tensor.rs
[stmap]: https://raw.githubusercontent.com/huggingface/safetensors/main/bindings/python/src/lib.rs
[sgpr]: https://api.github.com/repos/sgl-project/sglang/pulls/61121
[sgcpu]: https://api.github.com/repos/sgl-project/sglang/pulls/61207
[sgmodel]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_flash.py
[sgidx]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py
[sgihc]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/kernels/jit/csrc/hunyuan/ihc_exact_3072.cuh
[sgengops]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/kernels/ops/embeddings/hy4_flash_engram.py
[sgconf]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/configs/hy_v4_dfly.py
[sgdraft]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_flash_dfly.py
[sgcommon]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_dfly.py
[sgmoe4]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a8_fp8_moe.py
[sglc4]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a8_fp8.py
[veng]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4_flash/common/engram.py
[vengops]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4_flash/common/engram_ops.py
[vamd]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4_flash/amd/attention.py
[vdfcfg]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4/dfly_config.py
[v73233]: https://api.github.com/repos/vllm-project/vllm/pulls/73233
[v73237]: https://api.github.com/repos/vllm-project/vllm/pulls/73237
[dfpaper]: https://arxiv.org/html/2611.34776
[ange]: https://raw.githubusercontent.com/Tencent/AngelSpec/a82c5bd89cdff9f984692b93e90fb1ebf5777af5/examples/hy-v4-1-flash-dfly21/README.md
[anT]: https://raw.githubusercontent.com/Tencent/AngelSpec/a82c5bd89cdff9f984692b93e90fb1ebf5777af5/tests/test_hy41_flash_dfly21.py
[spec]: https://proceedings.mlr.press/v202/leviathan23a.html
[fiddler]: https://arxiv.org/html/2402.07033
[fiddlercode]: https://raw.githubusercontent.com/efeslab/fiddler/main/README.md
[kt]: https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/kt-kernel/AVX2-Tutorial.md
[ik]: https://raw.githubusercontent.com/ikawrakow/ik_llama.cpp/main/README.md
[moeinf]: https://arxiv.org/html/2401.14361
[moeinfcode]: https://raw.githubusercontent.com/TorchMoE/MoE-Infinity/main/README.md
[pi]: https://raw.githubusercontent.com/SJTU-IPADS/PowerInfer/main/README.md
[pi2]: https://arxiv.org/html/2406.06282
[fastdec]: https://arxiv.org/abs/2403.11421
[pread]: https://man7.org/linux/man-pages/man2/pread.2.html
[open]: https://man7.org/linux/man-pages/man2/open.2.html
[statx]: https://man7.org/linux/man-pages/man2/statx.2.html
[uring]: https://man7.org/linux/man-pages/man2/io_uring_enter.2.html
[roc]: https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
[llvm]: https://rocm.docs.amd.com/projects/llvm-project/en/latest/reference/rocmcc.html
[fp8]: https://rocm.docs.amd.com/projects/HIP/en/latest/reference/fp8_numbers.html
[tensile]: https://rocm.docs.amd.com/projects/Tensile/en/latest/src/cli-reference/tensile-create-library-cli.html
[hiplt]: https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/conceptual/pci-chip-id-predicates-walkthrough.html
[hiphost]: https://rocm.docs.amd.com/projects/HIP/en/docs-6.1.0/how-to/programming_manual.html
[hipasync]: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html
[vrecipe]: https://recipes.vllm.ai/tencent/Hy4.1-flash
[sgr]: https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash
[vmetrics]: https://docs.vllm.ai/en/latest/features/per_request_metrics/
[gguf]: https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF/raw/main/README.md
[ggpr]: https://api.github.com/repos/ggml-org/llama.cpp/pulls/32517
[atom]: https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF/raw/main/README.md
