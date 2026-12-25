# R1 Wave 6 — Serving / ViT 集成、冷装物理上限与长会话峰值守卫

基线：`main@de8807f`，交付前对照新合入的 `34e9803` [L5][l5]。目标是 oak-direct 的 Hy4.1-flash-INT4、Ryzen 3900X / 约 60 GiB DDR4（无 swap）、RX 9070 XT 16 GiB（GPU0，经 X570 Gen4×4）、Radeon VII 16 GiB（GPU1，CPU 直连 Gen3×16）和 `/mnt/z`。以 [Wave 3 拓扑][wave3]、真实模型头和 [L0–L5 证据][score] 为准，不沿用章程的早期预估。本轮只读源码、上游、远端配置和模型头，做 CPU 内存夹具；**零 GPU，无新推理、构建、装载或磁盘基准**。

| 决策 | 结论 |
|---|---|
| **先接单序列 HTTP/SSE，再接长上下文与媒体。** | L4 有 **11.27 tok/s** 的短文本 target 和 K8 因果重放，不是已有 HTTP、128 Ki prefill、ViT splice 或 DFly E2E。低开销指 socket 不阻塞模型线程、命中前缀不复制 KV、只发已提交 token，不是声称网络和序列化零成本。 |
| **全量冷装先验算存储，再优化流水。** | L1 搬 **88.670 GB（82.581 GiB）/21.706 s = 4.085 GB/s**。进 10 s 至少需持续 **8.867 GB/s** payload；两盘为 Gen4×4 和 Gen3×4，若读量随等量条带近似均分，仅链路就 **≥11.26 s**（按 L1 实际读量约 11.27 s）。精确条带表未获只读权限，不下无条件结论。 |
| **128 Ki + 2048² + DFly：一条序列，按阶段预留，同一 arena 按 lease 复用。** | 2048² 入塔 16,384 patches，语言侧 **4,160** 个视觉位置（含 64 个 newline）加 2 边界。L3 128 Ki smoke 后扣原安全底线，GPU0/VII/RAM 新增空间约 **428 / 395 / 760 MiB**，并非真实长文运行峰值。不要物化 8 GiB 的 ViT BF16 score、额外复制整套 CPU ViT 或再开同规格 KV。 |

## 1. engine/server 与 engine/vision 集成合同

### 1.1 入口、运行时分工、避免重复工作

| 层 | 现状与应接接口 |
|---|---|
| **target / runtime** | [L4 Target API][target-h] 支持单文本序列 `append(1..8)`、`rewind`、`capture`；[FP32 线性 KV][target-kv] 上限 4096，保留 SWA 前缀，与 [L3 BF16 SWA 环/DSA pool][cache-h] 不同。L4 text-only 省略 ViT+DFly **2,210,968,560 B**；K8 **26.50 pos/s** 是已知位置验证，不是接受 tokens/s。先用 L4 做短文本协议与基线；长 prefill/decode 再接真正写 L3 型缓存的 backend，不强转 FP32 指针、不同时再建一份长 KV。 |
| **热专家** | [L5][l5] 的 held-out GPU hit **25.39%→58.55%** 是同容量热集的 routed-MoE replay，不是新 loader/E2E/驻留峰值。L4 的 PlacementFn 是构造期接口，不是 live migration。ViT/HTTP 不逐出热专家；显式预留不足时拒绝媒体、走有预算的 CPU 路径，或使用独立的小上下文 profile。 |
| **HTTP 线程** | `http + request_codec + sse_writer` 分别负责非阻塞 I/O、schema/模板适配与 UTF‑8 framing。不在 HIP stream 或 model worker 里做阻塞 send/JSON。初始绑定 loopback；如经反代开放，需鉴权、限额、deadline、关闭 SSE buffering。不隐式抓取任意 image URL 或读客户端任意本地路径。 |
| **协调器与 adapter** | `AdmissionPlan{profile,ctx,caps,request_epoch}` → immutable token/position/media spans → 单一 model owner → 有界队列中的 `CommittedTokenSpan`。模板/分词一次，GPU 不为 HTTP 增加每层/逐 token 同步。原 L4 全 logits D2H 是 correctness 对照，后续只输出采样所需的最少数据。流/非流共用事件源，长序列初版只一个 active。writer 可批合短 delta 写入但首可见内容立即 flush；同输入对比直调 L4 与 loopback 的 TTFT/首正文、ITL 与 CPU/字节，只有 observe 而不是 layer fence 的计时才比较净 serving 开销。 |
| **媒体** | `VisionPlan → pixels/grid → encode → FeatureSpan`；校验尺寸/格式/预算才解码。PAD 计数、MRoPE、patch 顺序用同一计划。GPU0 路径把 device span 持有到消费完成，CPU 只上传一次分块特征。图像张量不进 JSON，不按每 token 重做 ViT。 |

只读重查 `oak-direct:/mnt/z/aiproject/qwen4-infra2/main@69bc2b04ee8c5342b1a8de47e929290e55370ca1`。可借 `engine/server/http.cpp:35–79,98–173` 的 RAII/短写/timeout、`main.cpp:118–192,225–288,330–362` 的预检后开 SSE 与 heartbeat、`backend.hpp:9–54` 的 transport/runtime 分离、`runtime/prefix_cache.hpp:11–60` 的 live branch + dirty publish；**不移植**串行 socket loop、Qwen ChatML/MixBPE、2048 维图像行、六 checkpoint 的容量假设或断流判定。其 `agent_stream.hpp:49–67` 使用裸 `<tool_call>`，与 Hy 不兼容。固定树未见根级复制授权，沿用 [Wave 2][wave2] 的仅借机制边界。

### 1.2 OpenAI-compatible wire：支持子集，不假装参数生效

- **入口**：`GET /v1/models`、`POST /v1/chat/completions`（stream/一次 JSON），另设 `/health/live`、`/health/ready`。先验鉴权、body、媒体、schema、token 和内存，**在 SSE 200 前**返回参数 4xx、队列配额 429 或资源不可用 503。初版 `n=1`、实际实现的 greedy/max_tokens/stop 和 tool_choice none/auto；强制工具、未实现采样或约束解码显式拒绝。示例起步上限：单图、header 16 KiB、body 16 MiB、等待 body 总 32 MiB、每流 egress 256 KiB，均计入 RAM。原图宽高/解码字节、schema 深度和单个 tool args 也要分别限额。
- **模板**：用 [Tencent 固定模板][chat] 与同版 tokenizer，不额外加 BOS/EOS。从 reasoning_effort 或 chat_template_kwargs.reasoning_effort 归一化 **high/no_think**（缺省同模板 high），冲突值先报 400，同一值给 renderer、输出解析与 prefix key。兼容时将 max_completion_tokens/max_tokens 映射成同一输出上限，冲突也拒绝。high generation prefix 已开 `<think:opensource>`，解析从 reasoning 开始直到关闭；no_think 前缀有空对，从 content 开始。保留真实 `preserved_thinking` 语义（有工具时默认保留，否则历史可能重写）、工具 role 和 ID 顺序，下一 turn 必须重新比渲染 token，不能仅比消息数量。
- **工具状态机**：`<tool_calls:opensource>` 包多个 `<tool_call:opensource>NAME…`，使用 arg_key/arg_value 对、没有 Qwen 分隔符。确定合法 name 后发 tool `index,id,type,function.name`，后续按同一个 index 发 JSON 参数字符串片段；先结束含歧义的值再按 schema 类型序列化，正确转义/嵌套，不对每个 delta 单独 JSON.parse。API 输入的 arguments 字符串先解析为 object，再给模板；工具返回按合法调用 ID 对齐。服务只**产出调用**，不执行；截断/未闭合不报成功。
- **事件顺序**：增量 token 解码（保留 UTF‑8 尾和可能的标记/stop 前缀）、reasoning/content/tool FSM、`data: {JSON}\n\n`。每条流固定 id/model，首事件 role=assistant；`delta.reasoning_content` 是 Hy 扩展，若客户端需要另一字段通过明确选项适配，不同时重复输出。自然收束且调用完整才 finish=tool_calls；EOS/用户 stop 与长度截断分别 stop/length。最终 finish chunk → 可选 include_usage（choices 为空）→ `data: [DONE]\n\n`。缓存 token 算在 prompt_tokens 内、cache hit 另报；非正文的 reasoning 和工具 token 仍计预算。heartbeat 用 SSE comment，不是 token；断线可无 usage/DONE。[WHATWG][sse] · [OpenAI SDK chunk 类型][oai] · [vLLM Hy tools][hy-tools]。

### 1.3 前缀缓存：第一阶段只复用同序列的有效尾部

1. **身份与边界**：按 tenant、model/load generation、tokenizer/template、processor/ViT、cache ABI/precision、attention/position policy 划域。精确匹配**渲染后的 IDs、绝对 token 位置和 MRoPE 三轴**；同 PAD ID 可能是不同图片，比较 canonical pixel/grid/processor identity 或不可变的 feature 内容键。不同换图/次序、归一化或版本不能命中，不按聊天 ID、消息数或 raw 文本猜复用。
2. **Live lease，无复制**：只保留同 arena 的 committed tip。新 prompt 逐项包含这段前缀时从 committed_end 追加；完全相同仅在该边界有有效的 last logits 时从它采样，否则用有证明的 replay 或重算。分别记 render_len / processed_committed_len / emitted_len；采样出的 EOS 或最后发出的 token 不一定已写 KV。短截、分叉、换图、切会话而无安全 checkpoint → 重算。L3 没有任意 rewind API；SWA 520 槽不能保证旧短前缀所需的 **512 行**还在，不能只改 size。
3. **完整状态**：DSA latent 页与有效长度、各 SWA 窗和环索引、已 seal IndexPool/严格历史组数、当前未满组与 recent keys、DFly recall IDs（或明确重算）、下一位置/MRoPE delta、对应 render identity；Engram 保存**最后两个提交的原始 token ID**，不是最后两个可见正文 token。[L3 Cache][cache-c] 在 commit 推进 history；[Engram][engram-r] 即使某些 PAD/视觉 ID 不注入，也按实际 ID 推进历史。AIO worker result 按请求 epoch 隔离。
4. **再做 COW checkpoint**：DSA/Index 真正共享的页才免复制；旧 SWA、tail、MRoPE 都要可恢复。按新增独占页/末页填充收费，TTL/LRU 摘除不等于释放，有引用、IO 或 compute event 未完就不回槽。首版仅一个 live 长 arena，不留额外全长快照；多租户不共享 prefix，避免缓存时序暴露另一租户历史。不借 Qwen 的 checkpoint 数量当本机容量结论。

### 1.4 断开、取消和资源清理

`QUEUED → ADMITTED → MEDIA/PREFILL → DECODE/VERIFY → FINISH`，未完成阶段可转 `CANCELLING → DRAINING → RELEASED`。socket 线程处理 EOF、EPIPE/ECONNRESET、明确取消和 egress deadline；**仅关闭客户端写半边且请求体完整，不代表客户端不读响应**。只置 stop flag+epoch；有界发送队列超时就取消，不让慢读者阻塞 model owner。TCP chunk 与 token、UTF‑8 字符和 SSE event 无一一关系。

1. **安全边界停止新工作**：在媒体 tile/ViT block、prefill chunk、MoE 规划和每轮 verify 之间检查 stop，不承诺抢占已提交 GPU 工作。DFly 未验证 proposal 不进 SSE；target 完成并接受后才推进 committed prefix 和 Engram 历史。
2. **Drain 后释放**：冻结 publish；L3 在已发 writer 完成后按事务执行 commit(0) 或保留已验证前缀，L4 走自己的短线性 rewind。Linux AIO/io_uring 发取消请求不等于原 I/O 已结束；等完成、识别 late CQE。DMA/compute event 必须已绑定到本 epoch 的提交；旧/未记录 event 或 cancel 的确认不能当成该工作的完成。同卡实际完成之前不归还 pinned/设备槽或 expert lease；不使用跨卡事件假设。epoch 核对后资源 token、FD、arena/队列一次归还。socket callback 不等待 GPU/future、不调用 hipFree 或销毁会 join 的对象。
3. **缓存与错误**：不发布失败、半个工具或未完成交付的 assistant turn。不能证明恢复到最后完整边界，则标 dirty 并重算。200 后内部错误以明确错误结束，不伪造成功 finish；断线不保证终止包。设备错误标 not-ready，drain/隔离，必要时受控重启，不在循环中发起第二份 cold load。L3 现有 worker 的 get/sync 不照搬到 socket 热路径；参见 [Wave 4 HIP 图合同][wave4]。

### 1.5 27 层 SigLIP2：保持热专家原地

- **预处理与 shape**：本轮真实表头确认 `vit.*` 为 **441 tensors / 933,258,720 B BF16（890.02 MiB）**，draft 另 1,277,709,840 B；L3 full loader 已包括两者，L4 text-only 均未装。 [固定 processor][pcfg] 静态图像面积上限 4,194,304 px、按 32 对齐；2048² 恰到上限，尺寸不因上限缩小，像素仍按固定 resize 实现。RGB BICUBIC、等价 x/127.5−1，16×16 CHW patch 行优先，无 Qwen merge-block 重排。27 层 D=1152、16 头×72、MLP 4304、逐图双向 attention、精确 GELU；绝对位置表 [16385,1152] 去 row0 后带 +0.1 插值，不启用本工件未打开的视觉 2D RoPE。[模型规范][spec] · [HF vision][hfvit] · [HF resize][hfimg]。L0 64×96 → 8×3072 的 CPU FP32 fixture max err 0，输入已缩放；它不验证原图路径、GPU 或 splice。
- **连接到语言主干**：RMSNorm → 2×2 stride-2 projector → 每行学习 newline。2048² 的 grid_thw=[1,128,128]；64×65 = **4,160×3072** 包含 newline。特征只覆盖 PAD，不覆盖 IMG_START/END，也不拿词表里的 newline embedding 充当特征。三轴位置 (b,b+r,b+c) 含 newline，媒体结束后游标加 max(R,C)，后续文本三轴同增，保存 mRoPE delta；KV slot 仍按实际 token index 计。L4 只有文本位置，须接 embedding/position spans 并验证 64 维交错 MRoPE（[12,10,10]；DSA θ=10⁷、SWA θ=10⁴），不能只把 PAD 加进 vector<int>。64×96 fixture 的 24 patches 应对应 8 个 PAD；用它检查 newline 列和续写文本的三轴位置。[HF Flash processor][hfproc] · [Wave 2 MRoPE][wave2]。
- **GPU0 优先、分相位复用**：tile MLP（如 256×4304 BF16 约 2.10 MiB），Q/KV 分块 online softmax，FP32 max/sum/out。不输出全量 score。Q64/K128 每 head-tile FP32 score 32 KiB、输出累加 18 KiB、BF16 K/V 36 KiB；不能假定同时放进片上，按实际并发乘积与库 workspace 入账。27 blocks 矩阵乘加按 2 FLOPs 算 **46.868 TFLOP**（patch/merge 另约 0.319 TFLOP，未含 norm/softmax/搬运）。低精度激活要与 L0 对拍。GPU0 保持原位权重与固定 arena，不为 ViT 丢 hotset。
- **CPU 只作为有预算的退路**：先小图/正确性对照，按层取当前 BF16 weights（27 block 平均约 29.07 MiB/层，patch/position/projector 另计），只将当前 panel 扩 FP32，用同一 tiled attention。大图就算能维持 0.4 TFLOP/s，矩阵也约 **117 s**（假设，非 3900X 测量）。GPU0 scratch 不够且 CPU 预算/SLA 不满足则明确拒绝，或用客户端选择的小图 profile；不暗缩像素、不驱逐热专家。GPU0 features 保持 device lease，CPU features 按 chunk 上传一次，最后一块消费后释放。

## 2. 冷启动：先找 I/O 上限，再去阻塞与页拷贝

### 2.1 实际字节、链路和不可优化掉的下界

[L1][l1] 21.7059 s 是全量 resident Model 装载（不装 118 GiB SSD Engram），payload **15,949,665,348 / 15,112,728,576 / 57,607,925,760 B**（GPU0/GPU1/RAM），共 **88,670,319,684 B**。`/proc/self/io read_bytes` **88,764,579,840 B**，额外 **94,260,156 B（0.106%）**；3.8 是 **GiB/s**，十进制 **4.085 GB/s**。L3 128 Ki 的 Model 21.31 s，L4 text-only 另一测次 22.12 s；都不能直接代入相减得到阶段耗时。

**本轮只读拓扑**：/mnt/z 是 NTFS3 的 LDM device-mapper dm-0，不是 sysfs 可见的 Linux md；两个 slave 为 CPU 直连 Gen4×4 **KIOXIA EXCERIA PRO** 与经芯片组 Gen3×4 **ZHITAI TiPlus5000 1TB**。两盘与 dm queue 的 max_sectors_kb=128（大用户 read 可以被拆成多个块请求）。dmsetup 读 striped table 被权限拒绝，未提权；精确 stripe/table 和这批请求的每盘份额未知。KIOXIA [厂商][kioxia] 标称最高 7.30 GB/s，不是本机持续读速。

令 F 为 payload、f 为慢盘读份额。128b/130b 后、未扣 TLP/NVMe/FS 的 Gen4/Gen3×4 是 **7.877/3.938 GB/s**，储存时间至少 max(F·(1−f)/B_fast, F·f/B_slow)。若 [均匀条带][dmstripe] 导致 f≈0.5，阵列理想≤**7.877 GB/s**，全量至少 **11.257 s**（按 L1 实读 **11.269 s**），连 L4 少装两模块仍 **≥10.976 s**。想在 10 s 且无余量过线，慢盘份额至多 **44.42%**，协议/驱动/收尾还会收紧。不能把单盘链路峰值相加当阵列读速；若以后验证不是近似均分，按真实份额重算。NVMe1 read 上行与 GPU0 H2D 下行不是同一方向相减，仍共享芯片组/DDR/调度资源。

| 阶段 | 按 L1 独立速率推导，非冷装 profile |
|---|---|
| GPU0 / GPU1 H2D | **2.452 / 1.066 s**（6.5056/14.1751 GB/s）；独立 owner 流可重叠但不保证两链同时满。 |
| RAM staging memcpy | **2.852 s**（单向 20.2017 GB/s）；不含匿名 arena 首次 fault 或 THP compaction。 |
| DDR 争用 | SSD 全部 DMA 写 staging，RAM 再读+写，GPU 部分再由 DMA 读，计逻辑 **234.949 GB**（10 s 约 23.495 GB/s）；若再计 RAM 首触清零的额外一次写流约 **292.556 GB**。cache/写分配/回写会改变物理流量，L1 孤立 DDR 46.44 GB/s 顺序读不是混载保证。 |
| 理想流水 | 下界是 SSD、两卡复制、RAM 路径之最大值，再计 catalog、填/排空和同资源争用；不能将各段全加，也不能从实测 21.7 s 中直接减独立速率的估计。 |

### 2.2 当前路径、实头对齐试算、改进顺序

[loader][loader] 按 (device,shard) arena（host 单一匿名 arena）分配，slice 256 B 对齐；8 reader、4 MiB job、每 reader 4 MiB+4 KiB portable pinned 槽。全局按 shard/offset 排序、各线程 O_DIRECT pread → host memcpy 或同步 H2D；跨线程已有部分重叠，同一个槽的 read/copy 仍串行。[safetensors][safetensors] 按 4 KiB 取整，有 EINTR 重试及短尾检查。mmap+MADV_HUGEPAGE 只是 hint，不预触或保证 THP。[L4 affinity][load-affinity] 已修 libgomp 初线程单物理核掩码被 reader 继承的问题，新池沿用 cpuset 合规的 OpenMP places 并在 decode 前恢复亲和。

**实头重放（只读）**：132 headers、2,213 tensors、261,968 header bytes。L1 26/101/385 的 4 MiB 切片生成 **5,485 / 3,649 / 13,817** jobs；对齐读计划 **88,764,301,312 B**，距实测 read_bytes 仅 **278,528 B**。同文件窗口去重可降至 **88,670,822,400 B**，多读只约 93.48 MB；合并主要省提交/调度，不可能靠缩读量翻倍。L3 128 Ki 重放也对上 **59,253,866,496 B** host payload。

1. **先量分段，再扫参。** reader 2/4/8/12 × job 1/2/4/8 MiB，同 payload 比 catalog/plan、pread 队列和时延、per-drive bytes、host memcpy/fault、GPU0/GPU1 event spans、验证/drain、rss/PSI 与总 ready 时间。关注 CPU affinity、128 KiB 拆分、thermal 和 Engram 争盘；只在磁盘需要更多在途时加 QD。保持原 shard 顺序和 fallback；相邻小 slice 可合并，不能吞进 Engram。
2. **先以有界 producer/consumer 拆阻塞，再选 io_uring。** 例如 8–16 个 4 MiB 对齐槽（约 32–64 MiB + 边角），有限 QD 磁盘读 → RAM copy 或直读 final → 两卡各自 owner stream 上 pinned async DMA。槽的 FREE→READING→READY→COPYING→FREE 要等 disk CQE、CPU 消费或 GPU event；失败/取消先停投再 drain。控制分设备配额，避免慢 GPU 占住全部读槽。[io_uring fixed buffers][uring] 可减少每次注册或提交开销，不提高介质峰值；实测 NTFS3 DIO、页注册、pin/memlock 配额和 completed bytes，失败回退已有有界 pread/AIO，不整模型 pin。
3. **RAM 直读取决于对齐，不能只换 API。** file offset 与 dst 有相同 alignment residue 才能共用直读中段；现有 RAM slices 在 **4096 或 512 对齐都为 0 B** 可直读。若调整 slice 起点匹配 file residue 且维持 256 B tensor 基址对齐，L1 **38,404,947,968 B**（约 66.7% RAM payload）、L3 128 Ki **39,502,241,792 B** 是候选；实际 NTFS3/DIO 支持尚未跑。保留头尾 staged、其它不兼容 slice 全 staged，按实际 STATX_DIOALIGN 或受控小样验。防止覆盖相邻 weights/scales，抽查相同逻辑张量和 SIMD 指针对齐。只有后续明确授权才做页对齐无损 resident-only sidecar，不改原 shard。
4. **有界提前触页，不全量 pop。** A/B 比较当前 first-touch、2/4 worker 的 MADV_POPULATE_WRITE（例如 32–128 MiB lookahead）、是否 THP hint；同时记 minor fault、AnonHugePages、compaction、CPU wall 和混载读速。[madvise(2)][madvise] 允许部分成功，内存不足仍可能直接被 OOM kill；[THP 文档][thp] 有 defrag 代价。只读快照 THP/defrag 都为 madvise 模式，NUMA 单 node；不改全局 sysctl，不先并行清零 55 GiB 再开始 IO。超预算应拒绝。
5. **真正 <10 s 的路线**：获准后在独占窗口先测 per-member sectors/持续读速与载入份额。若近似等量条带，只有减少启动必读 bytes 或更快/非均匀分配的存储路径才跨硬界：例如独立可寻址盘上的无损 resident-only 布局，按实测 B_fast:B_slow 份额分摊并保留原 Engram。不承诺换容器就能改变旧阵列条带。text-only readiness、已驻留 warm restart、lazy-load 尚未 ready 的模块另报，不算全功能冷装 <10 s。按 AB/BA 报 fresh process→catalog→Model→ready 和各段，带完整 parity/释放守卫，不把半启动或一次异常快样本计入。

## 3. 128 Ki + 2048² + DFly：峰值预算与 24/7 守卫

### 3.1 可观察的边界，不等于同时运行峰值

[L3 smoke][l3-smoke] 的 128 Ki 处于 13/103/396 专家列、**1,930,979,328 B** BF16 cache（含 IndexPool/tail/recall）及 **59,253,866,496 B** host expert payload；测点仍持有 Model、Cache、DFly、Engram/Projection，只做一次 lookup + draft smoke。没有测目标 128 Ki prefill、真 2K 图或图/大批 scratch。不能与 L4/L5 不同 placement 的峰值拼成同一实测。单位 MiB：

| 128 Ki smoke 后 | GPU0 | GPU1 | host |
|---|---:|---:|---:|
| 观测剩余物理 VRAM / MemAvailable | 683.77 | 651.32 | 2,296.09 |
| 保留 safety / host reserve | −256 | −256 | −1,536 |
| 快照推得最大新增峰值（必要条件） | **427.77** | **395.32** | **760.09** |
| 再扣原规划 workspace（非实测同时使用） | 384→余 43.77 | 256→余 139.32 | 按 host cap 另算 |

L3 loader 的 **57 GiB** cap 扣 host payload、1,536 MiB reserve 和 8 个 4 MiB+4 KiB staging 槽，账面只余 **291.08 MiB**，还要计自有元数据。staging 装载后释放；loader cap 与 live MemAvailable 是不同检查，两笔余额不能相加。若服务延续 57 GiB 作为 whole-service cap，以实测 resident 和已预留阶段峰值重算，不把 760.09 全花掉。DFly scratch 32 MiB 是规划 allowance，DFly 对象在 smoke 测量时已活跃，**不重复扣或另复制 target KV**；L3 的 [DFly 源码][dfly] 7 queries 只 gather 选中行，scratch 跨层复用。交付核验期间主线新并入 `d73f146` [L6][l6]：**22,376,384 B/实例**的 shape-derived scratch payload（32 MiB 预算，不含 allocator，不是峰值）；H64/H2048 的 GPU0 A8 p50 **3.931/4.726 ms**、VII **8.499/9.868 ms**，仅独立样本 7/7，未达到 sub-3 ms，未验与 target 的接受率或整段 decode。此数据不替换 L3 128 Ki 实载测点；接 L6 后要重新测实际峰值。新 [L4][l4] 加回两模块必须重做 placement。本次只读 SSH 快照 MemAvailable **13,305,408 KiB（约 12.69 GiB）**、SwapTotal 0；这种外部占用下应拒绝全量 load，不是机器常态，也不是操作系统清缓存的理由。

- **判死的无界张量**：2048² 的一份 [N,1152] BF16 **36 MiB**、QKV **108 MiB**、全 MLP 中间 **134.5 MiB**、feature **24.375 MiB BF16 / 48.75 MiB FP32**；16 头的 dense score **8 GiB BF16 / 16 GiB FP32**，尚无 softmax 输出。独占新增整份 CPU ViT **890/1780 MiB** 已超 host 上限；第二份全长 BF16 cache **1.798 GiB** 已超 GPU0 余量。[Wave 5][wave5] 的 DSA-only Q8 候选可省 720 MiB，未通过质量/峰值门之前不计入。
- **prefill 按 tile**：不物化 [131072,120832] FP32 logits（**59 GiB**）；只保当前验收行和最终 prompt logits。B=1024、32头对全 128 Ki 物化 score 又是 **16 GiB**；DSA 先由 IndexPool 选 2,048 行，再做 attention，B=8 的32头 score payload 只 **2 MiB**（仍非完整 scratch）。不能把粗 chunk 一次写进 520 SWA 环；遵照 [Wave 4][wave4] 保住旧 512 历史加至多 8 staged rows。Engram 预知 prompt 可分块 hash、去重并 bounded AIO；B=1024 的四站有用行是 **12 MiB**，不得把每次读的对齐页/全历史 lookup 结果常驻。
- **共享 arena 的具体界**：GPU0 先以 **≤384 MiB** 的全新增工作区、GPU1 **≤256 MiB** 作为试行 cap，不是已证明完成的 kernel。算持久 weights/cache/DFly 后，只有经 fence/drain 才让 ViT、prefill、verify 相位复用 scratch；若 feature 跨相位存活则从执行空间扣掉。384 MiB 中占 BF16 feature 后只余 **359.625 MiB**，占 FP32 feature 后 **335.25 MiB**。双缓冲、库/graph 私有 workspace、arena 对齐、激活 bounce、IO 与 DMA 的两份副本另计。如果允许重叠，把同时 live 的相位**相加**，不能继续用 max(相位)；首版禁止多长会话、ViT/prefill 并行。host 小图与 ingress/egress/worker pool 用固定额度；不够就收紧 tile 或拒绝，而不是热路临时抢内存。
- **128 Ki 先数实际位置**：单张 2048² 占 **4,162**（含两个边界），只余 **126,910** 给模板/文本/生成。如果“128K 文本再加图”，至少 135,234 positions，L3 公式额外 **60,733,440 B（57.92 MiB）** cache，未计其它模板/输出。按 prompt_positions + reserved_output ≤ C 做 admission，再按剩余容量缩 verify 宽度；不重复计算同一批 proposal 的输出预留，也不让 tentative slots 写过 C。MRoPE delta 不是 KV 位置折扣。

### 3.2 Admission、故障隔离与长测

1. **两级 guard + 原子预留**：启动采用 [loader][loader] 的 min(HIP free, sysfs total-used)，逐设备前后检查、host MemAvailable/cap/cgroup/pinned 限额；allocator 返回成功不表示首触后仍安全。先预建预算内 arena，记录 ready 高水位。admit 用逐设备的新增持久量 + 最大同时活跃相位 + 未 drain 工作项 + reserve 与 live free 比；已经实分配的 workspace 用池额度，不能把它在 device free 中重复扣。host 同样检查全服务 cap（含像素解码、SSE 队列、prefix/IO），预留令牌一次性拿齐、失败完整回收。profile 变更时重新核账，禁止双 full model 并驻。
2. **现实中的防线**：[cgroup v2][cgv2] 的 memory.high 是 throttle/reclaim；memory.max 在回收不成时可触发 OOM，不是 admission 替代。驱动/其它进程占用不可控，不能保证绝对无 OOM。低水位先停止接新请求与非必要工作，在安全边界 drain 并释放可回收资源。监控逐卡 physical/HIP free、arena live/cached/retired bytes、MemAvailable/RSS/匿名锁页、memory.current/events、PSI、FD/socket/worker/event 数、I/O/H2D 队列和取消到 drain 延迟。非热路稀疏采样，不循环重扫大映射。见 [Graveyard][grave] 的物理 reserve、RAM preflight、affinity 和 30 s lock 实例。
3. **逐级验收能力**：先 L4 短文本、golden parity/模板/Wire、单序列与有界连接排队；再对 prefix hit/miss 比次轮 logits；小非方图/两图隔离/2K 图依次核数值和 scratch；最后仅在 GPU 获准时，压力跑总 128 Ki+一张 2048²+DFly，测峰值、TTFT/首正文、ITL p95、长针回忆和 AL。保同 static hotset/原 BF16/原 Engram 作对照，单独切 Q8 cache/hotset；不能以 L5 replay 报服务 tok/s。
4. **24/7 故障矩阵**：短长 turn 交替、真实半关闭/硬断/慢读，媒体、prefill、半个 verify、IO/H2D、发送中分别取消，late CQE、epoch ABA、相同 PAD 不同图片、同 token 不同 MRoPE、封组与 SWA wrap、外部压力和设备错误。验证安全恢复时的 logits、prefix/Engram last-2、无错误工具完成、slot/FD/pinned bytes 归基线；再单独批准 2 h/24 h soak，检查无单调内存上涨、无 OOM/死锁且超额入队/媒体返回明确可重试状态。峰值未测或守卫未过即不宣传该组合 ready。

## 工程顺序与本轮核验

- **先短文本 server 和 CPU 对拍**（L4 short target）；并行拆冷装阶段和 per-drive 份额、验证 RAM DIO 候选；再接 typed 长缓存、单图 ViT 和 DFly，守卫入账先于打开功能。
- **已核验**：固定远端仓、两 NVMe 链路、实际媒体配置/表头，复算 L1 字节、对齐候选与长缓存/视觉几何。CPU 内存夹具通过 **123** 个 SSE 字节切点（另有逐字节/截断两例）、**9** 个 prefix 身份用例、**60** 个取消/drain 交错（拒绝提前回收负例）、**6** 个预算边界。这些是抽象合同检查，不是线上 API、HIP 或 FS 验收。
- **未证实**：确切 stripe/每盘读份额、io_uring/直写 arena 实际提升、全功能 <10 s、真实 API、2048² 数值/峰值、128 Ki prefill+DFly E2E 与稳定 soak。未启动远端服务、改配置、写模型/sidecar 或动 GPU。

## Sources

- 本仓：[Scoreboard][score]、[Graveyard][grave]、[L0][l0]、[L1][l1]、[L3][l3]、[L4][l4]、[L5][l5]、[L6][l6]、[模型规范][spec]、[Wave 2][wave2]／[Wave 3][wave3]／[Wave 4][wave4]／[Wave 5][wave5]。参考仓固定提交与路径见 §1.1。
- 接口与媒体：[Tencent 模板][chat]／[processor][pcfg]、[HF resize][hfimg]／[vision][hfvit]／[Flash processor][hfproc]、[vLLM Hy tools][hy-tools]、[WHATWG SSE][sse]、[OpenAI SDK][oai]。
- 装载与资源：[Linux dm stripe][dmstripe]、[KIOXIA EXCERIA PRO][kioxia]、[madvise(2)][madvise]、[THP][thp]、[liburing register_buffers][uring]、[cgroup v2][cgv2]。

[score]: ../../SCOREBOARD.md
[grave]: ../../GRAVEYARD.md
[l0]: ../../control/ledger/L0-oracle-and-spec.json
[l1]: ../../control/ledger/L1-memory-tier-loader.json
[l3]: ../../control/ledger/L3-kv-engram-dfly.json
[l4]: ../../control/ledger/L4-e2e-target-engine.json
[l5]: ../../control/ledger/L5-expert-trace-and-hotset.json
[l6]: ../../control/ledger/L6-dfly-sub3ms.json
[spec]: ../model_spec.md
[wave2]: R1-wave2-systems.md
[wave3]: R1-wave3-pcie-and-serving.md
[wave4]: R1-wave4-prefill-and-hipgraph.md
[wave5]: R1-wave5-kvquant-and-promotion.md
[target-h]: ../../engine/target/target.hpp#L26-L44
[target-kv]: ../../engine/target/target.cpp#L24-L44
[cache-h]: ../../engine/runtime/cache.hpp#L37-L86
[cache-c]: ../../engine/runtime/cache.cpp#L118
[engram-r]: ../../engine/runtime/engram.cpp#L113-L150
[loader]: ../../engine/core/tier_loader.cpp
[safetensors]: ../../engine/core/safetensors.cpp#L222-L247
[load-affinity]: ../../engine/target/main.cpp#L19-L36
[l3-smoke]: ../../engine/runtime/measure.cpp
[dfly]: ../../engine/runtime/dfly.hip
[chat]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/chat_template.jinja
[pcfg]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/processor_config.json
[hfimg]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_vl/image_processing_hy_v4_vl.py
[hfvit]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_vl/modeling_hy_v4_vl.py
[hfproc]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/processing_hy_v4_flash.py
[hy-tools]: https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/tool_parsers/hy_v4_tool_parser.py#L715-L990
[sse]: https://html.spec.whatwg.org/multipage/server-sent-events.html
[oai]: https://raw.githubusercontent.com/openai/openai-node/main/src/resources/chat/completions/completions.ts
[dmstripe]: https://docs.kernel.org/admin-guide/device-mapper/striped.html
[kioxia]: https://www.kioxia.com/en-apac/personal/ssd/exceria-pro.html
[madvise]: https://man7.org/linux/man-pages/man2/madvise.2.html
[thp]: https://docs.kernel.org/admin-guide/mm/transhuge.html
[uring]: https://raw.githubusercontent.com/axboe/liburing/master/man/io_uring_register_buffers.3
[cgv2]: https://raw.githubusercontent.com/torvalds/linux/master/Documentation/admin-guide/cgroup-v2.rst
