# R1 Wave 7 — DFly2.1 的 2.5 ms 路线与 coding-agent 流式合同

基线：起始 main@1fe0977（含 L6），复核到 84c5860（含 L7）。设备为 RX 9070 XT/gfx1201 Wave32、Radeon VII/gfx906、Ryzen 3900X，模型 Hy4.1-flash-INT4。**本轮零 GPU，无构建、模型推理或远端写入。** 性能数字为既有台账；其余为源码、公式或本地 CPU 夹具。

| 决策 | 根据 |
|---|---|
| **先改 FP32 MLA 的访存/拆分，再试 LC 缩链；不是只改两段就能进 2.5 ms。** | GPU0 H2048 的 L6 p50 **4.72571 ms**，差 **2.22571 ms**；MLA+LC 的独立事件均值约 **2.24908 ms**。在这个预算代理里几乎得把两段都消掉才够，还需动 head/FFN/其它阶段。缩验证宽度是服务收益，不等于七槽 <2.5 ms。 |
| **先把 L7 的 target 接到 L6 快 drafter。** | 新 L7 的 110/110 paired greedy tokens 用的是 L3 drafter；当前 TargetPrefix 调用与 L6 BF16 Cache API 不同。精确 LC slot‑0 依赖 target head 选出的 anchor；可前移确定性准备，不能抢跑整个槽。 |
| **模板前强制逐 ID 双射，流只发已提交 token。** | 固定公开版 Jinja 实跑：有效逆序结果 B、A 归为 A、B；重复 assistant call ID 却得到 **A、A**，漏掉 B。模板重排不是校验器。 |
| **远端取证有缺口。** | 三次只读 SSH 均在 oak-direct:22 超时。参考服务器按此前已核固定快照分析；**未重读 L35/L45 台账，未复验部署盘 chat_template.jinja**。模板实测来自固定公开发布版。 |

## 1. DFly2.1：何处还有 2.226 ms 可省

### 1.1 先固定计时口径与目标

[L6][l6] 的 H64/H2048 是五个 tap 各自选中的历史 KV 行数，不是 max context 或端到端 AL。真实权重、合成 target hidden 和倒序组历史夹具，七槽 correction 后一次 collect，A8 四组均 7/7 top‑1。p50 是包含 readback 的墙钟；阶段数字为**另一组 event runs 的均值**，不能相加到 p50 或当严格下界。

| GPU0 L6，ms | H64 | H2048 |
|---|---:|---:|
| eager p50 / p95 | 3.93070 / 3.98249 | 4.72571 / 4.75290 |
| MLA：absorb（含 compact/rotate/gather）+ score（含 softmax）+ mix（含 merge）+ values | 0.645532 | **1.417465** |
| 其中 score + mix | 0.239470 | **0.984899** |
| LC：gate + down + out（含信心和 argmax） | **0.841882** | **0.831613** |
| draft head / FFN | 0.635652 / 0.953438 | 0.634177 / 0.980084 |
| 仅作预算：墙钟减 MLA/LC event 均值 | 2.443286 | 2.476632 |
| 距 2.500 ms 仍需节省 | 1.43070 | **2.22571** |

若试验能把长 MLA、LC 分别做到 **0.65 / 0.40 ms**，其它阶段也得进 **1.45 ms**，相对预算代理还需约 **1.03 ms**。这是目标分解，不是预测。FP8 draft head 矩阵 [120832,3072] 加 BF16 block128 scales 约 **371,241,216 B**；若实读一遍，640 GB/s 峰值也需 **0.580 ms**，基线 event 约 0.634 ms。先量 cache hit 与 VRAM bytes，再承诺 head 优化。L6 的纯权重模型为 **1.996 ms**（所有 draft 权重各读一次）或 **2.256 ms**（LC 再读六遍）；后者若在 2.5 ms 内读完需约 **577.4 GB/s**，尚无 KV、激活和调度。这不是实际带宽下界：cache/权重复用会改变读量。VII L6 为 8.499/9.868 ms；迁移还需计 GPU0 KV 的无 P2P handoff，非该目标的捷径。

**不复活已失败的精度/计时捷径。** [L6 Graveyard][grave] 的早期 WMMA+128-row mixing 在 H2048 相对 logits L2 **0.08891317**（过 0.1）却只 **6/7**；双 BF16 分解 FP32 latent 仍 6/7。固定输入 HIP Graph 在 GPU0 H64/H2048 比 eager 仅 **−12.73 / +1.89 µs**，冻结 anchor、位置和 views，不能当 advancing-request 加速。

### 1.2 RDNA4 absorbed MLA：保 FP32，先减少访存和冗余 grid

[当前 MLA][mla] 吸收查询 q_c=q_nope·W_K；每行 score 为 (q_c·c_512 + q_rot·k_rot_64)/16，同一个 latent 做 V 加权后过 W_V，保持 gate 和既有舍入点。compact 保序，跳过 −1 holes、非法 ID 报错；历史之后追加七个私有行，query m 只看前 m+1 个候选行。**sink 有 logit、零 value**。L6 已一次 gather、FP32 score/softmax，并按 64 行做 mix partial 和 FP32 merge；“开始 split-K”不是新优化。

**定位成本。** 32 头、7 queries、576 BF16/行，H2048 加尾部最多 2056 行槽。单 tap gather **2,368,512 B**、prob **1,842,176 B**、mix partial **15,138,816 B（14.4375 MiB）**；partial 写后读，五 tap 最多 **151,388,160 B** 逻辑流量，不是 DRAM 实测。每层 causal score+mix 约 **1.0002 GFLOP**，五层约 **5.001 GFLOP**，未计 absorb/values。H64 仍用按 topk 上界的固定 grid，许多 CTA 提前 return：可按已知 prefix length 分 short/long bucket，无需 D2H 取设备 n。

1. **低风险，先优化 L6 两阶段。** 单因素比较 score 的 2/4 keys per wave、mix chunk64→128/256、相邻头共享 c tile、沿现有 interleave 的向量 loads 和 wave 内概率广播。保持 FP32 reduction、原 RoPE/BF16 舍入。改变 chunk 也会改加法顺序；L6 失败的 WMMA+128 行联合试验不证明单改 chunk 的结果。看 same-path event、VGPR/LDS、scratch spill、L2/VRAM bytes，再回整段 proposal。
2. **融合 score/online mix。** 按 [Flash-Decoding][flashdec] 与 [合并源码][flashmerge]，每 split 保 FP32 (m,l,z_512)：m=max(s)，l=Σexp(s−m)，z=Σexp(s−m)c。全局 M=max(m_i,sink)；den=exp(sink−M)+Σexp(m_i−M)l_i，num=Σexp(m_i−M)z_i，最后除。只加**一次** sink，空 split 跳过避免 −inf−−inf；不访问无效/未来行。逻辑 split 128/256/512 对应 17/9/5 份，(7×32×514) FP32 partial 为 **7,829,248 / 4,144,896 / 2,302,720 B**。64-row online 本身仍约 15.20 MB；**融合不自动减少 partial**。需要同时验证省掉的 prob passes、合并成本和峰值。
3. **物理 tile ≠ 逻辑 split。** 16/32 行 BF16 c+k 需 **18/36 KiB**，64 行即 **72 KiB**；不假设整段同时入 LDS。试 K16/32、H=1/2、Q tile=2/4/7。全七槽 512 维输出分给 32 lanes，约 **112 个 FP32 accumulator/lane**，还不含 q/K/score，七槽融合可能被 occupancy/spill 吞回。必要时分 Q、分维度，保两阶段参考；据实际 gfx1201 资源报告决定，不填未经证实的 LDS/VGPR 容量。

**精度 gate**：固定相同 tap/selection 顺序，覆盖 H0/1/63/64/65/127/128/129/2047/2048、重复 ID、−1、非法 ID、末块 mask、sink 极值与非有限诊断。比 score/LSE/latent mix/V/gate、LC pre/post logits、confidence、near tie。保 L6 同前缀 7/7、full/head-only L2 门（<0.1/<0.01），再比真实 AL。FP32 online merge 不等于 bit-exact；要求位级相等时需保原归约序。本轮 CPU 合成夹具 **280** 组合的 max abs **1.90735e−6**，只证算式与边界，不证 GPU 实现或模型质量。

### 1.3 INT4-g128 LC：支持的指令不等于相同的数学

[LLVM 固定源码][llvm-gpu] 将 gfx1201 归 GFX12；[编码测试][llvm-dot]、[VOP3P][llvm-vop3p] 可见 **v_dot4_i32_iu8 / v_dot8_i32_iu4**，signedness 由 operand modifier 控制，亦有 v_dot2_f32_f16。不要照搬其它 ISA 的名字 v_dot4_i32_i8 或 flags。[AMD RDNA4 WMMA 指南][wmma] 的 Wave32 F16→F32 16×16×16 布局和 RDNA3 不同；F32 accumulator 不代表换精度后的输入正确。本轮未用指定 ROCm 汇编/反汇编或测吞吐。

- **先优化 L6 已有路径。** [draft_lc.hpp][lc] 把 E4M3FN code 值精确装入 binary16，用 magic exponent 将原 nibble 中心化到 [−8,7]，每 8 权重做四次 dot2、FP32 累积；保留 BF16 g128 scale、FP32 token amax/448，以及 gate/up、down/slot_scale、vocab delta、base+delta 的 BF16 rounding。可试 Wave32 连续 g128 panels、uint4 load、低/高 nibble 一次重排、两条独立累加链、相邻行复用输入、FP32 FMA（先验 near-tie）。优先 gate/up（长历史约 0.395 ms）和 out（约 0.309 ms）；**不**重新拆开已融合的 lc_out delta+局部 winner，不丢最低 ID tie-break 或 invalid flag。
- **整数 dot 必须单列精度。** 对新 **INT8 activation** 方案，dot4 是四个 8×8→INT32；W4 有符号扩展再 dot，每 g128 最坏约 128×8×127=130,048，组后乘权重及激活 scales。若用 unsigned nibble 加偏置，必须减 8·Σq。dot8 IU4 两边都是 nibble，非原生 W4×A8；拆高低半字节可以重组整数和，仍有额外 dot/修正。原 E4M3FN 同时可有 448 与 2⁻⁹，单个 signed INT8 scale 不可能无损保这两者。故 dot4+均匀 INT8 不是原 A8 QDQ 等价替换，要独立过 per-slot logits、近 tie 和真实 AL；不能把整数点积挪进严格 FP32 attention。
- **七槽的序依赖不可横切。** [dfly][dfly] 的 pack_lc(i) 依赖 anchor（i=0）或上一个槽**修正后** argmax 的 embedding。虽然 hidden 已批量 normalize，amax([h,e_prev]) 仍随前一 ID 变。L6 已停用逐槽 host sync，保每槽 spatial parallelism；不要再提“去七次 host 同步”作为新收益。LC 矩阵+scale **27,641,856 B**（gate+up 19,464,192、down 202,752、out 7,974,912），七次全读约 **193.493 MB**，峰值纯读约 **0.302 ms**，cache 未知。可试小型版本化 normalized embedding cache（64×3072×2=384 KiB），但不能预设合成输入的动态 scale。先 profile pack/gate/down/out/conf/winner，避免无 residency 证明的跨 block 自旋栅栏。少算槽数必须由先验 V_eff 和因果对拍支持；只报服务收益。

### 1.4 Target head/final layer：能前移的是准备，不是完整槽

新 [L7][l7] 短文本 **16.72 HOT K1 tok/s**，PCIe/sync 18.95→3.54 ms 是 fenced 等待口径，非物理字节下降。六例 **110/110** paired greedy matched（含各个 prefill 首 token），六例平均 20.44 tok/s 包括 fib/count；四个主样本仅 **17.23 net vs 17.71 serial**、AL **1.641**。测的是 **L3 drafter**，不是 L6 快版。当前 [spec.cpp][l7-spec] L57–64/L81–121 调旧 runtime::TargetPrefix（FP32 pre-norm collapse、各 tap FP32 KV 和 selection）；[L6 头][dfly-h] 则接 device BF16 target_hidden + runtime Cache，主线搜索 TargetPrefix 只见这两处调用，未见定义。[L10 brief][l10-brief] 亦明确先适配。不构建，报告为源码接口缺口，不把 merge 当已联通。

- **依赖边**：target.cpp:287–301 跑最后层后 HC collapse→mix、另拷给 branch 做 final norm→LM head→D2H；host 从最后 target argmax 取 pending anchor。DFly fuse 需要**前 final norm**的 collapse 和 anchor embedding，还共享 [25,29,33,37,41] taps（含最后层）。**精确 anchor 前不能发整个 DFly 或真正 LC slot‑0**，后者还依赖五层 draft。
- **可重叠**：已 seal 的 tap/selection 可在持有 lease 时做历史 compact/gather；collapse ready 后可在 target head 期间预 cast/normalize hidden。半边线性投影若提前做改变归约/舍入，要有独立 AB。将 target greedy argmax 下沉 GPU 后用同卡 event + device anchor descriptor，保最低 ID tie 和非有限检查，避免为了一个 ID 回整行 logits。当前 capture 在 append 返回后借用、next append 会变，必须接 versioned typed prepare/enqueue；不能读 tentative Cache、把 post-norm 当 pre-norm、或让 anchor 先占入历史。
- **另一个局部并行窗口**：五层 draft 结束后，slot‑0 的 LC pack/gate/down 可只依赖该槽 hidden 和已知 anchor，和 **draft** LM head 并排直到 lc_out/best 需要已舍入 logits。两路当前共用 q.buf/partials/暂存，先隔离有限 scratch、同卡记录读完事件、测 L2/VRAM 干扰；不推导为 target head 和 LC0 已重叠或七槽可并行。

## 2. 参考服务器：UTF‑8、SSE 尾延迟和 client cancel

**证据边界。** [Wave 2][wave2] 和 [Wave 6][wave6] 曾只读核到 oak-direct:/mnt/z/aiproject/qwen4-infra2/main@69bc2b04ee8c5342b1a8de47e929290e55370ca1。本轮 SSH 三次超时，L10 brief 也记录暂离线。以下是此前固定源码与公开协议的结论；**未读 L35/L45 原始 ledger，不报告其版本、分位数、零 spike 或客户端 verdict**。恢复后从同一 tree 找 ledger 并核源码/测试 commit，或请提供这两张 ledger；固定树此前未见仓级复制授权，不复制实现。

| 固定快照路径 | 可借与不可推断 |
|---|---|
| engine/server/utf8.hpp:13–65、test_utf8.py:55–72、agent_stream.hpp:48–119 | 每流的残字节缓冲，不把 token 当独立 UTF‑8 字符；还要另存 stop/tag 可能前缀与当前工具体。缓整工具可验证 JSON，但可能造成可见输出成团。其裸 tool_call 和 Qwen ChatML/JSON 不是 Hy 格式。 |
| http.cpp:35–79,111–179、test_http.py:78–99 | Socket RAII、短写/EINTR/MSG_NOSIGNAL、timeout、Agent request framing。已有探测和半关闭处理思路；不能以 read EOF 判一切取消，send 成功也不证明对端正读；不把 Agent 的 chunked/100 Continue 逻辑外推到旧模式。 |
| main.cpp:118–192,225–288、test_pi_agent.cpp:59–98、test_pi_agent.py:155–262 | 先验证再开 SSE、comment heartbeat、role/tool index/finish/usage/DONE 和工具回环。串行 socket loop、按已见工具计数挑 finish 均不是 Hy 的完整性门；旧 mock/test 通过不证明截断、尾延迟或 Anthropic Messages 兼容。 |

### 2.1 三层字节边界与输出节奏

1. **token→UTF‑8**：由同版 tokenizer 的增量原始 bytes 驱动，最多保留 3 个合法未完成尾字节；校验 overlong、surrogate、越界和 EOF 半字符，不对单个 token decode(replace)，否则 4-byte emoji/中文断点会提前变替代字。文本坏字节可按明示策略替换，工具 args 的坏 UTF‑8/不闭合不可悄悄修成一个可执行值。结构优先用真实 added-token IDs，备选在有效 bytes 上保留可能的 stop/tag 前缀；不能先全局 skip_special_tokens 再猜终止。
2. **结构→SSE**：reasoning/content/tool FSM 在完整 Unicode span 上工作，换行等由 JSON serializer 转义；TCP chunk、HTTP framing 和 SSE event 互相独立。[WHATWG][sse] 的 UTF‑8、CR/LF/CRLF、空行派发、comment、EOF 丢未完成 event 必须覆盖。首可见正文立即 flush；随后可试 1–4 个已提交 token 或 ≤2 ms 的短批，writer 处理部分写与定额背压，不在 model/HIP 路径做阻塞 send。工具值可确定后渐进发 JSON 字符串片段，完整、合法、schema 通过前**不可执行**。保留最大 payload/depth。
3. **别承诺绝对零 spike**：分别量 target commit、入队、UTF‑8/stop/args hold、序列化、可写与真正 send；按 TTFT/首 reasoning/首正文/首工具及 p50/p95/p99、max、queue watermark 报告。分别跑慢读、长工具输出、短字节 delta、代理/TLS 和主动取消；关闭 proxy buffering。heartbeat 不代表 token 还在前进，不掩盖 backpressure。
4. **取消合同**：HTTP body 已收完后客户端写半关闭，服务器读 EOF 仍可能可以送响应；本地 socketpair 真试通过。写错误、明确 abort 或 egress deadline 才交 request epoch 取消；停止新提交，等原始 AIO CQE 与同卡 DMA/compute 完成再回槽。断线后不发成功 finish、不发布半个 turn、旧 event 不承认完成新 lease；socket 线程不等 GPU。确认链路另测真正 SDK 退出、慢读窗口与 I/O late completion。

### 2.2 两个 provider，各自的 codec

| 接口 | 事件和工具回流 |
|---|---|
| **OpenAI Chat Completions** | 按 choice.index + tool_calls[].index 拼，稳定 id/type/name，arguments 为分片 JSON string。结果 role=tool + tool_call_id；工具完整才 finish_reason=tool_calls，stop/length 区分。include_usage 的附加帧 choices=[] 后发 data: [DONE]；中断可能缺 usage。SDK 提前退出会尝试 abort，不证明服务器已 drain。[SDK 类型][openai] · [SDK stream][openai-stream] |
| **Anthropic Messages** | message_start → content_block_start/delta/stop（按 block index）→ message_delta → message_stop；tool_use 的 input_json_delta.partial_json 单独拼装。tool_result 是后续 **user** 消息中的 block，用 tool_use_id、可有 is_error。tool_use/end_turn/max_tokens 与 OpenAI finish_reason 分离，usage 按累计口径，不发 OpenAI [DONE]。原始 API 流页面区域重定向；根据[官方 Messages SDK][anthropic]、[Agent SDK 事件][anthropic-events]，未把 wrapper 截断或 ping/error 推成所有原始客户端保证。 |

先实现 OpenAI Chat Completions 的明示子集，再用独立 Messages adapter，保持统一 canonical event 流；不能只换 URL 就自称兼容 Claude，也不能把 Chat Completions 与 Responses API 混称。未实现的 thinking signature 不伪造。CPU 通过 **22** 个跨 UTF‑8 切点、**4** 个非法/截断拒绝、**265** 个 SSE 切点（两个工具 block 交错、残帧不派发）；这是合同夹具，**不是** Hy/qwen HTTP 服务或真实客户端测试。

## 3. Hy4.1 coding-agent：模板确证与适配守门

[Tencent 公开发布版 511b3709…][chat] 模板 **17,235 B**，SHA‑256 **11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35**。Python/Jinja 3.1.6 以 [HF ImmutableSandbox 与 tojson 行为][hf-jinja] 渲染原文，**37 个断言通过**（含触发原模板缺口）。部署盘未复验同哈希。新增 token ID 见 [Wave 2 的固定 tokenizer 对照][wave2]；本轮不声称重新分词或生成。

| 模板分支 | 固定版行为与上线措施 |
|---|---|
| **工具 arguments** L292–319 | 可取 function wrapper/扁平对象，但直接 arguments.items()。OpenAI 的 arguments string 必须先严格 JSON→object，拒绝重复键、非对象、非法值；直接传 string/null 均失败，空对象无 arg tags。字符串原样、非字符串 JSON（ensure_ascii=False），不要全文再加一层引号。 |
| **并行调用与工具结果** L183–227、293–303、340–342 | 相邻 tool messages 合成一个 role=tool，每条结果都有 tool_response 包裹；只用直接前一个 assistant 的 call ID。合法逆序 B,A→A,B；数量不匹配、调用缺 ID、重复 result ID 等可能退回输入顺序。**反例** call IDs 为 a,a、结果为 a,b，模板每次找到同一条 a，给 A,A。适配层强制 calls/results 各自唯一且集合严格相等；并行晚到先聚合，不串 turn。统一 tool_call_id/旧 id alias；已定义的空主键不会 fallback，拒绝空/冲突。 |
| **tool frame 与响应不是一个 JSON blob** | Hy 使用 tool_calls/tool_call:opensource 与 arg_key/arg_value 标签，无 tool_sep；API id 是系统关联，不从模型正文猜。结果字符串 raw，列表可渲染 text/item.output；含结构分隔符的数据要用经过对拍的可逆边界编码或明确拒绝，不能把工具日志识别为另一条模型调用，也不能静默删内容。服务不执行调用。 |
| **lazy tool search** L116–129、142–178 | defer_loading 的 schema 不在初始工具块；同内容列表相邻 tool_search_output 形成一个 tools 块，遇普通文本关闭后可再开。只从可信 registry 提供与 schema 一致的能力；普通工具日志不能靠标签注册新工具。 |
| **high / no_think** L26–51、242–290、347–355 | 只接受 high/no_think，缺失默认 high；None、none、low、medium 实际拒绝。mode 在首 system（缺失时合成），**切换会重写前缀开头和历史 reasoning**，非仅切输出字段。reasoning 非空优先，空则 fallback reasoning_content；没 tools 时旧于最后 user 的历史默认剥除，有工具默认保留。no_think 覆盖 preserved_thinking，think 对为空；high 生成前缀已开 think，解析从 reasoning 开始。 |
| **末 assistant / retry / role** L321–355 | 末条 assistant 不再加第二个 prefix。raw_last_assistant 无工具只留正文、不闭合；有工具仍保留结构，不能一概删 think/tool tags。reasoning_toolcall_retry 强制 high、关闭 generation prompt、末 assistant 不闭合；只用在受控 retry。developer 只是 raw role fallback，不证明 OpenAI 优先级。AST 不消费 tool_choice/parallel_tool_calls；没有真实限制实现要明确按子集拒绝，不能声称模板会强制。 |

**接线上线顺序。** 先对 canonical ID、arguments、provider role 做预校验，再渲染；绑定同一份 tokenizer/template/effort/media 版本到 prefix key。固定一套多轮样本：双调用逆序结果→下一 user→终止，另测缺/重/过期 ID、空/坏 JSON、中文 emoji、模式切换、长度截断、raw continuation 和两 provider 的顺序。一个流内 only target-verified tokens 才能进 wire，最后的 pending correction/bonus 与 KV 已写位置分别计。实际锁定 SDK/coding agent 发 loopback 请求，验两个 endpoint 的 schema、headers、回传 ID、stop 与 cancel；再谈“开箱即用”。不以 CPU 模板夹具冒充真实生成/工具执行。

## 推进顺序与未验证项

1. **L10 接线先行**：typed prefix 统一 L7→L6，逐步比 pre-final-norm collapse、五个 tap、positions/slot_scale/A8、每槽 logits/接受与回滚；L6 FP32 和现有 L7 greedy 基线均留住。然后在获准的 GPU 窗口做同 fixture 的 FP32 split-K 与 LC 单因素 A/B，报 p50/p95/p99、计数和实际字节。六个或更少槽的快速路径、Suffix/V_eff 另报服务收益，不抵充七槽 <2.5 ms。
2. **协议可并行落地**：在本地先冻结两个 codec fixture、模板输入守卫和 egress/cancel 资源生命周期，再接真 target。只在已验证的 provider/SDK 组合开放能力。
3. **远端待补**：恢复 oak-direct 后读 L35/L45 原台账和对应测试 commit，复验部署目录模板 SHA。除此以外，本轮已用台账、固定上游/历史快照、CPU 夹具和算术交叉检查。**未验证 gfx1201 新 kernel 时延、活跃请求重叠、快 drafter 真实 AL、Qwen 延迟或任何真实 Agent 兼容性。**

## Sources

- 本仓：[L6][l6]、[L7][l7]、[Graveyard][grave]、[L10 brief][l10-brief]、[Wave 2][wave2]、[Wave 6][wave6]。参考仓固定历史版本与文件行号见 §2。
- 内核：[LLVM gfx1201][llvm-gpu] / [GFX12 tests][llvm-dot] / [VOP3P][llvm-vop3p]、[AMD RDNA4 WMMA][wmma]、[Flash-Decoding][flashdec] / [split merge][flashmerge]。
- 协议与模板：[WHATWG SSE][sse]、[OpenAI SDK types][openai] / [stream][openai-stream]、[Anthropic Messages SDK][anthropic] / [Agent SDK events][anthropic-events]、[Tencent chat_template][chat]、[HF Jinja][hf-jinja]。

[l6]: ../../control/ledger/L6-dfly-sub3ms.json
[l7]: ../../control/ledger/L7-spec-e2e-and-sync-kill.json
[grave]: ../../GRAVEYARD.md
[l10-brief]: ../../control/briefs/L10-dfly-al-audit-and-server.md
[wave2]: R1-wave2-systems.md
[wave6]: R1-wave6-serving-and-load.md
[mla]: ../../engine/runtime/draft_mla.hpp#L40-L207
[lc]: ../../engine/runtime/draft_lc.hpp#L6-L135
[dfly]: ../../engine/runtime/dfly.hip#L220-L276
[dfly-h]: ../../engine/runtime/dfly.hpp
[l7-spec]: ../../engine/target/spec.cpp#L57-L122
[llvm-gpu]: https://raw.githubusercontent.com/llvm/llvm-project/cbaaba027c4f14c9f8ed5e4b1c356da0c3422878/llvm/lib/Target/AMDGPU/GCNProcessors.td
[llvm-dot]: https://raw.githubusercontent.com/llvm/llvm-project/cbaaba027c4f14c9f8ed5e4b1c356da0c3422878/llvm/test/MC/AMDGPU/gfx12_asm_vop3p.s
[llvm-vop3p]: https://raw.githubusercontent.com/llvm/llvm-project/cbaaba027c4f14c9f8ed5e4b1c356da0c3422878/llvm/lib/Target/AMDGPU/VOP3PInstructions.td
[wmma]: https://gpuopen.com/learn/using_matrix_core_amd_rdna4/
[flashdec]: https://crfm.stanford.edu/2023/10/12/flashdecoding.html
[flashmerge]: https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/flash_fwd_kernel.h#L1195-L1209
[sse]: https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream
[openai]: https://raw.githubusercontent.com/openai/openai-node/master/src/resources/chat/completions/completions.ts
[openai-stream]: https://raw.githubusercontent.com/openai/openai-node/master/src/core/streaming.ts
[anthropic]: https://raw.githubusercontent.com/anthropics/anthropic-sdk-typescript/main/src/resources/messages/messages.ts
[anthropic-events]: https://docs.anthropic.com/en/agent-sdk/streaming-output
[chat]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/chat_template.jinja
[hf-jinja]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/utils/chat_template_utils.py
