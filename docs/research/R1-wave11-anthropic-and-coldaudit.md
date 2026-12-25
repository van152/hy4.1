# R1 Wave 11 — Messages/Vision 双协议、L12 冷路径审计、oak-direct 900 秒复机矩阵

**审计切点：** Wave 11 初测 `main@6a4f129`，封稿代码证据 `main@7a3ad37`（含 `e76ee8f` 的 L13 合并；后续 `2684b3c` 仅增加 R2 文档）。L14/L15 以未合入 main 的独立对象为准。**零 GPU、零 SSH、零部署**，只交付此档案。`oak-direct` 硬件、模型与预算取自 `CHARTER.md:6–20`；实际复机重新核对双卡、SMT/L3、RAM、NVMe、ROCm 和 RAS。Charter 的层数摘要旧于 L0 按 132 个头核验的 **12 DSA / 30 SWA**（`GRAVEYARD.md:5–9`），物理位置/缓存验收以 `docs/model_spec.md` 为准。

## 决策摘要

- **两个 HTTP 入口，共用一个生成事务。** 不把 OpenAI SSE 转译成 Messages SSE；先验证全部工具并等 native 终态，再发布工具事件。Messages 接本地可回放 thinking，不声称有 Anthropic 第一方签名。两协议共用 Vision resolver；URL 只允显式鉴权且在 allowlist 内的 HTTPS 源。
- **L12 的大并集回退只在 Windows 合成夹具上确证。** 首先拆低 m 解包快路，但 U115→128 的共同跳变还要分离缓存、内存、调度与计时；1.534× 是压缩比，不是 tok/s。另一个发布阻塞：**L13 合入后主线不再走 L12 的异步 loader**，不能把旧 cap、cgroup 读数或 A/B 开关当作新二进制现状。
- **900 秒用于复机分诊，不替代完整真机验收。** 安全闸失败就停，工件缺失就标 BLOCKED；不把 32K、2048²、AL、PPL 或未提交工作树写成通过。

## 1. 双协议 HTTP 合约（拟实施，非当前 API 能力）

### 1.1 改动点和入站白名单

在 `main@7a3ad37` 上，`engine/server/service.py:158–199` 仍只服务 Chat；`engine/server/codec.py:58–111,128–183,218–230` 仍只接文本及现有两档推理；`engine/server/parser.py:19–32,68–119,149–173` 做 raw stop 并提前吐工具 delta。L13 合入改变的是 native worker/prefill，不是 HTTP 协议。Wave 10 的 Pi 负对照得到 `stop + weather {}`，消费者若仅见 ID 就执行会出错（`docs/research/R1-wave10-client-handoff-ops.md:99–105`）。

| 层 | 最小改动 |
|---|---|
| HTTP/admission（`service.py`） | POST `/v1/chat/completions` 与 `/v1/messages` 分别挑请求/响应 codec。同一 native owner、一活动请求；先校验路由、身份、头/body 配额、参数和媒体预算。文本 loopback 可保旧无认证开发模式；URL 取图与跨用户模式必须鉴权，不把 `X-Hy-Session` 当身份。 |
| 请求规范化 | 两边都构造 `TurnRequest(model,principal,session,turns,tools,effort,max_new,stops,stream)`；turns 是有序的 `Text/ImageBlobRef/VerifiedThought/ToolCall/ToolResult`。不套一层 `parse(openai_json)` 丢掉 Messages 的 block/缓存/预算语义。 |
| 生成事务（`backend.py`/`parser.py`） | worker 仍是唯一生产 token ID 的地方。加 `on_begin(validated_cached_rows)`：验证 `begin` 后、等待首个 prefill/生成 `block` 前通知。区分 EOS、预算、cancel+`done 0`、native/egress 错误；惰性地产出**有序 grammar 事件**，再走 visible stop 和工具事务。取消过的 native lease 不发布 cache tip，即使 HTTP 侧正常结束为 `stop_sequence`。 |
| 双渲染器 | 用同一个 `Terminal(reason,matched_stop,usage,thought_seals,committed_tools)` 编码 Chat completion 或 Messages JSON/SSE。非流式等合法终态再发 HTTP 状态与 body；完整 body 后客户端 TCP 写半关闭不等同取消、不得先发 200。已发流头的故障只发协议错误，不伪造成功终态。 |

| 输入 | Chat | Messages local-v1 |
|---|---|---|
| 路由、版本、头 | `/v1/chat/completions`，认证模式使用 Bearer；保留 `/v1/models`。 | `/v1/messages`、JSON、`x-api-key`（或明确配置的 Bearer，拒绝冲突身份）。`anthropic-version` 必填，只收 `2023-06-01` / `2026-10-21` 两个 **Hy4 子集**；缺省/未知/重复 400，不假装是 Claude 全 API。普通 SDK 请求不需 query；允许的 Pi 兼容提示见下，其余 beta 功能和 count/batch/files/server tools 均拒绝。 |
| 对话 | 现有前置 system、user/assistant/tool 白名单；图像扩展只允许 user content parts。 | 顶层 `system` 为字符串或纯 text blocks；`messages[]` 只接受 user/assistant，纯字符串归一成 text block；最终须有 user 输入或完整 tool result。首版不接 assistant prefill、citations/document/audio、任意 cache-control/TTL。 |
| 生成控制 | `max_completion_tokens` 与 `max_tokens` 同传必须相等，默认 128；`n=1`，缺省或 `temperature=0`，`stop` 字符串或列表。`high/no_think` 可由根或 `chat_template_kwargs` 指定，不能冲突。 | `max_tokens` 必填正整数，`stream` 布尔，`stop_sequences` 只收列表。greedy 固定：旧版仅省略采样参数或给 `temperature:0`（拒绝 `top_p/top_k`）；新版拒绝传入 `temperature/top_p/top_k`，即使值是默认值。两边最多 4 条非空序列、每条 ≤256 Unicode code points；`physical_prompt_rows+max_new≤capacity`，默认 4096。见 [版本说明](https://platform.claude.com/docs/en/api/versioning.md) 与 [新版迁移](https://platform.claude.com/docs/en/api/migration-2026-10-21.md)。 |
| Thinking | `high` 走 Hy 模板并返回 `reasoning_content`，`no_think` 不产生 thought。 | 省略/`{"type":"disabled"}` → `no_think`；`{"type":"adaptive"}`，仅 `output_config.effort:"high"` 或省略 → `high`。这是 **Hy4 两档**，不是 Claude 自适应算法或固定预算/显示保证；拒绝 `enabled/budget_tokens`、其他 effort、redacted/omitted display，不偷偷忽略约束。 |
| 工具声明 | 仅 function，`tool_choice` auto/none；拒绝未实现的 strict/required/forced 或 parallel 保证。 | `{name,description,input_schema}` → function spec，`tool_choice.type` auto/none；拒绝 named/any 与未支持的 strict/parallel 约束。`none` 不允许输出工具。只接客户端 tools，server 不执行；eager/beta 不能改变工具发布时机。 |
| 历史工具 | assistant `tool_calls` 与 `role:tool,tool_call_id` 完整配对。 | assistant `tool_use {id,name,input}` → ToolCall。下一个 user 的 `tool_result {tool_use_id,content,is_error?}` 排在其他内容块之前，每个 pending ID 恰好一次；未知/重复/漏项、越过 pending 的新消息均 400。首版结果纯文本，`is_error:true` 用明确的结构化错误文本表示，不当正常结果。客户端发的是**下一次请求**，不是服务端在 SSE 自动执行或回吐 result。 |

**Thinking 回放**：真实闭合的 Hy thought 产生 `thinking` block、`thinking_delta`，结束前给 `signature_delta`。只证明**本服务的本次 epoch** 发过该原始 UTF-8 thought，不是 Anthropic 第一方签名。建议 `hy4v1.<msg_id>.<i>.<tag>`：进程启动生成密钥，使用标准 HMAC-SHA256 覆盖规范化的 `(profile,epoch,principal,scope,model/template fingerprint,msg_id,block_index,thinking)`，常时验证。保留有界成功响应 ID/过期表，只有 native done 且成功终态发布才记录；异常流中见到的 thought/signature 不可回放。改一个字、错序/错域、跨 epoch 或过期明确拒绝；不伪造签名，不自动剥离块，不在日志存 thought/密钥。映射到 checkpoint 的 preserved thinking 另验真实模板。参考 [官方 thought/签名](https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking.md)、[adaptive](https://docs.anthropic.com/en/docs/build-with-claude/adaptive-thinking.md)。

### 1.2 不变量：禁止发布未完成工具

1. **按生成顺序处理。** 先增量 UTF-8 解码、再走 Hy grammar（Thought → Text → 可选 ToolEnvelope），仅可见 Text 进入 stop；think/定界符/工具参数保持原义。不能在旧 `Parser.feed()` 的整批 list/error 之后才判断 stop：同一 piece 先正文 `STOP` 再接坏工具，旧 feed 在返回前抛错。新接口须边产出边决策；早于坏工具的可见 stop 生效，余部不再解析/计为交付。
2. **匹配不随切分改变。** 可见文本块内「最左命中；同起点最长」，保留至多最大停词长度的可能前缀。较晚完整命中也要等待较早候选能否跨 piece 完成；块结束/EOS 时排除未完成候选再 flush，不跨块拼接。`["ABC","B"]` 在 `ABC` 上始终命中前者，不像旧 parser 单 piece 输出空、分 piece 输出 `A`。记录实际 stop 串；正文 stop 赢时取消 native 并等待 drain。工具参数中出现同一串不构成截断。
3. **工具全批事务。** 同一 envelope 的声明、ID、参数、schema 都进私有 bounded buffer（建议单调用 JSON ≤64 KiB、全批 ≤256 KiB、≤64 调用）。在 **闭合 + 全批校验 + natural EOS + native `done` invariant** 前，不发任何工具 start/index/id/arguments。用 `bench/wire.py:34–42` 的完整 schema 校验思路；生产依赖显式 pin，限制 schema 深度/属性/字符串/总验证量，禁外部 `$ref` 与不支持关键词。未知工具、第二工具坏、非法 UTF-8、语法未闭合就遇 EOS、native error → 整批丢弃并报错。真 EOS 恰逢 cap 仍是 EOS；闭合恰逢 cap **但没 EOS** → `length/max_tokens`、零工具；stop/cancel → 零工具。未增加经确认的 grammar-terminal 之前，不猜测工具成功。
4. **成功发布是最后一步。** 内存中编码整批已验证的工具 start + 完整 args + end 与成功终态，再在一个有界 egress group 送出。每条 Messages 只发一条包含**完整对象**的 `input_json_delta`，Chat 也完整发 arguments。此约束指**应用层不发布截断工具**，不承诺 TCP 原子交付；消费者仍等成功终态、所有块闭合和参数校验，断线不能执行。失败/取消先排空，不能排空就退休 worker；不发布失败 turn 的 cache tip，不重试已产生工具副作用的 turn。

### 1.3 输出帧、终态、用量

| 阶段 | Chat | Messages |
|---|---|---|
| 开始 | `data:`，首 delta `role:"assistant"`，id/created/model 不变。 | `event: message_start` + 同名 JSON `type`；消息 `{id,type:"message",role:"assistant",model,content:[],stop_reason:null,stop_sequence:null,usage}`。等 native `begin` 才知道 cache；可发正式 `ping`，不算 TTFT 或模型推进。 |
| Thought / Text | `delta.reasoning_content` / `delta.content`，UTF-8 原样。 | `content_block_start`（thought 用 `{type:"thinking",thinking:"",signature:""}`）→ `thinking_delta` → `signature_delta` → `content_block_stop`；正文同序，用 `{type:"text",text:""}` / `text_delta`。可等待完整 thought 闭合再发该块，正文可渐进。 |
| 已提交工具 | `index,id,type:"function",function:{name,arguments:<完整 JSON 字符串>}`。非流最终调用无 index。 | **内容块** index（计入前面的 thought/text）；`content_block_start` 带 `{type:"tool_use",id:"toolu_…",name,input:{}}` → 单条 `input_json_delta.partial_json` → `content_block_stop`。非流式最终 `input` 为对象。 |
| 成功收束 | finish → 可选 `choices:[]` usage → `[DONE]`；include_usage 时普通帧 `usage:null`。 | 一次 `message_delta` 带 `delta.stop_reason/stop_sequence` 与累计 `usage.output_tokens`，接 `message_stop`。无 `[DONE]`，非流 JSON 同义。 |
| 用量 | prompt/completion/total、`prompt_tokens_details.cached_tokens`。生成 ID 计数承认隐藏/工具框架和 EOS；没交付的拒尾不计。 | `input_tokens=prompt_rows−cached_rows`，`cache_read_input_tokens=cached_rows`，`cache_creation_input_tokens=0`；start `output_tokens=0`，终态累计。无 cache TTL 能力，不重复加缓存命中；TTFT/tok/s/AL 在独立 engine telemetry。 |

无工具 EOS → Chat `stop` / Messages `end_turn`；可见 stop → `stop` / `stop_sequence` 且回填命中串；预算 → `length` / `max_tokens`；完整工具 → `tool_calls` / `tool_use`。除真实 stop 命中，Messages `stop_sequence:null`。工具执行要同时验证合法块、`tool_use` 和最终 `message_stop`，不能用见到工具起始判定成功。

发头前：坏字段/未知版本/未支持功能 `400 invalid_request_error`；未认证 `401 authentication_error`、未授权 `403 permission_error`、超限 `413 request_too_large`、占用 `429 rate_limit_error`（Messages error type）。未 ready/不可用固定为 Messages `529 overloaded_error` / Chat 503；已接纳但 native 管道失败，未发头则 502（Messages `api_error`）。Messages 错误体 `{"type":"error","error":{"type":…, "message":…}, "request_id":…}`，`request-id` 同源；Chat 使用 `{"error":{"type":…, "message":…, "param":…, "code":…}}` 与 `x-request-id`。发头后 Messages 用 `event: error`，Chat 用 `data:{"error":…}` 后关闭，**不补成功终态**。诊断不回显密钥、图片或 URL 查询串。见 [创建消息](https://platform.claude.com/docs/en/api/messages/create.md)、[官方流规范](https://docs.anthropic.com/en/docs/build-with-claude/streaming.md)、[错误](https://docs.anthropic.com/en/api/errors.md)、[stop reason](https://docs.anthropic.com/en/docs/build-with-claude/handling-stop-reasons.md)。

**Pi 兼容边界。** 固定 [Messages provider](https://raw.githubusercontent.com/earendil-works/pi/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/ai/src/api/anthropic-messages.ts) 默认给工具加 `eager_input_streaming:true`；关掉开关会改发 `fine-grained-tool-streaming-2025-05-14` beta 头。可在显式启用的 Pi 兼容 profile 中仅把这两个已知字段当作提示，仍然整批提交，不能承诺提前发部分参数；其他 beta/强制 eager 语义须拒绝。配置使用 Hy4 的 adaptive/high 或 disabled 两档，不能照搬 budget thinking；签名回放、两工具和错误/截断零调用验过前，不开启 Agent 工具执行。

### 1.4 Vision 共同路由（不是服务端读文件）

| 接收 | 归一化与放行 |
|---|---|
| Messages `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"…"}}`；Chat `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` | 严格 Base64 / MIME 与真实格式相符；维持 1 MiB 总 body / 16 KiB 头上限，inline 建议最多 512 KiB 解码 bytes。Chat detail 只接未指定/auto。 |
| Messages `{"type":"image","source":{"type":"url","url":"https://approved.example/p.png"}}`；Chat 对应 `image_url.url` | **显式授权 URL profile**：仅管理员 allowlist 的 HTTPS 源及 443；禁止账号/片段/重定向/环境代理，禁向上游传认证头/cookie。规范化主机名，所有候选 A/AAAA 均须通过公开地址/网络 allowlist；连接固定到验证地址并保留原主机 TLS 校验，防解析与连接分离。无法固定目的地址时用独立受限 egress fetcher 或拒绝。拒绝私网、环回、link-local、保留/元数据地址、其他协议和 http。仅 GET、连接/总时限（建议 2/8 秒）、禁自动解压、流式限制 bytes（≤16 MiB）及 MIME，取消一并终止，日志不含源查询串。见 [OWASP SSRF 防护](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)。 |
| 共同 `ImageBlob` | 一个 user image part、静态 PNG/JPEG；保留 text/image 顺序。拒绝文件路径、`file://`、file_id、HTTP multipart 和首版未支持的嵌套 tool_result 图片。鉴权及预约内存后检查尺寸/帧（≤`16<<20` 解码像素），按 EXIF 方向定 Plan；分配前校验总内存和物理槽，坏图/越额/塔或语言接线缺失明确拒绝，不吞图降级。 |

**后端顺序**：`admit→受限 ImageBlob→尺寸/方向与 Plan→模板单占位并 expand→物理槽/内存放行→预处理/Tower.encode→scatter embedding→四路 iHC→三轴 M-RoPE→语言 prefill`。`engine/vision/image.py:54–92,95–110` 的 expand 保留 START/END，scatter 必须在 lookup 后、iHC 展开前。主线 `engine/target/ops.hip` 的文本 embed 仅 lookup/复制 4 路，`engine/server/codec.py:218–230` 与 `engine/server/worker.hpp:21–28` 拒绝 image pad，不能只解除白名单。T/H/W RoPE 位置不等于 KV 物理行；64×96 为 8 特征 + 2 边界，2048² 的 **4160 特征**已超过 4096。首版图片 turn 冷启、target-only，不复用文本 tip；将来再开放 lease 时，缓存键须含解码后内容摘要/版本、plan、模型及位置映射，不能按 URL 或相同 pad token 命中。没有 **Vision→iHC→语言首 token→同一 Context** 的真实 parity，不开联合发布 flag。[Claude Vision](https://docs.anthropic.com/en/docs/build-with-claude/vision.md)。

### 1.5 本地证据和实现验收

- 主线 `6a4f129` 初测与 `7a3ad37` 封稿复跑均为：`python -B -m unittest discover -s engine/server -v` **14 通过、2 跳过**（真实 tokenizer/template、编译 native CPU double）；`bench.test_wire bench.test_suite.GuardTests bench.test_suite.DecodeTests` **18 通过**。旧 HTTP 不因这些回归而拥有 Messages 或 Vision。
- 参考 stop matcher 的 **4,394 种切分**与整串期望一致，旧 parser 的 piece 依赖和整 piece 晚坏工具均复现；工具参考模型验证 2 个完整调用和 6 个拒绝对照，参数内出现 stop 不截断。实际 `Plan.expand` 验证 64×96/8 行、2048²/4160 槽越限；真 PNG Base64 负例拒绝非法尾字符。均非已接通 adapter/Vision tower。
- **独立 loopback 参考 SSE**（不经过 `engine.server.Service`）：官方 wheel 的 Anthropic Python **2.25.0** 请求 **5 次**，抓到默认 `anthropic-version: 2026-10-21`、一次显式 `2023-06-01`。SDK 聚合了 thinking/signature、两个工具、下一请求原签名与工具 ID 回放、截断零工具和错误；参考 uncached/cache-read/output **8/3/22**。OpenAI Python **3.76.1** 的 Chat 请求 **1 次**，聚合流及 prompt/completion/total **11/22/33**。这是线格式证据，不是原生 adapter、真模型推理或 Pi/mcode UI 通过。
- **L14 独立代码 `c959fec` 的 CPU 检查**：真 64×96 inline PNG 经过 `codec.parse` 成为 image part；HTTPS、file、坏 Base64 均被拒并得 8 特征槽。该 Git 快照服务回归 **14 通过、3 跳过**（含 `test_image_pipe`），未跑 tower；分支另有 tokenizer+C++ CPU 夹具的 HTTP 报告（`f7d34e6:control/ledger/L14-hip-vit-sub200ms.json`）。L14 代码已有 inline PNG/JPEG→mode 2 pipe→Vision/iHC/M-RoPE 接线，默认容量 4096，可配 4608 做几何验收；图片不走 draft，未有 Messages/HTTPS fetch 或与 L13 同一构建的实证。
- 上线 gate：两协议各测 high/disabled、签名原样/篡改/异常未封存/重启过期、两工具回放错序、前缀停词/UTF-8 跨 piece/参数内 stop、EOS 与长度临界、半关闭/慢读/断开和 native done 坏值。对于**发出前**的故障，按原始 bytes 断言零工具起始和零成功终态；对于传输中断，断言消费者不执行。URL 负例用合成 resolver，验证拒绝来源/重定向/超限时 worker 调用为零；真图用 64×96 对比 L0 IHC/位置/首语言 token。不要把 SDK 聚合参考 SSE 称为主线已上线。

## 2. L12 冷专家与 loader：确认什么，怎么修

### 2.1 大并集回退不是一个可直接归因的 cache 结论

原数据是 **Windows 合成、10 线程、各路径 median-of-5**，单位 ms（`control/ledger/L12-cold-mixedbit-and-10core-avx2.json:7–16`、`9462a9f:engine/kernels/cold_mixedbit.test.cc:218–256`）。用其实际 `ids[i]=i%U` 重算，而不是只看 K/U 标签：

| K / U | 每专家服务 token 数 m 的分布 | W4 → HYCB（ms） | HYCB 相对耗时 |
|---|---|---:|---:|
| 1/16 | 16×m1 | 237.050 → 198.075 | −16.44% |
| 8/16 | 16×m8 | 448.685 → 301.879 | −32.72% |
| 8/72 | 16×m1、56×m2 | 374.777 → 318.444 | −15.03% |
| 8/115 | **102×m1**、13×m2 | 351.776 → 414.505 | **+17.83%** |
| 8/128 | **128×m1** | 821.258 → 984.291 | **+19.85%** |

- **代码支持的首要假设是低 m 解包不能摊薄。** HYCB `packets→decode→dot`：g128 生成 16 个 8-lane FP32 权重向量。stock W4 每向量约 5 个源码操作（broadcast、可变移位、mask、OR、FP subtract，4 B 读可能折到 broadcast）；HYCB 另有 packet 移位，W2 加 widen，W3 加 `pshufb/palignr`，低位另取 zero point。逐组静态约 **W4 stock 80、HYCB W2/W3/W4 98/99/92 个向量操作**（不含组尾相同的 FMA、加载、C++ 调度和编译器消除；不是机器 µops）。一组每 route 都有 16 次点积 FMA 和 1 次组 scale FMA；K8 四例等于 `128×(3072+1536)×12×17=120,324,096` 次向量 FMA。m1 仍付完整解码，m2–4 共享；`M>4` 拆两次遍历是寄存器压力折衷，**U115/U128 没有这个拆分**，也没有额外 W4 补算。`9462a9f:engine/kernels/cold_mixedbit.cpp:22–62,72–107`、`9462a9f:engine/kernels/moe_avx2.cpp:37–64`。
- **不能归咎于更细 team 或明显的 job 数失衡。** 两条路径均一 OpenMP team、GU/down 用 64 行 tile、`schedule(static,4)`、两相依赖 mid/part。示例 HYCB bank 边界每专家每相 26 次 stripe dispatch，stock 24 tile，非新增 phase。按合成 route 加权，U115/U128 的 10 workers 分块仅差 1（76–77），仍可能有 false sharing、跨 CCX 的 mid/part、时钟或 barrier 尾部；不是「线程数开多」的已证故障。本性能夹具未开 QDQ。`9462a9f:engine/kernels/cold_mixedbit.cpp:131–148,278–301`、`9462a9f:engine/kernels/moe_avx2.cpp:96–120`。
- **容量能解释要测什么，不能代替 counter。** W2/3/4 code 为 32/48/64 B 每组；12 组即 384/576/768 B 每物理行，另有 24 B scale、低位 12 B zero。W3 的 48 B group 可能分布在两条 cache line，但不等于每个 16 B load 都跨线或 DRAM 翻倍。HYCB 从 bank 行 ID 散写原始 `mid/part`，不同 worker 可能争同一输出 line；压缩后 LLC 工作集仍大。U115 权重约 **400.25→260.91 MiB**，U128 **445.50→290.41 MiB**；历史现场每核 L1D 32 KiB / L2 512 KiB、4 个 16 MiB L3 共享域（`docs/research/R1-wave2-systems.md:15–19`），须现场重读。**U115→128 权重仅 +11.3%、route/FMA 不变，却连 W4 也慢 2.33×（HYCB 2.37×）**；必须先复现共同跳变，不能用一种低位解包指令解释共同跳变。没有本轮 Zen 2 计数或真权重延迟。
- **合成对照有混杂。** 固定案例顺序、同一份合成专家复制、重复地址、只在计时后查两端有限；打印的 `logical_GBps` 不是 DDR 计数。历史 L2 的 K8/U72 有 **8×m8 + 64×m1**，不同于本 L12 的 m 分布，不可直接比同名格。轮换时必须同时更新 W4 的 `p.jobs` 与 HYCB 的 `plan.jobs`，不能只有 W4 换地址；两侧内存条件、热/超 LLC 状态、每格 AB/BA 配对须相同。`9462a9f:engine/kernels/bench_moe.cpp:61–89`、`9462a9f:engine/kernels/moe_avx2.cpp:96–100`、`9462a9f:engine/kernels/cold_mixedbit.cpp:131–138`。

### 2.2 微优化与可证伪 A/B（先小再大）

| 顺序 | 落地改动 | 怎样区分 / 不变量 |
|---|---|---|
| 1. `m=1` 快路 | 不换 HYCB ABI：W4 直接 32-bit 广播、W2 用 16-bit 零扩展广播，W3 比较「前 15 包安全 32-bit 读取后屏蔽高 byte，末包从 group `+44` 读 4 B 再右移 8」与现有 packet 路径；严禁最后从 `+45` 读 4 B。使用定义良好的未对齐读（`memcpy`）；零点/bias、BF16 scale 保持原义。可试交错独立 gate/up 累加、共用激活读：不要改每行 FMA 顺序或在 16 个 YMM 上引入 spill。 | 先 1 核热 tile，对比 stock W4、HYCB 全 W4 identity、旧 mixed、单改 mixed；看 cycles/group、instructions/group 和实际反汇编，验证无越界末包/DP spills。相同数值下热态 cycles+instructions 一起降才支持解包归因；`llvm-mca -mcpu=znver2` 只做静态调度对照。 |
| 2. 调度 / 输出线 | 若证据指向 RFO/尾部，按原输出行条带分配唯一 writer，对齐 `mid/part` 到 64 B，预计算 bank→原行的连续 span；保持 GU→down→归并栅栏。比较按 expert/CCX 局部性和按 `m×组数+解包代价` 平衡的 tile 分配，先记录每线程完成时间再改。 | 仍用同一 packed bytes/算术；按实测 SMT/CCX 做 9/10 物理核各一 worker，测 L1/L2 refill、LLC/DTLB、RFO/跨域证据、barrier 尾、内存流量。低平均 cycles 而 p95 上翘不算过。若只能看 generic `cache-misses`，不得把它换算成 DDR B。 |
| 3. 选择策略 | 安全发布保留 stock W4；用稳定的真实 cold 路由的 `m` 直方图、bit mix、实际 kernel wall 定阈值，不写死 `U≥115`。真实 W4 必须可用才可回退：不能把 W2/3 无损变回原 W4，不能为跨阈值在 57 GiB 内暗藏整份双权重。先按部署 profile 单格式或已预算的小热点层双样本 A/B。 | `7a3ad37:engine/target/routing.cpp:173–179` 仍走 stock `cpu_moe`，不能因 HYCB 源码在树上就说已启用。先保路由、原专家归并顺序及精度 profile。L12 的真权重质量 screen 是计划中的 4 labels/604160 logits、无 greedy flip 且 mean ΔNLL≤ln(1.01) 的 reject-only，不是 PPL 合格证明。 |

**测量建议而非数据**：每格 ≥50 对随机平衡 AB/BA（不在 15 分钟里跑），分别做 1/9/10 核、热/预触页轮换且远超 LLC、同 route m 直方图和真实 trace 回放；先确认 U128 双路跳变是否可复现。记录每相位时间、频率、cycles、instructions、L1/L2/LLC/DTLB 及迁移；IBS/DF 按现场 `perf list`/权限可用才加，单独报告不可用，不改系统安全设置。局部正确性覆盖 m=1..8、GU/down、F32/QDQ、guard page、完整向量输出；同编译/同 profile 的 identity/mixed 同量化标量对照逐值相等，另验真实权重 oracle。建议启用阈值：超 LLC U115/U128 的配对耗时比（修后 HYCB/同格 stock W4）中位数的 **95% CI 上界 ≤0.95** 且 p95 不退；K1/U16、K8/U16/72 的 p95 不退超过 2%；未达就不默认启用。独立只读位展开对照通过 **524,288 个 W2 lane、32,816 个 W3 packet** 和 W3 末包 guard 负例；未重编或测实际 AVX2 微基准。

### 2.3 Loader：L12 固定版与 L13 合入后主线路径分开验收

| 审计 | 已证与修法 |
|---|---|
| **L12 固定版：有 57 GiB loader cap，不是全树上限** | L12 的 `min(host_limit,57 GiB)` 预算含 padded arena、pinned ring、页表、栈、元数据、余量与 `extra_host_bytes`，分配前查 `MemAvailable` 和可见 cgroup v2 祖先的 `memory.max/current`。当时 target caller 未填 `extra_host_bytes`，不能把 `Model` 后建的 Target/DFly/routing/HTTP 计在内。合并修复时用不重计的 load/serve 峰值预算补入这些缓冲，进程树外层另用有效 cgroup 闸。证据：`9462a9f:engine/core/tier_loader.hpp:103–123`、`9462a9f:engine/core/tier_loader.cpp:44–74,198–218,614–646`、`9462a9f:engine/target/main.cpp:295–320`。 |
| **L12 算例余量很小，不是现场 load 余量** | 128K 合成 dry-run：arena **59,253,866,496 B**、16 槽 staging **67,178,496 B**、charge **61,176,210,368 B**，距 **61,203,283,968 B** cap 仅 **25.82 MiB**。同布局 8→12 readers 要多 32 MiB 栈；余量 1.5→2 GiB 也超；少一个 GPU expert column 主存 payload 多 **149,630,976 B**。实际 L13 布局不同，不能由此声称一定 OOM；也不能靠调低 reserve 通过。 `9462a9f:engine/core/tier_loader.test.cc:264–273`、`control/ledger/L12-cold-mixedbit-and-10core-avx2.json:22–30`。 |
| **亲和不是全树安全证明** | L12 固定版 loader 可核对每读者 singleton affinity；target 在恢复原 mask 前启动 monitor，不能把读者校验推广成所有 TID 的隔离。当前 L13 target 走 `LoadAffinity`，原入口仍有历史 CPU 编号。两条路径都必须由拓扑已核、外层有效 cpuset 约束整棵树，在启动前和工作阶段读回每个 TID，不让 monitor/OpenMP 回到可疑核。 `9462a9f:engine/core/cpu_affinity.hpp:105–140,217–223`、`7a3ad37:engine/target/measure.hpp:14–38`、`7a3ad37:engine/target/main.cpp:234–267`。 |
| **L12 异步 DMA 与真实 I/O 分开验** | 每槽 refs 等 RAM copy 与各 GPU event 后才退休；异常唤醒、join/drain，不能证实 DMA 停止就不正常释放 pinned 槽。mock 证明 FIFO 槽不提前复用、故障排空，不等于真 HIP。只看下个 file-offset job 会有 HOL：2 slots、GPU1 已占 1 credit 时，下个 GPU1 job 可让独立的后排 RAM job 和空槽都等着；这不是死锁或实测的性能瓶颈。 `9462a9f:engine/core/tier_loader.cpp:302–318,348–425,456–515,634–646`、`9462a9f:engine/core/tier_loader.test.cc:278–348`。 |

**主线合并回归（封稿 `7a3ad37`）：** `e76ee8f` 接入 L13 的按层/专家切片 loader，`Model` 验证 materialized payload 与 owner plan 相符；按块用每 reader 的 pinned buffer 和同步 `hipMemcpy`，**没有 L12 credit ring 或 `HY4_LOAD_SYNC` / `HY4_LOAD_TRACE`**。`plan_placement` 查 `MemAvailable`，会在收到有限 `host_limit` 时执行 cap；但是 `Budget::host_limit=SIZE_MAX`，当前生产 `target` 直接构造 Budget，设置 10 readers 和 `Layout::reserve` 的 host reserve，**没有设置 57 GiB，也未走会设置它的 `RuntimeBudget::loader`**。主线路径未见 L12 的祖先 cgroup 余量检查或 `extra_host_bytes`。L13 台账中的「57 GiB refused offline」不是当前 CLI 默认闸。在恢复 L12 的合并版守卫以前，缺外部**经验证的预算、有效 cgroup 与实测余量**，联合冷加载直接 BLOCKED。旧 L12 loader test 仍引用已删的 `extra_host_bytes`，不可拿它作为 main CPU 编译通过的证据。证据：`7a3ad37:engine/core/tier_loader.hpp:104–118`、`7a3ad37:engine/core/tier_loader.cpp:128–132,190–236,303–355`、`7a3ad37:engine/runtime/cache.cpp:29–42`、`7a3ad37:engine/target/layout.hpp:35–48`、`7a3ad37:engine/target/main.cpp:234–267`、`7a3ad37:engine/core/tier_loader.test.cc:244–251`。

**工程顺序：** 保留 L13 owner map/单份权重及切片 payload 等式，先恢复主线 allocator 前的完整 charge（含 padding、各相位暂存、页表/栈与保留量）和 cgroup 闸，再移植 file-offset 队列、tier credit、event-retire 与 fail-closed drain；重接旧 mock 并补真实 HIP 排空。旧 `[0,4)` 少计 4,608 B 只对 `1bf795c` 确证；L13 `Layout::cache(first,end)` 已按层计 KV 格式，切片仍须逐项对齐规划与真实分配，不能按旧值补常数。

**性能对照：** 在**同一 owner layout、checkpoint、CPU mask**上，用固定 L12 或已重新接入且验证过的工件比较 `HY4_LOAD_SYNC=1` 与异步默认，启 `HY4_LOAD_TRACE=1`，记录各 tier credit/ack、completed bytes、等待、实际 wall、物理读量及 RAM/双卡峰值；不把累计等待当关键路径 wall。主线未重接时只记实际 `load_s` / placement / 物理量，不宣称 A/B。若实证 HOL，再做有界 lookahead/分 tier queue，仍保相同 slots/credits 与读对齐。历史 L1 读 **88.765 GB**/21.706 s（`control/ledger/L1-memory-tier-loader.json:14–21`）；同读量在 12/13 s 完成的零开销下限为 **7.40/6.83 GB/s**。 `aligned_request` 不是 RAID0 实际物理读量；L12 台账 `load_s=null`，不能承诺 12–13 s。

## 3. oak-direct：单一 900 秒现场矩阵

**900 秒是带守卫的复机分诊，不是完整性能认证。** 现场首次获得授权控制台即记单调时钟 T0；挂载、驱动或权限未就绪不重置时钟。这个矩阵没有在本轮执行。

### 3.1 预置工件与不可混用的 lane 证据

| Lane | 固定对象与边界 |
|---|---|
| L8 `a110ad5` / L9 `634370b` | L8 有单 owner 与精确 m=1..8 panel；旧 hot-only pilot 未完成联合 parity，61.09% 是 held-out 路由命中率，不是新 panel 性能。L9 有 tile/SWA/IndexPool/VII staging，台账 oak **0 次**。只准备短独立 prefill 和同 profile oracle。`a110ad5:control/ledger/L8-hotset-and-panel-gemm.json:56–78`、`634370b:control/ledger/L9-fast-prefill-and-longctx.json:5–45`。 |
| L10 `ff0f339` / L11 `632011f` / L12 `9462a9f` | L10 修 post-norm，重放 L7 不是新 AL。L11 64×96 同机 CPU tower **7.385 s**，分阶段 max abs=0；跨机冻结 hash 首差 `vision_embed`，2048² 全 27 层 900 s 仍未跑完（`control/ledger/L11-vit-and-bench-suite.json:25–63`）。L12 固定版是异步 loader 的对照，**其路径已被 main 的 L13 loader 替换**；HYCB 内核仍在树上，真实 RAID0、PPL 和物理峰值未测。 |
| **L13 `9f8ccd0`（代码 `70e177c`，已合入 main）** | 同一 native Context：bulk prefill→尾行 append→verify，共用 history、线性 DSA、FP32 IndexPool+近期 raw keys 和 SWA，不是外部 iHC/NPZ 的 KV import。容量 ≤4096 仍线性，长 SWA 用 **512+max(chunk,8)** 行保住 K=8 verify 的回退；chunk=128 为 640。post-norm、五 taps 与 BF16 draft gather 保留。Q8_0 只压 DSA latent（每行 672 B vs BF16 1152 B）；SWA 仍 BF16，Engram/Index 不量化。离线通过 32K bulk→verify、裸环负对照、0..8 rollback 与合成 Q8/BF16 数值检查；无 native ROCm 可执行或真 GPU 模型 parity。 `9f8ccd0:engine/target/context.hpp:9–21,35–69,74–106`、`9f8ccd0:engine/target/layout.hpp:10–17`、`9f8ccd0:engine/target/decode.hpp:107–130`、`9f8ccd0:control/ledger/L13-grand-unification-v1.json:8–30,42–43`。 |
| **L14 台账 `f7d34e6`（代码 `c959fec`，未合入 main）** | HIP ViT bounded banks、inline 图片 turn、三轴位置，含图 target-only。64×96/256×288 host 调度重放对齐，不是 HIP kernel parity；台账 GPU 真机计数为 0。2048² 审计 arena **344,145,920 B**（350 MiB 限内）不含整个进程 VRAM 峰。相同 FP32 路径仅 linear/SDPA 就需 **47.19 TFLOP/图、200 ms 需 235.93 TFLOP/s**；按台账乐观峰值算，9070 XT/VII 的纯算术下限 **0.969 / 3.413 s**，所以不能把现有 FP32 路径的 <200 ms 当作 smoke 门槛；需要独立设计/数值验证的高吞吐算术路径。 `c959fec:engine/vision/vit_hip.hpp:9–16`、`f7d34e6:control/ledger/L14-hip-vit-sub200ms.json:45–74,102–150,163–169`。 |
| **L15 `b8a971c`（beam 代码 `6f6a680`，未合入 main）** | 已有归一化 LC beam、按 greedy 对照定 verify budget、可选首两槽 leaf swap，并检查有限值和稳定有序 Top‑5。本轮从该 Git 对象直接运行比较器的 **2 个 CPU 负例测试，均通过**，未跑 GPU；固定对象没有 lane 台账或签收硬件结果。L15 分支另显式设置 57 GiB cap、192 MiB `extra_host_bytes`，**不是 main L13 已恢复这道闸**。等 verify width 只约束 target 行数，不能保证换 token 后 MoE route、冷并集/字节或 AL 相同。 `b8a971c:engine/runtime/lc_beam.hpp:20–50`、`b8a971c:engine/target/main.cpp:289–307,317–335`、`b8a971c:engine/target/compare.py:10–20`、`b8a971c:engine/target/test_compare.py:12–47`。 |

**计时前 manifest 必填**：lane/source SHA、已链接二进制哈希及 ROCm ABI、模型/tokenizer/template、L0 同 profile golden、短 IDs、命令、精度、cap、CPU mask、每阶段的 deadline/清理人。复机核 manifest 和目的机快照，不临时拉取、改分支、编译、重新对整份 200 GiB 模型哈希。只有 IR/未提交代码/缺 fixture 都是 **BLOCKED**。

现有现场 owner 协议见 `CHARTER.md:25`：先验真实共享 `gpu_lock.py`、双卡样本、服务 drain/显存回收；每个 GPU 阶段都锁前、锁内查空闲，只依赖同一把锁，禁止嵌套或绕过。健康 CPU mask 以本 boot 的实际 SMT/L3/APIC 为准，外层 cpuset 保护 monitor、OpenMP、worker。CPU、温度、主存/RAS 必需样本过期，有未解释 MCE、硬件 latch 或设备不对，只停在只读 gate。联合 loader 未重新证明有效 cap 前，必须签收获准的外部峰值预算和有效 cgroup 闸；仅 `MemAvailable` 足够也不放行。

**包装器不能直接拿来计时。** `9f8ccd0:engine/target/run.sh:17–32,92–103` 固定历史 CPU 并执行 make；`9f8ccd0:engine/prefill/bench.py:233–247` 启动 make；`c959fec:engine/vision/run.sh:16–43` 也 build，small/rect 先现算 reference。预置同 ABI 工件及短输入/金标，用经过审查的纯运行入口保留 idle、锁和 **30 s** 保护，不随意去掉。例外：`bench.decode.live` 能直接启动已编好的 target，自带 idle 两检、一个锁和 30 s，不得再套同锁 wrapper（`bench/decode.py:185–217`）。

### 3.2 唯一执行序列

窗口相加 **900 s**。各阶段截至表内绝对时刻，不要求空等：确认排空就可前进，不借后续预算，最后 60 秒只清理。`bench.decode.live` 的 **30 s 是锁内运行超时**，不是取得锁或全阶段超时；预置工件须由受审的外层 supervisor 限制等待锁、READY 及整树收束，不用松锁或不带 watchdog 的重试补空档。不能证明在余下预算内安全开始/收束就 BLOCKED。非只读取证的资源重任务不与 GPU 并发，不在已近 57 GiB 的进程旁跑 ~750 MiB 冷核基准。

| 窗口 | Lane / 动作（工件缺失即 BLOCKED） | 达标或拒绝条件 |
|---|---|---|
| **0–120 s** | **全局安全闸**。记录 boot id、`journalctl --list-boots`、`journalctl -k -b -1 --no-pager` 及当前 kernel/RAS；核 PCI BDF（L1 历史 25:00.0/2f:00.0 仅对照）、实际 SMT/L3/隔离 TID、温度、MemAvailable、有效 cgroup、模型盘/manifest。查服务已排空、无残留 owner。 | 未解释 MCE、重要样本不可取、资源/CPU/锁不符 → 停所有硬件阶段，不退为全核、不跳锁、不默认清 latch。 |
| **120–230 s** | **L12 loader + L10 短 serial/adaptive**。若有固定 L12 工件，用 stock W4、短 IDs（≤64）、cap=9，采 `host_charge/available/cgroup peak/两卡余量/completed`；同布局同步工件齐且时间足够才试一轮 A/B。若只有签收的 main L13 工件，按额外外层预算放行后只测其 `load_s/placement` 和 L10 基线，L12 A/B 记 BLOCKED。 | 逐 token greedy、matched count 和 prefix invariant 一致，logits 有限，真实峰值无越限。没走 K>1 则 K8 未覆盖，不以默认 cap=96 的 `code.fix` 代替最小 smoke（`bench/cases.jsonl:1`）。未证明同布局不报 12–13 s。 |
| **230–330 s** | **L8 owner/panel 和 L12 短冷核对照**。相同输入/精度，真实权重的预构建小 fixture 对 `m=1` 与多 token panel 和 gold；验非连续 map/实际 owner。CPU 余量充足且无 resident server 时，可跑预建 identity/W4 和一格低 m 大 U。 | 有限、逐值/批准阈值、确定性、所有权正确且无同一专家双份。旧 padded pilot 不算通过，无真实权重 quality gate 不默认启用 HYCB。短格只记录现象，50 对与 PPL 留出窗。 |
| **330–455 s** | **L9 短 prefill + L13 同 Context**。有签收的 L9 小工件才比 chunk/final logits；L13 先 FP32 `check/check8`、显式 `HY4_CHUNK=128`，见证真实 bulk 进度、prompt 尾行、post-norm 与首次 decode。**环**需预置 `capacity>4096` 的 native serve/仪器化工件，在 640 行环跨槽后定向触发拒绝；短容量 check8 仍线性。 | golden/serial K1、实际 verify/拒绝/回退与 DSA/Index/Engram/taps 都分项记录。128K reference 的 4962 slots 需 **63,015,174,144 B** 最小 MemAvailable，57 GiB 已离线拒，不能为验证扩大预算；BF16/Q8 同 placement 另验后才谈 reinvest。 `9f8ccd0:engine/target/layout.hpp:10–17`、`9f8ccd0:control/ledger/L13-grand-unification-v1.json:24–30`。 |
| **455–580 s** | **L11/L14 64×96**。CPU 小图对同 profile L0 gold；L14 预建 HIP 首测 9070 XT，VII 只有独立余量和安全小窗才测。若有 inline 签收工件，走 feature→slots→iHC→首语言 token。 | 查几何、newline、位置及逐阶段容限，再记 tower ms、设备峰、整 turn TTFT；CPU-only/仅几何不算 HIP/VQA。未测 VII 标 BLOCKED；2048² 计时出窗，图片不报 DFly AL。 |
| **580–695 s** | **L15**。有已签收工件才启动：先 `HY4_LC_BEAM=1`、`HY4_LC_LEAF_SWAP=0` 对发布基准/K1 逐 token；再量短输入同预算 B2/B4，若有已知命中/拒绝的 leaf fixture 且时间足，独立启 swap。比较器先验 nonfinite / ordered Top‑5；固定 L15 可直接用该比较器，主线旧版仍需独立稳定排序。 | 按轮记 `budget`、`V_exec`、commit/greedy、leaf hit 和 actual cold bytes；beam 不能增加对照给的 target budget，不以同宽推 bytes 或 AL。缺固定工件/站点守卫则 BLOCKED；**不执行恢复脚本的 publish/build 全流程**。 `b8a971c:bench/decode.py:79–126`。 |
| **695–840 s** | **最终 HTTP smoke**：有签收的 loopback 服务才启动，先短 Chat 顺序与 usage；有 Messages adapter 才发两头版本/思考/工具回传请求。签收的 L14 可做 inline 图；HTTPS 仅用授权的预置源。停词/工具错误用确定性假 worker，不能靠真模型偶然输出坏包。 | 正文/用量/真实终态；精确检查 tool ID、断线和截断路径没有可执行工具。未实现 Messages/URL 记 BLOCKED，若 manifest 声称实现却 404 则 FAIL。不同 SHA 的单 lane PASS 不合成联合栈 PASS。 |
| **840–900 s** | **收束**：停 admission，确认 ACK/drain、worker/cgroup、GPU owner/显存/锁释放；存 boot/time/SHA/profile/IDs 摘要、首差、容量/耗时/RAS delta、最后安全状态。 | timeout 后设备工作若无法证实停止，不再启动任何后续 owner；按 Wave 10 latch/人工恢复。全表状态分为 PASS（此场景观测满足）、FAIL（实际违背）、BLOCKED（缺依赖或未证）。 |

### 3.3 可核对的入口和不能压缩的门

只供获授权的现场人员，变量、CPU/cgroup 和锁等待闸必须来自 manifest；`CANDIDATE_DIR` 要预置，`REPORT_DIR` 由 bench 新建。本轮未执行以下硬件入口。

~~~sh
# 固定 L12 或 main L13 短配对；live 自取共享锁，锁内 30s，不外套同一把锁。
python - "$TARGET" "$MODEL" "$IDS" <<'PY'
import json, sys
from pathlib import Path
from bench.decode import live
target, model, fixture = map(Path, sys.argv[1:])
ids = list(map(int, fixture.read_text(encoding="utf-8").split()))
assert 0 < len(ids) <= 64
print(json.dumps(live(target, model, ids, 9)))
PY

# L11 CPU 小图；同 profile 样本，不假定异机 hash 相等。
python -m engine.vision --model "$MODEL" --fixture --out "$CANDIDATE_DIR/vit.npz"
python -m bench --out "$REPORT_DIR" parity "$GOLD_DIR" --case vit --candidate "$CANDIDATE_DIR"
~~~

- **L13**：预建二进制入口 `target MODEL check8 N ID...`、`target MODEL serve CAPACITY`。一次经验证的共享锁内执行。binary 的 `HY4_EXPERT_MAP`/`HY4_EXPERT_ORDER` 是实际文件路径；symbolic hot/block8/k1/k8 由原 wrapper 生成或解析，需预置。`HY4_BASE_SLOTS` 是规划上限不是覆盖 live guard，`HY4_REINVEST=0` 才能固定质量对照。`9f8ccd0:engine/target/run.sh:5–10,42–63`、`9f8ccd0:engine/target/layout.hpp:65–78`。
- **L14**：同一批准 guard/锁内，预建 HIP `.so` 与 reference 后 `HY4_VIT="$MODEL" HY4_VIT_DEVICE=0 HY4_VIT_REFERENCE="$REF_NPZ" python -m unittest -v engine.vision.test_hip.Native.test_small`；VII 改 1 并重新验 BDF/guard。小图 loopback 用签收的 L14 构建 `python -m engine.server --model "$MODEL" --target "$TARGET_VISION" --capacity 4096 --vision-device 0`，单 turn 后排空。2048² 放到出窗，参考模板 4184 prompt rows 加 128 reserve，4096 拒绝/4608 可过几何，不代表全模型 fit。 `c959fec:engine/vision/run.sh:18–43`、`c959fec:engine/server/__main__.py:16–35`、`f7d34e6:control/ledger/L14-hip-vit-sub200ms.json:141–153`。
- **L15 恢复入口**：`b8a971c:control/recover_and_verify.ps1` 的 `-PlanOnly` 是离线审阅模式，正常模式会做 SSH、暂存和 atomic push；`b8a971c:control/recover_oak.sh` 后续走 build/多轮校验。二者均未在本轮执行，不把整套发布流程放进 900 秒；现场只取经授权、预建、保留唯一锁和 watchdog 的 probe。上一 boot 的 RAS 审阅由授权人签收，不自动给 `-ReviewedPreviousBoot`。 `b8a971c:control/recover_and_verify.ps1:12–22,35–84`、`b8a971c:control/recover_oak.sh:47–68,119–155`。
- **出窗必须另签**：L8 真实 panel 联合性能，L9 32K TTFT/VII staging/长召回，L10 多案例 AL/配对 greedy，L11/L14 2048² 全层/两卡峰值/VQA，L12 真实 RAID0 同布局 A/B+PPL+DMA 故障，L13 多精度/环/索引/带图交接及 reinvest，L15 等宽的实际 bytes/每 commit 成本与恢复演练。各独立 smoke 不能代替**同一个不可变联合 build/ABI/部署清单**上的端到端验收。

## Sources

- Anthropic：<https://platform.claude.com/docs/en/api/messages/create.md>、<https://platform.claude.com/docs/en/api/versioning.md>、<https://platform.claude.com/docs/en/api/migration-2026-10-21.md>、<https://docs.anthropic.com/en/docs/build-with-claude/streaming.md>、<https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking.md>、<https://docs.anthropic.com/en/docs/build-with-claude/adaptive-thinking.md>、<https://docs.anthropic.com/en/docs/build-with-claude/vision.md>、<https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/implement-tool-use.md>、<https://docs.anthropic.com/en/docs/build-with-claude/handling-stop-reasons.md>、<https://docs.anthropic.com/en/api/errors.md>。
- 客户端：[固定 Anthropic SDK 2.25.0](https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/v2.25.0/src/anthropic/_client.py)、[固定 Pi Messages provider](https://raw.githubusercontent.com/earendil-works/pi/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/ai/src/api/anthropic-messages.ts)、[Pi compat 字段](https://raw.githubusercontent.com/earendil-works/pi/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/coding-agent/docs/models-configuration.md)。
- 防御与测量：[OWASP SSRF 防护](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)、[LLVM llvm-mca](https://llvm.org/docs/CommandGuide/llvm-mca.html)、[Linux perf stat](https://man7.org/linux/man-pages/man1/perf-stat.1.html)。仓库证据的 commit/path/行号见各节；历史现场数据与合成数据未混算。
