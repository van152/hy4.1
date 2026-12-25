# R1 Wave 10 — Client/Agent 接入、prefill→decode 交接与复机规范

**回环审计基线：** 本地 `main@28bc6fe`；交付前 `main@6ddbd1c` 的 L12 增量在 §3 单独复核，分支证据用固定 Git 对象标明。**本轮零 GPU、零 SSH**；未连接、部署、推送或重启 `oak-ubuntu` / `oak-direct`，未修改客户端配置。硬件按 `CHARTER.md:6–9`：RX 9070 XT 16 GiB + Radeon VII 16 GiB、Ryzen 3900X、约 57 GiB 可用主存、NVMe、无 swap；这些是项目记录，不是本次复机取证。

## 发布判定

| 决策 | 依据 |
|---|---|
| **只进入受控的 loopback 文本验收，不能宣称 Agent 全协议兼容** | 实际 OpenAI Python SDK / curl 已读回文本、推理、双工具、usage；不兼容字段被严格拒绝。工具被截断时，当前流仍可能带工具增量以及一个看似成功的终态。默认不让 Agent 执行这些调用。 |
| **Vision 和 Anthropic Messages 都不应宣告已上线** | Anthropic SDK 直接请求 `/v1/messages` 得 404；图片 JSON、文件 URL、HTTP multipart 均在进入 worker 前返回 400。L11 的图像特征和 slots 不是语言模型的在线交接。 |
| **L13 合树不等于状态交接；不得把裸 512 环接到 K=8 verify** | 需先落地同一 native owner 的状态租约、原子发布及数值对拍。满窗时裸环覆盖首 query 需要的 7 行；全 abort 需保住 8 行。 |
| **不能直接启用 24/7** | 当前 `run.sh serve` 是持共享锁的 30 s smoke；`/health/ready` 在正常忙碌时也返回 503。常驻 supervisor、服务全树 RAM 守卫、有效绑核、双卡遥测和跨重启硬件锁存都是启用门槛；新版 loader 已有 57 GiB 默认上限，不是整套服务的现场验收。 |

## 1. 客户端与协议

### 1.1 已执行的本地证据

- Windows Python **3.14.10**、h11 **0.16.0**、curl **8.23.0**。运行 `python -B -m unittest discover -s engine/server -v`：14 通过、2 跳过（真实 checkpoint tokenizer/template 及另需编译的 native CPU fixture）；另运行 `python -B -m unittest -v bench.test_suite.GuardTests bench.test_suite.DecodeTests bench.test_wire`：18 通过。合入 L12 后在 `main@6ddbd1c` 重跑，两组计数不变。L10 台账另记其自有夹具 16/16，不是本轮计数。
- **OpenAI Python 3.76.1 + curl**：对实际 `Service.listen(0)` 的回环 HTTP/SSE 请求，后端为 `Scripted/ByteCodec`。两个按 index 分片的工具还原为 JSON 对象，非流式返回同样的参数；回传两个结果 ID 后，嵌套 `no_think` 与两 token 上限生效。Unicode 推理「原因🙂」和正文「正文」保持分轨。curl 取得 19 个 JSON SSE 帧，尾部是 `tool_calls` finish → `choices:[]` usage → `[DONE]`。夹具 usage **13/891/904**（prompt/completion/total），这是按字节伪 token 记数、含 EOS，**不是模型 token 或性能测量**。
- **负例均实跑**：`stop=["END"]` 跨块命中，保留「前🙂」、计数 10、取消尾部；在工具参数内截断时，只有工具声明、无完整 arguments，但仍发 `finish_reason=stop` 和 `[DONE]`。工具闭合恰逢预算耗尽时，流上有工具分片、终态 `length`，非流式没有 `tool_calls`。未知工具导致非流式 502；SSE 已发头则 HTTP 200 + `data: {"error":…502…}`，**无 `[DONE]`**，SDK 抛 `APIError`。curl 的退出码不能区分该响应与成功。另抓到 TCP 写半关闭的**非流式**请求也可得到 HTTP 200 + JSON `error.code=502`（`probe` 提前送头）。同样的生成 bytes `ABC` 配 `stop=["ABC","B"]`：单 piece 输出空串，分 piece 输出 `A`，证实 stop 的边界语义取决于模型 piece 切分。
- **拒绝路径**：冲突 token 上限、非零 temperature、`off` 直接传入、冲突 effort、`developer`、`parallel_tool_calls`、`include_obfuscation` 均 400；真 PNG data URL、dummy `file://` 和含 PNG 的 `multipart/form-data` 均 400，worker 调用增量为零。`/v1/responses` 404；**Anthropic Python 2.25.0** 实际发出 `/v1/messages`，得到 404。SDK wheel 隔离使用，未更改系统环境或用户配置。
- **独立 pipe/cache 对照**：实际 `Worker` subprocess adapter + synthetic native peer，用同前缀、改 session、改 effort、重放及不带 header 的六次请求得到 `cached_tokens=0,3,0,0,3,0`；worker 正常排空、退出。不是生产 KV 的命中率。
- **真实客户端的边界**：以上证明客户端库能发/收相应协议，不证明 GPU 推理、应用 UI 或工具自动执行通过；MiniMax Code 的配置与能力来自公开 BYOK 文档，未操作本机配置、凭据或应用 UI。Pi 的版本与验证范围见下节。

### 1.2 线协议差异与修复

基线 `engine/server/__main__.py:14–32`、`engine/server/service.py:105–200`：默认 `127.0.0.1:8080`，单序列、一个固定模型 ID `Hy4.1-flash-INT4`、未填充文本，worker 容量默认 4096。只读 `/v1/models` 并不代表生成或图片可用。当前无认证；`X-Hy-Session` 不是认证头。保持 loopback；若跨用户或机器，加鉴权、限流和租户隔离的网关，不直接发布此端口。

| 优先级 / 接口 | main 实际行为 | 统一服务要求 |
|---|---|---|
| **P0 工具终态** | 首次带 `index,id,type=function,function.name` 及空 arguments，后续以同 index 发 arguments 字符串片段；工具、必填项和部分类型校验，非完整 JSON Schema。`stop` 在结构解析前匹配；`length` 也会保留此前已发的工具增量。`engine/server/parser.py:35–49,68–119,149–173`。 | 客户端/网关只在 **成功终态 + `finish_reason=tool_calls` + 每个完整对象通过声明 schema** 后放行工具；不能用 index 已出现、`toolcall_end` 或 `[DONE]` 单独判定。服务端把识别出的工具调用缓存在有界区，完整校验后再发布可执行的 calls；异常不发布已验证的子集。流/非流采用同一 finish 规则；`length/stop/error` 不提交工具。现有完整 schema 校验可参考 `bench/wire.py:34–42`。 |
| **P0 错误、断开与重试** | 发 SSE 前可用标准 JSON 状态；发头后无法更改 HTTP 状态。`/health/ready` 混合 worker 可用和未 busy；忙回 429，无 `Retry-After`；worker 不可用 503。流有 `: alive`，由接收 worker 回调时探测，并非独立的定时 heartbeat。`engine/server/service.py:65–102,171–179,202–232`、`engine/server/backend.py:52–71,97–110`。 | 网关识别 error/半包/EOF 缺终态，不能补一个成功 `[DONE]`；终态前工具零副作用。拥塞才给有上界的 `Retry-After`；自动重试只在未收到任何输出/未执行工具的安全请求，保留 request ID 去重，对 UI/Agent 会话级重试另外验收。连接中断/超时按原事务 drain 或退休 worker，不拿旧 tip 接下一条。 |
| **P0 stop 保留范围** | 接受空列表/单字符串/至多 4 条、每条 1..256 字符；增量解码后在**原始输出**匹配，可截断思考标签或工具参数。`split` 先选当前已完整命中，不等更靠前的跨 piece 候选。`engine/server/codec.py:150–156`、`engine/server/parser.py:19–32,149–165`。 | 先规定 stop 的作用域与优先级。建议 Agent 档在解析后只匹配正文，或在含工具的首版显式拒绝 stop；不可把结构控制串视为正文 stop。多 stop 采用确定的最左完整命中，必要时保留尚可匹配更靠前候选的有界 suffix；终态记录实际原因/匹配串供 Messages 适配。 |
| **P1 Chat 请求子集** | `max_completion_tokens` 或 `max_tokens`，同传必须相等，默认 128；校验 `prompt_rows + budget <= capacity`。仅 `n=1`、greedy `temperature=0`；一个前置 system，末条 user/tool；auto/none 非严格函数，拒绝 named/required/strict，拒绝 `developer`、`top_p`、`store`、`parallel_tool_calls`、`response_format` 等未声明字段。`engine/server/codec.py:58–111,128–183`、`engine/server/service.py:180–193`。 | 先按白名单生成请求；省略不支持参数，不把 `parallel_tool_calls:false`、strict 或采样约束静默当成已满足。转换 `developer→system` 仅由适配层在明确可保留单一前导指令语义时做，否则拒绝。按渲染后的 prompt 行预算，不按字符数或 advertised input 上限。 |
| **P1 推理** | `high` 为默认，模板尾打开 think；`no_think` 渲染为空 think 段。根 `reasoning_effort` 和 `chat_template_kwargs.reasoning_effort` 均可，不能冲突；`low/medium/off/none` 不接受。另允许布尔 `chat_template_kwargs.preserved_thinking`，不是其他 provider 的 `enable_thinking` / `preserve_thinking`。流为 `delta.reasoning_content`，非流为 `message.reasoning_content`；这是 Hy4 扩展，不是 SDK 标准强类型。`engine/server/codec.py:141–146,218–230`、`engine/server/parser.py:54–66,166–173`。 | 优先显式选择两档并用抓包验证。实测 SDK 可从 `model_extra` 取该字段；不把思考当正文或可执行工具；有回答才算应用接通。只有兼容方明确支持时回放；禁止从未证实的 Anthropic 签名/思考协议派生。 |
| **P1 usage 与 SSE** | `stream_options.include_usage` 仅 stream 可用；末帧有 `choices:[]` 和累计计数，普通帧省略 `usage`，未实现官方普通帧 `usage:null` 的形状，拒绝 `include_obfuscation`。非流总有 usage。`engine/server/service.py:111–154`、`engine/server/codec.py:135–140`；见 [OpenAI SDK 的流选项](https://raw.githubusercontent.com/openai/openai-python/v3.76.1/src/openai/types/chat/chat_completion_stream_options_param.py)。 | 容错消费者接受省略/null，先查 choices 是否为空；对严格 Chat profile 补齐 `usage:null`，明确未实现的扩展。工具拼接按 `(choice.index,tool.index)`；保持单一 id/model/created、UTF-8、finish→usage→DONE、禁代理缓冲。不要从首 role 或心跳推出 TTFT。 |
| **P1 prefix cache** | 只复用同一个进程的一个 native tip；同 `X-Hy-Session` + effort 允许复用，逐 token 比对，最多保留 `len(prompt)-1`，最后行重算。失败完成/stop 清域；生成尾端未计算的 token 不写入 tip。`engine/server/service.py:183–198`、`engine/server/worker.hpp:29–53`、`engine/server/backend.py:74–81`。 | `cached_tokens` 为此次确实跳过的 prompt 行，不是命中次数或 draft accept。不带 header 默认冷；令牌/budget 已改不自动等于跨会话命中。发布时把 cache key 绑定租户/模型+模板+KV ABI+图片摘要及约束，一次事务只用已提交的内容；验同前缀、改一 token、跨 session/effort、取消后的冷启动。 |

### 1.3 客户端接入与 Messages 适配边界

**OpenAI Python + curl。** 基地址给 SDK 用 `http://127.0.0.1:8080/v1`，curl 用完整 `/v1/chat/completions`。下列是将来现场启动服务后可用的最小示例（Windows curl 调用 `curl.exe`、JSON 建议用 UTF-8 文件）。本轮对同一 HTTP 入口在动态回环端口实测，不要求常驻服务现在已运行。

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-fixture-only",
            max_retries=0, timeout=30) as c:
    with c.chat.completions.create(
        model="Hy4.1-flash-INT4", messages=[{"role":"user","content":"回复 OK"}],
        temperature=0, max_completion_tokens=128, stream=True,
        stream_options={"include_usage":True},
        extra_body={"chat_template_kwargs":{"reasoning_effort":"no_think"}},
    ) as stream:
        for chunk in stream:
            if not chunk.choices:
                if chunk.usage:
                    print("usage:", chunk.usage.model_dump())
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                print(delta.content, end="", flush=True)
            # 推理扩展在 (delta.model_extra or {}).get("reasoning_content")。
            # 如请求工具，在成功终态前只缓存并验证，绝不执行。
```

```sh
curl --no-buffer --http1.1 --noproxy '*' --max-time 30 -sS -i \
  -H 'Content-Type: application/json' --data-binary @request.json \
  http://127.0.0.1:8080/v1/chat/completions
```

curl 验收解析 SSE 行/空行、忽略 comment、检查 HTTP / JSON error、finish 和最终 `[DONE]`；启用 usage 时还须检查末帧。`request.json` 可直接用下面的最小请求，或者刻意只变更一个字段做负例：

```json
{"model":"Hy4.1-flash-INT4","messages":[{"role":"user","content":"回复 OK"}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":128,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}
```

**MiniMax Code（mcode）**：[官方 BYOK 指南](https://code.minimax.cn/docs/code/account/byok-agent-setup.md) 给出的协议名是 `openai-completions`，`options.baseURL` 需自带 `/v1`，不要加完整生成路径。按文档用 `custom_provider` 供应商条目；先只声明 text、不给工具和思考档位，待真实应用验证后逐项加开。占位示意，不是用户现用配置：

```yaml
custom_provider:
  hy4-loopback:
    name: "Hy4 loopback"
    kind: custom
    enabled: true
    api: openai-completions
    options:
      baseURL: "http://127.0.0.1:8080/v1"
      apiKey: "<local-test-placeholder-not-auth>"
    models:
      Hy4.1-flash-INT4:
        name: "Hy4.1 flash (local text)"
        enabled: true
        limit: {context: 4096, output: 128}
        modalities: {input: [text], output: [text]}
```

官方说明普通非关闭档位用顶层 `reasoning_effort`；`off/none` 有特别映射，**不能假定**改成 `no_think` 或任意档位会原样透传。省略档位时服务器默认 high；要验 no_think，抓取应用实际请求或由受控网关显式映射，不能只改 UI 标签。`tool_call:true` 只在工具完整性 gate 后单独启用。门槛是：指定实际应用版本和协议→短正文→两轮有界只读工具回放→重新测试 high/no_think 和失败不执行；没有做这些，就标为「BYOK 配置方案」，不是「mcode 已兼容」。不要静默回退托管模型或公开 API key、会话键、提示词。

**Pi**：官方代码已迁至 [earendil-works/pi](https://github.com/earendil-works/pi)，审计固定 [fe821ad](https://github.com/earendil-works/pi/commit/fe821ad34800a8afb3def76b385be0cb31abd4b7)。选择独立 provider ID，`api: "openai-completions"`、`baseUrl: "http://127.0.0.1:8080/v1"`；不认成内置 openai。未知 URL **默认也可能发 `store:false`**，而 Hy4 拒绝该字段；因此必须设置 `compat.supportsStore:false`，并钉住 `supportsDeveloperRole:false`、`supportsStrictMode:false`、`supportsUsageInStreaming:true`、`supportsFinishReason:true` 和 `maxTokensField:"max_completion_tokens"`（或明确选 legacy `max_tokens`）。使用 `thinkingFormat:"openai"`、`supportsReasoningEffort:true`、`thinkingLevelMap` 把 `off→no_think`、`high→high`，隐藏其余未支持档位；若采用 `chat-template` 改绑嵌套字段，不要两套同时发。关闭不支持的 prompt-cache key/retention 和工具扩展；如需实测复用，通过经授权的私有 session header 传递，而非伪造平台 cache 参数。Pi 可读 `reasoning_content`、索引工具 delta、usage/cached_tokens，也可把附件转成 data URL，后者不是 Hy4 当前支持。见 [Pi OpenAI 请求及解析](https://github.com/earendil-works/pi/blob/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/ai/src/api/openai-completions.ts) 和 [精确配置键](https://github.com/earendil-works/pi/blob/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/coding-agent/docs/models-configuration.md#openai-completions)。provider 默认重试不是整套 Agent 的重试政策；另验其会话级重试。

**Pi 安全闸不能交给 finish 标签之外的猜测。** [固定 Agent loop](https://raw.githubusercontent.com/earendil-works/pi/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/agent/src/agent-loop.ts) 第 254–279 行：`error/aborted` 短路，`length` 异常工具有专门路径；其他终态一旦留有 `toolCall`，可进入执行流程，后续还要通过各工具自己的参数校验。因此给 Pi 暴露 `stop + 残留 tool_calls` 不能以「stock Agent 一定会等 tool_calls finish」兜底。修服务端工具原子性或使用严格 adapter，不开此路径的自动工具执行。

**Pi 实跑（官方 [`@earendil-works/pi-ai@1.11.0`](https://registry.npmjs.org/@earendil-works%2fpi-ai/1.11.0)，Node 26.13.1）**：用发布包中 `api/openai-completions` / `api/anthropic-messages` 对真实 Hy4 loopback HTTP 入口、假 worker 发请求。默认配置的 `store:false` 被拒；显式 compat + `cacheRetention:"none"` 后，`max_completion_tokens`、`include_usage`、`system`、顶层 `high` 均符合预期，得到 `toolUse`、两个工具、Unicode 思考，usage 为 input/output/total **8/891/899**（假 token）。`off→no_think` + legacy `max_tokens` 路径返回正文 `OK`。注入同一个 stop 截断用例，Pi 产生 **`stopReason=stop` 且保留 `weather {}`**；只观察流结果，未执行任何工具。直接以 Messages provider 请求仍为 404。已清理隔离依赖；这不是完整 Pi CLI 或用户配置的端到端测试。直接引入 guide 见 [固定版本 Pi AI README](https://raw.githubusercontent.com/earendil-works/pi/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/ai/README.md)。

**Anthropic / Pi Messages 适配**：单独实现 `POST /v1/messages`，不能把 Chat SSE 改 URL 即当原生兼容。第一版只开放已实现子集，并用 [官方流规范](https://docs.anthropic.com/en/docs/build-with-claude/streaming.md) 和 [Pi Messages 源码](https://github.com/earendil-works/pi/blob/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/ai/src/api/anthropic-messages.ts) 做合约测试：

1. 输入把顶层 `system`、内容块、`tools[].input_schema`、配对 `tool_use/tool_result`、`max_tokens` 和 `stop_sequences` 映射到规范化请求。拒绝无法保真排序的混合块、不支持的 tool choice、cache TTL、采样、文件类型；`temperature` 不能隐式从非零降到 0。需要隐藏/验证思考签名时初版只提供 no_think；不要伪造 `signature_delta`，不要把未签名 Hy4 思考塞入可回放的 Anthropic thinking block。
2. 输出 `message_start` → 每块 `content_block_start`/`delta`/`stop` → `message_delta` → `message_stop`；SSE `event:` 和 JSON `type` 一致。分别发 `text_delta` 和工具 `input_json_delta.partial_json`，索引是 **内容块** 序号；工具成功才产出 `tool_use`，输入对象及 ID 可回放。没有 `[DONE]`。失败用相应状态或命名 `error` event，断流不伪造 `message_stop`。
3. 明确区分 EOS→`end_turn`、长度→`max_tokens`、已校验工具→`tool_use`、真实用户 stop 命中→`stop_sequence` 并回填实际串。仅有 Chat `stop` 无法反推命中何种原因，须在内部携带判定。usage 用初始 input/cache 与累计 output；若输出缓存读的语义，`input_tokens = prompt_tokens - cache_read_input_tokens - cache_creation_input_tokens`，只报实际量，未实现的写缓存为零/缺省，不声称支持 Anthropic TTL。使用真实 Messages SDK/Pi provider 验证缺 `message_stop`、错误、截断与正常两轮，再开该协议。

### 1.4 Usage 与性能遥测

**已有**：`prompt_tokens=len(prompt)`、`completion_tokens` 是 API 计费式原始生成 ID 数（含 EOS、think/工具框架、命中 stop 所在 ID；同一块 stop 之后未交付的 ID 不计）、两者之和，以及 `prompt_tokens_details.cached_tokens`。**没有** HTTP TTFT / decode tok/s / DFly AL；不能从 SSE 帧数、正文 token 数或 `cached_tokens` 估计 AL。详见 `engine/server/service.py:120–154`。

| 拟统一指标 | 取样 / 口径 |
|---|---|
| `ttft_model_ms` / `ttft_visible_ms` | 单调时钟，从请求体读完（另记 admission / tokenize / cache / prefill）到首个已验证可生成 ID、首次非空正文写出，分别记录。另记 first reasoning/tool/text delta；只有思考或工具时正文 TTFT 为 null。代理缓冲和客户端 TTFT 独立从客户端发请求测，不拿角色帧和心跳充数。 |
| `decode_tok_s` | 与 `bench/decode.py:136–166` 对表：prefill argmax 不计入 decode；`ΣC×1e6/Σnative_decode_us`，纳入 draft、verify、回读/同步和 K1。HTTP 的 native wall 可能含 pipe ACK/背压，单独打点并另报交付速率；去掉 ACK 的值必须命名为计算口径，不能冒充同一个 wall 指标。另存首/尾时间、计数、模式、取消/截尾标记；无 decode 实测为 null。 |
| `dfly_al` / `verify_only_al` / `acceptance` | `Q=verify_width−1` 为送进 verify 的候选槽数（未提交的裁掉槽另记），`A` 为前缀匹配的 draft 数，`C=A+1` 为该轮输出进度（含 target 修正/bonus；本轮新入 KV 的 C 行是旧 anchor 和 A 个 draft，token 身份不同）；全轮 `ΣC/R`（含 K1），verify-only 仅 `Q>0`，acceptance 为 `ΣA/ΣQ`。不要按请求简单平均；无样本时为 null。记录 rejected / censored / V_exec。历史 L7 `64/39=1.641` 及条件 replay 不是 L10 实测，也不是可承诺的 AL。 |
| 对外承载 | 继续保持标准 usage；用受控的请求 ID、结构化指标/本地 sidecar 或明确协商的 Hy4 扩展对齐时间和 DFly 计数。当前文本流水线仅传 `begin/block/done`，应加版本化 native telemetry 通道或 out-of-band 记录，不能让额外 stdout 行破坏 pipe 协议，也不把指标伪装成额外 choice。指标不含提示词、工具参数、图片或明文 session key。 |

### 1.5 Image 输入：JSON content parts 不等于 HTTP multipart

- **已实现**：`codec.messages` 只接纯文本或 `{"type":"text","text":...}` parts；`image_url` 被字段白名单拒绝。`service.route` 只接 `application/json`（现有 body 上限 1 MiB）；`HyCodec.encode` 与 native worker 都拒绝 image pad 等特殊 token。`engine/server/codec.py:78–84,218–230`、`engine/server/service.py:12–14,180–189`、`engine/server/worker.hpp:21–28`。`engine/vision/__main__.py:16–53` 是读**本机 CLI**图像、输出特征 NPZ，不是 Web 路由。选择 Vision/上传不能仅由模型名判断。
- **拟路由**：一个 user 消息里的 ordered content parts（text + `{"type":"image_url","image_url":{"url":"data:image/png;base64,…","detail":"auto"}}`）→ 严格 Base64 和 MIME/实际格式核验 → 受限 `ImageBlob` → `preprocess`/`Tower.encode` → 模板中单个 SPAN → 扩槽、scatter、M-RoPE→ 语言 prefill。首版限单个静态 PNG/JPEG，只承诺 `detail:auto`；拒绝未实现的 detail/多图/远程 URL/工具结果图片，不能静默降成文本。
- **本地文件**：让 SDK/UI 在**客户端**读取经用户选择的文件，转 data URL；或由受控 `multipart/form-data` 上传端点接收字节，签发鉴权域内、限时、限大小的 opaque ID，再走同一 `ImageBlob` 路径。裸路径、`file://`、网络 URL 均拒绝，服务不解析用户给的 OS 路径、不外联、不跟随链接。用户选文件名只作显示，不是服务端文件地址。缺上传能力时明确报不支持。
- **配额和位置**：接收、解码、解压像素设独立配额；Base64 约膨胀 4/3，不能在保留 1 MiB 总 body 时声称允许 L11 的 16 MiB 原图。独立上传配额与内存 reservation 必须在分配前执行；按 `engine/vision/image.py:9–11,54–92,95–110` 核对 16 MiB/约 16.8M 解码像素、32 对齐和格点界限。64×96 的 plan 为 8 行（含每行 newline）；2048² 可产生 **4160 个 image rows**，不计任何文本/输出也超过 4096。按 **physical rows + output reserve** 审批；`(t,h,w)` 是位置向量，不是已用 KV 行数。缓存键纳入图片字节/规范化版本、plan、位置和模板；相同占位 ID 不能跨图片复用。
- **验收**：无效 data URL、MIME 不符、超大/动画、预留不足、文件 URL、取消和重复提交均不应越过内存/owner gate；用 64×96 对比 L0 IHC、三轴位置和首个语言 token，再走真实应用附件。没有经 `StateLease` 接到语言 target 之前，模型 catalog 的 input 仍为 text，禁止返回“看懂图像”的假成功。

## 2. L8/L9/L10/L11 交接：合并存在，状态 ABI 不存在

### 2.1 按 Git 对象区分实现、证据和缺口

| Lane / 固定对象 | 已实现或已留证 | 尚未交接 / 发布门槛 |
|---|---|---|
| **L8 `a110ad5`** | 单份 expert owner map、CPU `m=1..8` 精确 panel；L13 `2556519` 合入，target 可读 `HY4_EXPERT_MAP`，与 `HY4_RANKS` 互斥。`a110ad5:engine/kernels/moe_avx2.cpp:73–113`、`2556519:engine/target/main.cpp:298–321`。 | 61.09% 是 held-out 路由命中率，旧 hot-only pilot 用旧 padded CPU，不是新 panel 的联合性能。台账有重复不一致；联合 parity 仍未验。L13 prefill 仍按连续 ID 的 `n0/n1` 前缀分派、验证此前缀，不能把 `gpu_experts` 计数当 map；map 路径不提供这套前缀计数。应由两路径读取同一 `owner(layer,expert)`，保证 gate/up、down 和 scales 同 owner；没有复制一份权重来兼容旧调度。`a110ad5:control/ledger/L8-hotset-and-panel-gemm.json:10–24,56–77`、`1bf795c:engine/prefill/dispatch.cpp:92–110,196–201`、`1bf795c:engine/core/tier_loader.hpp:118–127`。 |
| **L9 `634370b` → L13 `1bf795c`** | 分块 prefill、SWA gather + tile staging、因果 IndexPool、VII staging；台账是 CPU 测试/编译 IR，实机 **0 次**。`1bf795c:engine/prefill/engine.cpp:27–62,188–225`、`634370b:engine/prefill/check.cpp:131–189`、`634370b:control/ledger/L9-fast-prefill-and-longctx.json:5–45`。 | `Engine::append` 只返回层间 `[k,4,3072]` iHC 或末层 logits；`out.bin→in.bin` 是层切片激活，不是 checkpoint。未导出 SWA ring、DSA latent/pooled keys/tail、Engram 历史、末行 post-norm/selection。32,768 是 L9 prefill 上限，不代表 L10 可 decode 32K。`1bf795c:engine/prefill/engine.hpp:5–17`、`1bf795c:engine/prefill/engine.cpp:87–106,263–328`、`1bf795c:engine/prefill/bench.py:138–162`。 |
| **L10 `ff0f339`，代码 `ab881f5`** | 已接 **target→DFly**：默认 post-`model.norm`，从 FP32 target KV 只提选中行转 BF16 scratch，无整份影子。测试跨 2048 accept/reject 的 synthetic backend；历史 L7 计数不是 L10 AL。`control/ledger/L10-dfly-al-audit-and-server.json:5–12,61–73`、`ff0f339:engine/target/test_decode.cpp:63–99`。 | `Target` 只有 `append/rewind/capture`，当前线性 KV 和 `drive` 还要求至少重放最后一个 prompt row，不能接 `P==prompt.size()` 的导入状态。`1bf795c:engine/target/target.hpp:28–42`、`engine/target/decode.hpp:85–119`、`engine/server/worker.hpp:29–47`。 |
| **L11 `632011f` / L14 `59ff2b5`** | L11 同机 64×96 CPU 对 L0 逐阶段 `max_abs=0`；跨机冻结 hash 首差 `vision_embed`，2048² 全 27 层超时；RED/BLUE 没有实际语言答案。L14 在该对象与 L11 共用 Vision，尚无 `vit_hip.*` 或 L14 ledger，≤350 MiB / <200 ms 是目标。`632011f:control/ledger/L11-vit-and-bench-suite.json:25–63,125–148`、`59ff2b5:control/briefs/L14-hip-vit-sub200ms.md:6–17`。 | `Slots.scatter` 只演示 embedding 替换；语言 target 禁 PAD 特殊 ID，现有 HIP embedding 单纯查词表再复制 4 路 iHC。视觉接入口必须是**词表 embedding 之后、四路 iHC 展开之前**，保留 START/END，按 Plan 传 T/H/W，视觉 pad 不注入 Engram。`engine/vision/image.py:54–92`、`engine/target/ops.hip:7–12`、`engine/target/target.cpp:282–287,321–329`、`docs/model_spec.md:119–122,178–184,233–237`。 |
| **L13 `2556519→1bf795c`** | 先合 L8，再合 L9；二者不在本轮 `main@28bc6fe`。target/prefill 仍是 FP32 KV；不能把 brief 的 Q8_0 KV 或联合吞吐写成成果。`1bf795c:engine/target/target.cpp:24–32`、`1bf795c:engine/prefill/engine.cpp:27–33`、`control/briefs/L13-grand-unification-v1.md:10–17`。 | 无状态导出/导入、双向 owner layout 打通或该 SHA 的联合台账。先修下列 loader 回归，再做可重放的 FP32 状态对拍，Q8 ABI/精度另立 gate。 |

**新增 P0：L13 分层 loader 计量失配。** `1bf795c:engine/core/tier_loader.cpp:34–40,72–112,303–333` 先筛选层区间，再用固定 `41×512` 推算统一 expert-slot 字节，最终要求计划 payload 等于筛选后实际 bytes。按 `1bf795c:engine/kernels/moe.hpp:12–19` 的 packed + scales，每层每专家是 **3,649,536 B**。默认 needle 第一段 `[0,4)` 有三层 MoE，实际 `3×512×3,649,536=5,605,687,296 B`；计划 `floor(5,605,687,296/(41×512))×41×512=5,605,682,688 B`，少 **4,608 B**，成功经过前置资源检查后会在分配前报 `resident slices do not match the planned payload`。只有 dense layer 0 的切片产生 `slot=0`，两种布局共有的 GPU 容量计算在前置检查通过后会除以零。全 `[0,42)` 恰好凑满 41 层，不会区分该缺陷。修法：按**实际切片层、逐层专家和 owner** 计量，单列 slot 字节不从全模型总数倒推，零 expert 层显式走非 MoE；以 L9 原核算 `634370b:engine/core/tier_loader.cpp:51–76` 为对照。先验 `[0,1)`、`[0,4)`、非零起点、全模型、非连续 map/ranked/worker 各方式，检查分配前计划与实际字节全等。这里是源码路径和 CPU 字节复算，不是现场崩溃记录。

### 2.2 建议 ABI：同一 native owner 的独占 `StateLease v1`

`P` 为独占的下一个**未计算物理行**；`[0,P)` 已提交。token ID、物理行和 RoPE 坐标各自有意义，不能用最后一个输出 ID 数推得 `P`。先将 L9/L10 作为同一 native worker 的两阶段；移交句柄、布局和 fence，**不**通过 Python pipe/NPZ 复制整份 KV，也不从 logits 猜状态。

| 字段 | 生产/消费不变量 |
|---|---|
| `identity, epoch, owners` | 模型/权重、tokenizer、模板、KV/indexer 版本、dtype、strides、layer/BDF、expert owner map、会话/请求 generation 一致。Prefill 等所有 GPU stream / VII staged transfer / CPU 作业完成并成功校验后才发布 sealed 租约；decode 对租约独占认领，任何错误都不留下半导入状态。重启后 epoch 失效，不从旧文件恢复可变 KV。 |
| `P, token_ids, position_map, rope_next, reserve` | 保留已提交 ID 轨迹或由同 owner 指向的只读视图；明确各行绝对序号、环索引与 text/Vision 的位置映射。检查 `P+最大输出预算`、绝对可用行、arena 容量和 RAM/VRAM reservation。只有文本时 RoPE 与物理行一致；视觉不能传一个 `pos=P` 假冒三轴坐标。 |
| `SWA[layer]` | 每层归一化 MLA latent 和旋转共享 key，最近 `min(P,512)` 行及其**绝对 row tags**、base/head、容量、所处设备、生命周期。chunk 内按 p 查所需窗；不能复用旧 epoch 的同模 slot。L9 bulk（可能远大于 8）仍走旧窗 gather+当前块 staging、完成后 commit suffix；`520` 只用于有上界的 K≤8 verify。 |
| `DSA[layer]/IndexPool` | 全历史 latent/rot key 由绝对物理行索引；保留 `floor(P/4)` sealed pooled keys、必要的 raw per-token key tail `P%4`，按组第一行的 RoPE。verify 的拟写组/尾 key 事务化，不能让淘汰行的 pooled key 可见。每次提交后以 `floor((P+C)/4)` 和 `(P+C)%4` 裁剪，过期 stats/selection 不继承。 |
| `Engram` | `last2_raw_ids` 是按提交物理序列排列的最后两枚**原始输入** ID，短前缀缺位用 checkpoint 的 pad 规则。下一行从这两个 ID 和当前 ID 重新算 lookup；拒绝的 ID 不参与，不能保存一次不可回退的哈希结果。L11 padding/边界与 Engram mask 遵循 `docs/model_spec.md:161–184`。 |
| `last_committed, taps, next_anchor` | `p=P-1` 的 post-`model.norm` hidden（不是 pre-norm），与同一行配对的 logits/argmax、五个 DFly taps `{25,29,33,37,41}` 每层有效 recall 与顺序；无 sparse selection 仅短前缀可用连续 `[0,P)`。提交 C 后选**最后接受的输入行**，而非 batch 最后一行或 newly emitted bonus。DFly 只将所需 FP32 行转 BF16 scratch。`engine/target/decode.hpp:39–50,130–134,156–176`、`engine/runtime/dfly.hip:314–325`。 |

**首轮入口二选一，不做隐式双算。** A（推荐）：导入 fully prefilled `P=prompt_rows`，以 `p=P−1` 的有效 logits 得到 pending anchor，新增 `drive_from_prefill`，绕过现有要求 uncached tail 的 `drive`。B（过渡）：生产端**停在** `P=prompt_rows−1`，交出该刻 state，L10 只补最后一行；不得把已满的 512 环仅减一个 length 当成有旧窗/选表的回退。两种都从同一个边界给出首 argmax 和 DFly 输入。每轮成功 `C=1+A`，KV 写入的是 **旧 pending anchor + A 个接受的 draft 输入**；本轮最后发出的 correction/bonus 是**下一枚 pending**，尚无 KV。当前 target 的 `length = prompt_rows + emitted_count − 1` 和 worker 的 tip 检查必须保持。取消要么按 `C=0` 回到完整旧状态（包括 last hidden/selection），要么像当前服务 `rewind(0)` 整体退休，不能继续用被污染的旧 tip。SSE 成功仍不早于 native 完成 fence；HTTP 完成失败不得把 native tip 发布给下一个请求。

### 2.3 K=8 / SWA-512 证明与 DSA 因果边界

1. `K≤8` 包含 anchor，verify 行 `p=P+j` 的有效窗是 `[max(0,p−511),p]`。取 `P=512,K=8`：先写裸 512 环会覆盖槽 0…7；首 query `p=512` 需要 `1…512`，丢旧行 **1…7**。只收 anchor 后下一窗仍缺被覆盖的旧行；全 abort 需恢复旧 `0…511`，共缺 **8** 行。即使最终 C=8，早期 logits 已错。**当前 target 是线性 KV，不在此路径触发该覆盖；这不是已上线的环损坏。**
2. 同时保护旧 `[max(0,P−512),P)` 和拟写 `[P,P+K)`，连续 union 长度 ≤520；对容量 `≥520` 取模注入，或把 K 写入独立 staging，用 row tag/视图读取，按 `P+C` 原子提交后才淘汰旧行。`519` 能保首 query 所需的 511 旧行和 ≥1 commit 的该集合，却不保 C=0 的完整旧状态。禁止直接接裸环。L6 `runtime::Cache` 的 `SWA+8` 是可参考**另一套缓存**，并非已走 L9→target。`1bf795c:engine/runtime/cache.cpp:10–12,118–164`、`1bf795c:engine/target/target.cpp:174–216,315–323`。
3. DSA 每 query 只允许 rank **`g<floor(p/4)`**，不是 batch end 的 complete pool 数。`p+1≤2048` 时走 dense；越过边界为 511 个早期完整组选行（×4）+ 本组开始到 p，余位 `-1`。`p=2047…2052` 的有效行数 **2048,2045,2046,2047,2048,2045**；例如 P=512 时第 127 组已封但 p=511 看不到它，p=512 才可见。`P=2050,K=8,C=1` 后第 512 组的第 4 项必须用替换 token 的 row 2051 重封，不能把拒绝尾的 pooled key 传给 p=2052。`P=2047,K=8,C=1` 的 accepted tip 仍 dense，不能偷用后续 sparse selection。`1bf795c:engine/kernels/indexer.hip:136–158,216–243`、`1bf795c:engine/target/target.cpp:146–170,199–216,315–354`。
4. 最小验收：serial K1 vs L9 chunk→L10 K1→K8，逐行比较 SWA 绝对 ID、DSA 索引集合/顺序、latent、尾 key、Engram 请求 ID、post-norm hidden、排序 Top-5 和 greedy ID。覆盖每个 C=0..K、0/1/2 尾 ID、`P=511/512/513/519/520/2047/2048/2050`、长 chunk 跨环、拒绝后重封、取消/异常的租约失效。再做双卡 owner 路由同一性和 Vision 槽拼接；先测同精度，Q8、强度较大的多模态、长窗口召回各自单列。不能只比最后 token，也不能把 synthetic/index fixture 当真权重 parity。

**本轮 CPU 对照结果**：独立的行号/组边界夹具 1,012 个 `(P,K,C)` 组合通过；裸环负例重现首 query 缺 7、abort 缺 8；核对真实 `Plan.expand` 的 64×96 八行、RoPE delta=-4，以及 2048² 在 4096 槽失败。另复算 L13 分层字节数与组 512 拒绝后重封。没有运行真实权重的 L13 prefill→decode、C++/HIP 重建、Vision Tower 或量测 TTFT/AL。

## 3. oak-ubuntu：自启和自动恢复是 supervisor 合约，不是 smoke 改名

**交付前主线增量（`6ddbd1c`）**：`009ac82` 合入 L12 `fe5546c`；随后新增 L15 brief。对 Git 树比较确认 `engine/server/`、`engine/target/`、`engine/runtime/`、`engine/vision/` 与 `bench/` 无文件改动，L13 仍是 `1bf795c`，故 wire 和缺失 handoff 的结论不变。**修正 Wave 9 旧结论：最新 main 的 target 新构建会继承 loader 默认 57 GiB 上限**。`Budget` 默认 `host_ceiling` 且 preflight `min(host_limit,host_ceiling)`；包括 loader arena、padding、页表、staging、线程栈、队列与 reserve，并从 `MemAvailable`、可见祖先 `memory.max/current` 取约束。再镜读 target：先构建 `Model`，再构建 `Target` 和 `DFly`，调用点未填 `extra_host_bytes`；因此 **已有限 loader，不等于已覆盖 HTTP+KV+DFly+Vision 的服务全树，也不等于 Linux 现场限制已生效**。证据：`6ddbd1c:engine/core/tier_loader.hpp:103–123`、`6ddbd1c:engine/core/tier_loader.cpp:42–75,199–218,623–647`、`engine/target/main.cpp:290–321`、`engine/target/Makefile:20–24,38–40`。

L12 还有 `HY4_SAFE_CORES`、SMT/L3 校验/绑核读取和 loader worker affinity、以及可在 OpenMP 前 exec 的 CPU launcher；target 的现有 `LoadAffinity.restore()` 仍会恢复入口 mask，不能令外层 mask 放开。接入 supervisor 时先核机型拓扑，用受限 cgroup 与实际 TID 验证，不用「loader 执行过 pin」替代。L12 ledger 的 mock DMA/预算/CPU 对照通过，但未实测 oak 上真权重装载、显存回收或生产常驻；L15 brief 也不是恢复脚本已实现。证据：`6ddbd1c:engine/core/cpu_affinity.launch.cc:9–18`、`6ddbd1c:engine/core/cpu_affinity.hpp:77–119,123–150`、`6ddbd1c:engine/core/tier_loader.cpp:658–673`、`engine/target/main.cpp:291–316`、`6ddbd1c:control/ledger/L12-cold-mixedbit-and-10core-avx2.json:18–30`、`6ddbd1c:control/briefs/L15-lc-beam-and-audit-fixes.md:11–15`。

### 3.1 受控上线顺序

1. **现场只读取证先行**（本轮未执行）：确认 `oak-ubuntu` 的硬件/设备路径、发行版/systemd/cgroup、boot ID、日志与 model/release 挂载，不沿用 `oak-direct` 的 `/mnt/z/...` 和别名假设。先检查 `journalctl --list-boots`、`journalctl -k -b -1` 以及当前 boot 的 RAS。对旧 MCE 保存 CPU/APIC、Bank、STATUS、IPID、ADDR/SYND、时间和拓扑；上一 boot 缺日志不能判无错。`docs/research/R1-wave9-code-audit.md:59–108`。
2. **发布不可变工件**：目标机预置 CPU ABI、HIP/ROCm ABI、Python 环境、权重与模板清单和已核对的板卡 BDF；启动只验证/运行，**不** build、git pull、下载或用 `run.sh serve`。现包装器会 `make`、固定 12 OMP 线程、使用共享锁包 `timeout 30s`（`engine/target/run.sh:6–20,30–78`）。锁要复用经现场核对的**同协议/同 inode** owner 机制，在 warmup、两卡、所有设备资源及 worker 排空期间持有，禁止再套同一把锁或引入竞争的第二锁。当前 `/health/live` 仅 HTTP 存活；`/health/ready` 不是 watchdog 探针。
3. **开机流程**：专用非 root UID、局部读权限和正确 DRM/KFD 设备权限；管理员确认 linger（开机运行 user manager，退出登录后仍常驻），为该用户启用 unit。检查模型挂载、共享锁路径和遥测已就绪；user manager 不靠系统级 `After=network-online.target` 推断挂载/守卫 ready。按 `BOOT_GUARD→LOCK→LOAD→WARMUP→READY_IDLE`，ready 前不接单；较重 warmup 由实际测量设限，不能混用 30 秒 smoke。启动发现锁已占用或有效 CPU 集合触及隔离核，绝不加载第二份模型或退为全核。
4. **恢复顺序**：普通进程故障/pipe timeout 重启整个 unit，重新取锁、过 guard、冷启动，不热接旧 KV。硬件/关键遥测不可信走持久锁存和人工解锁。维护 benchmark 先 drain 并停服务，确认 worker、显存与锁均已释放再交给其他 lane。现场守卫、版本和权限不达标保持 disabled，而不是降低限制自动开跑。

### 3.2 拟交付的 user unit

以下是**待实现** `hy4-supervisor` 的 unit 合约；仓库没有该可执行文件，不可直接复制启用。安装路径为现场约定示例，实际 `AllowedCPUs/MemoryHigh/MemoryMax` 由验证后的 drop-in 写入，缺它们 supervisor 必须拒绝启用。时间参数为 commissioning 起点，不是 oak-ubuntu 实测 SLA。

```ini
[Unit]
Description=Hy4 single-owner guarded inference
StartLimitIntervalSec=1h
StartLimitBurst=3

[Service]
Type=notify
NotifyAccess=main
WorkingDirectory=%h/.local/opt/hy4/current
ExecStart=%h/.local/opt/hy4/current/bin/hy4-supervisor --config %h/.config/hy4/server.toml
StateDirectory=hy4-server
StateDirectoryMode=0700
RuntimeDirectory=hy4-server
RuntimeDirectoryMode=0700
UMask=0077
LimitCORE=0
TimeoutStartSec=6min
TimeoutStopSec=45s
WatchdogSec=60s
Restart=on-failure
RestartSec=20s
RestartPreventExitStatus=77 78
KillMode=mixed
MemoryAccounting=yes
MemorySwapMax=0
OOMPolicy=kill

[Install]
WantedBy=default.target
```

- **状态与 notify**：`READY=1` 只由 PID 主进程在确认锁、有效限制、双卡/主机样本、模型握手+capacity+预热及 loopback 探测后发；裸脚本打印 ready 不算。不要让锁 wrapper 成为一个无法代表 worker 状态的 PID，也不要将 `NOTIFY_SOCKET`/watchdog 环境透传子进程。启动失败须有明确状态和退出码。`KillMode=mixed` 允许主进程先处理 SIGTERM、停止新单、排空和等待 worker；超时由管理器清理整个 cgroup，锁在子进程确实结束前不能提前交接。不可中断 GPU/内核任务不是“杀了 PID 就恢复”；检测不干净须封锁启动并上报。
- **进度看门狗**：读有效 `WATCHDOG_USEC`，同一主事件循环按不大于其一半的间隔检查，**只有健康才**发 `WATCHDOG=1`。idle 查事件循环调度、worker 存活/心跳、守卫新鲜度，不要求 token 增长；busy 分阶段观察 native `begin/block/done` 或新增的真实 tile/核进度、ACK/backpressure、取消确认。设置有界阶段和总 deadline，经实测校准；若合法长 prefill 超过旧 pipe 的 30 s 默认读超时，需要可验证中间进度及新的绝对 deadline，不无限延长。现有 `120 s` 握手 / `30 s` 单读 / `5 s` pipe ACK / `3 s` 出网 drain 只是当前实现。`engine/server/backend.py:19–50,58–110`、`engine/server/service.py:74–102,171–179`。进展停止、守卫过期、worker 死亡→停止接单并退出或让 watchdog 失败；不能用独立线程无条件喂狗。区分「活着」「健康且模型已加载」「已有一单所以不接第二单」三个信号。
- **重启与硬件锁存**：普通异常主进程非零退出（如 `70`）按 unit 重启；`77` 用于硬件锁存，`78` 用于配置/守卫不可就绪，均不自动重启。60 分钟最多 3 次启动用于限制抖动，不是跨重启的封锁。重要硬件故障先关 admission，尽快持久原子登记（包含证据、boot ID、BDF、release、阈值和受影响 CPU），再受限排空/退出。用管理员管理的持久 latch（如 `/var/lib/hy4-guard/`）及只读的新鲜样本接口；用户服务不能自行清 latch。I/O 失败或无法确认 latch 时默认不加载。`reset-failed`、重登、reboot 均不能取代取证和人工批准。

### 3.3 资源和硬件 guard

| 守卫 | 启动闸与运行行为 |
|---|---|
| **RAM：57 GiB 上限不是可独占预算** | 当前 main 保持 L12 的 57 GiB loader cap，把运行时尚未计入的空间显式填入 `extra_host_bytes` 并对**整个服务树**上限计量。独立的 L9/L13 固定对象不能借用 main 的默认上限；合并时同时保留 L12 的 cap 与 L13 的正确切片/owner 计算。令 `H ≤ min(57×2^30, MemTotal−host_reserve, effective_ancestor_budget)`；现场用真实权重和工作负载标定 host reserve/高水位，必须 `MemoryHigh < MemoryMax=H`，`MemorySwapMax=0`。在 H 内预留并核算 model host tier、预取/页缓存、锁页/DMA staging、两条 KV 路和临时 tile/DFly/图片，不准双份状态超峰。监控 `memory.current/peak/events`、`MemAvailable`、回收/PSI；持续 high/低可用→先拒绝新请求、降额或排空；OOM 只允许有界冷重启，重复触发视为预算错误。`MemoryHigh` 是节流而非硬限；`MemoryMax` / OOM 只是末道，不负责 VRAM。分别验证两张卡的 reserved/used/free 及对 staging 的余量。 |
| **CPU：全树 cpuset** | 先核在线 CPU、SMT siblings、L3/APIC 映射并批准 mask。历史 10 物理核路径的逻辑 mask `0-8,10,12-20,22`，9 核路径 `0-8,12-20`，历史疑点 `{9,11,21,23}` 或隔离其所在更大组；**不是现场开机默认值**。把前端、native worker、OpenMP、预取/loader 线程全部置于有效 cpuset，`OMP_NUM_THREADS/PLACES/PROC_BIND` 仅用于分工，不能承担隔离。核对 cgroup v2 祖先和 `cpuset/memory` controller、`EffectiveCPUs`、`cpuset.cpus.effective`、所有 TID 的 `Cpus_allowed_list`；配置字符串不是生效证明。无有效委派，须管理员预建并验证受限 slice 或改用受管 system unit，不降级裸 `taskset`。 |
| **双 GPU 热与占用** | 通过稳定 PCI BDF 绑定 9070 XT / VII 的 hwmon，核对标签/单位（毫摄氏度）、输入与告警，分别验证卡支持的 edge/junction/hotspot/显存温度通道，不能假定 `cardN/hwmonN/tempN` 顺序。阈值分卡分通道，取驱动 `crit/emergency` 与已批准板卡策略更保守的一方，另设软阈和滞回。初始可按 1 s 采样、5 s 新鲜度、降至恢复阈后连续 60 s 才接单来调试；**不编造实际 °C 上限**。软越限先关新单并降负载/排空；硬越限、critical/emergency alarm 或必要通道消失立即停接、受限停机并锁存或置为未知。runtime suspended 或无数字并不是低温；锁内校验新样本后才启动，不把本服务自己的忙占用算作外部抢锁。独立观察器应能发现主进程挂死，且不能被 supervisor 刷新假样本。 |
| **MCE / EDAC / RAS** | 只接受带 boot ID、单调时间、计数基线/增量和可信来源的新鲜样本；持久保存前次 boot 当前 boot 的关键事件，不能对不同 boot 的绝对计数盲差分。新 UE、未解释 MCE、内核硬件故障、重复相关 CE 触发锁存；单个 CE 记录并按站点批准的分量/时间阈值观察，阈值未批准不能默认正常。日志不可读、计数重置/不支持、没有持久旧 boot、传感器 mapping 未验证均为「未知」，不能当作零故障；若硬件无 EDAC 可用，需要独立可审计的 MCA/RAS 证据和显式批准的降级策略。用户服务不提升成 root；协调管理员提供最小只读观察接口或独立 guard。 |

**现场验收指令（仅规范，不在本轮运行）。**

```sh
# 现场管理员/服务用户分别读取；日志受权限保护，不外传裸事件。
systemd --version
loginctl show-user hy4 -p Linger -p State
findmnt -T /sys/fs/cgroup -n -o TARGET,FSTYPE
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE,CACHE
journalctl --list-boots
journalctl -k -b -1 --no-pager
journalctl -k -b 0 --no-pager

# unit 已由现场批准启动后，核验实际控制面，不只看 unit 文本。
systemctl --user show hy4-server.service \
  -p MainPID -p ControlGroup -p ActiveState -p SubState \
  -p EffectiveCPUs -p MemoryHigh -p MemoryMax -p MemorySwapMax -p NRestarts
journalctl --user -u hy4-server.service -b --no-pager
```

结合 `ControlGroup` 检查该节点与祖先的 `cgroup.controllers/subtree_control`、`memory.current/high/max/swap.max/events`、`cpuset.cpus.effective` 和所有线程；空值、超集或黑名单命中都拒绝验收。启用前，用目标发行版的 `systemd-analyze --user verify` 检查 unit 和安装后的 drop-in，再对已通过 gate 的服务由管理员一次性 `loginctl enable-linger hy4`，由服务用户 `systemctl --user daemon-reload` / `systemctl --user enable --now hy4-server.service`。这些会改变运行现场，须在批准窗口执行；本报告未运行、未安装。

| 故障注入（优先 CPU double / 遥测合成输入） | 必须观察到 |
|---|---|
| 开机未登录 / 登出、模型挂载缺失、竞争锁、有黑名单 CPU | 健康配置在无登录时 ready；条件缺失不加载、不占第二份 VRAM、不靠修改掩码兜底。确认 supervisor、worker 和所有子进程都在同 unit/cgroup。 |
| 正常 busy、长合法 prefill、慢客户端、断开、worker crash/hang | busy 不重启；合法工作呈现可验证进度；慢客户端断开可取消或退休；死 worker 整树收敛重新取锁、无 stale KV，最多按配置有界重试。 |
| MemAvailable 低 / cgroup high / OOM、遥测 stale、热越限、合成 MCE/UE | 负载被拒绝或有界排空；不制造真实过热或 MCE，仅注入样本/小限额 CPU fixture；硬件 latch 横跨测试重启仍阻止 `READY=1`。保存日志并由人工确认拓扑、内存、温度和 RAS 恢复才解锁，失败则保持 stopped。 |
| 授权的真实长跑 | 冷启、前缀命中/失效、温升和 RAM 高水位稳定，故障后冷恢复；记录两卡传感器、MCE/EDAC delta、进程树和峰值；按已批准窗口做复机演练再签 24/7。缺任一现场证据的结论是 **BLOCKED**，不是“应该会恢复”。 |

## 下一棒：三条发布门槛

1. **L10/L11 API**：修流式工具终态与 post-header 错误，定住两档请求和真实 usage/telemetry；用 curl、SDK、Pi 复现正反例后才做 mcode UI 接通。Messages/Vision 仅在各自适配与端到端 gate 后宣告支持。
2. **L13 集成**：修分层 slot 计数 + L8 owner 消费，再落 `StateLease`；先通过 512/520、2048 与 rollback 对拍，再办真实权重、双卡、长 prefill 和 Vision iHC。Q8 与 DFly AL 是单独可测的变更，不能拿旧 pilot 替换。
3. **现场值守**：单独实现并审查 supervisor 和管理员守卫；核实 `oak-ubuntu` 版本、linger、控制器、有效 CPU、57 GiB 内峰值与两卡/RAS 新鲜样本。完成有界 restart 和 latch 恢复演练后再 enable。

## Sources

- MiniMax Code：<https://code.minimax.cn/docs/code/account/byok-agent-setup.md>、<https://code.minimax.cn/docs/code/account/byok>。
- OpenAI Python SDK 3.76.1：[release](https://github.com/openai/openai-python/releases/tag/v3.76.1)、[固定 tag SSE decoder](https://raw.githubusercontent.com/openai/openai-python/v3.76.1/src/openai/_streaming.py)、[chunk schema](https://raw.githubusercontent.com/openai/openai-python/v3.76.1/src/openai/types/chat/chat_completion_chunk.py)、[stream_options](https://raw.githubusercontent.com/openai/openai-python/v3.76.1/src/openai/types/chat/chat_completion_stream_options_param.py)、[create 参数](https://raw.githubusercontent.com/openai/openai-python/v3.76.1/src/openai/types/chat/completion_create_params.py)、[image part](https://raw.githubusercontent.com/openai/openai-python/v3.76.1/src/openai/types/chat/chat_completion_content_part_image_param.py)。
- Anthropic：[Streaming Messages](https://docs.anthropic.com/en/docs/build-with-claude/streaming.md)、[SDK 2.25.0 release](https://github.com/anthropics/anthropic-sdk-python/releases/tag/v2.25.0)、[usage 类型](https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/v2.25.0/src/anthropic/types/usage.py)。
- Pi：[固定源码与配置](https://github.com/earendil-works/pi/commit/fe821ad34800a8afb3def76b385be0cb31abd4b7)、[provider retry](https://github.com/earendil-works/pi/blob/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/ai/src/utils/provider-retry.ts#L32-L76)、[agent loop](https://raw.githubusercontent.com/earendil-works/pi/fe821ad34800a8afb3def76b385be0cb31abd4b7/packages/agent/src/agent-loop.ts)。
- systemd：[loginctl](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html)、[service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html)、[sd_notify](https://www.freedesktop.org/software/systemd/man/latest/sd_notify.html)、[unit 252](https://www.freedesktop.org/software/systemd/man/252/systemd.unit.html)、[resource-control 252](https://www.freedesktop.org/software/systemd/man/252/systemd.resource-control.html)。这些手册版本不是目标机的实测版本。
- Linux：[cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)、[amdgpu thermal](https://docs.kernel.org/6.5/gpu/amdgpu/thermal.html)、[hwmon](https://docs.kernel.org/hwmon/sysfs-interface.html)、[RAS](https://docs.kernel.org/6.14/admin-guide/RAS/main.html)。
