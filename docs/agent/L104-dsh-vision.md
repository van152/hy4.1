# L104：DSH 接入视觉 Hy4 与 2060 FP16 混合精度

2027-01-01。把 2060 视觉塔默认切到 FP16 混合精度，把带视觉的 Hy4 worker
起在主仓库并接入 DeepSeek Harness（DSH Desktop）的自定义 provider；同时移除
过期的千问 Token Plan 渠道。

## DSH 渠道（`~/.dsh/profiles/desktop/cordis.patch.yml`）

`llm-pi-ai.providers` 新增 `hy4-oak`，删除了 `qianwen-token-plan-personal`；
`~/.dsh/.credentials.yaml` 的 `refs` 删除 `QIANWEN_TOKEN_PLAN_PERSONAL_KEY`，
新增 `HY4_OAK_KEY: local-only`（服务无鉴权，只为满足 pi-ai 的 key 检查）。
修改前备份为同目录 `*.bak-before-hy4-20270101-004437`。DSH 的 `dsh-hmr`
监听 `cordis.patch.yml`，写入后热重组，无需重启（若下拉列表未刷新，重启 DSH）。

```yaml
      hy4-oak:
        displayName: "Hy4.1 Flash (本地)"
        apiKeyEnv: HY4_OAK_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:18941/v1
        compat:
          thinkingFormat: openai
          supportsDeveloperRole: false
          supportsReasoningEffort: true
          supportsUsageInStreaming: true
          maxTokensField: max_tokens
        models:
          - id: hy4.1-flash-gsq-rco
            name: Hy4.1 Flash GSQ-RCO
            input: [ text, image ]
            contextWindow: 204800
            maxTokens: 8192
            reasoningEfforts:
              off: no_think
              high: high
```

- 协议：OpenAI Chat Completions；`reasoningEffort` 为 `off` 时发送
  `reasoning_effort: no_think`，为 `high` 时发送 `high`（服务端其余等级都归一到
  high）。`thinkingFormat` 用 `openai` 而不是 `deepseek`，因为服务端只读
  `reasoning_effort`，不识别 `thinking: {type: disabled}`。
- 图片：声明 `input: [text, image]`。服务端只接受**每个请求一张**内联
  PNG/JPEG（`data:` URL、`detail=auto`）；同一会话中出现第二张图或历史里保留
  旧图时，引擎会返回 400。DSH 默认的 `maxRequestImageBytes` 上限（每图约 1 MiB
  原始字节）落在服务端 4 MiB JSON 预算内。
- 凭据引用 `HY4_OAK_KEY` 写在 `.credentials.yaml` 的 `refs`，与其它本地渠道一致。

## 带视觉 Hy4 worker（主仓库）

`control/start_gguf_agent.ps1 -Vision` 或以 `bin/hy4-server` 直接启动：

```bash
cd /run/media/oak/10C65D94C65D7B44/hy4flashinfar
PYTHON="$PWD/.venv/bin/python" \
HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_BF16_PACK=0 HY4_RECLAIM=1 \
HY4_BASE_SLOTS=960,4300 HY4_CHUNK=1024 HY4_SERVER_STATS=1 HY4_TIMEOUT=0 \
bash bin/hy4-server --model var/Hy4.1-GSQ-RCO --vision \
  --vision-url http://192.168.137.1:8765 --max-ctx 204800 --profile code \
  --host 127.0.0.1 --port 18941
```

- 首次在 204800 / 32768 直接起视觉 worker 会在 READY 检查失败：
  `target runtime VRAM reserve exhausted on AMD Radeon RX 9070 XT: 684 MiB free`
  （要求 768 MiB）。原因是 `serve`（非 `serve-text`）不走长文本预算分支，
  GPU0 专家槽位自动填满，加载后只剩 ≤700 MiB。`HY4_RECLAIM=1`（嵌入表移主机）
  加 `HY4_BASE_SLOTS=960,4300` 后：READY 881 MiB / 4.34 GB，槽位
  `[960, 4300, 15732]`，host slack 9.22 GB。
- `HY4_CHUNK=1024` 把预填充从默认 128 行提到 1024 行，204800 容量可正常装载；
  `--vision` 默认 `auto` 探测 2060（本机实测连到 `192.168.137.1:8765`）。
- 必须用主仓库 `.venv/bin/python`（含 Pillow/NumPy/CPU torch/safetensors）；
  旧 L81 环境没有 Pillow，图片请求会报 `Vision dependencies unavailable`。
- 该 worker 属于 `serve` 路径：没有跨请求前缀复用，也没有 `serve-text` 的
  2048 行 turbo 预填充，长 prompt 每次都会完整重算，DSH 长会话的预填充会慢，
  这是后续迭代点。

## 2060 视觉塔：FP16 混合精度

`scripts/vision2060.bat` 默认 `--precision fp16`（登录任务 `Hy4Vision2060`
会自动拉起）。`GpuTower` 的 fp16 路径：

- FP16：全部 ViT/投影/卷积权重（含位置编码表）、GEMM/conv 运算数、注意力
  Q/K/V 与 SDPA 内核、GEMM 输出与 GELU 输出等只喂 GEMM 的中间激活。
- FP32：残差流、LayerNorm/RMSNorm、bias 与残差加法、GEMM 累加（张量核
  FP32 累加）。仅最终特征按原契约返回 CPU FP32。

实测（`scripts/check_gpu_vision.py --quick`，2060 6GB）：

| 项目 | 数值 |
|---|---:|
| 服务整卡占用（health `vram_used_gib`） | **2.04 GiB**（FP32 时为 3.11） |
| 进程 idle 分配 / reserved | 903 / 930 MiB |
| 2048² 峰值（分配 / reserved） | 1651 / 2128 MiB |
| 64×96 / 256×288 / 992×704 vs CPU relL2 | 1.27e-3 / 1.34e-2 / 1.8e-3 |
| 992×704 远程无缓存（热） | 0.44 s（缓存命中 7 ms） |
| 1024² / 2048² 远程首次 | 0.86 s / 7.7 s（本机 `GpuTower` 稳态 0.53 s / 5.70 s） |

精度与旧纯 FP16 路径同量级（略高，来自位置表 FP16 与 GELU 舍入），显存和
带宽访问明显下降；若需要 CPU 级数值，仍可显式 `--precision fp32`。

## 端到端验证

经本地 SSH 隧道 `127.0.0.1:18941`（`oak-direct`）对 DSH 同款请求验证：

- 流式 + `reasoning_effort=high` + `read` 工具：2.4 s 返回 117 字符思考、
  `finish_reason=tool_calls`、参数精确为 `{"path":"engine/server/parser.py"}`，
  usage `196/49/245`。
- 96×64 PNG 图片请求：2.6 s 返回“红色、蓝色。”，经 2060 FP16 远程塔编码。
- 文本 `no_think` 非流式：1.3 s 返回“2（在常规十进制算术下，1+1=2）。”。

## 已知边界

- 单个请求只支持一张图；多图或带历史图的会话会被引擎拒绝。
- 204800 是 worker 容量上限；带视觉 `serve` 路径未启用长文本前缀复用/分块加速，
  DSH 实际 30K+ prompt 的预填充延迟尚未验收，视为待优化项。
- DSH 渠道改动是用户级配置（`~/.dsh`），不属于仓库；本记录只固化参数与启动方式。
