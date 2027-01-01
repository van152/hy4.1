# hy4-infra

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://mitnc.fyi/zh/)

> **已归档（Archived · 2027-01-01）**：本项目已停止开发与维护。最终健康基线（L106，含全量质量债清偿、全套 CPU/GPU 回归测试通过及与 `llama.cpp` 对照复盘）已锁定在 `archive-2027-01-01` 标签。在 AMD RDNA4（如 RX 9070 XT）上部署 Hy4.1-flash 及大型 MoE 模型，建议直接使用支持 `expert_tiered` 动态热专家换入与 KV-loan 的 [Radiance Omni](https://github.com/rkcth/radiance-omni)。

面向**异构双 AMD 工作站**的 **Hy4.1-flash** 单序列推理引擎：RX 9070 XT（`gfx1201`）+ Radeon VII（`gfx906`），冷 MoE 专家驻留 CPU 内存，Engram 查表由 NVMe 支撑。对外提供 OpenAI Chat Completions 与 Anthropic Messages API，支持 SSE 流式、工具调用与内联图片。

> **原生 GGUF Agent（L82–L102，当前主线）。** 先读 [实验索引](docs/agent/README.md)、[模型准备](docs/agent/L82-native-gguf.md)、[DSH 环境](docs/agent/L83-agent.md) 与 [L102 验收记录](docs/agent/L102-agent-closeout.md)。原生路径直接读取原始 GGUF 专家块（Q2_K / Q3_K / IQ4_XS / Q4_K），不转成 W4。

> **历史基线：L80b。** `main` 是持续演进的研究代码，不是打包发布版。`SCOREBOARD.md`、`HANDOFF.md`、`docs/MORNING-QUICKSTART.md` 描述的是 L0–L28 阶段，属于历史资料，不代表当前运行时。

## 质量债清偿与采样复盘（2027-01-01，L105–L106）

- [L106 · 偿还 L82–L102 有损加速质量债与 llama.cpp 对照](docs/agent/L106-quality-rebalance.md)：对照 `llama.cpp` 排除了引擎权重/模板疑云，并系统清偿了五项有损加速债——`Q2_K` GPU 精度误差降 4×、默认主干由 `fp6` 改回原生 `FP8`、prefill 默认恢复全量 `DSA=2048`（8-query 分片保住 `pipe=1`，6.2K 仅 +83 ms）、解码恢复 100% 精确路由（DFly2.1 接受率从 37% 恢复至 ~78%，解码 24–33 tok/s，仍比 `llama.cpp` 快 5–10×）、对齐官方 `0.9/1.0/1.0` 采样并默认关闭强制合思考与 LoRA。
- [L105 · 为什么改了温度仍按贪心解码？](docs/agent/L105-sampling-postmortem.md) 记录了接口放宽后参数丢失的提交与无需 GPU 的复现方法。下方 L101 / L102 是旧激进路由（丢弃 ~63% 解码路由 + FP6 + DSA=512）的历史速度极限记录，不代表当前健康默认。

## 性能回放基线（2026-12-31，L101 / L102）

测试环境：`oak`，RX 9070 XT + Radeon VII，Ryzen 9 3900X 12 物理核；A0、code 热度表、容量 204800、Q8 KV、2048 行预填充分块、high 思考、DFly 图回放，Z0 关闭；模拟工具回传，不执行模型给出的命令；计时不含约 29 秒的首次模型装载、GUI 绘制与实际工具耗时。

**DSH Desktop 0.4.0-rc.2（pi-ai 1.11.0 适配器，Windows → SSH 回环）**

|配置|冷首 token 中位|Read 工具就绪中位|四轮总时中位|解码 tok/s（首 token 后）|端到端 tok/s|单次 ≥75|
|---|---:|---:|---:|---:|---:|---:|
|自动 1210 / 5458|6.684 s|7.320 s|14.326 s|98.39|42.55|24/24|
|限制 1162 / 5456|6.795 s|7.394 s|22.370 s|81.77|46.43|14/16|

40 条请求全部通过内容、工具参数与缓存核对；低驻留两次 Hello 为 74.62 / 74.67 tok/s。

**原生 worker 同工作量对照（L87 → L101，固定布局、610 输出、189 轮验证、逐轮输出摘要一致）**

|指标|L87 关闭副卡间隙优化|L101|
|---|---:|---:|
|每次验证循环平均提交|3.206 token|3.206 token|
|单次验证循环墙钟|44.07 ms|32.39 ms|
|其中验证|39.35 ms|28.17 ms|
|其中草稿|4.52 ms|4.02 ms|
|加权解码（高驻留）|72.75 tok/s|98.98 tok/s|
|四轮总时（高驻留）|20.802 s|14.171 s|

- 高驻留四轮节省的 6.63 秒里，首 token 等待减少 4.424 秒、解码减少 2.208 秒，约三分之二来自更早开始输出；低驻留（1039 输出、391 轮）解码 82.73 tok/s，四轮 22.053 s。
- 提升主要发生在验证阶段（每循环验证耗时降幅约为解码墙钟降幅的 96%），不是靠少想、放宽验收或猜得更准。
- **尚未达成**：未证明任意请求都能过 75、未稳定达到 100 tok/s、冷首 token 未低于 6 秒；低驻留仍有 2/16 未达线；并发和 94K 以上长上下文未验证。

详细数据与口径见 [L101](docs/agent/L101-agent-bridge.md)、[L102](docs/agent/L102-agent-closeout.md)、[跨轮复盘](docs/research/AGENT-BREAKTHROUGH-2026-12-31.md) 与 [逐请求计时](docs/research/agent-timing-L82-L101.csv)。

## 远程视觉塔（L103，可选）

图片编码（SigLIP2 27 层 ViT）可以外置到 1 GbE 直连的笔记本 RTX 2060：
2060 上用 `python -m engine.vision.remote_server --model Hy4.1-flash-vit-BF16.safetensors --host 0.0.0.0 --port 8765` 起服务（`scripts/vision2060.bat` 默认 `--precision fp16` 混合精度：权重/GEMM/注意力 FP16，残差/归一化/累加 FP32，整卡约 2.04 GiB）。oak 上 `--vision` worker 默认 `auto` 探测笔记本（有线 `192.168.137.1:8765`、Wi-Fi `192.168.1.8:8765`），探测不到时回退本地 CPU ViT；`--vision-url off` 强制本地，或显式给 URL。文本与 token 路径零改动。FP32 模式与 CPU 特征 relL2≈4e-6–1.2e-5，992×704 图 0.91 s；FP16 混合精度 relL2≈1.3e-3–1.8e-3，992×704 约 0.44 s、2048² 本机稳态约 5.7 s（CPU 记录 >900 s）；客户端特征缓存命中约 7 ms。笔记本登录自启可用 `scripts/install_vision2060_task.ps1 register` 注册。DSH 接入、视觉 worker 200K 启动参数（`control/start_gguf_agent.ps1 -Vision`）与完整实测见 [L104](docs/agent/L104-dsh-vision.md)，权重转换、协议与早期实测见 [L103](docs/agent/L103-vision-rtx2060.md)。

## 运行时概览

- **模型：** 220B 总参 / 约 12B 激活；42 层（10 层稀疏注意力、32 层滑动窗口）、四路 iHC、门控 MLA、1 个稠密层 + 41 个 MoE 层（512 专家、top-16 路由）、内置 DFly2.1 草稿模型与 ViT；另有 4 层约 63.5B 的 Engram 哈希查表。原生 GGUF 路径直接使用原始量化专家字节；旧 INT4 检查点约 200.6 GiB、132 个 safetensors。
- **放置：** A0 与 B25 拓扑；旧路径默认无损 W4 冷专家，可选混合位 HYCB 缓存用于 CPU 冷执行；原生路径按实际字节变长放置，Engram 表留在 NVMe。
- **长上下文：** 文本 worker 支持最高 **204,800 token**（`Q8_0` KV、自动前缀复用、分块/加速预填充、SWA 图捕获）。
- **Agent 路径：** `HY4_AGENT=1` 为长思考回合启用矩阵注意力与路由专家快速路径；`HY4_DRAFT=auto|always|off|check` 选择草稿绕过、强制起草、串行执行或 K1 验证。
- **热度表：** `global`、`code`、`math`、`zh`、`en`、`chat`、`code_zh` 选择专家驻留；空闲原地换档为可选功能且要求 W4。

## 构建

依赖：Linux、同时支持 `gfx1201` 与 `gfx906` 的 ROCm/HIP、C++17/OpenMP、`libjansson.so.4`，以及满足 [engine/server/requirements.txt](engine/server/requirements.txt) 的 Python 3。图片请求另需 NumPy、Pillow、CPU 版 PyTorch 和 safetensors。

```bash
make -C engine/target ROCM=/path/to/rocm -j4
python3 -m pip install -r engine/server/requirements.txt
export MODEL=/path/to/Hy4.1-flash-INT4
```

Makefile 与启动脚本仍包含本机的 ROCm、GPU 锁与 CPU 亲和性默认值。换机器时请覆盖 `ROCM`，并调整 `control/launch.sh` 与 `engine/server/launch.sh`。包装脚本只调用预编译二进制，启动时不编译、不安装。

原生 GGUF Agent 的模型准备、槽位与启动方式见 [L82](docs/agent/L82-native-gguf.md) 与 [L83](docs/agent/L83-agent.md)。

## 运行

```bash
# 12 个 CPU 核心的文本 worker，等待输出 "hy_v4 ready:"
HY4_SAFE_CORES=12 bin/hy4-server --model "$MODEL" --max-ctx 32768 --forever

# 支持图片的 worker（本地 CPU ViT；加 --vision-url URL 可改用远程 2060 视觉服务）
HY4_SAFE_CORES=12 bin/hy4-server --model "$MODEL" --vision --max-ctx 32768 --forever

curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-flash-INT4","messages":[{"role":"user","content":"你好"}],"reasoning_effort":"high","max_tokens":4096}'
```

服务默认只监听回环地址，单序列，**没有鉴权**——不要对公网暴露。支持的路由包括 `/v1/chat/completions`、`/v1/messages`、`/v1/models`、`/health/live`、`/health/ready`。包装脚本默认超时 120 秒；`--forever` 供人工值守的服务关闭超时。

**仅保留高思考模式。** Chat 省略 `reasoning_effort` 或指定 `high`，Messages 省略 `thinking`
或指定 `{"type":"enabled","budget_tokens":...}`（正整数且小于 `max_tokens`）。
明确关闭思考的请求返回 HTTP 400。DSH 的 Hy4 模型仅声明 `high: high`。
温度 0 只选择贪心解码，不跳过思考；输出预算包含思考，需要为正文留足空间。

**逐请求采样（Chat / Messages）。** `HY4_AGENT=1` 省略温度时默认对齐官方 `generation_config.json`：
`temperature=0.9, top_p=1.0, repetition_penalty=1.0`，各字段可单独覆盖。
显式给出温度时，其余默认值恢复为 `top_p=1, repetition_penalty=1, presence_penalty=0`；
因此只传 `temperature=0` 就能对照原始贪心路径。非 Agent 请求默认贪心。
`HY4_THINK_SAMPLING=0` 仅关闭隐式预设；`HY4_DRAFT=check` 不允许采样。
原生程序与 Python 服务需一起更新，旧 worker 不支持采样时会返回 400，不会静默忽略。

- 温度为 0 或 [1e-6, 2]，`top_p` 为 [1e-9, 1]。温度大于 0 时按调整后分数降序（同分取小 ID），
  截至累积概率首次达到 top_p 的 token，重新归一化后抽样。首 token 也采样。
- 最近 96 个**本次生成**的 token（不含提示词）中每个 ID 只处理一次：正分除以、
  非正分乘以 `repetition_penalty` [0.1, 2]，再减 `presence_penalty` [-2, 2]。
  两种惩罚均可与温度 0 组合。Messages 的惩罚与 `seed` 是本地扩展。
- `seed` 接受有符号或无符号 64 位整数。随机数按输出位置取用，拒绝的草稿不消耗后续随机数；
  不保证不同路由、浮点内核或前缀缓存下的 logits 一致。采样禁用近似接受和同义词救回，
  不改变路由策略，不伪造 EOS 或追加用户消息。诊断统计 `head_bytes` 仅计解码验证行。
- **回答预留默认关闭（`HY4_THINK_RESERVE=0`）。** 若显式设置 `HY4_THINK_RESERVE=1`，
  在自动预设的 Chat 且 N ≥ 512 时预留 `min(N//3, 2048)` token 并在预留区前强制插入
  `</think:opensource>`（注意强行截断思考可能将未完思维链泄入正文）。
  Messages 沿用客户端的 thinking budget，不套用预留。日志 `think_capped=1` 表示实际触发。

Windows 启动器 `control/start_gguf_agent.ps1` 默认使用仓库 `.venv/bin/python` 且**不加载 LoRA**（需加载时显式传 `-Lora`）；
在独立分支工作树测试时可配合 `-RemoteRoot <path>`。启动前请确认旧服务已退出、端口及锁空闲。

直接 CLI 冒烟（旧的 9–10 核受限启动器，30 秒上限含装载）：

```bash
bin/hy4-engine --profile code "$MODEL" check 12 802 8778 299 12749 341
bin/hy4-engine --help
```

## 常用开关

|开关|作用|
|---|---|
|`HY4_SAFE_CORES=12`|服务默认：CPU 0–11、文本快速路径。`9` 或 `10` 走旧的受限 CLI 启动器。|
|`--profile NAME`|专家驻留档位。`--allow-profile-morph` 启用免鉴权的空闲 `POST /v1/expert-profile`，仅限可信回环使用。|
|`HY4_AGENT=1`|为文本 worker 启用 Q8 长回合 Agent 策略。|
|`HY4_AGENT_DRAFT=graph\|lanes\|direct`|DFly 草稿输入布局；`graph` 为默认，`direct` 恢复原布局。|
|`HY4_AGENT_HC=0`|关闭 L101 的相邻 HC 衔接（只影响符合条件的长上下文 Agent 回合）。|
|`HY4_AGENT_VERIFY=0`|关闭验证阶段的小核融合/衔接计算，不关闭逐 token 目标验证。|
|`HY4_AGENT_VII_PACE=0`|关闭 Radeon VII 验证间隙的限时保活标记。|
|`HY4_AGENT_THP=1`|恢复主机模型区的大页提示（默认仅对目标映射使用基页以消除 KFD 队列驱逐）。|
|`HY4_DRAFT=auto\|always\|off\|check`|草稿接受/绕过策略；`check` 将输出 ID 与串行 K1 逐位核对。|
|`HY4_GRAPH=0`|关闭文本快速路径的 HIP 图捕获。|
|`HY4_TOPOLOGY=A0\|B25`|选择 GPU/CPU 专家放置；默认 A0。|
|`HY4_KV=q8_0\|bf16\|fp32`|KV 缓存格式；服务默认 `q8_0`。|
|`HY4_BACKBONE=off\|fp6`|L1–41 注意力主干权重格式；默认 `off`（原生 FP8），`fp6` 仅作显式 opt-in。|
|`HY4_PP_DSA=2048\|1024\|512`|预填充稀疏注意力键数；默认 `2048`（全量）。|
|`HY4_PP_COLD` / `HY4_PP_TAIL`|预填充专家尾剪枝上限；短提示/增量轮默认 `0/0`（精确），2K 批量块默认 `0.20/0.25`（`rare=0`）。|
|`HY4_BASE_SLOTS=1210,5458`|限定两卡专家槽位；仅用于受控对照，装载后请核对实际槽数与常驻字节。|
|`HY4_COLD_FORMAT=mixedbit`|可选的 CPU 冷缓存有损格式；还需 `HY4_COLD_CACHE` 指向已审计的 sidecar。|

各开关的完整含义、默认值和回退行为见 [docs/agent/](docs/agent/README.md) 各轮记录。

## 仓库地图

|路径|用途|
|---|---|
|`engine/server/`|Python HTTP 前端，OpenAI Chat Completions 与 Anthropic Messages。|
|`engine/target/`|C++/HIP 目标运行时、模型装载、解码与 CLI 入口。|
|`engine/kernels/`、`engine/runtime/`、`engine/prefill/`、`engine/core/`、`engine/vision/`|HIP/CPU 内核、模板、预填充路径、装载/分层代码与视觉。|
|`tracks/hotset/`|专家热度档位数据与工具。|
|`scripts/`|快速基准、Agent 基准与遥测上报。|
|`control/`、`deploy/`|GPU 守卫、启动/恢复辅助脚本，以及默认禁用的 systemd 模板。|
|`docs/`|[模型规格](docs/model_spec.md)与历史 [L28 运行手册](docs/MORNING-QUICKSTART.md)。|
|[docs/agent/](docs/agent/README.md)|原生 GGUF Agent 实验记录、环境、回放与质量重平衡（L82–L106）。|
|[docs/research/](docs/research/README.md)|审计、研究笔记、Agent 复盘与逐请求计时。|
|`SCOREBOARD.md`、`HANDOFF.md`、`GRAVEYARD.md`|历史成绩、交接说明与已知陷阱；请对照当前分支与硬件核实。|
|`Makefile`、`scripts/check_python.py`|离线仓库检查；`make check` 不需要 GPU 或模型。|

## 仓库检查

```bash
make check          # Python/shell 语法 + 采样单元测试，不需要 GPU/模型
make check-native   # 原生 Agent/路由/冷专家/压缩放置 CPU 检查（需要 Linux 工具链）
```

在 Windows/NTFS 检出上可执行位可能丢失；请用 `bash` 运行包装脚本，或执行 `chmod +x bin/hy4-engine bin/hy4-server scripts/*.sh`。如果 Git 只报告权限位变化，`git config core.filemode false` 适用于这类检出。

## 分支归档

不再活跃的实验分支会以 `archive/branches/<name>` 标签保留，仓库只保留 `main` 与当前活跃实验分支。清单见 [docs/research/BRANCH-ARCHIVE.md](docs/research/BRANCH-ARCHIVE.md)。

## 范围与局限

实际性能取决于具体机器、模型资产、内核构建、启动档位与上下文长度。离线检查与跨架构 IR 不能证明 ROCm 下的执行结果、吞吐或峰值内存。systemd 单元是默认禁用的模板，常驻服务需要单独的安全评审。现有成绩均为单机单序列、约 6.2K 输入、模拟工具回传下的自报数据；未做独立第三方复现，不构成对全精度模型质量或任意负载的保证。

## 许可

本项目采用 [MITNC-1.0（MIT + No Claude）](https://mitnc.fyi/zh/)：除 Anthropic, PBC 及其关联方、代理、爬虫、模型与产品外，其余使用者享有与 MIT 一致的宽松权利。许可全文见 [LICENSE](LICENSE)。
