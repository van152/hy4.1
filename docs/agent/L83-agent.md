# L83：原生 GSQ-RCO 的长上下文 Agent 路径

## Windows / DeepSeek Harness

从本地项目根目录用 PowerShell 7 运行（依赖已有 ssh 别名 oak-direct 和远端预编译工作树）：

~~~powershell
pwsh -NoProfile -File ./control/start_gguf_agent.ps1
~~~

等到 `hy_v4 ready` 再发请求。该窗口保持前台，Ctrl+C 停止。脚本不写 DSH 用户配置、不开机启动、不替换默认模型。端口冲突可加 `-Port 18942`，同时调整客户端地址。默认两端都只绑定回环地址；服务无认证、单序列，勿对公网开放。多个本地客户端也应串行使用。

DSH → 设置 → 模型 → 自定义模型 API：

- Provider ID：`hy4-oak`；协议：OpenAI Chat Completions（不是 Responses）。
- Base URL：`http://127.0.0.1:18941/v1`；本地免密，只声明 `high`。参见 [DSH 配置示例](L104-dsh-vision.md)，文本服务使用 `input: [text]`。
- 模型 ID：`hy4.1-flash-gsq-rco`；仅文本，含输出总窗口 204800，建议单次输出上限至少 4096，推理等级 high。工具定义使用 function + JSON Schema。
- 单独验证：`Invoke-RestMethod http://127.0.0.1:18941/v1/models`。可为不同调用方指定不同的 `X-Hy-Session`，缺省同属 default；前缀还需逐 ID 匹配，并且推理等级、端点、profile epoch 一致。不要将它当做多租户隔离或认证。

使用本机 DSH 随附的 pi-ai 1.11.0 流式适配器做过回环测试，不是替换当前 GUI 模型：独立会话的首轮缓存为 0，返回 read(src/settings.py)，模拟工具结果 WORKER_LIMIT = 37 后，第二轮命中 4140 个 token，最终答 37。没有执行模型生成的任何命令。该冷请求用 850 个输出 token 会在思考阶段被截断；放宽到 2048 后用 1558 个 token 完成。推理长度仍可能波动。

## 路径与开关

- 仅 A0、12 核、原生 GGUF、serve-text、Q8 KV、stack、code profile、容量 >131072、HY4_AGENT=1 且未另给 profile 文件时启用。所有请求均以思考开始；长 Agent 路径按完整提示长度（至少 2048 个 token）选择，不再检查末尾的模式标记。
- 稠密骨干默认 FP6，专家保持原 GGUF 字节流；Z0 关闭。自动配置 2048 行预填充，矩阵投影从 K=2 开始，减少 128 MiB 规划余量，保留每卡 768 MiB 的 READY 硬检查。已提交的思考结束标志才会触发更保守的输出路由；未接受的草稿不触发。没有放松投机验收条件。
- 只复用精确匹配的已确认 ID，按 4 行索引组回退，至少重算末行。小于等于 128 行的 Agent 末段由已有验证路径处理。设备端快照追踪最近一轮，主存另留一个 16.875 MiB 初始窗口，供长分支后回退，不保存全量 KV。取消请求回到 0。
- 这是吞吐优化路径，不保证与每轮重新预填充的结果逐 token 相同。FP6、专家筛选、分块和 KV 续接都会影响生成。加 `-Canonical`（HY4_AGENT_CONTINUE=0）恢复整块历史；加 `-Baseline`（HY4_AGENT_OPT=0）恢复旧原生 Agent 路径。HY4_BACKBONE=off 可单独关闭 FP6。

## 实测：同一台 oak，RX 9070 XT + Radeon VII，200K 容量

固定约 6200 token 的源码上下文，依次 Read → Bash → Python → Hello，保留思考、模拟工具回复。以下是单次完整回放，不含模型装载或外部工具运行时间。基线为 3c459b8 的同一原生模型。两版的输出长度不同：1336 → 1039 token；墙钟缩短不能直接当作同 token 数吞吐提升。

| 连续任务 | 首 token 秒：旧 → 新 | 解码 tok/s：旧 → 新 | 新命中 / 输入 | 总秒：旧 → 新 |
|---|---:|---:|---:|---:|
| Read | 16.076 → 12.336 | 42.28 → 76.26 | 0 / 6198 | 23.102 → 13.280 |
| Bash | 3.596 → 0.689 | 41.64 → 51.93 | 6220 / 6321 | 7.415 → 7.987 |
| Python | 5.353 → 1.511 | 48.91 → 61.10 | 6384 / 6746 | 16.332 → 7.829 |
| Hello | 5.541 → 1.655 | 38.71 → 46.70 | 6772 / 7146 | 14.299 → 5.896 |

四轮 61.148 → 34.992 秒（-42.8%），后三轮首 token 合计 14.490 → 3.855 秒。按 Σ(输出-1) / Σ解码秒 加权，43.56 → 55.05 tok/s（+26.4%），未达到全程 75 tok/s。Bash 多生成了 220 个 token，虽首 token 更快、解码速率更高，单轮总耗时仍略增。最终一次加载 28.86 秒。两次工具名和参数精确匹配，Python 仅做语法、函数签名/返回结构和人工检查，不执行生成代码。

分支测试：3288 token 输入推进至 5593 后再回退。没有额外主存快照时命中 0、用时 8017.67 ms；有快照时命中 3224、用时 447.63 ms。相同分叉在活跃环与快照恢复后预测的下一 token 一致，取消后再请求缓存为 0。这是单独构造的回退实验，不代表所有轮次。

独立请求（--fresh，模型保持装载，每轮命中均为 0）Read / Bash / Python / Hello 分别为 79.79 / 69.48 / 59.35 / 53.47 tok/s，加权 60.12 tok/s，首 token 12.21–12.80 秒；四项均通过。

## 校准和复现

8 条另选的中英文工具、解释和编码请求作为校准集（不含四个评测请求；共享类似源码上下文）。对每个验证步骤确定提交的首行，在驻留偏置和裁剪前计入 top-16；总计 577 行。保留分层聚合计数，不存会话文本。按 80% Agent 计数 + 20% 原 L5 code 训练计数归一化混合并做 marginal_order。校准比例及参数参考了本回放，成绩不是盲测。独立二进制表不改原有 L5 bank；旧、新驻留槽数分别为 880/5426 和 1162/5456，随启动时空闲显存变化。

从 Linux 工作树根目录执行，模型制备见 L82-native-gguf.md：

~~~bash
export PYTHON=/mnt/z/aiproject/hy4-infra/.ref/l81/src/.venv/bin/python
export HY4_MODEL="$PWD/var/Hy4.1-GSQ-RCO" HY4_KV=q8_0 HY4_SAFE_CORES=12
export HY4_AGENT=1 HY4_BF16_PACK=0 HY4_TIMEOUT=460s HY4_EXPERT_PROFILE=code
unset HY4_BASE_SLOTS HY4_PROFILE_FILE HY4_CHUNK HY4_PP_TURBO HY4_BACKBONE HY4_AGENT_OPT HY4_AGENT_CONTINUE
"$PYTHON" -B tracks/hotset/agent_profile.py
make -C engine/target -j10 build/target agent-check
for extra in "" "--fresh"; do
    bash scripts/agent_bench.sh --profile code --context 6200 --limit 1200 $extra --cases read bash python hello
done
(
    root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
    source engine/server/launch.sh
    run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
)
~~~

agent-check 为无 GPU 检查，覆盖顺序表、可变槽与提交边界。旧 cpu-check 仍引用 e03b76f 已移除的测试源，不能作为本分支的回归入口。
