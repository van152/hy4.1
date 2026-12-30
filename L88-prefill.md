# L88：原生 GGUF 预填充流水线与 CPU 四行投影

## 实验设置

以 1a47739 为对照，A0、12 个物理核、Q8 KV、204800 容量、分块 2048，保留 high 思考及 L87 活跃验证期 VII 调度。每个程序跑一次完整的 Read → Bash → Python → Hello 对话，首轮未命中缓存，工具回传模拟，外部工具不执行。计时从请求进入已装载的 worker 开始，不包含模型加载或网络传输。固定每组的专家槽位上限，不在不同组之间计算提速。

## 路径

- CPU 预填充一次处理两对 gate/up 行或四行 down 投影；同时做三个 token 的点积。每次保持 12 个 YMM 累加器。将四条独立的 8 元素累加链分别连续存放，保持原来的 FP32 FMA 和归约顺序。共享输入每个活跃 token 只整理一次，借用 down 阶段之前还未使用的 part 缓冲；mid 与最终输出保持原索引。只解包线程当前所需的四行，不创建专家副本。
- GPU 驻留 tile 内，把 1–4 条活跃路由的任务交给混合宽度核，5–8 条使用原有八行核。每个 tile 单独分组，去掉原生专家不需要的 W4 成对占位，路由槽和求和顺序不变。
- 在两个等长 1024 行半块中，上一半的 CPU 计算期间提前提交下一半的注意力、路由投影和回传。两份回传交替使用原有锁页内存的两半。上一次合并完成前的流同步保证下一次 CPU 读取就绪；设备事件保护尚未被上投影读完的合并缓冲。遇到 Engram 层边界仍先排空流水线。不等长半块、终结分块和非流水路径不做这一前移。
- 未改变 FFN 裁剪、专家选择、KV 复用条件或投机接受策略。额外预填充保活只做试验，未合入；不把短请求或截断样本用作验收。

## 独立检查

- CPU 独立实测：相对原版，64 个真实专家、每专家 32 路由，Q2_K / Q3_K 均约 1.51×；混合扇出约 1.34–1.36×。逐位核对活跃中间值和合并结果；已覆盖 96 行以上及残缺分组。
- 在改生产 HIP 之前独立比较六种调度。256 行、168 个任务、841 个活跃路由的合成工作分布，VII 上 Q2_K 投影从 3997 到 3024 µs，Q3_K 从 4256 到 3195 µs，IQ4_XS 从 4106 到 3448 µs。这些是投影时间，不是模型吞吐。

- 正式构建：1、4、12 线程的分组预填充逐位对比通过；CPU 回归覆盖全部 8 种投影类型组合和空 tile。两张卡各 8 个代表层的混合解码与新旧预填充逐位对照均通过。单专家 GPU/CPU 对照 128 组，最大相对 L2 0.0026072；MLA 对照 60 组逐位通过。关闭 P2P 的会话检查通过，分支恢复命中 3224，预填充和解码取消后下一请求均为零命中。

## 正式版对照

| GPU0 / VII 槽 | 输出 token | 冷首 token 秒 | 首 token 累计秒 | 四轮秒 | 加权解码 tok/s |
|---|---:|---:|---:|---:|---:|
| 1210 / 5458 | 610 | 10.806 → 8.609 | 12.527 → 10.265 | 20.042 → 17.784 | 80.64 → 80.59 |
| 1162 / 5456 | 1039 | 11.855 → 8.659 | 15.521 → 11.948 | 32.668 → 27.192 | 60.36 → 67.90 |

两组内部输入、命中、常驻字节和逐轮完整 token SHA-256 一致。高槽组解码基本不变，首 token 缩短 20.3%。低槽旧版这次 Engram 等待约 1.494 秒，新版 0.313 秒，不能把整个解码差异归因于本轮。不对两种不同输出长度做跨组提速比较。

低槽位各做四次独立 Read，无跨轮 KV 命中（--fresh），输出均为相同的 73 个 token。旧版 10.897 / 10.785 / 11.423 / 10.740 秒，新版 8.685 / 8.620 / 8.559 / 9.103 秒。首 token 中位数 10.841 → 8.653 秒，下降 20.2%；工具就绪中位数 11.594 → 9.404 秒。

## DSH 回环复测

Windows 上使用已安装的 DSH Desktop 0.4.0-rc.2 随附的 pi-ai 1.11.0 OpenAI Chat Completions 适配器，调用 127.0.0.1:18941 经 SSH 转发的原生服务。系统提示词和 7 个工具的定义来自同一份 Agent 基准，模拟工具结果，不执行实际命令。自动驻留为 1210 / 5458，没有替换当前 GUI 的默认模型。此处为客户端流式计时，不是 UI 绘制时间。

|任务|提示 / 缓存|输出|首个流式 token 秒|工具就绪或首段正文秒|总秒|首 token 后 tok/s|
|---|---:|---:|---:|---:|---:|---:|
|Read|6198 / 0|86|8.646|9.474|9.474|102.66|
|Bash|6336 / 6280|44|0.352|0.740|0.740|110.82|
|Python|6428 / 6376|326|0.305|3.952|4.248|82.42|
|Hello|6775 / 6556|154|1.099|3.307|3.478|64.31|

四轮流式总时间 17.940 秒。首 token 含思考，按 Σ(输出−1) / Σ(总秒−首 token 秒) 计算为 80.39 tok/s；按含首字等待的四轮总时间计算为 34.00 tok/s。Read、Bash 名称和 JSON 参数正确，正文及输出长度与同槽位的直连回放一致。Hello 和低槽位整段解码仍未达到 75。

## 复现

从工作树根目录按 L83-agent.md 配置 PYTHON、HY4_MODEL 和 ROCm。旧版应先在独立位置保存可执行文件、profiles.bin 和 agent.bin，在相同输入和槽位下设置 HY4_TARGET 指向旧版；新旧均串行使用 GPU 锁。

~~~bash
export HY4_SAFE_CORES=12 HY4_AGENT=1 HY4_EXPERT_PROFILE=code HY4_KV=q8_0
export HY4_CHUNK=2048 HY4_BF16_PACK=0 HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_TURBO HY4_PP_PIPE
make -C engine/target -j9 build/target build/check_quant build/check_mla_tile agent-check
make -C engine/prefill -j6 build/prefill
for n in 1 12; do OMP_NUM_THREADS=$n taskset -c 0-11 engine/target/build/check_agent_cold; done
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock bash -ec '
  engine/target/build/check_mla_tile
  for d in 0 1; do for l in 1 8 16 18 20 22 23 24; do
    engine/target/build/check_quant "$HY4_MODEL" "$l" 511 "$d"
  done; done'
for slots in 1162,5456 1210,5458; do
  HY4_BASE_SLOTS=$slots bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read bash python hello
done
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --fresh --cases read read read read
(
  unset HY4_BASE_SLOTS HY4_CHUNK
  export HY4_P2P=0
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
)
~~~
