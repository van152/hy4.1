# L100：原生 Agent 的 DFly 连续读与动态图回放

基线 6240aa0。oak：RX 9070 XT（gfx1201）、Radeon VII（gfx906）、Ryzen 9 3900X 12 物理核，A0，code，容量 204800，Q8 KV，2048 分块，保留 high 思考。原始 GGUF 专家、变长放置、目标模型、投机宽度选择、逐 token 验收、THP 基页建议、推理历史和 Z0 关闭均不变。没有执行模型给出的工具命令。

## 定位与取舍

基线高驻留一组四轮需要 189 轮验证和 179 次草稿。Hello 的 62 轮中，验证约 1.74 秒，草稿约 0.27 秒。只减少草稿成本不能把全部生成时间按同一比例压缩。限时 rocprofv3 样本里取到 8310 对宽度一致的相邻路由和 178 次完整的七槽草稿；剖析改变了提交间隙，不作速度成绩。

- 测了 30 种目标端值投影布局，以及两卡的原生 Q2 / Q3 逐平面展开方案。前者每层通常只省约 1 微秒，后者在 VII 上常常变慢，本轮不改目标端。
- 临时修改提案宽度定价时，出现过 100.12 tok/s，但同一组输出由 610 变成 677 个 token，整轮反而更长。另一个候选的 Python 在 1200 token 仍没有结束思考，校验失败后停止。没有把这些变体并入正式版，也不把不同输出作为突破依据。
- 先独立编译 HIP，使用非零输入和真实的读写布局。原版每线程处理两个通道，替换成四个后，2048 个键的混合与归并 77.53 → 60.73 微秒。把所有 64 行分块都塞进同一工作组则变慢，仍并行计算分块并顺序归并。

独立测量单层收集、打分、softmax、混合及归并合计（微秒），先校验概率与最终状态的每个字节：

|有效键|历史|原路径|新布局|
|---:|---|---:|---:|
|517|BF16|75.59|69.33|
|517|Q8|77.78|69.08|
|2048|BF16|188.39|160.50|
|2048|Q8|193.42|162.67|

图可行性测试先在固定输入上各取 15 个实际前缀，原布局直接提交与图回放的中位耗时为 4557 / 4286 微秒，新布局为 4482 / 4216 微秒。随后在会话内对 179 次动态前缀逐次双算，直接路径与图路径的 greedy ID、置信度与候选路径逐位相同。影子校验、重复相同输入的时间都不计作服务吞吐。

## 实现

1. 每次只重排 DFly 自有临时行的 512 维潜向量，把同一逻辑 lane 需要的四个 BF16 放在一起。保留 64 维 RoPE 尾部顺序和量化回读时的舍入，七个查询的因果边界、每 64 行累加和跨块归约顺序都不变。目标 KV 从未被改写。
2. 锚点和目标隐藏行的融合在图外执行。每次提案经原来的前缀有效期检查后，将当前锚点、RoPE 位置和五层历史视图（包括有效长度、KV 地址、选中行地址）按值发布到设备端。图只记录模型、草稿工作区和参数包的固定地址，不绑定捕获时的外部前缀。首个校正槽也读新锚点，其余槽使用前一槽的实际提案。一次同步提案完成后才允许复用参数包。
3. 仅长上下文原生 Agent、主卡动态 FP8、标准贪心单束、非图像偏移的 Q8 稀疏历史符合条件。其余路径走原计算。HY4_AGENT_DRAFT=direct 恢复原布局；lanes 只改临时布局；graph 为默认值。HY4_GRAPH=0 禁用捕获时，最高使用 lanes。agent_draft 报告配置，draft_graph_launches 单独统计实际回放次数。

## 正式同二进制对照

主要对照固定 GPU0 / VII 槽位 1210 / 5458，先默认 graph 再 direct。每种配置独立装载一次，连续六个会话，每个会话依次 Read → Bash → Python → Hello，首轮缓存为零。6198 个输入 token，输出含思考与 EOS。所有会话在四轮分别输出 86 / 44 / 326 / 154 个 token。与 6240aa0 的每轮输出 ID 哈希、提示长度、缓存命中、工具名及参数、正文、选中与实际路由数量、验证工作量均一致。

解码 = Σ(输出−1) / Σ首 token 后秒数，端到端 = Σ输出 / Σ整轮秒数。不含权重装载时间；首 token 可以是思考，工具就绪要等参数完整。时间区间有重叠；单核收益不能简单叠加。无事件探针或 profiler。两组进程在各自的 24 次请求期间均未记录新增 KFD 队列驱逐。

|配置|草稿调用 / 实际图回放|单次草稿均值 ms|草稿累计秒|验证累计秒|首 token 中位秒|四轮总时中位秒|合并解码 tok/s|合并端到端 tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|direct|1074 / 0|4.589|4.928|32.866|6.6735|14.4035|95.58|42.25|
|graph|1074 / 1074|4.247|4.562|32.953|6.6375|14.3565|96.31|42.40|

草稿耗时缩短 7.44%，合并解码提高约 0.76%。两组均为 1134 轮、5826 行验证，接受 2502 个草稿 token，11616 个冷端作业；目标验证仍是主要成本。此次不改预填充，不把首 token 的差异归为草稿计算收益。

|会话|Read|Bash|Python|Hello|四轮解码 tok/s|首 token 秒|Read 就绪秒|四轮总秒|草稿 ms|解码 AIO 等待 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|direct-1|121.38|131.23|94.19|76.84|93.68|6.756|7.456|14.662|825|217|
|direct-2|130.17|138.49|98.61|74.96|96.19|6.664|7.318|14.401|820|118|
|direct-3|125.17|137.49|97.46|76.30|95.70|6.596|7.275|14.349|821|120|
|direct-4|128.95|135.92|97.32|76.04|95.80|6.598|7.257|14.351|820|115|
|direct-5|130.69|138.01|97.91|76.26|96.39|6.683|7.334|14.406|821|119|
|direct-6|128.08|139.02|97.98|75.13|95.80|6.709|7.373|14.458|821|117|
|graph-1|122.70|133.60|96.61|76.50|95.00|6.785|7.477|14.611|765|118|
|graph-2|127.72|139.45|98.05|76.18|96.24|6.623|7.289|14.366|760|121|
|graph-3|129.72|139.68|96.95|76.84|96.10|6.628|7.283|14.362|759|125|
|graph-4|129.10|139.77|98.87|76.62|96.96|6.674|7.332|14.351|759|123|
|graph-5|131.63|139.43|97.16|77.17|96.47|6.605|7.250|14.314|759|122|
|graph-6|128.46|140.09|98.86|77.16|97.12|6.647|7.308|14.311|759|118|

## 低驻留与独立冷提示

低驻留固定 1162 / 5456。四个独立会话每次 1039 个输出、391 轮验证、1866 个验证行、644 个接受 token 和 4428 个冷作业，与基线相同。四次累计 1488 次草稿全部走图，合并解码 80.15 tok/s、端到端 45.87 tok/s。首次 Read 的预填充读表等待 489 ms，Bash 的解码 AIO 等待 616 ms；这组没有删去。

|会话|Read|Bash|Python|Hello|四轮解码 tok/s|首 token 秒|Read 就绪秒|四轮总秒|草稿 ms|解码 AIO 等待 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|低-1|102.12|68.46|85.86|73.94|77.15|7.258|7.963|23.607|1585|822|
|低-2|119.29|76.62|86.26|73.65|81.40|6.750|7.354|22.365|1577|237|
|低-3|119.22|76.17|85.93|73.76|81.13|6.713|7.317|22.339|1577|242|
|低-4|118.62|75.88|86.27|73.66|81.09|6.696|7.303|22.296|1577|240|

另做低驻留零缓存 Read 八次，完整输出均为 73 个 token，与基线相同。八次首 token 秒数：6.808 / 6.721 / 6.650 / 6.694 / 6.694 / 6.765 / 6.728 / 6.678。中位 6.7075 秒（上版 6.6850），最慢 6.808 秒，工具就绪中位 7.3265 秒（上版 7.3025）。没有观察到冷预填充加速。

## DSH Desktop 客户端

Windows 安装版 Desktop 0.4.0-rc.2 所带 pi-ai 1.11.0，OpenAI Chat Completions 流，通过 SSH 仅回环转发，不含界面渲染。固定七个工具定义；每次换独立会话，首轮命中 0，后续在同一会话内复用。使用实际客户端请求与解析，工具只返回模拟结果。核对思考流、正文、工具参数、停止类型、输入、历史命中、输出长度和后端草稿计数。API 不返回全部 token ID，完整哈希只在原生基准中核对。

|会话|Read|Bash|Python|Hello|解码 tok/s|首 token 秒|Read 就绪秒|四轮总秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|低-1|109.27|75.75|85.95|73.42|80.54|6.829|7.487|22.669|
|低-2|117.82|76.00|86.05|72.94|80.87|6.773|7.385|22.515|
|低-3|113.61|75.76|85.43|73.63|80.58|6.701|7.335|22.468|
|低-4|117.82|75.97|85.75|73.83|80.97|6.763|7.374|22.463|
|自动-1|120.70|131.82|97.41|76.36|95.13|6.736|7.440|14.620|
|自动-2|130.04|137.52|98.46|75.10|96.12|6.667|7.321|14.481|
|自动-3|128.39|137.89|98.48|76.69|96.66|6.717|7.379|14.486|
|自动-4|131.04|137.34|98.63|77.08|97.09|6.747|7.395|14.485|
|自动-5|129.76|129.94|96.14|77.08|95.41|6.755|7.410|14.638|
|自动-6|127.69|138.54|98.08|77.20|96.62|6.706|7.372|14.473|

|布局（L99 → L100）|首 token 中位秒|Read 就绪中位秒|四轮总时中位秒|合并解码 tok/s|合并端到端 tok/s|
|---|---:|---:|---:|---:|---:|
|低驻留 4 次|6.765 → 6.768|7.386 → 7.379|22.649 → 22.491|79.67 → 80.74|45.81 → 46.12|
|自动布局 6 次|6.716 → 6.727|7.378 → 7.387|14.587 → 14.485|95.03 → 96.17|41.76 → 41.98|

40 次客户端请求均对齐。低驻留实际 1488 次、自动布局 1074 次草稿生成全部走图。自动布局 24 次请求解码全部超过 75 tok/s，最低 75.10；六次整段速度为 95.13–97.09 tok/s，未达到稳定 100。低驻留有 12/16 次超过 75，四次 Hello 为 72.94–73.83。默认首 token 较上版慢约 11 ms，Read 就绪慢约 9 ms，四轮合计中位缩短约 102 ms。不同时间采集有噪声，以同二进制对照判断草稿收益。

## 回归

- 新增设备检查：32 个直接与重排、32 个直接与图的逐位对照。覆盖 BF16 和 Q8 历史、0 / 64 / 2048 及邻近长度、重复 ID、选择空洞、非法 ID 后恢复、换缓存、换锚点、长度回退、换执行流。图只捕获一次，对比有效选择 ID、概率与掩码、旋转后的 Q 和 KV、混合结果、打包数据与缩放。
- 关闭全局图后，6198-token Read 仍返回相同的 86 个输出，17 次草稿、0 次图回放。11718-token 长输入返回与原版相同的 81 个 token，18 次草稿均使用图。非法 HY4_AGENT_DRAFT 值在装载前被拒绝。
- 开关 P2P 分别通过真实会话测试。两个分支恢复与回放都命中 3224。预填充、验证和跨块预取取消后命中归零。改变第二块后，两次请求各生成 24 个 token，逐个比较相同；每次 7 次草稿均走图。该限长测试只用于状态恢复，不列为速度成绩。
- 双卡编译、主机 agent-check、127 组投影、144 组融合验证、3 组辅助、40 组配对投影、96 次滑窗图回放、104 组 MLA 与 128 组稀疏打分、144 组 RMS 及 42 组 LC 均通过。16 组双卡原始专家 live=exact，128 项均为有限输出，最大相对 L2 为 0.0026072。

## 复现

沿用 L83 的 PYTHON、HY4_MODEL 与 ROCm 环境。正式二进制 SHA-256：e62b0009a1130c0f447a12faa62274d482263144c4279473dae4074158c683c5。6200 项目输入 fixture SHA-256 为 6c57a75e53f716a5fe249e90e9e7564614c692e3ac0f29424ba0e812d4eb224a，与 L99 一致。基准和服务内置锁，独立设备校验单独加同一把锁，不并行抢卡。

~~~bash
set -eo pipefail
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_BF16_PACK=0 HY4_SERVER_STATS=1
export HY4_EXPERT_PROFILE=code HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_CHUNK HY4_BASE_SLOTS HY4_TARGET HY4_GRAPH HY4_AGENT_OPT HY4_P2P HY4_AGENT_THP HY4_AGENT_DRAFT
unset HY4_PP_TURBO HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_PIPE HY4_AGENT_PIPE HY4_AGENT_VERIFY HY4_AGENT_ENGRAM HY4_AGENT_REUSE
make -s -C engine/target -j9 agent-check build/target build/check_agent_verify build/check_agent_device build/check_mla_tile build/check_quant build/check_draft_norm build/check_draft_mla
make -s -C engine/prefill -j6 build/prefill
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock bash -ec '
  export OMP_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=true
  taskset -c 0-11 engine/target/build/check_agent_verify --peer
  taskset -c 0-11 engine/target/build/check_agent_device --peer
  engine/target/build/check_mla_tile
  for d in 0 1; do for l in 1 8 16 18 20 22 23 24; do
    engine/target/build/check_quant "$HY4_MODEL" "$l" 511 "$d"
  done; done'
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock timeout 65s engine/target/build/check_draft_norm
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock timeout 90s engine/target/build/check_draft_mla
for path in graph direct; do
  HY4_BASE_SLOTS=1210,5458 HY4_AGENT_DRAFT=$path bash scripts/agent_bench.sh --profile code --context 6200 --digest --kfd-stats --repeat 6 --limit 1200 --cases read bash python hello 2>&1 | tee "/tmp/hy4-$path.log"
done
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --digest --kfd-stats --repeat 4 --limit 1200 --cases read bash python hello 2>&1 | tee /tmp/hy4-low.log
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --digest --kfd-stats --repeat 8 --limit 1200 --cases read
HY4_GRAPH=0 HY4_BASE_SLOTS=1210,5458 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read
HY4_BASE_SLOTS=1210,5458 bash scripts/agent_bench.sh --profile code --context 11720 --digest --limit 1200 --cases read
for p2p in 1 0; do (
  export HY4_P2P=$p2p
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
); done
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture > /tmp/hy4-fixture.json
~~~

在 Windows 用 L89 的 PowerShell 7 / Electron 方法，选取同一布局 repeat=1 的四条 case JSON 作为参考。低驻留启动环境加 HY4_BASE_SLOTS=1162,5456，自动布局不另设上限。服务启动信息应为 agent_draft=graph，生成统计中 draft_graph_launches 与符合条件的 draft_calls 一致。
