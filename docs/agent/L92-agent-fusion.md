# L92：减少原生 Agent 验证中的小核调度

基线 cbe01f5，RX 9070 XT + Radeon VII，3900X 12 核，原生 GGUF 专家，code 热度表，204800 上下文，Q8 KV，2048 分块，保留 high 思考。未改专家格式、热度排序、路由阈值、草稿长度选择、目标验收和缓存条件。Z0 保持关闭。

## 验证路径

- 在限定的 rocprofv3 采样中找到 11667 个宽度相同且相隔小于 2.3 ms 的相邻路由片段。主卡在一段中通常要执行约 41 个（SWA）或 54 个（DSA）核。采样本身影响墙钟时间，正式结果不带分析器。
- 保留四路 HC 加和与 256 线程归约顺序。把混合和输入 RMSNorm 合并，分支输出的 RMSNorm 直接写入四路残差。每路单独一个工作组优于让单个工作组串写四路。
- Q-A、KV-A 和 gate 输入共用准备网格。FP8 查询与 FP6 gate 的计算块独立，复用原来的点积函数和空闲 MLA 工作区；SWA 旋转与环形写入在 gate 归约网格中完成。图重放读取设备端位置，不固化捕获时的位置。
- DSA 合并查询旋转、KV 旋转及 Q8 写入。每 32 个值先做原来的 BF16 舍入，保留无效值、缩放异常检查。三组索引投影共用网格，随后完成新键归一化、最近键写回、未封口键回填和索引查询旋转。旋转环容量必须容纳所有新键和最多三个旧键，组池化仍用原函数。
- 双向 P2P 可用且不使用独立重叠队列时，主卡只转换一次潜在向量，供双方的原生专家读取；主机继续收到完整 FP32 数据。没有改变任何权重精度，也不把 CPU 冷路由改用 FP16。无 P2P 时保留旧传输和转换。
- Engram 验证阶段的五个 BF16 投影、五次归一化和四个独立注入由 14 次启动合为 3 次，四份键借用本来只用于跟踪的缓冲区。预填充和跟踪路径不借用这块空间。

## 隔离实验

HIP 先独立微测，先核对相同输入下的每一位，再评估时间。下表都是 K=4 的设备端局部时间，单位微秒，不能直接相加预测整机速度。

|局部测试|原有|候选|
|---|---:|---:|
|HC、共享残差与两次归一化，图重放|38.55|31.15|
|Q-A / KV-A 归一化与两组输入打包|23.84|7.12|
|SWA 查询、gate 投影与发布|116.14|104.96|
|三组索引投影|59.56|14.23|
|DSA 旋转、Q8、历史交接（含相同输入复位）|55.35|19.01|
|Engram 五投影至四分支更新|201.13|100.51|

## 原生四轮回放

直接 worker，Read → Bash → Python → Hello。工具只校验不执行，计时不含首次约 29 秒的模型装载。加权解码按 Σ(输出−1) / Σ(整轮时间−首 token 时间)，首 token 包含思考。相同放置内匹配常驻字节、缓存、输入、完整输出 ID 哈希（含 EOS）和验证工作量。两个布局生成不同内容，不跨布局计算加速。

|GPU0 / VII|输出|验证轮 / 行|加权解码 tok/s|四轮总秒|首轮首 token 秒|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|1039|391 / 1866|70.67 → 76.50|25.300 → 24.149|7.475 → 7.478|
|1210 / 5458|610|189 / 971|84.47 → 91.51|16.274 → 15.488|7.443 → 7.317|

上表均显式指定 2048 分块。低驻留验证时间由 12.819 降至 11.703 秒，草稿均约 1.77 秒。另一次开发版曾因 AIO 等待由约 0.31 秒升至 0.63 秒，整段解码只有 73.56 tok/s。这里只把未带计时探针、完成全部任务的正式版本作为对照，不能据单次成绩承诺稳定速度。

## DSH Desktop 复测与分块修正

客户端为已安装 DSH Desktop 0.4.0-rc.2 随附的 pi-ai 1.11.0 OpenAI Chat Completions 适配器。Windows 经 SSH 回环访问，每次新建会话 ID，首轮零命中，七个工具定义。客户端逐轮核对停止原因、提示长度、缓存、输出长度、可见文本和工具参数，不报告协议里没有的完整 token 哈希。不是 UI 绘制延迟，未修改当前用户的默认模型。

首次只设置 HY4_BASE_SLOTS=1162,5456 的服务落入旧的 512 行分块，第一轮预填充 25.717 秒，生成长度与 2048 行参考不同。客户端正确拒绝，该次不计入下表。现仅对符合原生 Agent 条件的自动分块改为 2048，无论槽数是否受限。显式 HY4_CHUNK 优先，旧的非 Agent 路径保留。每种布局重新装载一次服务。

|布局-会话|Read|Bash|Python|Hello|加权解码 tok/s|首轮首 token 秒|Read 就绪秒|四轮总秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|低-1|104.97|71.61|70.63|69.48|72.41|7.473|8.158|25.028|
|低-2|109.79|71.95|81.17|61.24|74.40|7.308|7.964|24.433|
|低-3|109.81|71.89|81.13|69.90|76.56|7.339|7.994|24.094|
|自动-1|116.58|123.49|92.84|71.93|90.38|7.424|8.153|15.790|
|自动-2|121.27|127.85|93.18|71.67|90.99|7.285|7.986|15.579|
|自动-3|122.48|130.79|92.96|60.86|86.17|7.330|8.024|15.992|
|自动-4|121.50|125.10|93.25|72.76|91.38|7.349|8.048|15.627|

低驻留（1162 / 5456）三次合并加权 74.42，含首 token 等待的端到端 42.38 tok/s。自动驻留（1210 / 5458）四次合并加权 89.68，端到端 38.74 tok/s。低驻留仍未稳定超过 75，Hello 单轮也仍然较慢。

低驻留第一次 Python 的 134 个验证轮共 4.824 秒，后两次均为 4.120 秒。路由等待分别约 3.808 / 3.120 / 3.127 秒，草稿约 0.59 秒，AIO 等待约 0.12 秒。路由计时包含等待已提交的设备工作，不是纯主机选路时间，不能和其他分项相加。

## 回归与复现

最终二进制不设置 HY4_CHUNK，固定 1162 / 5456 槽位，HY4_AGENT_VERIFY=0、1 均选择 2048 行。加权解码 69.18 → 76.29 tok/s；四轮的 1039 个输出 token、完整 ID 哈希、缓存命中、391 轮验证与 4428 个冷任务一致，也匹配上面显式 2048 行的输出。两次 AIO 等待为 652 / 321 ms，故不能把这组差值都归因于融合。

- 新的逐位设备回归覆盖 K=1…8：16 组 HC、16 组投影、8 组 Engram、96 组 DSA 及 8 组跨卡发布，共 144 组；逐项核对输出、未写入的尾部和环形回绕。
- 既有 Agent 主机检查和设备检查通过，MLA 的 93 组布局检查通过。双卡各抽 8 层原始 GGUF 专家 511，128 组输出有限，最大相对 L2 为 0.0026072。
- 关闭 P2P 后确认 return=0、latent=0；分支恢复与回放均命中 3224，预填充和验证中断后不复用缓存，更改第二块的冷回放预测相同。
- HY4_AGENT_VERIFY=0 或 Windows 启动器的 -NoVerifyFusion 只关闭本轮合并的计算，不关闭目标模型的逐 token 验证。可通过启动信息中的 agent_verify 与 chunk 核实。

使用 L83 的 Linux 运行环境，设置 HY4_MODEL、PYTHON 与 ROCm 路径后在工作树根目录执行。独立设备检查加一次 GPU 锁；服务和基准自行加锁，串行运行。

~~~bash
set -eo pipefail
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_BF16_PACK=0 HY4_SERVER_STATS=1
export HY4_EXPERT_PROFILE=code HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_PIPE HY4_AGENT_PIPE HY4_BASE_SLOTS
unset HY4_CHUNK HY4_TARGET HY4_AGENT_VERIFY HY4_PP_TURBO HY4_P2P
make -C engine/target -j9 build/target agent-check build/check_agent_verify build/check_agent_device build/check_mla_tile build/check_quant
make -C engine/prefill -j6 build/prefill
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock bash -ec '
  export OMP_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=true
  taskset -c 0-11 engine/target/build/check_agent_verify --peer
  taskset -c 0-11 engine/target/build/check_agent_device --peer
  engine/target/build/check_mla_tile
  for d in 0 1; do for l in 1 8 16 18 20 22 23 24; do
    engine/target/build/check_quant "$HY4_MODEL" "$l" 511 "$d"
  done; done'
for slots in 1162,5456 1210,5458; do
  HY4_BASE_SLOTS=$slots HY4_CHUNK=2048 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read bash python hello 2>&1 | tee "/tmp/hy4-$slots.log"
done
for fuse in 0 1; do
  HY4_BASE_SLOTS=1162,5456 HY4_AGENT_VERIFY=$fuse bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read bash python hello
done
(
  export HY4_P2P=0
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
)
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture > /tmp/hy4-fixture.json
~~~

使用 L89 中的 Windows 客户端命令配合导出的 fixture 和同布局的完整 worker 日志做对照。默认启动器使用实时预算，低驻留对照另在远端服务环境中设置 HY4_BASE_SLOTS=1162,5456；核实实际槽数后再选择参考日志。模型只经本机回环和 SSH 传输，工具结果由测试端模拟，不执行模型返回的指令。
