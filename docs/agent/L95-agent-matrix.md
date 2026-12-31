# L95：原生 Agent 的主卡投影与提交重叠

以 77bdd4d 为基线。oak：RX 9070 XT（gfx1201）+ Radeon VII（gfx906），Ryzen 9 3900X 的 12 个物理核，A0、code、204800 容量，Q8 KV、默认 2048 行分块、保留 high 思考。GGUF 专家始终直接读取原始 Q2_K / Q3_K / IQ4_XS / Q4_K。未修改模型、变长放置、路由或剪枝预算、草稿长度、逐 token 验收、KV 命中条件和 Z0 开关。工具调用只校验，不执行。

## 定位与取舍

在临时计时版中分别为主卡和 VII 插入流事件，在已有同步点之后取数。一次常规 6198-token Read 的 246 个半块里有 243 个能提前提交另一半。按各自起点估算完成先后，157 段偏 CPU、68 段偏主卡、18 段偏 VII。三部分并行，不把重叠区间相加。主卡偏慢的分段暴露约 430 ms 合并等待，层 11、21、31 附近还有额外的 Engram 投影。

尝试过把提前提交改成独立线程、以及直接对调两卡的提交顺序。没有观察到稳定整轮收益，未引入额外线程。正式版只在全长、等分且具备映射回传的路径中，让原 OpenMP 主线程在打包屏障后提交下一半的注意力，其他线程同时开始动态上投影。回传目标是另一半的锁页区。提交仍在原线程、原设备流；出错先离开并行区再重抛。无可用 CPU 任务、诊断、非 P2P 或非等分时沿用串行提交。

## 算法

- 非矩阵路径上的 BF16 权重投影保留逐元素 FP32 乘加。每个 wave 同时处理 6 行输入 × 8 个输出或 8 行输入 × 4 个输出，沿两个方向复用数据。未填满时只复制最后一条有效输入的读地址，不写额外输出。按原来 16 / 8 / 4 / 2 / 1 的树归约，只有第 0 通道写入。短验证只为无偏置的 1536 → 3072 投影选择专用展开程度。路由钩子仍在投影后执行。
- 对原本就走 WMMA 的矩阵，按输入与输出形状调整波前覆盖范围和网格顺序，保持 K 方向的乘加与分组缩放顺序。FP6 骨干直接复用解包片段，不改变权重、量化或舍入。FP8 与不匹配的形状保留原来的网格。
- 完整 Agent 半块中，两个 1536 宽共享投影恰好装进当前半块的 3072 宽暂存区，无需额外显存。普通 BF16 共享 MLP 一次处理 1024 行，首个稠密层和其他路径仍分小块。

## 独立 HIP 微测

先单独编译投影，非零输入、不同网格交错、轮换权重、HIP 事件计时。先检查所有输出位与尾部哨兵，再比较时间。以下单位为微秒，是局部耗时，不能直接相加预测 TTFT。

|投影（输入行数；输入宽 → 输出宽）|原有|候选|
|---|---:|---:|
|BF16 + 偏置，1024；1536 → 3072|1997.95|969.14|
|BF16 + 偏置，362；1536 → 3072|748.90|372.02|
|BF16，1024；3072 → 512|702.35|298.93|
|BF16，256；3072 → 576|204.70|104.03|
|FP6，256；3072 → 16384|413.40|323.50|
|FP6，256；16384 → 3072|468.56|406.85|
|矩阵 BF16，1024；1536 → 3072|399.84|193.95|
|矩阵 BF16，1024；3072 → 1536|385.52|260.50|
|验证 BF16，4；1536 → 3072|23.96|22.18|

## 正式版与原生基线

在目标进程装载完成后计时，不含约 29 秒的进程启动。首 token 包括思考，工具就绪计至完整参数可解析，正文计至首个非空片段。加权解码 = Σ(输出数−1) / Σ首 token 后秒数；端到端 = Σ输出数 / Σ整轮秒数。两种配置的回答长度不同，只在相同槽数内比较。

低驻留、6198-token Read、--fresh、缓存全部为零。与 L94 相同的 73 个输出 token，包括思考与 EOS；完整 SHA-256 为 561f08ba071f93512d6b876c3aa19972e1a202fd5bfe924eedf4cc4c34b6e104。新旧的次数不同，列出所有原始测量。

|版本|首 token 秒|中位秒|工具就绪中位秒|
|---|---|---:|---:|
|L94|7.312 / 7.164 / 7.098 / 7.106 / 7.145 / 7.085|7.1255|7.7885|
|L95|6.957 / 6.753 / 6.691 / 6.757 / 7.353 / 6.717 / 6.754 / 6.698|6.7535|7.3845|

首 token 中位缩短 372 ms，工具就绪中位缩短 404 ms。新版本八次中七次低于 7 秒，最大 7.353 秒，不能以中位数保证每次都低于 7 秒。

原生连续四轮 Read → Bash → Python → Hello：

|GPU0 / VII 驻留|输出|验证轮 / 行|加权解码 tok/s L94 → L95|四轮总秒 L94 → L95|冷首 token 秒 L94 → L95|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|1039|391 / 1866|77.43 → 77.92|23.694 → 23.140|7.229 → 6.923|
|1210 / 5458|610|189 / 971|92.87 → 93.14|15.242 → 14.787|7.218 → 6.830|

同一布局内常驻字节、提示长度、缓存、工具 JSON、完整输出 ID 哈希、接受数和冷端作业总数均与基线匹配。两配置的验证总时间分别 11.514 → 11.450 和 5.633 → 5.616 秒。这轮主要收益来自预填充，而非解码峰值。

## DSH Desktop 实际适配器

安装版 Desktop 0.4.0-rc.2 随附 pi-ai 1.11.0，OpenAI Chat Completions 流式客户端。Windows 通过回环地址与 SSH 连接到目标进程，不含 UI 绘制。每个布局启动一次服务，四个会话分别使用新的 X-Hy-Session。七个工具定义和固定项目上下文；回放结束后关闭测试服务和端口。没有修改默认模型。

|会话|Read|Bash|Python|Hello|四轮加权解码 tok/s|首 token 秒|Read 就绪秒|四轮总秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|低-1|107.71|72.57|73.97|71.00|74.47|6.989|7.658|23.831|
|低-2|111.93|72.87|82.52|70.48|77.63|6.880|7.523|23.225|
|低-3|112.62|73.27|82.63|70.59|77.89|6.826|7.465|23.039|
|低-4|111.05|73.02|82.32|70.62|77.64|7.170|7.818|23.430|
|自动-1|118.40|126.78|94.22|73.88|92.13|6.953|7.671|15.077|
|自动-2|124.97|134.25|94.67|73.12|92.86|7.389|8.069|15.439|
|自动-3|126.87|134.09|94.43|73.83|93.16|6.791|7.461|14.818|
|自动-4|125.78|133.15|95.08|73.25|93.15|6.827|7.502|14.849|

八个会话、32 次请求全部对齐对应原生参考的工具名和参数、停止原因、正文、提示长度、缓存和输出长度。客户端协议没有提供全部 token ID，不将此处的对照称为 token 哈希验证。

|配置|首 token 中位秒|Read 就绪中位秒|四轮总时中位秒|合并解码 tok/s|合并端到端 tok/s|
|---|---:|---:|---:|---:|---:|
|低驻留，L94 → L95|7.201 → 6.935|7.861 → 7.590|23.956 → 23.327|77.12 → 76.88|43.42 → 44.44|
|自动，L94 → L95|7.120 → 6.890|7.797 → 7.587|15.357 → 14.963|91.36 → 92.82|39.71 → 40.54|

六次首 token 低于 7 秒。自动布局四次加权解码均超过 92 tok/s。低驻留第一次只有 74.47；Python 的后端路由等待约 3.605 秒，另外三次 3.075–3.079 秒；草稿均约 0.59 秒。路由计时也包含等待既有 GPU 工作，不能将延迟完全归为 CPU 选路。两种布局的 Hello 仍未达到 75 tok/s。

## 校验与复现

- 新增 127 组逐位对照：1–8 行短验证，31 / 32、319 / 320 边界及不整齐跟进提示，2048 行带偏置输出，原四块与单次共享矩阵结果，FP6 双方向和原网格回退。逐项核对有限值及尾部 64 个 float 的哨兵。
- 原有 144 组融合验证、40 组稠密投影、3 组 VII / AVX2 协助、104 组 MLA 和 128 组选择 ID 与分数对照通过；双卡各抽八层原始专家权重，16 组混合路由与满工作区逐位一致，128 组输出均有限，最大相对 L2 0.0026072。
- 1 / 4 / 12 线程与 12 线程 --stress 均通过，ASan / UBSan 的 4 线程冷端检查通过。新增主线程标识、回调只调用一次、提交失败不得读取对端缓冲、失败后重跑及正常提交先于获取 gate 的验证。
- HY4_PP_TRACE=1 的三个分块仍各有 164 个驻留包，共减少 43083 个小块作业；CPU 归属和 VII 辅助路由分别为 217085 与 80232。此诊断会插入同步，不用于计算速度。关闭 HY4_AGENT_PIPE 和 HY4_AGENT_VERIFY 后，未命中缓存的 Read 仍返回相同完整输出哈希。
- P2P 开启与关闭时分别运行真实会话回归，分支恢复与重放都命中 3224，预填充和验证中断后不复用已取消请求，更改第二块再冷重放的首个预测相同。

沿用 L83 Linux 的 PYTHON、HY4_MODEL 与 ROCm 环境。基准和服务内部加锁，独立设备测试只额外加一次 GPU 锁，全部串行。对照时把 HY4_TARGET 指向与 profiles.bin 和 agent.bin 同目录的 77bdd4d 版二进制。

~~~bash
set -eo pipefail
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_BF16_PACK=0 HY4_SERVER_STATS=1
export HY4_EXPERT_PROFILE=code HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_PIPE HY4_AGENT_PIPE HY4_BASE_SLOTS
unset HY4_CHUNK HY4_TARGET HY4_AGENT_VERIFY HY4_PP_TURBO HY4_P2P
make -C engine/target -j9 build/target agent-check build/check_agent_verify build/check_agent_device build/check_mla_tile build/check_quant
make -C engine/prefill -j6 build/prefill
for n in 1 4 12; do OMP_NUM_THREADS=$n OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 0-11 engine/target/build/check_agent_cold; done
OMP_NUM_THREADS=12 OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 0-11 engine/target/build/check_agent_cold --stress
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock bash -ec '
  export OMP_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=true
  taskset -c 0-11 engine/target/build/check_agent_verify --peer
  taskset -c 0-11 engine/target/build/check_agent_device --peer
  engine/target/build/check_mla_tile
  for d in 0 1; do for l in 1 8 16 18 20 22 23 24; do
    engine/target/build/check_quant "$HY4_MODEL" "$l" 511 "$d"
  done; done'
for slots in 1162,5456 1210,5458; do
  HY4_BASE_SLOTS=$slots bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read bash python hello 2>&1 | tee "/tmp/hy4-$slots.log"
done
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --fresh --cases read read read read read read read read
HY4_BASE_SLOTS=1162,5456 HY4_PP_TRACE=1 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read
HY4_BASE_SLOTS=1162,5456 HY4_AGENT_PIPE=0 HY4_AGENT_VERIFY=0 bash scripts/agent_bench.sh --profile code --context 6200 --limit 1200 --digest --cases read
for p2p in 1 0; do (
  export HY4_P2P=$p2p
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
); done
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture > /tmp/hy4-fixture.json
~~~

使用 L89 的 Windows PowerShell 客户端命令，把对应布局的原生四轮日志与导出的 fixture 传给客户端。两端项目上下文 fixture SHA-256 仍为 6c57a75e53f716a5fe249e90e9e7564614c692e3ac0f29424ba0e812d4eb224a。低驻留只在测试服务启动环境设置 HY4_BASE_SLOTS=1162,5456，自动布局不设槽数。Windows 的 -NoAgentPipe 和 -NoVerifyFusion 分别关闭 Agent 批量流水线增强及验证投影增强，不会绕过模型验证。
