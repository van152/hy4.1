# L89：原生 Agent 分条计算、异步合并与可复用的 Desktop 回放

## 环境与口径

基于 a06f611。oak：3900X，固定 CPU 0–11，RX 9070 XT + Radeon VII。A0，原生 Q2_K / Q3_K / IQ4_XS / Q4_K，变长专家放置，Z0 关闭，204800 上下文，Q8 KV，2048 分块，独立 code Agent 热度表。未改模型、量化、思考等级、草稿深度控制或验收条件。首 token 包括思考；工具可用时间计到完整参数可解析，正文计到第一个非空片段。加权解码为 Σ(输出−1)/Σ首 token 后秒，端到端按 Σ输出/Σ整轮秒。均不含约 29 秒的进程装载；工具结果模拟，不执行命令。

## 定位与改动

- 原版一次 6198-token Read 的 246 个长预填充分段中，CPU 冷专家累计约 6.07 秒，VII 计算约 3.36 秒，两者重叠。CPU 命中 217085 条，29561 个不同分段内的专家任务，超过 16 条输入的任务贡献 114147 条命中。
- CPU 将分组专家的中间激活也按 K 方向的四条 8-lane 累加链排列。4 行权重当前条带只需 6 KiB，按每组三个 token、每次最多八组复用；累加顺序和配对相加顺序不变。单/双输入的融合任务仍使用原行序，不增加专家或 KV 存储。
- 只有双半块互相提前计算、P2P 可用、非诊断的原生稳态路径允许推迟合并完成等待。先确认下一半块 D2H、对端输出及本地部分结果就绪，合并与本地上投影仍在同一条有序流上。CPU 路由下一半块时可与上一次合并重叠；再次写入两个输入缓冲前必须通过完成事件。诊断、单块和非 P2P 路径仍同步完成。
- 解码为活跃槽位建立位图，按 1/2/4/8 各桶、桶内槽号升序发任务，未用的路由字节仍清零。独立三份计划的五次中位数从约 7.26 降至 1.82 µs，16384 组与旧版一致；这只占整机极小一段，并非四倍解码加速。

## 先消除重复执行差异

最初的条带候选在 4 次冷提示中有 2 次返回相同工具参数但完整 token 指纹不同，整组不计入验收。禁用合并重叠后仍可复现。CPU 独立重复固定输入时，原版和早期候选在各 1200 次中分别出现 2 和 7 次不同。记录到的首个差异出现在第一批下投影的第 4–7 行（按每对 64 行子块计），不是返回工具参数的解析错误。额外内存栅栏和全体等长延迟没有解决问题。不能仅据此判定具体的硬件或编译器根因。

改成每组六个相邻专家，先横跨这些专家分发一对连续 64 行，再处理下一对，避免同时集中在单个高扇出专家。专家组间仍按原调度优先级，所有行只有一个写者。没有关闭核心或改系统设置。独立对照在常规混合、6 个高扇出、单个专家各场景使用重复输入，并检查活跃中间量、下投影和最终结果。新增 --stress 测试对 8 种投影组合各重复 150 次；诊断版 8 次冷回放 × 246 次输入、路由权重、CPU 输出指纹逐段匹配基线。有限次通过不等于所有负载的稳定性保证。

## 正式无探针结果

固定 1162 / 5456，上下文和工具定义不变，--fresh 强制八次独立请求、命中全为 0。Read 首 token 秒数 8.273 / 8.101 / 8.094 / 8.622 / 8.004 / 8.010 / 8.025 / 8.391，中位 8.098 秒；通过参数校验的工具就绪中位 8.824 秒。均返回相同的 73 个 token（含思考与 EOS，全量 SHA-256 561f08ba071f…）。前一轮 L88 的四次中位 8.653 秒；本轮重跑未修改的 L88 基准四次为 9.225 秒，有明显抖动。以更快的上轮记录为参照，冷首 token 缩短约 6.4%。

同一放置内比较上轮 L88 正式版和本轮 L89 正式版，四轮连续 Read / Bash / Python / Hello。输入、缓存命中、输出 token、完整 SHA-256、常驻字节和验证行数一致。组与组之间的内容和长度不同，不跨组计算提速。

|GPU0 / VII|输出|首轮首 token 秒|四轮累计首 token 秒|四轮总秒|加权解码 tok/s|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|1039|8.659 → 8.125|11.948 → 11.347|27.192 → 26.567|67.90 → 67.99|
|1210 / 5458|610|8.609 → 8.133|10.265 → 9.768|17.784 → 17.232|80.59 → 81.21|

解码差值很小，以首 token 改善为主。CPU 1 / 4 / 12 线程、4096 个稀疏计划用例及空组检查通过。GPU 各八个代表层的混合宽度与预填充对照 16 组逐位一致，128 组 CPU/GPU 输出检查最大相对 L2 0.0026072，MLA 60 组逐位一致。

两个 CPU 回归程序均通过 ASan / UBSan。关闭 P2P 的真实会话测试恢复并重放 3224-token 分支；分别取消预填充和首个验证块后，下一轮缓存为 0。

## 已安装 Desktop 复测

用同一启动进程，通过 SSH 转发的 127.0.0.1:18941 调用 DSH Desktop 0.4.0-rc.2 随附的 pi-ai 1.11.0 OpenAI Chat Completions 适配器。每次生成不同 X-Hy-Session，首轮均 0 命中。实测 1210 / 5458 槽，保留 high。两组均通过直接 worker 的 prompt、缓存数、输出长度、工具 JSON 和正文对照；协议不提供全部 token ID，因此这里不是 ID 哈希对照。没有修改默认模型、将提供商写入 GUI 或常驻服务。

|会话|任务|首 token 毫秒|工具就绪 / 首个正文毫秒|整轮毫秒|解码 tok/s|
|---|---|---:|---:|---:|---:|
|1|read|9173.5|10069.6|10069.6|94.86|
|1|bash|354.8|793.1|793.1|98.11|
|1|python|404.2|4255.5|4543.3|78.52|
|1|hello|1079.5|3930.8|4100.3|50.65|
|2|read|8069.2|8868.1|8868.1|106.39|
|2|bash|343.9|711.8|711.8|116.86|
|2|python|319.6|3976.7|4264.3|82.39|
|2|hello|1079.8|3292.4|3484.8|63.62|

两次都输出 610 token。会话 1 共 19.506 秒，71.34 tok/s；会话 2 共 17.329 秒，80.62 tok/s。合并加权解码 75.70 tok/s，端到端 33.12 tok/s，不代表每轮或每项稳定超过 75。第一次 Hello 的 62 次验证累计 2.723 秒，第二次同样 62 次为 2.104 秒；两次的草稿耗时都是 0.281 秒。两个回放的首个 Read 在服务端的预填充相差约 1.08 秒，不把波动全归因于网络或图构建。

## 复现

在 L83 的 Linux 环境中，保留 PYTHON、HY4_MODEL、ROCm 路径和相同两卡启动状态。用对照版本时令 HY4_TARGET 指向与 profiles.bin 和 agent.bin 同目录的旧二进制；命令串行执行，不把模型目录纳入提交。

~~~bash
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_EXPERT_PROFILE=code
export HY4_CHUNK=2048 HY4_TIMEOUT=460s HY4_BF16_PACK=0 HY4_SERVER_STATS=1
unset HY4_BACKBONE HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_PIPE HY4_PP_TURBO
make -C engine/target -j9 agent-check build/target build/check_quant build/check_mla_tile
OMP_NUM_THREADS=12 OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 0-11 engine/target/build/check_agent_cold --stress
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --limit 1200 --digest --fresh --cases read read read read read read read read
for slots in 1162,5456 1210,5458; do
    HY4_BASE_SLOTS=$slots bash scripts/agent_bench.sh --profile code --context 6200 --limit 1200 --digest --cases read bash python hello 2>&1 | tee "/tmp/hy4-$slots.log"
done
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture > /tmp/hy4-fixture.json
~~~

最后一条命令只导出基准系统上下文（含项目源码）、七个工具定义和合成任务，不启动 worker。文件留在可信机器上。Windows 侧先按 L83 启动只监听回环的服务，再把导出的 JSON 和槽数相符的一次完整日志复制到当前目录。以下示例在 PowerShell 7 中使用 DSH Desktop 自带的 Electron；若不是从 DSH 终端启动，把 DSH_NODE_EXECUTABLE 换成安装版可执行文件路径。最后一项日志可选，不传时仍会检查工具、结束原因、思考与缓存，但不做基线正文和 token 数对照。

~~~powershell
$prior = $env:ELECTRON_RUN_AS_NODE
try {
    $env:ELECTRON_RUN_AS_NODE = "1"
    & $env:DSH_NODE_EXECUTABLE ./control/bench_dsh_agent.cjs ./hy4-fixture.json 18941 "./hy4-1210,5458.log" | Out-Host
    if ($LASTEXITCODE) { throw "Desktop benchmark failed" }
} finally { $env:ELECTRON_RUN_AS_NODE = $prior }
~~~
