# L94：原生 Agent 的精确选路与一次生成驻留任务

基线 c41f42c，oak：3900X 12 物理核、RX 9070 XT + Radeon VII，A0。原生 GGUF Q2_K / Q3_K / IQ4_XS / Q4_K，code 热度表、204800 上下文、Q8 KV、默认 2048 分块、high 思考。只改主机计算和调度，不改模型、专家所有权、热度顺序、剪枝、草稿深度、投机验收或对话缓存边界。Z0 关闭。以下工具均模拟返回，不执行模型输出。

## 先定位

在 6198-token 无缓存 Read 的 246 个 1024 行分段中，低驻留时主机有 217085 条活跃路由，29561 组冷专家。现有 VII 路径已辅助了其中 80232 条的 gate/up。临时计时版第二次运行，冷端累计 5.105 秒：上投影 3.022 秒，等候 VII 0.069 秒，激活 0.081 秒，下投影 1.848 秒，归并 0.085 秒。它与双卡工作重叠，不能直接与其他分项相加。

## 实际改动

1. 在八个互不相交的 AVX2 通道中各保留前两名。取第二名的最小值作安全下界，至少已有 16 个分数不低于它。需要优先用驻留专家补足时独立计算驻留下界；不足时退至负无穷。保留所有相等项。所有 logits 仍然按原式计算 sigmoid，不使用近似函数或截断精度。
2. 用可排序的完整浮点位模式与反向专家编号构造整数键，正负零视为相等，分数相同先选小编号。只维护最多 16 个领先键，并保留被替换者供第二次选择。归一化前仍按专家编号升序加总。对非有限输入报错。
3. 复用稀有专家筛选前的计数：该步只会删除主机路由，所以两张卡计数仍然有效。没有计数时独立计算。按卡分别核对容量，在一次路由遍历中直接生成活跃作业和排名掩码，不先构建四份随后丢弃的小块作业。仍统计等价的原始作业数供 gate 预算使用。任一侧超出工作区时，该卡保留原分块。CPU 分组、顺序、掩码和聚合不变。
4. 对至少 48 组的 AVX2 冷列表，分发连续的 256 行任务而非 64 行。短列表仍使用 64 行。保持六个相邻专家间交错派发，点积、激活和四条累加链的顺序不变。

## 隔离测量与未合入方案

|CPU 局部回放|原有|候选|
|---|---:|---:|
|2374 行预填充选路，ns/行|5660|2886|
|2589 行验证选路，ns/行|2626|1407|
|246 个分段的任务规划，ms|79.916|32.965|
|相同 246 个分段的 AVX2 独立计算，ms|4749.69|4711.93|

选路输入取自实际的合成 Agent 基准，每种模式先核对所有专家编号和增益位模式再计时。规划表另用 180 个合成分布，分别传入及不传入直方图，比对两张卡的新旧任务包、超限回退、CPU 作业及 gate 决定。没有计数时新规划为 47.238 ms。CPU 计算使用记录的作业形状、原始 GGUF 切片和非零合成激活，先比较全部活跃中间量、下投影及最终归并，再汇总各分段三次耗时中位数；不含实际 GPU 回传等待。表中各项不是端到端性能。

主卡辅助下投影也先跑了独立 HIP 微测试：4 种原始格式、4 组分布、11 种网格，逐位核对 AVX2 数据。Q3_K 的 10 个专家、368 条路由最快计算 445 µs，但上传和回传另需 1940 / 399 µs。无条件辅助时，传输和队列等待抵消了主机收益；改成只在主卡空闲时提交后，246 段通常只触发约 27 次。两组各十次冷回放的输出一致，收益不足以引入额外拷贝和同步。DFly 临时重排后 2048 键 Q8 收集和打分由 104.26 降至 95.11 µs，尚未证明完整草稿有足够收益。两条实验均未合入。

## 正式二进制

保持同一驻留布局做成对对照。原生 worker 在模型首装后执行 Read → Bash → Python → Hello。首 token 包括思考；工具就绪计至参数可解析；正文计至非空文本。加权解码 = Σ(输出 token 数−1) / Σ首 token 后秒数；端到端 = Σ输出 / Σ整轮秒数。计时不含首次约 29 秒模型装载。

|GPU0 / VII|输出|验证轮 / 行|解码 tok/s L93 → L94|四轮秒 L93 → L94|Read 首 token 秒 L93 → L94|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|1039|391 / 1866|77.47 → 77.43|23.816 → 23.694|7.385 → 7.229|
|1210 / 5458|610|189 / 971|92.50 → 92.87|15.375 → 15.242|7.308 → 7.218|

低驻留单次解码基本持平。两组内分别核对常驻字节、输入、缓存命中、输出长度、含思考与 EOS 的完整 token ID SHA-256、接受数和冷任务数。两种布局的生成内容不同，不能跨布局计算加速。

低驻留 6198-token Read 的六次 --fresh 复测，所有请求缓存为零，均返回相同的 73 个 token 和 read 参数。

|版本|六次首 token 秒|首 token 中位秒|工具就绪中位秒|
|---|---|---:|---:|
|L93|7.339 / 7.242 / 7.264 / 7.212 / 7.267 / 7.299|7.2655|7.9180|
|L94|7.312 / 7.164 / 7.098 / 7.106 / 7.145 / 7.085|7.1255|7.7885|

中位首 token 缩短 140 ms，工具就绪缩短 129.5 ms。最快一次 7.085 秒，没有突破 7 秒。

## Windows DSH 回环

安装版 Desktop 0.4.0-rc.2 随附 pi-ai 1.11.0 的 OpenAI Chat Completions 流式客户端，经 127.0.0.1 和 SSH 到同一目标。每种配置单独装载服务，连续四个不同 X-Hy-Session；输入与 7 个工具定义来自同一固定 fixture。不是 UI 渲染延迟，也未修改当前用户的模型配置。

|布局-会话|Read|Bash|Python|Hello|四轮加权解码 tok/s|首 token 秒|Read 就绪秒|四轮总秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|低-1|106.64|72.93|82.47|70.63|77.50|7.272|7.947|24.288|
|低-2|111.62|73.31|81.13|62.91|75.44|7.130|7.775|23.994|
|低-3|113.21|73.26|82.35|70.61|77.81|7.100|7.736|23.524|
|低-4|111.90|72.98|82.45|70.97|77.77|7.474|8.117|23.919|
|自动-1|118.33|126.43|93.77|73.82|91.86|7.305|8.023|15.489|
|自动-2|126.90|134.87|94.74|73.11|93.06|7.142|7.812|15.225|
|自动-3|124.07|134.48|94.41|62.80|88.03|7.097|7.782|15.557|
|自动-4|124.66|133.74|94.01|73.55|92.65|7.056|7.738|15.172|

八个会话共 32 次请求，均通过对应布局原生参考的停止原因、提示长度、缓存命中、输出长度、工具名与 JSON 参数、可见正文对照。低驻留缓存为 0 / 6220 / 6384 / 6772；自动为 0 / 6280 / 6376 / 6556。客户端没有返回完整 token ID，不把它当作哈希检查。

低驻留首 token 中位数从 L93 的 7.396 降到 7.201 秒，自动驻留从 7.290 降到 7.120 秒。低驻留四次合并加权解码 75.91 → 77.12 tok/s，含首 token 等待为 43.42；自动驻留 91.10 → 91.36，含等待为 39.71。

这一次八个会话各自的加权解码均超过 75，但不代表所有请求都能达到。低驻留首次 Python 的后端预填充约 1.713 秒，另三次约 1.200–1.222 秒；两种配置都曾有一次 Hello 降至约 63 tok/s。抖动还在，并可能在预填充和解码之间移动，不能将跨会话波动都归因于代码。

## 回归

- 主机排名测试用完整排序与稳定分区作独立参照，4096 组输入 × 3 条路径，共 12288 组比较。覆盖所有分数相同、几乎相同、正负零、负分、缺少驻留候选、全部驻留、0 至 16 个不受限名额；另检查非有限输入拒绝。
- 双卡调度至少覆盖 96 组混合归属、按卡独立溢出和冷计数在稀有裁剪后变化的情况；空包、5120 个活跃槽及越界回退检查通过。主机排名与调度均通过 ASan / UBSan。
- AVX2 在 1、4、12 线程及 12 线程 --stress 复测通过，原有八种量化组合均包含 48 组的长块回放，检查中间激活、逐路结果与归并输出。
- 原始 GGUF 切片双卡各抽八层，16 次混合宽度、稀疏空行与满工作区对照通过，128 组输出均为有限值，最大相对 L2 0.0026072。144 组融合验证、3 组 VII / AVX2、40 组稠密投影、104 组 MLA 及 128 组选择 ID 与分数比较通过。
- 正式版 HY4_PP_TRACE=1 的三个分块仍各有 164 个驻留包，等价减少 14486 / 14023 / 14574 个作业，CPU 归属总命中 217085，VII 额外协助 gate/up 共 80232 条。此带诊断运行只验证工作量，不计入速度。
- 关闭 P2P 后恢复和重放分支均命中 3224；预填充取消、验证取消和更改第二块后的首次重放均从空缓存开始，变更内容再次冷重放首个预测一致。

## 复现

按 L83 的 Linux 工具链设置 PYTHON、HY4_MODEL 及 ROCm 路径。在实验工作树串行执行。单独 GPU 检查显式加锁，服务与 Agent 基准使用自身的锁。旧版对照应将 HY4_TARGET 指向与 profiles.bin、agent.bin 同目录的 c41f42c 对应可执行程序。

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
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --fresh --cases read read read read read read
HY4_BASE_SLOTS=1162,5456 HY4_PP_TRACE=1 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read
(
  export HY4_P2P=0
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
)
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture > /tmp/hy4-fixture.json
~~~

Desktop 按 L89 的 PowerShell 客户端命令使用对应槽数的日志验证，先核对实际常驻字节与槽数。低驻留实验只在远程服务环境中指定 HY4_BASE_SLOTS=1162,5456，自动布局则不设置。两端的 fixture SHA-256 均为 6c57a75e53f716a5fe249e90e9e7564614c692e3ac0f29424ba0e812d4eb224a。
