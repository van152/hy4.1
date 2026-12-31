# L90：原生 GGUF Agent 验证路径，保留完整输出

对照 a94d4c0，模型、FP6 编码、Q8 缓存、变长放置、code 热度、high 思考、草稿及验收规则不变。Z0 关闭。只改稠密投影和注意力计算，专家仍为 GGUF 原字节。

## 路径

- 在静态的 gfx1201 Agent 路径上，将使用同一 FP32 输入的 Q-A / KV-A、MLP 路由 / 潜在下投影、共享 gate / up 分别合入一个网格。两组 BF16 权重保留独立地址、步长和输出，不合并求和。每行仍由一个 Wave32 按原 FMA 顺序处理。不适用的权重形状或格式、LoRA、动态路由钩子、诊断或追踪走原分派。
- 调换 FP6 的网格坐标，连续读相邻权重块，回写仍按原条带次序。FP8 单条带检查只写实际行，省去单独裁掉填充行的归约；有额外条带时仍完整归约。
- 512、576、2048 键的 tiled MLA 在寄存器中保留 Softmax 的中间值。最大值和求和用独立的共享数组，保持原来的 256 线程顺序。短批次沿输出通道拆分 WMMA，绝不拆分键归约链。
- 在这块卡上，部分恰好填满网格的短调用出现了可重复的约 30–40 µs 额外等待。在特定网格尾部加入提前返回的工作组；不添加逻辑行、权重访问、KV 或候选。前置空组对照无效。这里只记录现象，不判定驱动或硬件根因。

## 隔离实验

在修改生产 HIP 文件前，单独提取运算核，使用非零输入、HIP 事件、交错次序；稠密投影轮转超过末级缓存的权重。先比较每个输出元素的位，再看时间。以下均为独立微秒值，不是整机加速比。

| 测试 | 原来 | 候选 |
|---|---:|---:|
| 两个 BF16 投影，1024 + 576 行，K=3 | 30.90 | 21.84 |
| 16384 × 1024 FP8，K=4，含打包 | 43.54 | 38.36 |
| SWA，K=4，从 KV 收集至加权（含同样的输入复位） | 73.17 | 36.10 |
| SWA，K=8，同上 | 81.76 | 42.28 |
| 2048 个选中键的 DSA，K=8，同上 | 138.15 | 93.34 |

启用原有额外队列的低槽对照为 66.02，关闭时 67.95 tok/s，没有将其设为默认。只改潜在向量的传输路径差异很小，未并入。稀疏索引的单独实验在不同上下文长度间有回退，也未并入。

## 真机验收

硬件为 RX 9070 XT + Radeon VII、3900X 的 12 个物理核。204800 上下文容量，2048 分块，A0，code，high 保留思考，Read → Bash → Python → Hello 四轮。对照基线固定在同一放置，原生 worker 计时不含约 29 秒模型装载。加权解码 = Σ(输出−1) / Σ首 token 后的解码秒，端到端 = Σ输出 / Σ整轮秒。

|GPU0 / VII 槽|输出|加权解码 tok/s|四轮秒|冷首 token 秒|验证秒|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|1039|67.95 → 70.81|26.627 → 25.973|8.158 → 8.140|13.396 → 12.783|
|1210 / 5458|610|80.79 → 83.83|17.294 → 16.938|8.137 → 8.101|6.614 → 6.339|

每种布局内部的常驻字节、四轮的提示长度、缓存命中、完整输出 SHA-256（含思考和 EOS）和工具参数均匹配。两组分别仍是 391 次 / 1866 行和 189 次 / 971 行验证；不同布局生成内容不同，不能跨组算加速。

1162 / 5456 槽另做四次 --fresh Read，提示 6198，缓存命中全为 0，返回内容 SHA-256 相同。首 token 分别为 8.106、7.974、7.965、8.686 秒，中位 8.040 秒，工具就绪中位 8.774 秒。与上一轮 8.098 秒相差不大，本轮主要收益是首 token 后的验证，而非冷启动。

回归：CPU agent-check 通过。GPU 覆盖 24 组 BF16 成对投影、8 组 FP8 直接写回及越界保护、8 组 FP6 条带对照、93 组 MLA 布局与 Q8 掩码对照。原生 GGUF 混合网格与预填充逐位比较 16 组通过，128 组 CPU/GPU 输出均为有限值，最大相对 L2 为 0.0026072。

关闭 P2P 后，备用路径可恢复并重放 3224-token 分支，预填充或解码取消后下一个请求的命中均为 0。

## Desktop 实测

Windows 上由已安装 DSH Desktop 0.4.0-rc.2 的 Electron 运行自带 pi-ai 1.11.0。仅使用回环地址和 SSH，自动放置实为 1210 / 5458。一次装载后连续三次独立会话，分别使用不同 X-Hy-Session；每次保留 high 思考，首轮零命中，后续命中 6280 / 6376 / 6556。七个工具定义来自同一系统上下文。只检查调用，不执行工具；正文、调用参数、prompt、cached 和输出长度均与同槽位直连参考一致。测的是适配器而非 GUI 绘制时间。

|会话|Read|Bash|Python|Hello|加权解码 tok/s|首轮首 token 秒|四轮总秒|
|---|---:|---:|---:|---:|---:|---:|---:|
|1|107.75|118.19|86.09|53.01|77.55|8.134|17.679|
|2|103.85|109.25|78.63|66.72|79.33|8.626|18.057|
|3|112.96|120.73|77.32|67.22|79.86|8.054|17.337|

三次各输出 610 token，合并加权解码 78.90 tok/s；端到端 34.48 tok/s。三次会话的加权解码均超过 75，但 Hello 仍然较慢，低驻留和单轮并没有普遍达到 75。首 token 含思考，流式计时从提交起算。

- 第一次 Hello：同为 62 次验证，服务端验证 2585 ms，第二、三次为 1993 / 1976 ms。路由等待分别为 2165 / 1543 / 1577 ms。草稿阶段均约 281–282 ms。
- 第二次 Python：Engram 相关 AIO 等待为 417 ms，另两次为 84 / 99 ms。第三次 Python 的路由等待升到 2944 ms，前两次为 2567 / 2609 ms。这些计时存在重叠，不能直接相加，也不足以认定某个驱动或 SSD 是唯一原因。

## 回归和复现

Linux 端继承 L83 的 PYTHON、HY4_MODEL 和 ROCm 环境。先在单独目录保存基线二进制和相邻的 profiles.bin、agent.bin；复测基线时设置 HY4_TARGET。使用内置 GPU 锁的 Agent 命令不要再嵌套锁。

~~~bash
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_CHUNK=2048 HY4_TIMEOUT=460s
export HY4_SERVER_STATS=1 HY4_BF16_PACK=0 HY4_EXPERT_PROFILE=code
unset HY4_BACKBONE HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_TURBO HY4_PP_PIPE HY4_OVERLAP
make -C engine/target -j9 agent-check build/target build/check_quant build/check_mla_tile build/check_agent_device
make -C engine/prefill -j6 build/prefill
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock bash -ec '
  engine/target/build/check_agent_device
  engine/target/build/check_mla_tile
  for d in 0 1; do for l in 1 8 16 18 20 22 23 24; do
    engine/target/build/check_quant "$HY4_MODEL" "$l" 511 "$d"
  done; done'
for slots in 1162,5456 1210,5458; do
  HY4_BASE_SLOTS=$slots bash scripts/agent_bench.sh --context 6200 --profile code --digest --limit 1200 --cases read bash python hello 2>&1 | tee "/tmp/hy4-$slots.log"
done
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --context 6200 --profile code --digest --limit 1200 --fresh --cases read read read read
~~~

按 L89 的 --dsh-fixture 命令导出输入并在 Windows 用 control/bench_dsh_agent.cjs 重放。使用同一进程但每次重新启动客户端；只对相同放置、实际输出长度和缓存一致的会话作比较。
