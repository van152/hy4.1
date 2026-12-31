# L101：原生 Agent 的连续 HC 验证、共享激活和 Q2_K 解包

环境：8a838d7，oak 双卡 RX 9070 XT（gfx1201）+ Radeon VII（gfx906），Ryzen 9 3900X，12 个物理核。模型为原始 GGUF 紧凑专家路径，A0、code、容量 204800、Q8 KV、2048 行预填充分块、high 思考、DFly graph。保持热度表、变长放置、量化字节、路由策略、投机宽度、目标逐行验收和已验证前缀边界；Z0 仍关闭。

## 实现

1. 以前的 normalized_residual 更新四路残差，下一步再从这些流计算 9×32 个部分和。现在每个 256 线程工作组负责一路上的两个相邻 384 列块。重复完整 3072 维 RMS 的原顺序计算，只更新自己负责的 768 列，同时在共享内存中生成八行线性投影的部分和和一行平方和。原位写入的区间互不相交，开始下一次混合前必须完成整个网格。每波只有首通道使用 DPP 结果，归约次序保持 16/8/4/2/1 和 4/2/1。
2. 层内从注意力衔接到 MLP。跨层只在后一层将直接消费残差时启用，按 checkpoint 的 Engram 表跳过注入边界，也不跨首个稠密层或模型尾部。捕获与回放共用同一选择条件；没有跨请求的 pending 标记。HY4_AGENT_HC=0 单独关闭衔接，HY4_AGENT_VERIFY=0 也禁用它。
3. 共享专家的两个 3072 → 1536 BF16 投影按行配对，在同一个 wave 计算两个独立的 FP32 累加链，直接写 SwiGLU 结果，不写回单独的 up 临时矩阵。要求无适配器、无动态路由钩子、两块权重均为普通 BF16；其他路径保留原调用。
4. Q2_K 从原始块选出四个缩放字节，把 0–15 的整数放在半精度 1024 的低位后减去 1024，成对计算 scale 和负偏移。有限 half × 一个四位整数在 FP32 下精确可表示；与原先乘后转 half 同舍入。它作用于两卡原生投影，包括预填充，独立于 HC 开关。Q3_K、IQ4_XS、Q4_K 没有更改数学路径。

## 独立微测（先于生产接入）

下表单位微秒。HC 用同一 HIP 图里连续六次转换、重复回放，比较四路残差、系数、临时部分和及输出；独立计时使用分离的输入与输出，正式设备测试覆盖原位写入。共享投影轮换 12 组非零 BF16 权重；对照为原双投影加单独激活。只核对通过的变体参与选择。

|验证行数|无共享分支 HC 原→新|带共享分支 HC 原→新|共享投影和激活原→新|
|---:|---:|---:|---:|
|1|20.67 → 12.84|24.33 → 13.32|39.86 → 35.93|
|2|20.55 → 12.68|24.08 → 13.15|40.16 → 35.94|
|3|20.64 → 12.74|24.12 → 13.22|41.75 → 36.62|
|4|20.80 → 12.80|24.20 → 13.32|41.46 → 37.22|
|5|21.00 → 12.88|24.40 → 13.37|44.96 → 38.52|
|6|21.17 → 13.05|24.56 → 13.53|45.54 → 38.25|
|7|21.34 → 13.14|24.70 → 13.59|44.61 → 39.25|
|8|21.66 → 13.35|25.04 → 13.84|45.62 → 41.45|

Q2_K 使用 64 个真实专家切片，10 组混合分布，上下投影两个阶段相加后的各组中位数之和：主卡 724.06 → 698.31 µs，VII 1184.55 → 1077.88 µs。正式版不额外展开 K 循环：展开在主卡略快，却明显拖慢 VII。IQ4_XS 双半字映射、任务直接作为内核实参传递、FP6/FP8 重新排列网格等没有两卡稳定收益，未合入。这些局部时间不能直接相加估算整轮。

## 固定工作量对照

新旧两份二进制分别以 1210 / 5458 和 1162 / 5456 槽运行，均先装载一次，再重复独立会话。顺序是新版高、旧版高、旧版低、新版低。每个会话为 6198-token 冷 Read → Bash → Python → Hello，模拟工具回传，不执行工具。高驻留每次输出 610 个 token，189 轮验证、971 行、417 额外接受、1936 个冷作业。低驻留分别为 1039、391、1866、644、4428。不同驻留之间不做同工作量加速比。

两种驻留的 prompt / cached / output / 完整输出 ID 的 SHA-256 前 12 位（含思考和 EOS）：

|用例|高驻留|低驻留|
|---|---|---|
|read|6198 / 0 / 86 / cab8490d9ec2|6198 / 0 / 73 / 561f08ba071f|
|bash|6336 / 6280 / 44 / 64f219f1689f|6321 / 6220 / 380 / 6b12e0b26cba|
|python|6428 / 6376 / 326 / e1612cc31859|6746 / 6384 / 387 / 355c04645201|
|hello|6775 / 6556 / 154 / 0f1cc4f837fb|7146 / 6772 / 199 / 80cba8c783d3|

对照完整 64 位十六进制摘要、思考长度、缓存命中、工具调用 JSON、可见文本、finish、常驻字节、接受数、提案数、路由总量和冷作业数，各驻留组内逐轮相同；所有工具参数及回答检查通过。worker 计时不含约 29 秒模型首次装载。首 token 允许为思考；工具时间是首个完整可用调用。解码按 Σ(输出−1)/Σ首 token 后秒计算，端到端按 Σ输出/Σ总秒计算。保留所有慢会话。

|配置|会话数|冷首 token 中位秒|Read 工具中位秒|四轮总时中位秒|合并解码 tok/s|合并端到端 tok/s|验证均值 ms/会话|草稿均值 ms/会话|≥75 的请求数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|高 / 8a838d7|6|6.678|7.348|14.408|94.61|41.60|5605.2|760.3|23/24|
|高 / L101|6|6.633|7.265|14.173|98.98|43.05|5323.2|760.0|24/24|
|高 / L101 只关闭 HC 衔接|3|6.633|7.275|14.251|93.61|40.62|5675.0|760.8|11/12|
|低 / 8a838d7|4|6.797|7.434|22.485|79.00|45.54|11453.4|1582.4|11/16|
|低 / L101|4|6.707|7.298|22.055|82.73|47.11|10862.6|1579.3|15/16|

本次旧版高、低驻留第三个会话的 Engram 主机等待分别约 1008、1426 ms；正常中位约 121、236 ms。分项可能重叠，不能把等待全部算成存储时间。四个主对照进程都未观察到新增 KFD 队列驱逐。合并解码的差值受慢会话影响，不能全部归于新内核。按四轮会话解码中位数，高驻留 96.96 → 99.00，低驻留 80.86 → 82.73；验证耗时中位数分别 5453.5 → 5324 ms、11148 → 10871 ms。先前的临时 HC 单项试验第一次也遇到约 671 ms 的 Engram 等待，三次合并仅 94.79，未据此声称消除了抖动。关闭 HC 衔接的三次加权解码分别为 86.28、97.65、97.88，第一次等待约 782 ms，不能用其合并速率单独归因。

|布局|每次会话冷首 token 秒|每次四轮合并解码 tok/s|
|---|---|---|
|高 / 8a838d7|6.674 / 6.634 / 6.719 / 7.41 / 6.681 / 6.667|95.69 / 96.73 / 84.47 / 97.46 / 97.19 / 97.62|
|高 / L101|6.694 / 6.618 / 6.647 / 6.52 / 6.619 / 6.649|98.07 / 99.04 / 98.95 / 98.79 / 99.62 / 99.43|
|低 / 8a838d7|6.808 / 6.637 / 6.874 / 6.786|80.64 / 81.16 / 73.65 / 81.08|
|低 / L101|6.722 / 6.703 / 6.711 / 6.696|82.46 / 82.64 / 82.81 / 83.02|

## Desktop 适配器

使用已安装的 DSH Desktop 0.4.0-rc.2 自带 pi-ai 1.11.0 OpenAI Chat Completions 适配器，Windows → SSH 回环 → oak。每次换 X-Hy-Session，第一轮 0 命中。与 L100 相同的基准输入，导出文件 SHA-256 为 6c57a75e53f716a5fe249e90e9e7564614c692e3ac0f29424ba0e812d4eb224a。协议检查了 SSE、思考、缓存数、输出 token 数、工具名、完整参数、正文和结束状态，服务端验证轮数、提案和路由计数也与本版原生运行一致。流协议不返回原始 token ID，逐位摘要对照在 native worker 中完成。测试使用真实适配器和模拟工具结果，不包含 UI 绘制、外部工具实际耗时或模型装载，也没有改用户默认提供商。

与上一轮 Desktop 原始数据比较，而非把本轮原生对照当成 Desktop 成绩。每列为 L100 → L101：

|槽位|冷首 token 中位秒|Read 工具中位秒|四轮总时中位秒|合并解码 tok/s|合并端到端 tok/s|
|---|---:|---:|---:|---:|---:|
|自动 1210 / 5458|6.727 → 6.684|7.387 → 7.320|14.485 → 14.326|96.17 → 98.39|41.98 → 42.55|
|限制 1162 / 5456|6.768 → 6.795|7.379 → 7.394|22.491 → 22.370|80.74 → 81.77|46.12 → 46.43|

|会话|Read|Bash|Python|Hello|加权解码|首 token 秒|工具就绪秒|四轮秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|自动-1|123.39|135.66|100.43|78.14|97.75|6.763|7.452|14.476|
|自动-2|133.29|140.71|101.17|77.60|98.90|6.690|7.328|14.313|
|自动-3|133.17|141.48|99.81|77.82|98.30|6.637|7.275|14.300|
|自动-4|133.83|133.02|100.52|77.38|98.23|6.677|7.312|14.338|
|自动-5|132.82|135.85|100.14|78.06|98.34|6.703|7.343|14.350|
|自动-6|133.04|139.86|100.42|78.46|98.82|6.621|7.260|14.241|
|限制-1|106.93|76.99|87.43|74.62|81.72|6.817|7.490|22.447|
|限制-2|118.41|77.50|87.26|74.67|82.32|6.736|7.344|22.256|
|限制-3|120.91|77.01|82.88|75.19|80.81|6.795|7.390|22.509|
|限制-4|119.60|76.91|87.27|75.33|82.27|6.796|7.398|22.293|

自动配置 24/24 条 ≥75，最慢 77.38。低驻留 14/16，Hello 有 74.62 和 74.67 两次未达线。自动模式合并解码仍未到 100；低驻留冷首 token 比上轮慢约 27 ms，不能把这次改动说成稳定的冷启动优化。两个限时服务都已关停。

## 回归和复现

- agent-check 通过。设备测试：16 个原 HC 与 16 个衔接检查（两种残差、1–8 行，检查所有部分和与未写尾区）、8 个共享激活、16 个成对投影、8 个 Engram、96 个稀疏索引和 8 个 P2P 校验；127 个稠密与批量投影、104 个 MLA 布局、128 个打分/选择对照。DFly 有 144 个归一化、42 个 LC、32 个打包与 32 个图回放检查。
- 双卡 16 组混合网格、预填充与活跃行一致，128 组 CPU/GPU 结果均有限，最差相对 L2 为 0.0026072。独立程序对每种有限 binary16 缩放值比较 Q2_K 的半精度结果位；两卡均无差异。峰值/离群未删。
- 全局图关闭时 6198 输入、86 输出，17 次草稿、0 次回放；长输入为 11718，81 输出，18 次草稿全部回放。两个输出摘要均与 L100 对应输入逐个相同。非法 HY4_AGENT_HC 在装载前被拒绝。
- 真机 P2P 开与关各一次：分支恢复命中 3224；预填充、解码与前瞻时取消，随后改变第二块内容，再次冷回放对比 24 个 token，均通过。

基于 L83 的 oak 工作树与环境。在改动前保留 8a838d7 的二进制及同目录 profiles.bin / agent.bin，设为 OLD。两个二进制在同一个当前工作树中分别由 HY4_TARGET 指定，始终串行使用 GPU。

~~~bash
export HY4_MODEL="$PWD/var/Hy4.1-GSQ-RCO"
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_BF16_PACK=0 HY4_AGENT=1
export HY4_EXPERT_PROFILE=code HY4_SERVER_STATS=1 HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_CHUNK HY4_BASE_SLOTS HY4_AGENT_HC HY4_AGENT_VERIFY HY4_PP_TURBO
bash -n bin/hy4-server
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture | sha256sum
make -s -C engine/target -j9 agent-check build/target build/check_agent_verify build/check_agent_device build/check_mla_tile build/check_quant build/check_draft_norm build/check_draft_mla
make -s -C engine/prefill -j6 build/prefill
sha256sum engine/target/build/target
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
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock timeout 150s "$PYTHON" -B scripts/bench_gguf.py "$HY4_MODEL" --devices 0 1 --batch 1 2 4 8
run() {
  HY4_TARGET="$1" HY4_BASE_SLOTS="$2" bash scripts/agent_bench.sh --profile code --context 6200 --digest --kfd-stats --repeat "$3" --limit 1200 --cases read bash python hello
}
NEW="$PWD/engine/target/build/target"
run "$NEW" 1210,5458 6
run "$OLD" 1210,5458 6
run "$OLD" 1162,5456 4
run "$NEW" 1162,5456 4
HY4_AGENT_HC=0 run "$NEW" 1210,5458 3
for p2p in 1 0; do (
  export HY4_P2P=$p2p
  root=$PWD; model=$HY4_MODEL; target=$NEW
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
); done
HY4_GRAPH=0 HY4_BASE_SLOTS=1210,5458 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read
HY4_BASE_SLOTS=1210,5458 bash scripts/agent_bench.sh --profile code --context 11720 --digest --limit 1200 --cases read
~~~

Desktop 对照按 L89 的调用方式。Windows 使用 control/start_gguf_agent.ps1 -TimeoutSeconds 170，各服务就绪后分别进行 6 次自动、4 次限制槽位的独立四轮回放。限制配置只在测试用启动副本的远端环境里加入 HY4_BASE_SLOTS=1162,5456。将同槽位的一个完整会话作为 control/bench_dsh_agent.cjs 的参考日志，不把答案传给模型。
