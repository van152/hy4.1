# L98：跨相邻预填充分块合并 Engram 读取，复用冷专家中间区

基线 16fcaa0。oak：RX 9070 XT + Radeon VII、Ryzen 9 3900X 的 12 个物理核、A0、code、204800 容量、Q8 KV、2048 行分块、high 思考。只优化原生 Agent 主机侧的预填充。原始 GGUF 专家、变长放置、路由与剪枝预算、Z0 关闭、DFly 策略、逐 token 验证、会话 KV 复用条件均不变。没有修改系统功耗、频率或存储策略。

## 探针与筛选

在临时宿主程序中记录分块、站点领取、批次 CPU 计算与设备等待的时间，不新增 HIP 栅栏。先通过 Desktop 适配器回放三个独立会话。首次首 token 6.834 秒，并未重现上一轮超过 8 秒的现象。第二次 7.274 秒，主要差异出在最后 54 个输入，耗时从 265 升到 759 ms。接着单次装载连续测九次零缓存原生 Read，均为 6198 个提示 token 和同一份完整输出哈希。

|先后次序|第 1 块 ms|第 2 块 ms|第 3 块 ms|最后 54 行 ms|累计等待读表 ms|
|---|---:|---:|---:|---:|---:|
|1|2784|2456|2584|314|1385|
|2|2677|2716|2169|241|1222|
|3|2162|2085|2116|240|72|
|4|2187|2053|2134|730|72|
|5|2218|2065|2131|240|95|
|6|2167|2086|2120|247|72|
|7|2202|2070|2165|239|74|
|8|2190|2101|2131|237|73|
|9|2523|2037|2180|237|76|

分块耗时包含站点等待，不能把末列再加到前四列。前两次的读取来不及被计算覆盖，等待不仅出现在首站，第 11、21、31 层也有停顿。第 4 次的主要延迟反而在最后 54 行，第 9 次存在额外的 GPU 流等待。另一次诊断观测到约 494 ms 的单次栅栏等待；它不能由读表计时解释。这里不推断是某个驱动、磁盘或调频机制所致。

尝试过双槽轮替、为同块重复行只算一次归一化，以及把 AVX2 写回合并成 8 / 16 个 float 的方式。后者在 28 份真实调度上对照活跃中间值及输出，六种实现逐位一致，基线 505.71 ms，候选 506.44–507.28 ms。没有采用这些未见稳定收益的变体。单独试相邻块复用时，十次交错 Read 全部零 KV 命中、工具参数及 token 哈希一致，每次开启均少请求 30638 行。

## 正式策略

1. 每个 Engram 站点只保存本请求上一完整分块的原始 BF16 表行与排序索引。必须满足相同 Memory 实例、表层和严格连续的起始位置；哈希重新计算，按包含头偏移的绝对行号逐个比较。已有行从工作区尾部放入，仍需读取的行写入连续前缀。所有原特征运算保留。读取及特征处理成功后才发布下一份索引，不跨工具请求、不预填回答、不跳过任何模型层。
2. 仅当还有完整的非终结 2048 行分块时保留。四站原始行和键最多约 26 MiB，额外预算保守预留 32 MiB。请求结束、取消或回退不会把这些临时行交给下一个请求。
3. 1024 行冷专家分段可以在原先为 2048 行分配的 FP32 工作区中给激活和输出各用 96 MiB。按完整物理路由数检查容量，不按活跃数猜测；不够则仍分配单独的中间区。避开首次 96 MiB 分配与清零。六次高驻留完整对话的临时计时中，复用时首个冷专家分段约 19–22 ms，首次另分配时约 114 ms；已有独立空间可复用时也只需约 25 ms，并非每层都省 90 ms。
4. 受原生 Agent、Engram 并行读取和批量流水线开关约束。HY4_AGENT_REUSE=0 在同一二进制内关闭上述两项。启动信息 agent_reuse 指示许可。HY4_SERVER_STATS=1 报告 prompt_reads、prompt_reused、prompt_io_wait_us，分别是批量阶段请求的原始行数、来自上块的行数、消费端实际等待及跨块交接时间；不是物理页数、NVMe 操作次数或全部 I/O 时长。


## 正式原生工作量与对照

单进程装载后开始计时。加权解码 = Σ(输出−1) / Σ首 token 后秒数，含思考；工具就绪是参数已校验，不执行命令。下表的 6.2K 两行是连续 Read → Bash → Python → Hello；11.7K 一行是单独 Read。同一行开启和关闭都使用同一正式二进制。两种驻留的输出不同，不能跨配置算提速。

|提示 / GPU0、VII 槽|首轮请求行数 关 → 开|首轮等表 ms 关 → 开|首 token 秒 关 → 开|加权解码 tok/s 关 → 开|总秒 关 → 开|末次 RSS MiB 关 → 开|
|---|---:|---:|---:|---:|---:|---:|
|6198 / 1162, 5456|259372 → 228734|82 → 541|6.902 → 7.272|79.70 → 77.44|22.779 → 23.595|41609 → 41513|
|6198 / 1210, 5458|259372 → 228734|1200 → 82|7.868 → 6.731|91.10 → 95.37|15.999 → 14.527|41473 → 41377|
|11718 / 1210, 5458|523835 → 470460|180 → 179|14.092 → 14.085|106.24 → 107.82|14.844 → 14.827|41506 → 41514|

6198 输入的四张表少请求 30638 行（11.81%），两个四轮对照的末次 RSS 都低 96 MiB。11718 输入少请求 53375 行（10.19%）；最后的不等长分段需要后备空间，RSS 没有下降，首 token 只差 7 ms。RSS 是结束时测量，不是峰值。

6.2K 四轮每种布局各做一次同二进制开关对照。低驻留开启时遇到约 541 ms 的预填充读等待，Bash 的解码 AIO 也等了 440 ms；高驻留关闭时遇到约 1200 ms 的预填充读等待。两组慢样本方向相反，不把这部分归因于优化。正式版不改变解码计算路径。

低 / 高两组分别为 1039 / 610 输出，391 / 189 验证轮，1866 / 971 验证行。与 16fcaa0 及本次开关对照相比，同布局内四个完整输出 ID 哈希（含思考）、命中数、提示与输出长度、工具调用和常驻权重字节均一致。11718 输入的两个输出也均为 81 个 token，SHA-256 为 c22ca4676d831288dae7d5384a0870c9f9ed599e44f48bb11f743b3cf5b424df。

另测低驻留连续八次独立的 6198-token Read，均从零 KV 命中开始，完整哈希同上版。每次都从相同的 259372 个原始表行需求中消去了 30638 个重复项，不跨请求复用。

|版本|首 token 秒，按运行顺序|中位秒|工具就绪中位秒|
|---|---|---:|---:|
|L97|6.852 / 6.707 / 6.719 / 6.802 / 7.209 / 6.728 / 6.706 / 6.741|6.7345|7.3510|
|L98|6.814 / 6.691 / 6.675 / 6.677 / 7.229 / 6.737 / 6.657 / 6.642|6.6840|7.3130|

首 token 和工具就绪中位数分别下降 50.5 和 38 ms。两版各有一次超过 7 秒，本版最慢一次为 7.229 秒，当次预填充等表仅约 73 ms。仅消除这些读等待也不足以让该次首 token 低于 7 秒。

## DSH Desktop 适配器

安装版 Desktop 0.4.0-rc.2，自带 pi-ai 1.11.0，Windows 通过回环地址与 SSH 转发连接 OpenAI Chat Completions SSE，不含界面绘制。每种布局启动一次服务，分别发起四个独立会话。首轮缓存都是 0。保留原始高思考、七个工具定义，核对调用后模拟回传，不执行。所有 32 次请求通过思考流、工具参数、结束类型、正文、长度与历史命中核对。客户端不返回全量 token ID，仅原生回放比对完整哈希。

|会话|Read|Bash|Python|Hello|四轮解码 tok/s|首 token 秒|Read 就绪秒|四轮总秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|低-1|108.42|74.54|85.28|72.63|79.61|6.787|7.451|22.756|
|低-2|114.39|74.88|85.17|72.77|79.96|6.822|7.451|22.676|
|低-3|113.00|75.11|84.71|72.97|79.90|7.170|7.807|23.142|
|低-4|115.69|75.31|81.77|72.62|79.00|6.776|7.398|22.960|
|自动-1|118.48|128.96|96.63|75.60|94.13|6.784|7.501|14.745|
|自动-2|125.93|132.73|97.41|75.01|95.06|7.218|7.894|15.103|
|自动-3|125.83|136.45|97.67|75.66|95.58|6.715|7.390|14.568|
|自动-4|126.85|134.68|97.43|75.75|95.51|7.078|7.748|14.932|

|布局（L97 → L98）|首 token 中位秒|Read 就绪中位秒|四轮总时中位秒|合并解码 tok/s|合并端到端 tok/s|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|6.998 → 6.805|7.628 → 7.451|22.991 → 22.858|77.60 → 79.61|43.90 → 45.40|
|自动 1210 / 5458|6.740 → 6.931|7.412 → 7.625|14.621 → 14.839|93.53 → 95.06|40.41 → 41.11|

本轮自动布局的 16 次单项均超过 75 tok/s，最低 75.01。低驻留有 10/16 次达到 75，最低 72.62。两个布局的合并解码有所回升，但此次代码不改变验证计算，不能据此承诺持续加速。自动布局首 token 中位数变慢约 191 ms，工具就绪中位数变慢约 213 ms。首次请求不再超过 8 秒，不代表长尾已经消失。

自动布局四次后端预填充耗时 6688 / 7135 / 6650 / 7032 ms，等表分别 84 / 96 / 97 / 93 ms。低驻留分别为 6707 / 6759 / 7123 / 6709 ms，等表 83 / 95 / 98 / 97 ms。八次首轮都复用 30638 个本请求内部的表行，后续短请求未跨会话或跨轮复用这些行。自动布局的慢请求主要差异不在读取。下一步要把设备 0 主流与设备 1 依赖完成的时间边界拆开，特别关注临时探针中间隔约 33 秒的成组长栅栏，不据此推断驱动根因。

## 检查与复现

- 主机回归覆盖同一行重复、同一局部编号不同头、全命中、全占位、错层、换实例、位置跳跃、放弃尚未发布的计划、完整 32768 行乱序及倒序。
- 向临时共享区填非零哨兵，核对边界、容量少一个元素时回退、所有活跃的中间激活和下投影、最终合并的逐位结果。1/4/12 线程和 12 线程 --stress 均通过。主机检查、4 线程冷端检查均通过 AddressSanitizer 与 UndefinedBehaviorSanitizer。
- 两卡构建通过；127 组投影、144 组融合验证、3 组辅助、40 组配对投影、96 次滑窗图回放、104 组 MLA、128 组稀疏打分与选择、144 组草稿 RMS、42 组 LC 通过。原生 GGUF 专家双卡各抽 8 层，16 组 live=exact，128 组数值检查均有限，最大相对 L2 约 0.0026072。
- P2P 开关两种状态均运行了真实会话恢复和取消测试。分支恢复与回放均命中 3224 行，预填充、验证和跨块预取取消后不复用已取消的请求；改动下一块再冷重放得到相同首个预测。非法 HY4_AGENT_REUSE=2 在启动时被拒绝。

沿用 L83 的 PYTHON、HY4_MODEL 和 ROCm 设置，单 GPU 锁串行执行。正式二进制 SHA-256：3fa9dcf783c40b738d7b26792eec338e0c3257f50ea4a2c644e252aa337af516。DSH fixture SHA-256：6c57a75e53f716a5fe249e90e9e7564614c692e3ac0f29424ba0e812d4eb224a，与基线一致。

~~~bash
set -eo pipefail
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_BF16_PACK=0 HY4_SERVER_STATS=1
export HY4_EXPERT_PROFILE=code HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_CHUNK HY4_BASE_SLOTS HY4_TARGET HY4_GRAPH HY4_AGENT_OPT HY4_P2P
unset HY4_PP_TURBO HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_PIPE HY4_AGENT_PIPE HY4_AGENT_VERIFY HY4_AGENT_ENGRAM HY4_AGENT_REUSE
make -s -C engine/target -j9 agent-check build/target build/check_agent_verify build/check_agent_device build/check_mla_tile build/check_quant build/check_draft_norm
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
for n in 1 4 12; do OMP_NUM_THREADS=$n OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 0-11 engine/target/build/check_agent_cold; done
OMP_NUM_THREADS=12 OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 0-11 engine/target/build/check_agent_cold --stress
for opt in 1 0; do
  for slots in 1162,5456 1210,5458; do
    HY4_AGENT_REUSE=$opt HY4_BASE_SLOTS=$slots bash scripts/agent_bench.sh --profile code --digest --context 6200 --limit 1200 --cases read bash python hello 2>&1 | tee "/tmp/hy4-$opt-$slots.log"
  done
  HY4_AGENT_REUSE=$opt HY4_BASE_SLOTS=1210,5458 bash scripts/agent_bench.sh --profile code --digest --context 11720 --limit 1200 --cases read
done
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --fresh --cases read read read read read read read read
for p2p in 1 0; do (
  export HY4_P2P=$p2p
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
); done
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture > /tmp/hy4-fixture.json
~~~

Windows 端按 L89 的 PowerShell 7 / Electron 方法，将校验脚本与布局一致的 opt=1 日志配对。低驻留测试服务在远程进程环境中指定 HY4_BASE_SLOTS=1162,5456，默认服务不设置槽位上限。测试服务和转发已释放，未修改当前会话默认模型。
