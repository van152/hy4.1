# L96：Agent 滑动窗口图回放与 DFly 输入复用

基线为 9d285f8。oak，RX 9070 XT（gfx1201）+ Radeon VII（gfx906），Ryzen 9 3900X 的 12 个物理核，A0，code，容量 204800、Q8 KV、2048 行预填充分块。保留 high 思考、变长专家放置、原始 GGUF Q2_K / Q3_K / IQ4_XS / Q4_K 字节、草稿策略与逐 token 验证。没有启用 Z0，未改路由、缓存命中条件、模型文件或系统电源策略。

## 两处改动

- 当已进入原生 Agent 的长上下文验证、滑窗已满、BF16 环形缓存且路由固定时，把前投影、KV 发布、注意力、后投影和路由投影装进同一张按层和宽度区分的图。图中使用前面同流写入的设备位置，不捕获旧的绝对位置；第 q 个查询只接受 [q, q+512) 的相对键。短上下文、动态路由、调试、无图和稀疏索引沿用原路径。没有预先提交未验证历史。
- 一个 256 线程块在共享内存中整理 16 个键，直接用原 WMMA 顺序计算分数，只有首组查询写转置的 V。宽度 1–5 每块一个查询，6–8 每块两个；处理奇数尾部时所有线程先完成协作加载。未增加常驻 KV 或跨轮缓存。
- DFly 的 RMS 与 LC 输入打包保留本线程首次加载的值。尤其是主机映射词向量，不再经过 PCIe 读取两次。维持 256 线程的累加顺序、精确开方和除法、FP32 输入转 BF16 的舍入点与 LC 缩放。

## 独立实验

先分离编译 HIP 候选，在非零输入、尾部遮罩、不同物理环位置下对照输出。下表单位为微秒。左列只算取数、转置和打分，右列包含完整矩阵注意力；两项相互包含，不叠加。完整注意力的三列依次是绝对位置的普通调用、读取设备位置的新调用和新调用的图回放。

|验证行数|取数+打分原版|融合|完整原版|完整新版|图回放|
|---:|---:|---:|---:|---:|---:|
|1|17.08|10.07|76.74|70.97|70.51|
|2|17.42|9.63|78.93|71.65|71.52|
|3|17.82|9.90|69.00|61.66|61.51|
|4|17.96|10.21|70.51|63.54|63.57|
|5|18.41|10.64|73.58|66.60|66.34|
|6|18.89|11.50|77.04|70.46|70.41|
|7|19.54|11.93|82.99|74.11|73.96|
|8|20.28|12.44|82.71|74.51|73.08|

独立 DFly 测量（微秒）：映射嵌入的 LC 输入打包，1 / 3 / 5 行分别为 36.58 → 12.71、34.96 → 14.09、34.46 → 15.41；显存常驻单行 14.03 → 10.21。映射嵌入 + FP32 目标特征归一化 36.42 → 13.72。微测的节省不能按次数直接外推至端到端。

额外验证：同一高驻留会话模式交错六次，保留事件依赖的加权解码为 94.92 / 95.95 / 95.03 tok/s；改用整条流同步为 92.13 / 92.75 / 92.35。六次完整输出 ID 哈希、189 轮验证、971 个验证行、417 个接受 token 一致。正式版保留事件依赖。单独扩大稀疏注意力图范围没有稳定的附加收益，不合入；会改变输出的草稿输入变体也未采用。

定位慢段时，另用只读 GPU 遥测配合临时逐层计时。在四次连续回放中观察到两段周期性长等待，相隔约 32.8 秒；此时主卡活动率、核心时钟和功率一同下降。低频可能是断供的结果，不能据此认定是降频导致卡顿。探针本身有开销，正式速度不包含探针。

## 正式二进制：相同工作量对照

服务端权重装载完成后计时（装载另需 29.5 秒左右），同一会话依次 Read → Bash → Python → Hello。首 token 允许是思考；工具就绪是参数齐全，首正文是第一个非空回答。加权解码 = Σ(输出−1) / Σ首 token 后秒数；端到端 = Σ输出 / Σ整轮秒数。两布局输出长度不同，只在同布局内对比改动。

|GPU0 / VII 槽|输出|验证轮 / 行|加权解码 tok/s L95 → L96|四轮总秒 L95 → L96|首轮首 token 秒 L95 → L96|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|1039|391 / 1866|77.92 → 79.65|23.140 → 22.701|6.923 → 6.848|
|1210 / 5458|610|189 / 971|93.14 → 95.07|14.787 → 14.664|6.830 → 6.848|

两组各自的常驻字节、提示长度、缓存命中数、输出长度及四个完整输出 ID 哈希（含思考）与上版一致。低 / 高驻留的接受数仍为 644 / 417，冷端作业数仍为 4428 / 1936。工具名与参数核对通过，未执行模型生成的命令。

|布局|验证累计 ms|其中图构建 ms|草稿累计 ms|
|---|---:|---:|---:|
|低|11450 → 11219|195 → 166|1770 → 1709|
|高|5616 → 5514|180 → 147|854 → 824|

低 / 高驻留的解码图发射次数分别从 64462 / 30561 降至 52882 / 25071。计时区间有重叠，不作简单相加。每种布局的正式原生四轮各一次，不能推断所有请求的速度下限。

另测 1162 / 5456，6198 token 的 Read，--fresh，缓存全部为零，八次均返回相同 73 个输出 token，SHA-256 为 561f08ba071f93512d6b876c3aa19972e1a202fd5bfe924eedf4cc4c34b6e104。

|版本|首 token 秒|中位秒|工具就绪中位秒|
|---|---|---:|---:|
|L95|6.957 / 6.753 / 6.691 / 6.757 / 7.353 / 6.717 / 6.754 / 6.698|6.7535|7.3845|
|L96|6.891 / 6.723 / 6.753 / 6.715 / 7.299 / 6.729 / 6.745 / 6.744|6.7445|7.3505|

首 token 中位数仅缩短 9 ms，变化小于测量波动；本轮不是冷预填充加速。工具就绪中位数缩短 34 ms。两版各有一次首 token 超过 7 秒，均为第 5 次，不剔除慢样本。

## DSH Desktop 实际客户端

在 Windows 通过 SSH 回环转发，调用 Desktop 0.4.0-rc.2 所带 pi-ai 1.11.0 的 OpenAI Chat Completions 流式适配器，并非浏览器渲染或当前 GUI 默认模型。固定七个工具定义，检查调用，模拟回传，不执行。这是同一模型装载后分别发起的独立会话，每次首轮缓存为 0，后续要求精确命中对应的历史。这里的 Read 就绪包括通过网络收到完整工具响应的时间。

|会话|Read|Bash|Python|Hello|四轮加权解码 tok/s|首 token 秒|Read 就绪秒|四轮总秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|低-1|108.73|74.89|76.00|71.77|76.32|6.994|7.657|23.508|
|低-2|115.02|75.18|83.56|72.26|79.45|6.786|7.412|22.714|
|低-3|115.73|75.03|84.40|72.51|79.75|7.131|7.753|23.071|
|低-4|115.67|64.42|75.08|69.82|71.46|6.782|7.405|24.397|
|自动-1|107.40|118.84|87.39|75.46|87.83|8.001|8.793|16.549|
|自动-2|128.15|136.24|97.17|75.01|95.23|6.827|7.490|14.702|
|自动-3|127.18|138.18|97.44|75.41|95.53|6.765|7.433|14.622|
|自动-4|126.23|138.49|96.92|75.51|95.23|6.818|7.491|14.717|

|布局（L95 → L96）|首 token 中位秒|Read 就绪中位秒|四轮总时中位秒|合并解码 tok/s|合并端到端 tok/s|
|---|---:|---:|---:|---:|---:|
|1162 / 5456|6.935 → 6.890|7.590 → 7.534|23.327 → 23.290|76.88 → 76.60|44.44 → 44.36|
|自动 1210 / 5458|6.890 → 6.822|7.587 → 7.491|14.963 → 14.710|92.82 → 93.34|40.54 → 40.27|

按各自输出和用时合并，而非算术平均四次速率。客户端只返回正文、思考流、调用和 usage；客户端核对工具及参数、停止原因、正文、提示长度、缓存和输出长度，不声称在客户端核对所有 token ID。

自动布局本轮 16 次请求的单项解码都超过 75 tok/s，最低为第二个会话的 Hello（75.01）。低驻留没有达到这个标准，第 4 个会话只有 71.46，Bash 单项 64.42。自动布局的四轮总时中位数下降，但首次冷读 8.001 秒，四个会话合并后的端到端从 40.54 略降至 40.27 tok/s。未剔除第一轮或最慢样本。

后端各会话在解码期间累计的 Engram 等待（毫秒）：低驻留 320 / 313 / 310 / 1388，自动 594 / 161 / 161 / 169。低驻留第 4 组的 Bash 与 Python 分别等了 596 和 618 ms；第 3 组为 112 和 112 ms。这里测到的是消费者等到特征就绪的墙钟时间，含宿主线程调度、提交、读盘与特征处理，不等于磁盘耗时。它也不包含预填充，不能据此解释 8 秒的首 token。下一步应分别测提交、完成和领取结果的时间点，检查尾部是否同源。

## 回归与复现

- 新的 SWA 回归在同一张图上替换位置，逐位比较绝对位置参考路径。K=1…8 各 12 个位置（含 557 行环边界、回退和跳到 182010），共 96 次。另拒绝不满 512 的历史和过短的环。注意力按整组最终输出核对，输入由固定种子生成。
- 两卡分别通过 144 个草稿 RMS 对照和 42 个 LC 对照，覆盖主机映射与设备输入、全零行、512 / 1024 / 3072、原地写、FP32 特征舍入和 1 / 3 / 5 行打包，比较打包值、缩放与未用区域。
- 主机 agent-check，127 组短验证与大批投影，144 组融合验证，40 组稠密投影，3 组 VII / AVX2，104 组 MLA 和 128 组选择及打分对照通过。原始 GGUF 专家双卡各抽 8 层，16 组 live=exact，128 组数值检查，最大相对 L2 为 0.0026072，无非有限输出。
- 分别设置 HY4_GRAPH=0 或 HY4_AGENT_VERIFY=0，Read 都返回与原版相同的完整哈希。P2P 开启和关闭时，独立会话回归均在分支恢复和回放命中 3224，预填充和验证中断后缓存清零；改动下一分块并冷重放的首个预测一致。

沿用 L83 的 ROCm、PYTHON 与 HY4_MODEL 环境。二进制 SHA-256：8b81184a1caa722281a0b650166ee8359c9d99b095c9ac8211cad27dbf245d14。原版为 9d285f8。单机串行，基准脚本内部有 GPU 锁，不要重复加锁。

~~~bash
set -eo pipefail
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_BF16_PACK=0 HY4_SERVER_STATS=1
export HY4_EXPERT_PROFILE=code HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_PIPE HY4_AGENT_PIPE HY4_BASE_SLOTS
unset HY4_CHUNK HY4_TARGET HY4_AGENT_VERIFY HY4_GRAPH HY4_PP_TURBO HY4_P2P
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
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock timeout 65s env HIP_VISIBLE_DEVICES=1 engine/target/build/check_draft_norm
for slots in 1162,5456 1210,5458; do
  HY4_BASE_SLOTS=$slots bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --cases read bash python hello 2>&1 | tee "/tmp/hy4-$slots.log"
done
HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --digest --limit 1200 --fresh --cases read read read read read read read read
for opt in HY4_GRAPH=0 HY4_AGENT_VERIFY=0; do
  env "$opt" HY4_BASE_SLOTS=1162,5456 bash scripts/agent_bench.sh --profile code --context 6200 --limit 1200 --digest --cases read
done
for p2p in 1 0; do (
  export HY4_P2P=$p2p
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
); done
"$PYTHON" -B -m engine.server.agent_bench - "$HY4_MODEL" --context 6200 --dsh-fixture > /tmp/hy4-fixture.json
~~~

Windows 侧沿用 L89 的 PowerShell 7 客户端方法，使用相同槽数的四轮日志。固定输入 SHA-256 仍为 6c57a75e53f716a5fe249e90e9e7564614c692e3ac0f29424ba0e812d4eb224a。自动布局使用默认启动器；低驻留测试只在远程环境中加 HY4_BASE_SLOTS=1162,5456。每种布局一次装载，连续启动四个独立客户端。测试结束后两个回环端口和 GPU 锁均已释放，没有常驻服务或用户配置改动。
