# L91：原生 GGUF 长提示首 token 与双卡预填充

基线 1d96826。3900X 的 12 个物理核心，RX 9070 XT + Radeon VII，Q8 KV，204800 容量，2048 行分块。保留变长热度放置、原始 GGUF 专家、FP6 骨干和 high 思考，Z0 关闭。不改路由、剪枝、思考长度、草稿、投机验收、输出校验或命中规则。所有工具结果为模拟，不执行模型输出。

## 为什么做这些改动

低驻留配置下，同一条 6198-token 无缓存 Read 的三块预填充共 246 次分段调度。临时探针测到 CPU 冷专家累计约 5.77 秒，VII 驻留专家计算约 3.34 秒。这些区间重叠，不直接相加。CPU 负载较大的分段可让 VII 帮算一部分重复使用次数较多的投影。

- 只从当前 CPU 作业的高复用前缀选择任务。由冷任务数、实际命中、VII 作业数和量化字节宽度估算余量，不看提示内容或答案。一次最多十个专家、96 个八行任务；单组至少 24 条活跃路由，合计不足 88 条不转移。该估算针对此主机，不是通用硬件保证。
- 借用两个已分配的锁页缓冲和 VII 的空闲工作区，仅临时复制原始 gate / up 字节和一份局部任务表，绝不写回源权重或修改专家归属。Q2_K、Q3_K、IQ4_XS 原格式直接展开。每 32 个通道按 CPU 的四条链做 FP32 FMA，按 8、16、4、2、1 的顺序合并。CPU 获得结果后沿用原激活、下投影和按路由序归约，Q4_K 下投影也不变。
- HIP 事件在回传后记录；同一流上的驻留投影在回传之后复用显存。主机同时处理未交给 VII 的其余任务，在 OpenMP 外等待回传。失败退出也在释放映射前排空对端流。无 P2P 时不提交辅助投影。
- 初版在设备计算阶段夹杂异步拷贝，出现 10–17 ms 级的长等待。只替换权重、回传不够，驻留元数据的传输仍会卡住。最终让 VII 从映射的锁页区按流序搬运输入、元数据和权重，沿用已有的拷贝核。独立非临时写入测试反而变慢，保持普通多核拷贝。
- 只在当前同步生成里，对已知提示的下一个完整非终结分块提前做首个 Engram 站点的查表。必须是同一个引擎、同一个绝对起点，当前分块及其前两个 token 逐 ID 一致。读任务在返回 worker 之前完成；不提前提交 KV、不跨请求保存票据。取消后改动第二块重新提交，仍需从 0 开始。
- 相邻两半都为 1024 行时，后续 Engram 站点也按前半、后半分别应用，仍先等生产者交付整块。每个半块只修改自己的流表示；第二半上传由前一半的合并同步保障，然后才能复用锁页区。非完整分块、视觉、普通解码和对照模式不走这条跨站点路径。

## 数值与调度验证

独立 HIP 测试先于生产构建。对两个设备用真实 GGUF 切片，覆盖三个实际 gate/up 类型、四种复用分布和十种网格，逐元素比较 AVX2 的 FP32 投影，含未填满的任务。以 12 个专家 455 条输入为例，VII 上最快候选按 Q2_K / Q3_K / IQ4_XS 分别为 2.784 / 1.949 / 3.933 ms，计入独立上下行拷贝则为 4.735 / 4.232 / 6.651 ms。微基准不是端到端吞吐。

真机影子版把每个开启对端协助的分段同时交给原 CPU 计算。166 个分段、172126 条活跃 CPU 路由（其中 57999 条在 VII 上参与 gate/up），中间激活、下投影和最终合并均逐位一致。用于诊断的双算时间不计入性能对照。单独加内存传输、只协助极重负载、全面协助、下一块查表和分半应用都做过开关对照。

正式版 CPU 与设备测试覆盖：1–8 路分桶、空组、96 个 Job 的上限、票据起点和所属引擎、113 行跨组尾部、512/576/2048 键的注意力和残余写越界检查。GPU 检查 --peer 单独验证三组原始类型组合的主机映射回传、所有活跃 mid、part 与最终合并，三组逐位匹配。93 组 MLA、40 组 BF16/FP8/FP6 检查通过。16 组双卡混合网格与 128 组输出检查通过，最高相对 L2 0.0026072。

正式版 HY4_PP_TRACE=1 对三块的 prepared 分别为 0 / 1 / 1，辅助了 1147 个分段内专家组、57999 条活跃路由，合计临时传输 3017801032 字节（不含原有的输入、驻留元数据及返回）。开关只调度工作，不改变 217085 条 CPU 归属的路由计数。

P2P 开启与关闭的实机回归均通过：分支重放命中 3224；在首个 2048 行完成、下一块查表已经准备好的情况下取消，改动第二块的 token 后重新发送，缓存为零；再次取消并冷重放变更后的请求，首个输出 token 相同。

## 首 token 和整轮实测

同一最终二进制 1162 / 5456，--fresh 每次零缓存，首 token 包含思考，不含约 29 秒的首次权重装载。Read 的 6198 个输入、73 个输出和工具 JSON 一致，完整输出哈希均为 561f08ba071f…（含思考和 EOS）。

|开关|次数|首 token 秒|中位秒|工具就绪中位秒|
|---|---:|---|---:|---:|
|0|4|8.202 / 7.981 / 7.949 / 8.529|8.0915|8.8050|
|1|8|7.538 / 7.337 / 7.321 / 7.999 / 7.313 / 7.361 / 7.340 / 7.331|7.3385|8.0515|

冷首 token 中位缩短 9.3%，工具就绪缩短 8.6%。冷首 token 仍未稳定低于 7 秒。

四轮为 Read / Bash / Python / Hello；下表以 L90 同配置的已验证二进制为基线。各布局内部的输入、缓存、常驻字节、完整 token SHA-256 和验证行数一致，不能跨布局比较不同回答长度的提速。

|GPU0 / VII 槽|输出|冷首 token 秒|四轮总秒|加权解码 tok/s|
|---|---:|---:|---:|---:|
|1162 / 5456|1039|8.140 → 7.475|25.973 → 25.300|70.81 → 70.67|
|1210 / 5458|610|8.101 → 7.443|16.938 → 16.274|83.83 → 84.47|

## Windows DSH 回环

使用安装版 DSH Desktop 0.4.0-rc.2 随附的 pi-ai 1.11.0 适配器，SSH 隧道两端仅绑定回环。实际 1210 / 5458，一次模型装载，四个独立会话，首轮均 0 命中，后续分别 6280 / 6376 / 6556。每次 610 个输出 token，均通过参考日志的提示和输出长度、缓存、正文及工具名与 JSON 参数检查。适配器未提供完整 token ID；不要把这项对照等同于引擎内部全量哈希检查。

|会话|冷首 token 秒|首个工具就绪秒|Read|Bash|Python|Hello|加权解码 tok/s|四轮秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1|7.508|8.295|107.93|112.71|84.98|67.21|83.36|16.513|
|2|7.897|8.642|113.98|121.73|86.61|66.49|84.72|16.739|
|3|7.396|8.140|114.24|120.07|86.62|58.18|80.97|16.574|
|4|7.343|8.094|113.22|120.37|86.55|66.71|84.68|16.227|

共 16 轮：按 Σ(输出−1)/Σ(整轮秒−首 token 秒) 为 83.41 tok/s，按 Σ输出/Σ整轮秒为 36.94 tok/s。单轮仍会慢，第三次 Hello 为 58.18 tok/s。解码差异受波动影响，不把它全部归因于新路径；本轮重点是降低冷提示首 token。

## 复现

按 L83 配置 PYTHON、HY4_MODEL 与 ROCm 路径。Agent 和服务入口已有 GPU 锁，单独运行设备测试才需要显式获取。只在激活原生 Agent、完整 2048 行 Q8 文本块时考虑新路径。设置 HY4_AGENT_PIPE=0 可全部关闭，Windows 启动脚本可单独加 -NoAgentPipe；-Baseline 同时停用其他 Agent 快速路径。

~~~bash
export HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_AGENT=1 HY4_BF16_PACK=0 HY4_SERVER_STATS=1
export HY4_EXPERT_PROFILE=code HY4_CHUNK=2048 HY4_TIMEOUT=460s
unset HY4_BACKBONE HY4_PP_TRACE HY4_PP_PROFILE HY4_PP_PIPE HY4_AGENT_PIPE HY4_BASE_SLOTS
make -C engine/target -j9 agent-check build/target build/check_mla_tile build/check_agent_device build/check_quant
make -C engine/prefill -j6 build/prefill
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock bash -ec '
  engine/target/build/check_mla_tile
  OMP_NUM_THREADS=12 OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 0-11 engine/target/build/check_agent_device --peer
  OMP_NUM_THREADS=12 OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 0-11 engine/target/build/check_agent_cold --stress
  for d in 0 1; do for l in 1 8 16 18 20 22 23 24; do engine/target/build/check_quant "$HY4_MODEL" "$l" 511 "$d"; done; done'
for slots in 1162,5456 1210,5458; do
  HY4_BASE_SLOTS=$slots bash scripts/agent_bench.sh --context 6200 --profile code --digest --limit 1200 --cases read bash python hello 2>&1 | tee "/tmp/hy4-$slots.log"
done
for pipe in 0 1; do
  HY4_BASE_SLOTS=1162,5456 HY4_AGENT_PIPE=$pipe bash scripts/agent_bench.sh --context 6200 --profile code --digest --limit 1200 --fresh --cases read read read read
done
(
  root=$PWD; model=$HY4_MODEL; target=$PWD/engine/target/build/target
  source engine/server/launch.sh
  run_worker "$python" -B scripts/check_agent_session.py "$target" "$model"
)
~~~

将 HY4_P2P=0 导出后可以重复会话测试，检查不使用辅助投影的回退路径。HY4_PP_TRACE=1 单独用于查看每个块的 prepared（复用了几次已完成的下一站查表）、gate_groups、gate_hits、gate_bytes（临时权重、任务表和结果总字节），会插入同步，不能用它报告正式速度。

Desktop 使用 L89 的导出和客户端命令。真实调用在 Windows 的已安装客户端执行，经 127.0.0.1 端口和 SSH 转发，不写入用户配置或替换当前模型。不同回放使用不同会话 ID。
