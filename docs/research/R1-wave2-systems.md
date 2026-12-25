# R1 Wave 2 · Zen 2 INT4、Qwen 参考仓复用与 Hy4.1 视觉/服务合同

> 2026-12-25 CST · `hy4-infra` Wave 1：`main@264aaeb`，[R1 Wave 1](R1-web-systems.md)。本轮只读 `oak-direct` 的 CPU/缓存拓扑、模型文件头、小块权重和参考仓源码；本地 CPU 做格式、模板和纯 parser 对拍。**零 GPU 命令、零远端构建/写盘，未测 tok/s、DDR 带宽或整模型 parity。** 研究开始时 Scoreboard 仍是 baseline pending，Graveyard/本仓 ledger 无条目。模型以 [腾讯 INT4 固定 revision][cfg] `511b3709fccd1889fbc2f5abb8b957fbdbaf1872` 为准；不采用章程的旧 10 DSA/32 SWA 与专家容量估算。

## 0. 决策摘要

| 决策 | 证据与限制 |
|---|---|
| **先做 canonical W4A16 参考，再做 AVX2 W4×Q8，对比不重排/重排。** | CT 是 offset-binary INT4 (`u−8`)、权重组 128、BF16 scale。保持 4-bit 的 `8×4` 试验重排已对真实切片通过字节往返与整数对拍；没有证明 Zen 2 实际加速。若现路径已吃满 DDR，等字节重排不能凭空带来 2–3×。 |
| **四个 CCX 是四个 16 MiB L3 域，不能当统一 64 MiB。** | 本机 12C/24T，AVX2/FMA/F16C，无 AVX-512/VNNI；初始按物理核固定工作池、优先局部复用，先测不预取，再用计数和耗时挑预取距离。 |
| **Qwen 只借独立机制，不带模型语义。** | 有界 I/O、事件/槽生命周期、arena 与 SSE/UTF-8 外壳值得借；Q8 行距、HC 数学、QSA 页裁剪、等容量分片、ChatML/工具标记必须替换。复制源码前确认授权。 |
| **ViT 使用学习绝对位置，当前权重不启用视觉 2D RoPE；语言主干仍做三轴 MRoPE。** | 确认 441 个 BF16 视觉张量；merger 为每个合并行附 newline embedding，processor 扩展的 pad token 与视觉行一一对应。文档标注的模型/processor 尺寸参数不能混用。 |
| **协议以固定模板和解析器行为为准。** | 模板默认 `high`；API 历史 tool `arguments` 需 JSON 对象归一化后交给模板。实测模板没有拦住 system 图/视频，Wave 1 那句话应撤回；若产品只允许 user 角色附媒体，必须在请求入口校验。 |

## 1. Ryzen 9 3900X：INT4-g128 直接读取、重排和验证

### 1.1 实物边界与可转用源码

只读 `/proc/cpuinfo` 与 `/sys/devices/system/cpu/cpu*/cache/index*`：`AuthenticAMD` family 23 / model 113，Ryzen 9 3900X；一 NUMA node。每物理核 L1D 32 KiB、L2 512 KiB，line 64 B；四个 L3 的 `shared_cpu_list` 分别是 `0-2,12-14`、`3-5,15-17`、`6-8,18-20`、`9-11,21-23`，每个 **16 MiB**。线程 `i` 与 `i+12` 为 SMT sibling（见本次读取，部署时重探测可用 cpuset）。`MemAvailable` 当时约 55.22 GiB，只是快照。没有测有载时钟、实际 DDR 档位或频宽，不把 DDR4-3200 的双通道理论 51.2 GB/s 当本机数字。[AMD GPUOpen CPU guide][amdguide] · [本机 Wave 1 工件账](R1-web-systems.md)

| 粒度 / 入口 | 可借 | 不可套用 |
|---|---|---|
| **llama.cpp** `ggml/src/ggml-cpu/arch/x86/quants.c`：[解包与点积 L87–133][ggunpack]、[Q4_0×Q8_0 L783–825][ggq4] | 16 B 解低/高 nibble，`vpsignb(w,w)` 取绝对值，`vpsignb(a,w)` 转移符号，AVX2 `vpmaddubsw → vpmaddwd(ones) → vcvtdq2ps → scale/FMA`。 | GGML Q4_0 是 32 项 + FP16 block scale、半块 nibble 顺序；不能把 raw CT 行映射为 `block_q4_0`，也不能按原路径假定 `a=-128` 可取反。 |
| **ik_llama.cpp** `iqk_gemm_legacy_quants.cpp`：[8 行计算 L1062–1104][ik8]、[装载/复用 L1106–1191][ik8load] | `mul_mat_q4_0_r8_q8_2_avx2` 的 8 输出行 SIMD lane、4 个连续激活字节广播，unsigned nibble 点积后用激活块和校正 `−8`；先解包权重再循环 `nrc_y`。 | `r8`/Q8_2 辅助和、量化块 ABI 是 GGML 私有；[K-quant L702–812][ikk] 另有 scale/min，不能读 CT BF16 scale 来替换。 |
| **KT-Kernel** [PR #2175][ktpr]，已于 2026-08-28 合并；[MXFP4 解码/激活布局][ktlut]、[1/4-token 计算及预取][kt4] | 两个 256-bit `vpshufb` LUT 产生 BF16 位型；`unpack(zero,u16)` 向量展开为 FP32；激活先转到解码天然顺序，4 个 token 共享一次解码；下一输出行预取 `0/64/128/192`。 | 它处理 **MXFP4 E2M1、group 32**，该路径把 scale 作为 FP32 使用（不是 CT INT4）；`m*k ≤ 4<<20` 才走 fast path。作者的双 EPYC 7452 / DeepSeek-V4-Flash 实测 `m=1` 989→440 µs（2.25×）是相对其旧 shuffle-heavy kernel；该 PR 的 65K 端到端 18.4→29.5 tok/s 也不是本机。不要把 2.25× 写进本项目收益预期。 |

**Zen 2 独立指令证据。** uops.info 的 YMM 寄存器微基准中 `vpshufb` ≈0.5 cycles/insn、latency 1（FP1/2）；`vpmaddubsw` ≈1 cycle、latency 4，`vpmaddwd` ≈1 cycle、实测 latency 3（两者同 FP0）；`vpsignb` ≈0.5 cycle、latency 1（FP0/3）。因此不能按两个独立端口把两个 madd 吞吐相乘；尽量减少跨 lane 权重 shuffle 和 `maddwd` 次数并避免寄存器 spill。这些不是加载、流式 cache miss 或整 kernel 指令计数。[PSHUFB][uShuf] · [PMADDUBSW][uMub] · [PMADDWD][uMwd] · [PSIGNB][uSign]

### 1.2 Canonical 读法、FP 基线及 INT8 快路径

以下 `T=1/8` 指同一专家收到的 token 数；`K_in=1536` 是内积长度，不混叫 K。每矩阵自有输入/输出：gate/up 共享同一个 latent 输入；down 的输入是专家自己的 `SiLU(clamp_gate) ⊙ clamp_up`。真实专家三矩阵 **3,538,944 B packed + 110,592 B BF16 scales = 3,649,536 B**（3.4805 MiB）。每 `[out,1536]` 原始权重行 768 B（12 个 64 B group），scale 行 24 B；gate/up 融合的前/后各 1536 行，不以 block-interleave 猜语义。[CT pack 位布局][ctpack] · [固定 index][idx]

- **解包合同。** 相邻输入 `2j,2j+1` 依次是字节的低/高 nibble，`u∈[0,15]`，`q=u−8`，`w=s_w[o, floor(k/128)]·q`。AVX2 从 `_mm256_loadu_si256` 开始，低 nibble `&0x0f`、高 nibble `srli_epi16(...,4) & 0x0f`（后一个 mask 不能省）；`vpshufb` 只在各 128-bit lane 内做索引。直接用 `unpacklo/hi_epi8` 时明确合并顺序；更简单的第一版本让**激活**以 even/odd 顺序存两个数组，匹配解码结果，勿为每一个权重做全宽重排。一个本机真实 down-plane 起点 `248` B（mod64=56），不要因每组 64 B 就用 aligned load。
- **W4×FP32/BF16 参考。** 约定 FP32 reference `y_o=Σ_g s_w[o,g]·Σ_{k∈g} q[o,k]·x[k]`，组内 FP32 accumulate，或用显式 FP32 `W` 作 oracle。`q` 扩成 i32→FP32；BF16 activation/scale 是将 uint16 放到 FP32 高 16 位（`vpmovzxwd` + shift，或经验证的 `unpack(zero,u16)`），**不是 F16C 的 FP16 转换**。把 BF16 输入一次展开，然后 gate/up、多个 routed expert 重用；down 重新处理。`mul` 还是 FMA、先把权重舍入 BF16 还是在组积后乘 scale，均可能改变末位：保留标量 FP32 oracle，分别报误差。W4A16/BF16 并不承诺复现发布配置的动态 FP8 activation 路径。
- **W4×Q8（候选非等价精度路径）**：按 token（或独立试验每 token×g128）取 `a_s=maxabs(x)/127`，`a=clip(round_nearest_even(x/a_s),−127,127)`；全零产生零，非有限输入按选定 oracle 报错/走 FP reference。不同输入 scale 时在各组内独立收尾。量化和 `Σ_g a` 辅助和对同一个 latent 输入只做一次，down 按 expert×token 重做。计算 `D[o,t,g]=Σ u·a − 8·Σ a`，最终 `y[o,t]=Σ_g s_w[o,g]·a_s[t,g]·D[o,t,g]`。**先在 i32 中按组扣偏移，再乘该组 scale**。不能把整行的校正放到 scale 之后；也不能对 offset nibble 直接做有符号点积。
- **无 VNNI 数值边界。** `vpmaddubsw(u,a)`：u 必须是 unsigned 第一个操作数，a 是 signed 第二个操作数，相邻两乘积的饱和上界 `2×15×128=3840`。8 次这种 pair 和可存在 i16（`30720<32767`），第 9 次理论已溢；随后 `vpmaddwd(...,ones)` 扩到 i32 累加。对一行两个 32-byte register 分平面，不同 scale 的组绝不共用未归约的累加。`vpsignb(q,q)` / `vpsignb(a,q)` 的符号转移变体要戒 `a=-128`（按字节取反仍是 -128）；上述 offset 校正路径对完整 INT8 `[-128,127]` 仍安全。可用 `0xf*−128` 等极值判别宽化是否太迟。

### 1.3 仅在有收益时启用的无损 `r8` 布局

**先测 A（canonical 行 + activation 重排）再测 B（r8 sidecar）**，不要把“最优 SIMD 布局”和“换了量化法”的收益混到一起。每矩阵以 8 行组 `rb`、每 128 列组 `g`、每 4 列小组 `j`：`P[rb,g,j,r,0..1] = disk_byte[8*rb+r,64*g+2*j+(0..1)]`；`S[rb,g,r] = BF16_bits[8*rb+r,g]`。行 tile 有 512 B weights + 16 B scales / g，scale 独立平面方便 weight 对齐；所有这份专家矩阵的行数/列数整除，无需 padding。每个 `j` 一次读 16 B，低/高 nibble 后用两个 128-bit `unpack` 合成 32 个 `u`（每四项一输出行），`a[4j:4j+4]` 四字节广播，`maddubs` / `maddwd` 后 8 个 i32 lanes 对应 8 行；每 8 个 `j` 宽化一次。`T=8` 优先试 2/4-token 内层复用与 split-T8，保留 `T=1` 特化，不因 16 个 YMM 寄存器不足把 accumulator 落回栈；用 objdump/编译输出核对 native AVX2，不启用 AVX512/AVX-VNNI。

- **验证过什么。** 从 layer 1/expert 0 的 gate、up、down 各取连续 8 个输出行（gate 起 0，up 起 1536，down 起 0），每组 6144 B packed + 192 B scale = **6336 B**。复现坐标（packed/scale 的绝对文件偏移，单位 B）：`model-00107-of-00132.safetensors` 的 gate `256/1207959808`、up `1179904/1207996672`；`model-00114-of-00132.safetensors` 的 down `248/603980024`。NumPy 先用 word little-endian 解码，再独立用 byte transpose 逆变换。真实切片全部 round-trip 一字不变，`T=1/8` 的每个 group 整数结果分别与直接 signed 点积一致；`k=127/128`、零激活、`u∈{0,15}` 与 `a∈{-128,-127,0,127}` 通过；漏 offset 或错用组 scale 的对照失败。此为**算法/布局仿真，不是执行 AVX2 指令或模型 parity**。
- **“零额外 RAM”的准确限定。** 4-bit weights 和 BF16 scales 的**常驻 payload** 是等字节替换，不是零 scratch、零页缓存或零磁盘增量。用极小有界转换工作集离线写 SSD sidecar（原工件只读），填 revision、行序、logical dims、g128、dtype/version、对齐和互逆检验信息；根据 L1 的 tier plan，CPU expert **只**常驻被选的表示，GPU 原布局用其自己的加载路径。不要同时常驻 canonical 与 repacked 全量，也不要做全量 BF16 解包。若要按次迁移先按缓冲高水位测 RSS/PSS 和 page-cache 波动，repack header、对齐内缝和格式副本分别记账；无法兑现预算则维持 canonical。

### 1.4 CCX 工作分配、prefetch 与 2–3× 的判定

- **线程布局。** 先 `1/3/6/12` 物理核，启用 SMT 的 `24` 单列；以 `sched_setaffinity` 探测/固定并按 4 个 L3 建小队列。优先以一个 expert 或不重叠的输出行带为所有权，独占输出 cacheline；`T>1` 按 expert 聚合法复用 weight，尽量在同 CCX 跟着工作，不在 CCX 间迁移同一 weight tile。每 CCX 四个整专家约 13.92 MiB，未计激活或其它状态；一层活跃数不保证均分，不把它作为缓存保留上限。尝试 `32/64/128` 连续输出行 tile（canonical 每矩阵 64 行约 48 KiB + scales），优先保证指针单调和激活组局部；少数冷专家可以按输出行切分，避免一个队列空转。复用 worker/barrier，不每层创建线程或假设 4 个 NUMA nodes。跨线程 router 加权汇总用明确顺序，对拍 latent 和 `W_post`。
- **预取不是默认开。** 对已在 RAM 且连续的权重先靠硬件；比较 `off/T0` 以及低优先级 hint，按 64 B 线的 `2/4/8/16` 或 `1/2` 个输出行做候选。scale 与 activation 小流单独看。按实际 routed expert 指针发有限 prefetch，避免错误猜测下一层稀疏路由；不向 SSD miss 许诺“CPU 预取”，也不以 prefetch 指令数替代读流量。分别测 L2/CCX 热、跨 CCX、超 LLC 本地 DRAM、同 GPU/SSD I/O 压力四档。测前先确认计数器可用；`perf` `cycles/instructions`、cache misses 与 Data Fabric/IMC 可用的读计数分开报，generic `cache-misses` 不等于 DDR bytes。[AMD GPUOpen 对 streaming/stride 和软件预取的建议][amdguide]
- **带宽账。** 全无 GPU hit 时，16×41 个专家约 **2.394 GB/目标 token**（40 GB/s 纯 DDR 上界约 **16.7 tok/s**）；若在 GPU 置 18 GiB、均匀路由且余下专家都在 RAM，则期望 **1.790 GB/目标 token**，同假设约 **22.3 tok/s**。但这要让 **53.35 GiB 专家**驻主存，相对 55.22 GiB 快照只留约 **1.87 GiB** 给尚未常驻的其它 payload/scratch；因此这只是带宽情景，不是可直接部署的容量方案。不同层 hot-set、I/O、同步、ANN/KV、HT 和实际频率均未纳入；不是实测。`T_batch=8` 并不代表每专家 8 个 token：均匀独立基线 `U(8)=512·[1−(1−16/512)^8]≈114.84` unique experts / 层，128 routes 的理论字节复用只有约 **1.115×**；只有 trace 显示实质重叠时才值得扩大每专家 T。应记录 `hist(n_e)`,`U(T)`, CPU hit、SSD miss 及每 accepted target token 的 DRAM/PCIe 字节。
- **判定门槛。** 在同 repack/原始字节、同 activation 精度、线程与 route trace 下，跑 `canonical scalar/FP32 → canonical vector → activation-reordered vector → r8`；再独立切 `FP32/BF16 vs Q8`。单步时间下界 `t_step≥max(B_DRAM/BW_measured, t_compute)`；不能重叠的关键路径费用另计。如果旧路径已被不变的 DRAM 时间占了可独立分解总耗时的 80%，即使其它部分免费也只有约 1.25×；2× 需证明旧路径至少有足够的解码/同步开销可消，或真实物理字节下降。**晋级建议**：DRAM 工作集下预热后配对/交错比较，记录 `ns/row`、有效 GB/s、实际字节/峰值 RAM、P50/P95 与 parity；候选 sidecar 未稳定带来至少约 10% 的实际 lane 收益就先不上。Q8 必须另过中间层、router/top-k、logits/greedy 与 DFly accepted-prefix 校验，不能用上述整数证明替代。

## 2. `qwen4-infra2/main@69bc2b04`：复用清单与停止线

远端 `/mnt/z/aiproject/qwen4-infra2/main` 的 `HEAD` 与 `main` 均核对为 `69bc2b04ee8c5342b1a8de47e929290e55370ca1`；通过只读 SSH / `git ls-tree` / `git show` 审查。下面 `engine/...:line` **是该远端提交的路径**，不是本仓已移植文件。没有执行参考仓测试，也没有启动旧服务。固定树未发现仓级 `LICENSE/COPYING/NOTICE`；`engine/server/qwen35_ranges.inc:1–19` 的 llama.cpp 派生数据 MIT notice 不为其它代码授权，因此**下表“可借”指接口、思路或已获授权的复制**。

| 入口 | 可借的机制 | Hy4.1 必须重做或禁用 |
|---|---|---|
| `engine/core/tp2_comm.hpp:9–71`；`tp2_comm.hip:53–79,174–259,332–350,395–442,477–541` | 两槽 mailbox 的 epoch/所有权、system-scope acquire/release、配对 stream 与失败时停止消费。 | fast `finish_experts`/EP8 注入依赖 Qwen 2048 维、每 rank 9 槽、FP16 高低平面和四流形状。不能假设 Radeon VII 好用。**基线**选 owner GPU，经 host-pinned slot 传不透明 payload：`D2H → 源完成 → H2D → 目标完成`；不依赖跨设备 event wait 或 coherent mapped spin。验双方向、尾部、超时、重复使用和槽位回收后再测 mailbox。Hy 四路 BF16 层交界为 24 KiB/token，优先少数边界而非无 P2P 逐层同步。 |
| `engine/core/engram_ssd_q8.hpp:7–35`；`engram_ssd_q8.cpp:20–66,90–127,168–213,269–284,304–362,474–481`；`core/gguf_reader.cpp:143–157` | `pread` short read/EINTR、lookahead/候选祖先和批内去重、工作队列；参考 `test_pi_agent.cpp:112–131` 的取消后串批检查。 | Qwen `PleHash`、单层 Q8_0（四块 / 136 B）+ 128 维和外置 GGUF 基址 192 均错；Hy 是四张 safetensors BF16 96×2=192 B 行，实际基址 152 B，要按层号/vocab map/prime/hash + 64-bit offset 寻址，不能借 EOS 补历史。不能按“合并范围 ≤4KiB”判断同一物理页。`discard_pending()` 只清调用者状态，旧排队工作仍可抢占 worker；加 cancel 标记、outstanding 上限，已发 I/O 等完成后再还 buffer。不要移植整表 RAM preload。 |
| `engine/runtime/ops_hc.hip:21–75,150–202,424–429,446–504`；`model_state.cpp:130–139` | 分阶段 scratch 复用、归约顺序测试、按编译架构分派。 | Qwen D=2048、逐流 RMS、`8192→260` 低秩/瓶颈和矩阵混合不同。Hy 四流 `3072`，flatten RMS 后 `F[8,12288]` 得独立前后门，identity residual + 独立 head；不能抄 Qwen 的 SiLU/Q8 或把无 `gfx1201` 计算体的 WMMA 当 `gfx906` fallback。 |
| `engine/runtime/index_pages.hpp:3–64,68–134`；`ops_qsa.hip:181–279,673–690,965–1061,1194–1219` | 残 0..3 token 跨 batch；候选只读可见祖先；提交/回滚维护占用和页水位；近似候选若启用须重打分。 | Qwen 四 token **Q8 均值**、4 个无权 ReLU heads；页裁剪的 128 行/页、Wave32 和 512 个见证点依赖这些条件。Hy 用 gated pool + APE、组首 RoPE、16 头权重、真实页槽位；固定当期槽位 = ≤511 个历史完整组 + 本组因果前缀。`t=2048`（0-based）Hy 最多 **2045** 个有效槽，原 Qwen 对照为 2049，不能沿用原阈值/证明。先用密集 selector oracle 和提交/回滚 fixture。 |
| `engine/core/vram_planner.hpp:7–35`；`vram_planner.cpp:11–46,51–109,112–137` | arena 对齐和逐设备容量检查、失败回收、用途账和抽查结构。 | 固定 `qwen4exp`/`dflash` GGUF、41 blocks、256 专家按 102/154、每卡固定 `15.2 GB` 与 GPU0 的 `5.44 GB` KV / `0.32 GB` index 不适用。读取 Hy headers 布局、42 层（41 MoE）×512 experts、量化/scale 绑定，分别核算 owner GPU + CPU/SSD/峰值 scratch；首尾字节抽查不是完整校验。 |
| `engine/server/http.hpp:6–25`、`http.cpp:35–79,111–179`、`utf8.hpp:13–65`、`main.cpp:118–192,225–288,330–362` | Socket RAII、短写和半关闭处理、SSE role/delta/finish/usage/DONE，按响应存 UTF-8 不完整尾部。可借 `test_http.py:78–99` / `test_utf8.py:55–72` 框架。 | 原服务单连接串行 HTTP/1.1；chunked/100 Continue 不是所有模式都有，legacy 与 Agent 截断语义不同。将传输分离并验证每条流的首包/终止/取消，缓存发布仅限已提交状态。缓存恢复必须连同 MRoPE offset、IndexPool tail、Engram 历史和媒体内容/网格。参照 `runtime/prefix_cache.hpp:31–60`，勿照搬身份键和复用条件。 |
| `engine/server/mix_bpe.hpp:19–24,67–76`、`prompt.hpp:25–75`、`agent_stream.hpp:48–88`、`agent_protocol.cpp:139–178,206–245,295–352`、`runtime/turbo_session.cpp:454–462` | JSON schema 外壳、事件次序及 `test_pi_agent.cpp:59–98`/`test_pi_agent.py:155–262` 的流程结构。 | `MixBPE` 锁定 Qwen35 预切/词表、ChatML、2048 image rows、裸 `<think>` 与 Qwen XML/JSON 工具回退和固定 EOS。`--mock` 仍读取 Qwen 工件；old Agent 实际 greedy（允许的 `temperature` 不等于执行采样），`required` 提示词不是强制结构。重建 tokenizer、模板和 Hy parser 金样，不移植生成参数/模板。 |

**优先搬运顺序**：L1 先按模型无关的 descriptor 切开 `read_at`、队列和 arena，K/V/index 事务及 peer handoff 分成可验证接口；L2 新写 Hy iHC/IndexPool 数学、只借归约和生命周期方案；服务 lane 先用模型无关 mock 跑 HTTP 和 UTF-8，再接 Hy tokenizer、媒体与解析器。旧工程的性能/成功测试不等于 Hy4.1 运行时结论。

## 3. Hy4.1 ViT：从像素到语言主干的固定合同

证据分三层：本机 INT4 视觉文件头 / 固定模型文件；腾讯与 HF 作者的 [Transformers PR #50903][hfpr]（原目标 Hy4-flash，snapshot `aac86b4…`）；[SGLang Day-0 PR][sgpr] head `fcde9ef…` 与 [vLLM Flash wrapper][vvflash] snapshot `a29e776…`。后两者均将 Flash 视觉塔接到 HYV4-VL 公用实现。**本轮未加载塔或运行像素 kernel**；下文区分源码的数学、加载与几何，以及 GPU 库实际 rounding 待对拍的边界。[config][cfg] · [processor config][pcfg]

### 3.1 预处理与对齐：不要套 Qwen 的 merge-block patch 顺序

1. **图像**：用 `processor_config.json.image_processor`，RGB 三通道，先 resize，再乘 `1/255` 并以各通道 mean=std=0.5 归一化（等价 `x/127.5−1`，实现舍入按同版本 TorchVision）。默认 `min_pixels=4096`、`max_pixels=4194304` 是**面积**，factor=`16×2=32`。先 `h'=round(H/32)·32,w'=round(W/32)·32`（Python ties-to-even）；若超预算，`β=sqrt(H·W/max_pixels)`，按 `floor(H/(32β))` / `floor(W/(32β))` 再乘 32、各不低于 32；若低于 min，`β=sqrt(min_pixels/(H·W))` 用 `ceil(Hβ/32)` 等。服务代码还拒绝非正维度、长短比 >200 和圆整后仍超上限；**别把它改成固定 512/2048 resize、正方形 letterbox 或长边 clamp**。`resample=1` 虽是 PIL LANCZOS 的编号，HF PR 显式强制 BICUBIC，SGLang/vLLM 将该枚举映射 BICUBIC；TorchVision resize 默认 antialias=True。图像解码/EXIF/alpha 的媒体入口差异需拿固定输入逐像素对拍。[SGLang resize/patchify L48–187][sgproc] · [vLLM processor][vproc] · [HF 图像处理 L58–209][hfimg] · [TorchVision backend L234–287][hfbackend]
2. **Patchify**：`pixel_values[Σ(T·h·w),768]`，`grid_thw=[T,h,w]` 的 `h=H'/16,w=W'/16`（还没做 projector merge）。每帧行优先 `t,r,c`，patch 向量 `[RGB channel, p_y, p_x]`，索引 `((t·h+r)·w+c)` 和 `((ch·16+dy)·16+dx)`。不要排成 `[2×2 merge block,block内 patch]`。多媒体按请求顺序拼 patch，保留 grid 指针。验证非正方形、横/纵平铺彩块，等形组 batch 后必须恢复原图顺序。
3. **视频**（部署专用接口，不把 HF `replace_video_token` 简化实现当 serving 协议）：公开 processor 预解码模式 `do_sample_frames=false`；默认 `fps=2` 是采样请求参数，不是把每条视频强制重采样两次。SGLang `VideoDecoderWrapper` 路径会先确定 indices 再传 `do_sample_frames=false`，sample N 默认按 `floor(total/source_fps·fps)`、min2/max2048 且不超过总帧；用 `s=(total−1)/N`，第 i 个 index 为两端 `round(i·s)` / `round((i+1)·s)` 的整数中点并截到 `total−1`。已经抽好的 frames 输入不能再抽一次。[SGLang video sampler L296–323][sgproc] · [SGLang server MM L257–275][sgmm]
4. **视频尺寸/时间**：固定 processor 的 clip budget `61,440,000` px，timestamp 保留 `1000+6T`，processor 的 `video_max_image_size=1024`（不要把 vision config 的 `768` 当部署 processor 默认覆盖）。原生 `adaptive_resize` 取 `f=32`,`u=floor(H·W/f²)+floor(max(H,W)/f)`，`b=max(1,floor(max_pixels/f²)−reserve−tokens_per_frame·T)`，`scale=min(1,sqrt(b/(u·T)),max_image_size/sqrt(H·W))`，两边按 `floor` 到 32、至少 32，另检查最终 clip 面积。锁定运行时 kwargs；等价性以实际读出的 indices/grid 为准。视频用同样 RGB/BICUBIC/归一化，T 帧按顺序 patchify；本份 `temporal_patch_size=spatial_patch_size=1`，无时/空额外压缩。时间戳默认 `offset+frame_index/source_fps`，若明确给 `second_per_grid_t`，用 `offset+i·interval`。文本格式 `<{time:.1f} seconds>` 不加 tokenizer special tokens。不要用 ViT 的帧序号代替展示时间戳。[SGLang video preprocess L202–233、L325–395、L624–695][sgproc] · [vLLM video interval adapter][vprep]

### 3.2 27 层、位置插值、每图/帧注意力与 merger

| 阶段 | 张量与算术（本机 safetensors + pinned 源码） |
|---|---|
| **Patch conv** | `vit.embeddings.patch_embedding.weight` BF16 `[1152,3,16,16]`，bias `[1152]`；stride=16，可将单 patch 写成 `b + W·patch768`。Torch 参照先按 Conv dtype cast。 |
| **学习绝对位置** | `position_embedding.weight [16385,1152]`（BF16 落盘，原生 loader 可用 FP32 table），**丢第 0 行，不给序列额外 CLS**；`weight[1:] → [1,128,128,1152] → FP32 NCHW`，`interpolate(mode="bilinear",align_corners=False,scale_factor=((h+0.1)/128,(w+0.1)/128))`，恢复 row-major、cast 到 patch dtype 再加；每帧重复一张 H/W 表。不能把 `scale_factor` 换 `size=(h,w)` 或删 `+0.1` 后宣称采样坐标相同。 |
| **每层 block** | `X′=X+O(softmax(QKᵀ/√72)V)`，Q/K/V 来自 **带 affine 和均值中心化的 LayerNorm(X, ε=1e−5)** 再接有 bias 的线性；16 头、每头 72 维，Q/K/V/O raw shape `[1152,1152]`，无 GQA、sink、gate。`X_next=X′+W₂·GELU(W₁·LN(X′)+b₁)+b₂`，GELU `x(1+erf(x/√2))/2`，W₁ `[4304,1152]`、W₂ `[1152,4304]`。无额外全塔初始/结束 LayerNorm；`remove_prenorm` 不表示删除上述 block 内两次 LN。 |
| **遮罩/打包** | 非因果，但**只在同一图/同一帧**内做全注意力。`cu_seqlens=cumsum([0,h*w,…])`（视频每帧一个段），不让另一图或另一帧的 patch 参与。`packed_seq_alignment=128` 不是用户 token padding 合同；`attention_backend=hf_align_sdpa` 是工件配置项，不等于选定 serving 后端一定走同名 kernel。 |
| **projector / newline** | 对每个 patch 先 `RMSNorm(X; γ, ε=1e−5)`，把 `[T,h,w,1152]` 布局转 NCHW。`proj.0` bias + Conv2d `[4608,1152,2,2]` stride=2 → **GELU** → `proj.2` bias + Conv2d `[3072,4608,1,1]`。`vit.perceive.norm.weight [1152]` 和 `image_newline [3072]` 真实存在；每个合并行末拼同一个 newline 3072 向量；**不是 `120121` 的文本 embedding**。`cat_extra_token=0`，无线性 projector 之后的额外 RMS 或视觉 start/end 向量。 |

本机只读：14 个包含视觉张量的 shard，`vit.*` 恰 **441 个 BF16 / 933,258,720 B**（patch+position 39,522,816、27 blocks 822,933,216、merger 70,802,688）。已对本地与固定发布版 `processor_config.json`、`tokenizer_config.json`、`tokenizer.json` 做 SHA-256 比对，三者逐个一致；没有读取全部视觉权重 payload。[SGLang 视觉塔 L61–105、L140–365][sgvit] · [vLLM 视觉塔 L39–192、L193–285][vvit] · [HF ViT L877–1182][hfvit]

**不启用视觉 2D RoPE。** INT4 `vision_config` **没有 `use_2d_rope`**；原生 vLLM/SGLang 该字段默认为 `false`，开关只在为真时构造视觉 Q/K rotary。只看到 `rope_2d_percent=1`、`rope_2d_theta=10000` 不能激活；HF PR 的视觉 forward 也未做 RoPE。仅用于其他明确启用 2D 的工件：以 `(r,c)` 取 H/W 行优先坐标（每帧复用），`head=72, partial_rotary_factor=.5 → 36`，每轴 18 个频率 `10000^(−2j/36), j=0..17`；拼 `[H phases 18,W phases 18]`，对 **72 维** Q/K 用 NeoX half pairing `(j,j+36)` 旋转，不转 V。这是原生源码可选支路，不给本工件打开。[SGLang vision config L217–281][sgvcfg] · [vLLM vision config][vvcfg] · [vLLM optional rotary L313–349][vvit] · [频率/NeoX 实现][vrotb] [apply][vrotc]

### 3.3 语言主干 MRoPE、占位与显存约束

- **图像** `[IMG_START,IMG_PAD,IMG_END]` 先由模板输出，其中 pad 替换为 `R·C` 个 **相同 IMG_PAD ID**，`R=h/2,C=w/2+1`（+1 含 newline）。视觉向量只覆盖 pad 位置，不覆盖边界 token，pad 数必须严格等于视觉 rows。**视频** 外层保留 `[VID_START,…,VID_END]`，内部每帧 `timestamp文本 + IMG_START + VID_PAD×(R·C) + IMG_END`；时间戳和边界由文本词表嵌入，不消耗 ViT features。对比 HF PR 的 `replace_video_token` 只是 `VID_PAD×T·R·C`，缺 native timestamp/frame wrapper；两条路径分开验收。模型端 padded vision 存真正的内容 identity，缓存不能只按 IMG_PAD IDs 命中。[模板][chat] · [SGLang replacement L567–594][sgproc] · [HF Flash processor L43–77][hfproc] · [HF scatter/mask L1516–1568][hfmodel]
- **语言 MRoPE**：非媒体位置三轴同一个游标 `p`（每个文本 token 加 1）。每帧从 `b` 开始，特征 `(r,c)` 位置是 `(T,H,W)=(b,b+r,b+c)`，包括末列 newline；累加 `max(R,C)`，其后边界、时间戳和非媒体 token 逐字累加；下帧再应用同样规则，不把 timestamp 秒数映射为 T id。请求状态保留 `delta=max(pos)+1−有效 token 数` 供续跑，**逻辑位置不替代 KV 物理 slot**。文本 rotary 64 维 32 对，`ω_j=θ^(−2j/64)`；在 `[12,10,10]` 重组规则下，`j%3=1 且 j<30` 取 H，`j%3=2 且 j<30` 取 W，其余 T。先按 `(2j,2j+1)` 旋转，不用视觉支路的 NeoX half；DSA `θ=10^7`、SWA `10^4`。[SGLang MM positions L36–124][sgmm] · [vLLM MM positions L261–352][vvbase] · [HF Flash positions/rotary L127–152、425–463、1344–1499、1571–1618][hfmodel]
- **可交给视觉 lane 的金样。** 64×96 输入为 `[1,4,6]`、24 patches、`2×4=8` media rows；512×768 → `[1,32,48]`、1536 patches、400 rows；2048² → 16384 patches、4096 个合并像素节点，实际给 LLM **4160** features（不含两个外边界）。`img_max_token_num=4096` 不是含 newline 的上限。`[text,IMG_START,IMG_PAD×8,IMG_END,text]`：第一个特征 `(2,2,2)`、最后一个 `(2,3,5)`，`IMG_END=(6,6,6)`，末 token `(7,7,7)`，delta `−4`。已执行 pinned SGLang 几何函数的 CPU 切片（NumPy Tensor shim）：6 个真实配置 resize 用例、两帧 48×768 row 顺序、单图 positions、带 bridge 的两帧、错误 grid/pad 数拒绝通过；未执行 TorchVision 插值、任何 ViT 数值前向或原生视频解码。
- **GPU 后续验收**：最小非方形/图像棋盘 → 两图跨 attention 段 → 单/双帧不同 timestamp → chunked prefill/恢复。固定媒体 bytes 和 processor args，比 `pixel_values`、单 patch conv+pos、block 0、block 26 及带 newline 的 `[rows,3072]`，最后对比 scatter、后续文本 logits 和 MRoPE cache delta。顶格单帧若天真物化 `16×16384²` BF16 attention logits，仅该矩阵 **8 GiB**；这是内存推算，不是 SDPA 使用量。先小图及 tiled/分段 attention，不以 1M 上下文或 2048² 规格默认承诺 SLA。

## 4. `hy_v4` / `hunyuan`：原始模板、工具输出与 SSE

### 4.1 固定字面量、模板和请求边界

下面标记的 ID 由 pinned `tokenizer.json` **全文件**读取，再用 Rust tokenizer `encode(..., add_special_tokens=False)` 验证每个都恰是一个 token。全角 `｜`、`▁` 与普通 ASCII `|`、`_` 不可混；`<tool_sep>` 不是本词表的分隔标记。[tokenizer][tok] · [tokenizer_config][tokc] · [chat_template.jinja][chat] · [generation config][gen]

| 标记 | ID / tokenizer 是否 special |
|---|---|
| `<｜hy_start:opensource｜>` / `<｜hy_middle:opensource｜>` / `<｜hy_end:opensource｜>` / `<｜hy_pad:opensource｜>` | 120000 / 120001 / 120025 / 120002，均是 |
| `<think:opensource>` / `</think:opensource>` | 120029 / 120030，均**不是** |
| `<tool_call:opensource>` / `</tool_call:opensource>`；`<tool_calls:opensource>` / `</tool_calls:opensource>` | 120033 / 120034；120035 / 120036，均不是 |
| `<tool_response:opensource>` / `</tool_response:opensource>`；`<｜reasoning_mode:opensource｜>` | 120037 / 120038；120039，均是 |
| `<arg_key:opensource>` / `</arg_key:opensource>`；`<arg_value:opensource>` / `</arg_value:opensource>` | 120040 / 120041；120042 / 120043，均不是 |
| `<｜hy_image▁start:opensource｜>` / `<｜hy_image▁end:opensource｜>` / `<｜hy_image▁pad:opensource｜>` / `<｜hy_image▁newline:opensource｜>` | 120118 / 120119 / 120120 / 120121，均是 |
| `<｜hy_video▁start:opensource｜>` / `<｜hy_video▁end:opensource｜>` / `<｜hy_video▁pad:opensource｜>` | 120122 / 120123 / 120124，均是 |

- **消息格式**：`HY_START + role文本 + HY_MIDDLE + body + HY_END`。没有首条 system 则合成；工具定义和 `REASONING_MODE + reasoning_effort:high|no_think` 只注入首 system。不要在已渲染的 prompt 上再自动插 BOS 或 EOS。`add_generation_prompt` 默认为 false，服务要显式开；末条不是 assistant 时追加 `HY_START assistant HY_MIDDLE <think:opensource>`（high）或空 think 对（no_think）。末条 assistant 不追加第二个 prefix；`raw_last_assistant` 打开无工具的最后一条时只放正文、不放 think tags 或 HY_END；有工具分支照样渲染调用，仍不放 HY_END。`fallback_strategy=reasoning_toolcall_retry` 强制 high，并关新 generation prompt；末条 assistant 不闭合。不要用裸 `<think>` 或未知的 `reasoning=false` 替代。[模板 L26–54、L230–355][chat]
- **历史 reasoning**：只接非空字符串，`reasoning` 优先于 `reasoning_content`。`preserved_thinking` 未传时有 tools 为 true，否则 false；否则仅最后 user 之后的 assistant 可保留原 thinking。`no_think` 覆盖历史，渲染空标签；直接调用模板时 `None`、`low`、`none` 均报错。客户端可明确传 `chat_template_kwargs.reasoning_effort="no_think"`，服务必须用**同一个归一化值**驱动模板和解析器。SGLang `hunyuan_effort` 适配器有额外 API alias（例如 `none→no_think`；`low` 是否保留取决于检测到的模板），不是模板自身接受这些值；固定镜像接线仍需探测。[模板 L278–291][chat] · [SGLang effort normalize][sgeffort] · [vLLM reasoning wrapper L253–271][vrea]
- **工具序列**：`<tool_calls:opensource>` 包住一个或多个 `<tool_call:opensource>NAME ... </tool_call:opensource>`；`NAME` 紧贴 tag、各参数顺序为 `<arg_key:opensource>key</arg_key:opensource><arg_value:opensource>value</arg_value:opensource>`，**没有 `<tool_sep>`**；无参也要闭合。模板对字符串值不再 JSON quote，其他值用 `tojson(ensure_ascii=False)`。工具返回归为 `role=tool`，每条 `<tool_response:opensource>…</tool_response:opensource>`；相邻合并后按上一个 assistant 调用 ID 重排须“数量相等且逐 ID 唯一匹配”，否则整组保持原顺序。`function.arguments` 的 API 层是 JSON string，进模板前必须解析为 object（`arguments.items()`）；SGLang pinned route 有 JSON-object normalize。不得对原模型字符串执行代码或仅凭 tag 触发工具；只按 allowlist/schema 完整验证后交给应用。[模板 L183–228、L292–334][chat] · [SGLang normalize L346–381 / L3638][sgchat]
- **system 媒体验证的勘误。** 模板 L74–102 的 `render_content(...,is_system_content=false)` 分支有 media guard，但 L255–270 的 system 调用未传 `true`。用固定模板和 tokenizer 实测 system 中 image+video **照样**渲染各自三段占位；Wave 1 “模板拒绝 system 携图”在这个 SHA 不成立。若产品限制仅 user 可带媒体，应由请求适配层拒绝；不能由静态文本有错误串就推断运行拒绝。[模板 L74–102、L255–270][chat]

### 4.2 Parser、完成原因、传输分块

| 关口 | vLLM `hy_v4`（固定源码） | SGLang `hunyuan`（固定 Day-0 head） |
|---|---|---|
| **reasoning** | `high` 的模型开头通常已经在 think（起标记由 prompt 提供），缺 `</think:opensource>` 则还在 reasoning。`no_think` 将输出全部交 content 下游。流式即使已经看见 token ID，也要等完整关闭标记**文本**再切；EOF 的半截标记归旧 reasoning，不显示成正文。 | `HunyuanDetector` 从词表取 think/tool suffix，与 chat effort 归一化连接；[auto 检测规则][sgdetect] 有 hunyuan 识别项，[cookbook][sgr] 给出 `auto`，部署应打印/检查实际 parser 名称。 |
| **tool** | normal/auto 按 atomic structural IDs 定位，不把普通 `<` 当半个标记；guided 可按文本切分并保留半个 tag。可恢复单个裸 `tool_call`（合成外包络、仍检查内层），非流式严格解析失败回退原 content。按 JSON schema 判断 `null/bool/int/number/object/array/string`，最终回退 JSON→`ast.literal_eval`→原字符串。 | 由词表是否含 `<tool_sep>` / suffixed 形式判 Hy3/Hy4，此工件走无分隔 Hy4。schema 解析的最终回退 JSON→原字符串；有清理空白/未知工具策略；默认不转发未定义工具，勿把容错差异当协议等价。字符串可增量输出，数值/对象或部分 tag 需要缓冲。 |
| **finish** | `stop` 且确有 tool calls、非 forced named tool → `tool_calls`；强制单个 named tool 仍 `stop`。`length` 不伪装工具成功。发最终 `data: [DONE]`。 | `stop` 且有调用且无未闭合调用 → `tool_calls`；截断/取消不标成功，结束同样 `[DONE]`。 |

源码：[vLLM reasoning L164–232][vrea] · [vLLM tools L460–520、L715–990][vtool] · [vLLM finish policy][vfinish] / [SSE][vchat] · [SGLang reasoning L1744–1774][sgrea] · [SGLang tools L255–274、L470–524][sgtool] / [SSE finish L4161–4196][sgchat]。

- **SSE 接口验收**：原始 `token IDs → 增量 decode UTF‑8 → reasoning → tool parser → OpenAI JSON events`，不要把 TCP chunks 当字符或模型 token。每个 choice 独立状态；`delta` 可只带 role 或空内容；工具用 `choice.index/tool_calls[].index` 合并，id/name/type 只在首次 chunk，`function.arguments` 是 JSON 片段，不单独 `json.loads`，一个 delta 也可能含两次调用。输出 `data: {JSON}\n\n`、选择的最终 `finish_reason`，可选 `include_usage` 最后 usage chunk（断流时可缺失），最后 `[DONE]`；vLLM 当前源码使用 `reasoning` 字段，SGLang 默认 wire 常见 `reasoning_content`，客户端按版本适配、区分首 token 与首可见正文。不向客户端泄露未完成工具动作；自然 EOS 120025（`generation_config` 的 BOS/PAD 120000/120002），用户 stop、`length`、取消分别验，不能把 `[DONE]` 当单条 tool call 已完整。模型样例 `temp=.9/top_p=1/top_k=-1` 不等于本机贪心/Draft 配置，按服务版本约定。
- **本轮 CPU 已覆盖**：固定 Jinja/Rust tokenizer 通过 high/空 no_think、未知 effort 拒绝、history trim/续写、两个工具含 Unicode/数字/布尔/null、逆序与缺失 ID、JSON string 错型以及 system 媒体真实行为。独立执行 pinned vLLM **纯** extractors：reasoning 31 个二段切点及 EOF 半标记、工具 auto 原子 token、guided 525 个二段切点与逐字符拆分、双调用含零参数、strict 框不完整回退通过。未跑 vLLM/SGLang server、HTTP 或真实网络分片；这些 CPU 回放不证明镜像、并发、cancel、usage 或采样的端到端行为。
- **交给服务 lane**：先用无 GPU stub 跑单字节网络切片（中文和 emoji 多字节、JSON escape、`data:`、分隔空行）、role/工具/usage/DONE、两个并发选择隔离、首个 choice 中途长度截断、client abort 后资源回收；再用同 checkpoint/模板/镜像 digest 验真实后端。固定单图 grid 与回放的两个 tools 是最小可交付验收用例，不能用 Qwen C++ mock 的 token IDs 代替。[vLLM Day-0 recipe][vr] · [SGLang cookbook][sgr]

## 5. 验收阶梯和未决问题

| Lane | 下一条可判真假的验收 |
|---|---|
| **L0/L2 CPU** | 标量 FP32 → canonical AVX2 → 可选 r8；用三段真实 weight/scale、错 nibble 顺序、±极值、k127/128 与精度/装配对拍；相同 T/routing 官方 W4A8/QDQ 参考作为另一维；紧接测每专家 T=1/8 的整专家耗时，而不是只测微指令。 |
| **L1** | 基于实时 `MemAvailable` 和 per-device reserve 验单份 RAM 布局；先 pinned staging + 显式 I/O cancel 语义，实测带宽/P99 和 page-cache 峰值，再试异步预取、mailbox 与 sidecar。 |
| **Vision** | 单独对拍原始 resize 像素、patch 数与每段 ViT 层，确认二维 rotary 关闭/三轴开启、newline 插入、两帧 timestamp 与 prefix hit 的 delta 恢复；最大图只用经证实的有界内存策略。 |
| **Serving** | 当前固定解析器纯函数已测；仍需实际模板 → tokenizer → SSE、finish、cancel、工具 schema 和媒体 reject 路径。Hy4.1 INT4 / gfx1201+gfx906 没有本轮 serving 主线验证，不能用日零镜像的 NVIDIA 结果背书。 |

## Sources

- 工件/处理：[INT4 config][cfg] · [权重 index][idx] · [processor_config][pcfg] · [chat template][chat] · [tokenizer][tok] / [tokenizer config][tokc] · [generation config][gen]。
- Zen 2/量化：[AMD GPUOpen][amdguide] · [uops.info PSHUFB][uShuf] / [MADDUBSW][uMub] / [MADDWD][uMwd] / [PSIGNB][uSign] · [CT pack][ctpack] · [llama.cpp][ggunpack] · [ik_llama.cpp][ik8] · [KT PR #2175][ktpr]。
- 参考仓：`oak-direct:/mnt/z/aiproject/qwen4-infra2/main@69bc2b04ee8c5342b1a8de47e929290e55370ca1`，精确文件/行号见 §2；并使用 [Wave 1](R1-web-systems.md) 已核验本机分片合同。
- 视觉：[Transformers #50903][hfpr] / [Flash modeling][hfmodel] / [HF ViT][hfvit] / [Flash processor][hfproc] · [SGLang #61121][sgpr] / [塔][sgvit] / [processor][sgproc] / [positions][sgmm] · [vLLM Flash wrapper][vvflash] / [塔][vvit] / [processor][vproc] / [positions][vvbase]。
- 服务：[vLLM `hy_v4` reasoning][vrea] / [tool][vtool] / [finish][vfinish] / [SSE][vchat] · [SGLang detection][sgdetect] / [effort][sgeffort] / [reasoning][sgrea] / [tool][sgtool] / [SSE][sgchat] · [vLLM recipe][vr] / [SGLang cookbook][sgr]。

[cfg]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/config.json
[idx]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/model.safetensors.index.json
[pcfg]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/processor_config.json
[chat]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/chat_template.jinja
[tok]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/tokenizer.json
[tokc]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/tokenizer_config.json
[gen]: https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/generation_config.json
[amdguide]: https://gpuopen.com/learn/ryzen-performance/
[uShuf]: https://uops.info/html-instr/VPSHUFB_YMM_YMM_YMM.html#ZEN2
[uMub]: https://uops.info/html-instr/VPMADDUBSW_YMM_YMM_YMM.html#ZEN2
[uMwd]: https://uops.info/html-instr/VPMADDWD_YMM_YMM_YMM.html#ZEN2
[uSign]: https://uops.info/html-instr/VPSIGNB_YMM_YMM_YMM.html#ZEN2
[ctpack]: https://raw.githubusercontent.com/vllm-project/compressed-tensors/c5128863a2cbd301f02905a0a5e7b241d78f9b38/src/compressed_tensors/compressors/pack_quantized/helpers.py
[ggunpack]: https://github.com/ggml-org/llama.cpp/blob/54fa06524ec8853ea2cc82958872346e0e01a293/ggml/src/ggml-cpu/arch/x86/quants.c#L87-L133
[ggq4]: https://github.com/ggml-org/llama.cpp/blob/54fa06524ec8853ea2cc82958872346e0e01a293/ggml/src/ggml-cpu/arch/x86/quants.c#L783-L825
[ik8]: https://github.com/ikawrakow/ik_llama.cpp/blob/25dabc5866a8a1c1d34049f49107a95bb5429015/ggml/src/iqk/iqk_gemm_legacy_quants.cpp#L1062-L1104
[ik8load]: https://github.com/ikawrakow/ik_llama.cpp/blob/25dabc5866a8a1c1d34049f49107a95bb5429015/ggml/src/iqk/iqk_gemm_legacy_quants.cpp#L1106-L1191
[ikk]: https://github.com/ikawrakow/ik_llama.cpp/blob/25dabc5866a8a1c1d34049f49107a95bb5429015/ggml/src/iqk/iqk_gemm_kquants.cpp#L702-L812
[ktpr]: https://api.github.com/repos/kvcache-ai/ktransformers/pulls/2175
[ktlut]: https://github.com/kvcache-ai/ktransformers/blob/661f6d552c6791838a18aec1661f231896008d6c/kt-kernel/operators/avx2/mxfp4-moe.hpp#L53-L88
[kt4]: https://github.com/kvcache-ai/ktransformers/blob/661f6d552c6791838a18aec1661f231896008d6c/kt-kernel/operators/avx2/mxfp4-moe.hpp#L217-L333
[hfpr]: https://github.com/huggingface/transformers/pull/50903
[hfmodel]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py
[hfvit]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_vl/modeling_hy_v4_vl.py
[hfproc]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/processing_hy_v4_flash.py
[hfimg]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_vl/image_processing_hy_v4_vl.py
[hfbackend]: https://raw.githubusercontent.com/huggingface/transformers/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/image_processing_backends.py
[sgpr]: https://api.github.com/repos/sgl-project/sglang/pulls/61121
[sgvit]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_vl.py
[sgvcfg]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/configs/hy_v4.py
[sgproc]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/configs/hy_v4_vl_processing.py
[sgmm]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/multimodal/processors/hy_v4_vl.py
[vvit]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4/common/vision.py
[vvcfg]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/transformers_utils/configs/hy_v4.py
[vproc]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/transformers_utils/processors/hy_v4.py
[vprep]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4/common/mm_preprocess.py
[vrotb]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/layers/rotary_embedding/base.py
[vrotc]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/model_executor/layers/rotary_embedding/common.py
[vvflash]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4_flash/common/vl_model.py
[vvbase]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/models/hy_v4/common/vl_model.py
[vrea]: https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/reasoning/hy_v4_reasoning_parser.py#L164-L232
[vtool]: https://github.com/vllm-project/vllm/blob/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/tool_parsers/hy_v4_tool_parser.py#L715-L990
[vfinish]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/entrypoints/serve/utils/tool_calls_utils.py
[vchat]: https://raw.githubusercontent.com/vllm-project/vllm/a29e776ce1705c3976f375441aec6cb2afed8f1f/vllm/entrypoints/openai/chat_completion/serving.py
[sgdetect]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/parser/template_detection.py
[sgeffort]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/parser/hunyuan_reasoning.py
[sgrea]: https://github.com/sgl-project/sglang/blob/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/parser/reasoning_parser.py#L1744-L1774
[sgtool]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/function_call/hunyuan_detector.py
[sgchat]: https://raw.githubusercontent.com/sgl-project/sglang/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/entrypoints/openai/serving_chat.py
[vr]: https://recipes.vllm.ai/tencent/Hy4.1-flash
[sgr]: https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash
