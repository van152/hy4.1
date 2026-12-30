# 接下来路线：社区机制先落地，再深挖本机关键路径（2026-12-30）

> 原则：**只服务本机 gpu-host（RX 9070 XT 16GB gfx1201 + Radeon VII 16GB gfx906 + Ryzen 9 3900X 12C/24T + 60GiB RAM + NVMe）做极限特化**；不追求通用框架/多硬件可移植性；但质量、数值、错误回收和 57GiB/768MiB 安全守卫不能省。
> 节奏：**一次只跑一条 GPU 实验线，深度优先**；社区机制先做“拿来即用/小改适配”的验证，结案后再回到自研内核关键路径。

## 当前状态（2026-12-30 19:03）

- Ubuntu（gpu-host / gpu-host）仍 SSH 不通，暂时不能编译/实机；台式机 Windows 只有模型下载。
- GSQ-RCO Q3_K_S 主模型：aria2 进度约 41GiB/63GiB（65%），~15MiB/s，ETA ~24 分钟。Engram BF16 126.72GB 仍未下；可优先尝试用旧 INT4 检查点 `--ple-only` 本地提取。
- 代码基线：main `96d11df`（含 L80b）；docs/research 已放 4 份审计/路线备忘录（本机 <repo>\docs\research）。

## Phase 1：先应用社区已验证机制（按顺序，单线进行）

### 1. Engram 常驻 producer + 读完即处理（llama.cpp host-tier 直读环 / Strata PLE worker 思路）
- 目标：消灭 74.40→64.33 对应的 98→660ms AIO 长尾，先稳 75+。
- 做法：只改 `engine/target/memory.cpp:114-170` 与 `engine/core/engram.cpp`；E0 单常驻线程/单在途、原四站 future 语义不变、正确绑核读回；通过后 E1 完成顺序 feature / 原 slot 发布（参考 llama.cpp host-tier 8 线程 O_DIRECT ring 读完即上传/消费）。
- 本机特化：按 12 核拓扑固定绑 1–11，不写通用调度器；O_DIRECT 对齐/短读语义原样保留。
- 验收：固定 SHA/模型/槽位/核数，4K 五题连续两轮 ≥75（至少消除 660ms 慢轮），Agent 3/3，逐字节输出/路由一致；默认开关+HOST 回退路径保留。

### 2. 动态专家晋升策略升级（llama.cpp CRF + Strata AsyncPromo / CpuMoeMissPool + ik_llama CPU share）
- 落点：`engine/core/expert_morph.hpp::promote_vii`、`engine/target/tier_loader.cpp` 现有 VII shadow 路径（`HY4_ASYNC_VII`/`HY4_PROMOTE_VII`）。
- 采用已验证策略：CRF decaying heat（半衰期 128 token、8 频率类、类内 LRU）、热度密度、迟滞 1.25、冷却 2 轮、prompt 路由预热（权重 0.5，上限 +6）、每轮平滑异步预算（独立流、非阻塞 event query）、CPU 分担 carry 精确比例；禁止跨卡重复（hy4 owner 单宿主保持）。
- 本机特化：只针对 gfx906 VII shadow/空闲槽与本机 PCIe/CPU 实测分担，不做通用多后端。默认关闭；先用 `routes.npz` 回放（已写 sim 脚本）计算冷降/H2D 回本，再单线 ABBA 上机。
- 验收：每项净省墙钟需超过搬入成本（一次 3.65MB H2D 需 ≥2–4 次未来 GPU 命中），4K/Agent/质量零退化才合入；否则归档淘汰。

### 3. 社区内核结构先做小移植（仅本机 RDNA4/gfx906）
- **EXPDEC 式 LDS 激活暂存**：对照 `engine/kernels/moe.hip::project<B,Down>`，每 expert group 把激活条目暂存 LDS、R/lane 复用、权重/累加顺序逐位一致；先 gate/up，微核 B=1..8 通过且端到端净正才保留。
- **llama.cpp #34310 思路**：expert-order tile/L2 复用、按每专家平均 token 数选宽 tile、两阶段加载计算重叠；只用于本机 `target/ops.hip` / `prefill/turbo.hip` 的短 K/分组路径，先微核后 e2e。
- 先不做：通用多量化格式、全平台后端、通用 multi-GPU scheduler。

### 4. 新 GGUF Q3_K_S 路线先拿社区基线
- 下载完成后核验大小/SHA；用旧 INT4 检查点临时去 `quantization_config` 后 `convert_hf_to_gguf.py --outtype bf16 --ple-only` 生成 `Hy4.1-flash-Engram-BF16.gguf`（126.72GB），核大小/加载/短推理；缺 DFly 投机先无 draft 跑。
- Ubuntu 恢复后构建 llama.cpp（优先主线 hy_v4_flash+PLE；体验 DFly 用 PR #35929 分支），按 Strata/llama.cpp 文档跑：`--ple`、`-ngl` 分卡、`--moe-cache-fit`、`--moe-cache-cpu-share`、`--moe-cache-host-mib`、warmup、direct I/O 环；记录真实 tok/s/RAM/VRAM/Engram 尾。
- 目的：① 拿官方 Q3_K_S 质量/速度基线；② 看 68.7GB 骨架释放 ~15–20GB RAM 的收益；③ 若值得，再立项把 Q2_K/Q3_K/IQ4_XS 混合精度用于自研冷专家（−20% DDR 字节，优先单层微核，不直接大改主线）。

### 5. 投机/服务机制小借鉴（低优先，避免分散）
- 参考 ik_llama `--spec-autotune` 做基于配对实测的宽度自调，不改现有 DFly/LC/ClockFree 核心；参考 SGLang HiCache/LMCache 只记录为未来长上下文可选，L64 94K 闭环前不做高压长上下文。

## Phase 2：深度优先，回到本机关键路径

- 前置：Phase 1 的 E0/E1 稳定基线 + 每轮关键路径 trace（request/round/K/commit/cold_bytes/H2D/图构建/GPU0/VII/CPU/Engram 每层 last-finisher 时间戳，默认关闭且开销<1%）。
- 只选 trace 证明的最长链做深：可能是 P-cross（单臂，基于 FP6 基线）、H-flat/H-x、D-W8/D-GU、Engram E2/E3 或 Q3_K_S 冷专家内核；每次一个假设走完诊断→实现→逐位/固定计划→配对 ABBA→合入/淘汰。
- 本机特化：固定 1610/4150（4K）/854/4370（Agent）/1250/4150（原版）槽位、12 核/9 核 mask、gfx1201/gfx906 各自内核；所有收益必须折算到每提交 token 墙钟，不以微核 µs 或理论带宽替代验收。

## 立即可做（Ubuntu 离线期间）
1. 盯 Q3_K_S 下载到 100% 并核验；准备本地 Engram `--ple-only` 临时配置目录（符号链接 132 分片 + 去 quant config 的 config 副本）。
2. 在本地工作区整理好 Phase 1 的三份实现 brief（E0 producer、promote_vii CRF/AsyncPromo、EXPDEC 式 microbench），Ubuntu 恢复后按顺序执行，不并行开 GPU 线。
3. 不改 main、不跑 GPU；所有新实验从最新 main 拉单独分支，结案即提交或淘汰归档。