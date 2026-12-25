# R1 Wave 14 — Grand Unification v3 合并顺序审计

**结论：从已含 L19、L20 的 `main@9c2eb6b` 出发，先补共同安全门，再移植 L18 exact readback/overlap，最后接 L21 静态 profile。** 定稿主线 × L18 有 **15 个**冲突路径（含 2 份台账文档）；不要覆盖旧 Target/路由器。L21 活树已有 CLI/morph，不能用其旧 HTTP 文件覆盖 L20。没有统一 SHA 的原生构建、现场 900 秒或可启用服务，**发布为 BLOCKED**。操作员入口见 [晨间一页命令卡](../MORNING-QUICKSTART.md)。

## 1. 冻结对象与证据

2026-12-26，本地、只读活动 worktree；沿用 [Charter](../../CHARTER.md)、[Scoreboard](../../SCOREBOARD.md)、[Graveyard](../../GRAVEYARD.md) 的站点/失败记录及 [Wave 13](R1-wave13-pre-unification-audit.md) 的判据。零 GPU、零 SSH、未恢复/重启/推送、未合并实际分支。设备、APIC/SMT、控制器、余量和模型路径是待现场核验的 manifest 项，不因主机名相似继承。

| Lane | 本轮固定切点与相对增量起点 | 实现、工作树与证据上限 |
|---|---|---|
| 主线 | 初审 `8190b21`；`388e623` 合 L19，`21b1498` 加 L22 brief；定稿固定 `9c2eb6b`（父 `21b1498`、L20 `04c04c7`） | **L19、L20 已入本地主线**，不重合。定稿保留 A0/off 对照；`memory.cpp` 合并解保留 image span fallback 与 L19 layer-0 AIO poll；未在这个联合对象上实跑。旧 main 当初缺的 A0 loader cap 不再描述为 `9c2eb6b` 行为。L23 新 brief 是下游合并/包装任务，不是完成证据。 |
| L18 | `7225fe4`（代码 `689a751`），自 `907d3fa` | 设备 greedy、MoE overlap、low-m HYCB；固定对象/活树在采证时无改动。CPU/mock 与 Linux host/双架构 **111 kernels/arch IR** 台账；无原生链接/真模型/GPU 测量。 |
| L19 | `d741fc4`（代码 `dcb5ecc`），自 `47f1e1a` | Engram 页 union、WMMA encoder、layer-0 后的 AIO poll；初见 `dcb5ecc`，后到 `d741fc4` 仅添台账/Scoreboard/Graveyard，复核时工作树干净。真实 ViT 权重的 CPU replay 与 IR/未链接 asm；无实际 HIP/SSD 性能。 |
| L20 | 初审 `3e0dfac`，后到代码 `08cd210`，台账 `04c04c7`；自 `6b66768` | L15/L16 统一，未含 L18/L19 实现。`08cd210` 提交增强恢复、bulk tip 检查及 proxy invalid bit；`04c04c7` 只添台账/Scoreboard/Graveyard。代码冲突按 `08cd210` 实测。台账的 68 项 Python、125 kernels/arch IR、CPU/mock 成功不算真机。 |
| L21 | `88bea74`，自 `9e8b502`；该 HEAD 已是审计 main 的祖先 | 提交只有 brief；后段活树已有 profile bank、`--profile`、C++ planner/交换与私有 worker/HTTP 接线，仍未提交。主树另有未跟踪 `domain_profiles.py` 和文本 `.order`，是不同格式。活树只作为接口证据，不能签发布或用其 Git HEAD 代替实现。 |

独立证据锚：`7225fe4:control/ledger/L18-device-greedy-and-overlap.json:5–16,55–66`、`d741fc4:control/ledger/L19-vit-wmma-and-engram-prefetch.json:5–54`、`04c04c7:control/ledger/L20-grand-unification-v2.json`、`88bea74:control/briefs/L21-domain-hotset-profiles.md:8–17`。L20 台账的 mock/IR/CPU 结论与本轮复跑分开；活树不进已签候选。

## 2. 精确冲突图：路径交集 != Git 冲突 != ABI 兼容

以 §1 各条的增量起点算路径交集；另在一次性裸 Git 对象库里用原对象作只读 alternate，对固定两端做 `merge-tree --write-tree --name-only`。表中 **T/** = `engine/target/`，**R/** = `engine/runtime/`，**C/** = `engine/core/`，**D** = `GRAVEYARD.md` 和 `SCOREBOARD.md` 两项；不把活树装进合并，也没移动引用。

| 配对 | 各自增量的共同路径（精确清单） | 模拟 Git 冲突路径 |
|---|---|---|
| main `9c2eb6b` × L18，base `907d3fa` | 定稿 L19+L20 联合底座，不再重合两 lane | **15**：D；R/ 下 `engram.cpp, engram.hpp`；T/ 下 `Makefile, decode.hpp, main.cpp, memory.cpp, ops.hip, ops.hpp, routing.cpp, run.sh, runtime.hpp, state.hpp, target.cpp`。main × L20 已是祖先，**0**。 |
| 中间切点 main `21b1498` × L20 `08cd210`，base `6b66768` | 继承下方 L19 × L20 的 6 个路径 | **3**：D；T/`memory.cpp`。初审 `8190b21 × 3e0dfac` 才是无冲突。 |
| L20 × L18，base `907d3fa` | **15**：D；T/ 下 `Makefile, decode.hpp, main.cpp, memory.cpp, ops.hip, ops.hpp, routing.cpp, run.sh, runtime.hpp, state.hpp, target.cpp, target.hpp, test_decode.cpp` | **13**：D；T/ 下 `Makefile, decode.hpp, main.cpp, memory.cpp, ops.hip, ops.hpp, routing.cpp, run.sh, runtime.hpp, state.hpp, target.cpp`。旧切点 12，新增 `Makefile`。 |
| L20 × L19，base `47f1e1a` | **6**：D；C/`tier_loader.hpp`；T/ 下 `main.cpp, memory.cpp, target.hpp` | **3**：D；T/`memory.cpp`。 |
| L18 × L19；main × L18 同形，base `907d3fa` | L18/L19 **7**：D；R/ 下 `engram.cpp, engram.hpp`；T/ 下 `main.cpp, memory.cpp, target.hpp` | 两对均 **13**：D；R/ 下 `engram.cpp, engram.hpp`；T/ 下 `main.cpp, memory.cpp, ops.hip, ops.hpp, routing.cpp, run.sh, runtime.hpp, state.hpp, target.cpp`。额外项来自 L19 继承的 L17，不是 L19 新写了这些项。 |
| L21 固定 HEAD × L18/L19/L20 | 只有 brief，无实现路径交集 | L20 × L21 **0**；活树未装入 merge-tree。main × L19 **0**，且 L19 已是祖先。 |

**L21 实际活树交集（仅路径，不报 Git 冲突）**：与 L18 **8**，T/ 下 `Makefile, main.cpp, routing.cpp, run.sh, runtime.hpp, target.cpp, target.hpp, test_decode.cpp`；与 L19 **3**，C/`tier_loader.hpp`、T/`main.cpp, target.hpp`；与 L20 **19**，上述八个 T/ 路径加 T/`layout.hpp`，以及 C/`expert_plan.hpp, tier_loader.cpp, tier_loader.hpp`、`engine/prefill/{engine.cpp,engine.hpp}`、`engine/server/{__main__.py,backend.py,service.py,test_http.py,worker.hpp}`。实际合并必须等 L21 提交再跑一轮同样的对象演练，尤其不能把旧 server 文件整份选入。

三条实现共同摸过 `T/main.cpp`、`T/memory.cpp`、`T/target.hpp`，以及 D。尤其 **`target.hpp` 与 `tier_loader.hpp` 自动合并也必须审**：默认值、结构体位置初始化、公共 Session 所有权可能变，make 的依赖也可能漏重编。先保留下表各接口，禁止按分支直接取整文件的 ours/theirs。

| 接缝（除特别注明，指固定对象） | 选哪边、必须接上的边 | 最小判别用例 |
|---|---|---|
| **C/`tier_loader.hpp`, `tier_loader.cpp`, `expert_plan.hpp`；T/`layout.hpp`** | 保留 L20 `Budget/Placement`、双卡 reserve/cap、唯一 owner/slice、可 bounded drain 的 loader；只加入 L19 `EngramReader` 的读接口/几何。未来 L21 先解析已核 profile 到同一 `expert_order`，再按拓扑分配，不绕 allocator 或把 A0 的 KV credit 算给 B25。定位 `3e0dfac:engine/core/tier_loader.hpp:105–145`、`3e0dfac:engine/core/tier_loader.cpp:45–74,241–261,702–724`、`d741fc4:engine/core/tier_loader.hpp:77–96`。 | A0/B25 + bf16/fp32/q8_0 各用同一 owner golden；精确 cap、减 1 B、祖先收紧、失败后无二次入场；独立 schema 复验 profile、错页/短读/pin/event。 |
| **T/`target.hpp`, `target.cpp`, `decode.hpp`, `state.hpp`, `ops.hip`, `readback.hpp`** | 以 L20 `tail()/screen()/set_image()/prefill(ids,final)`、beam/leaf 的验证预算与 `StepStats` 为主，加入 L18 的 exact `greedy()`/row key；不取 L18 的 GPU0 固定设备或旧 void-prefill。空间、stream、event、pinned buffer 归 **tail**（A0 GPU0 / B25 VII）；保留 `Run::stats` 的 `data_legs/copies`，新增 `head_bytes` 独立于 proxy mask。 `3e0dfac:engine/target/target.hpp:30–62`、`3e0dfac:engine/target/decode.hpp:150–245`、`7225fe4:engine/target/target.hpp:29–64`、`7225fe4:engine/target/target.cpp:310–349`。 | 同一次 head 结果 `host/check/device` 对比，不比较两次随机取样；K1..8、signed zero、低 ID 同分、非获胜 NaN/Inf、最后拒绝行、乱/陈旧包、trace、EOS/cancel/回滚、B25 尾卡。 |
| **T/`routing.cpp`, `runtime.hpp`, `memory.cpp`；R/`engram.cpp`, `engram.hpp`；C/`engram.cpp`** | L18 的 overlap 事件图（latent 到 copy；router D2H/plan 后本地 hot、VII/CPU 整轮并行；return + hot join）是旧 A0 实现，**不能用来恢复 B25 的 expert peer leg**。在 L20 front/back owner 内增量接事件，保原合并顺序。不拆 V8 伪造 overlap；搬运、reader 和 feature 任务都按 round epoch 退休。L19 的跨四 site 一次请求计划取代 L18 的重复 Per-site I/O，若继续异步 feature 准备，只消费该计划，A0 bulk 大块分支另保留。 `7225fe4:engine/target/routing.cpp:141–224`、`7225fe4:engine/target/memory.cpp:61–93`、`d741fc4:engine/target/memory.cpp:43–112,115–169`、`3e0dfac:engine/target/target.cpp:319–337`。 | 多轮乱序与延迟 DMA；去掉 join 必失败；每层 CPU m=1..8 和冷/热 owner；两卡 stage 各读自己权重，proxy 不读 Engram；前/尾同 round 只 submit 一次，重复/跨页/EOF、取消退 lease。 |
| **`engine/vision/vit_hip.hip` / `vit_wmma.hpp` / `hip.py` × HTTP image pipe** | L19 的 HIP encoder 文件是单侧新增，无 Git 文本冲突；L20 HTTP 当前仍在 `vision.prepare` 用 CPU `Tower`，不会自动接 `HipTower`。显式选择 backend/precision 并校验 BDF、ABI `hy4_vit_encode_ex`、工作区与模型权重 hash；一个 owner/共享锁，禁止独立 GPU tower 越过整树记账。保留 inline PNG/JPEG、FP32 rows×3072、newline、pre-iHC、T/H/W RoPE、Engram 抑制及冷 image `done 0`。见 `d741fc4:engine/vision/Makefile:5–32`、`d741fc4:engine/vision/hip.py:25–56,59–104`、`3e0dfac:engine/server/vision.py:40–77`、`3e0dfac:engine/server/backend.py:60–128`。 | 先同权重 64×96 与矩形的五阶段特征和首语言 token；两卡独立、断开/peak/无残留、Chat/Messages 原始终态。未签对应组合时拒绝，不静默把图当纯文本。 |
| **L21 活树接口：profile/控制面** | `engine/target/layout.hpp:118–145` 解析 `--profile / HY4_EXPERT_PROFILE`、独立 `HY4_PROFILE_FILE`；`engine/server/__main__.py:17–42` 转发给 native 并验初始 profile；`engine/core/expert_morph.hpp:10–45,58–134` 计算差集、用两 panel scratch 读回/写入、交换 pointers+owner、rebind 成功才升 epoch，失败回滚或 `ProfileFatal`。在 **L20+L19** ABI 上移植 planner/morph，不复制旧 `Layout`（仍是 `512+max(chunk,8)` 构型）及旧 text-only `service.py`（会掉 Messages/image）。`engine/server/service.py:166–202` 的 loopback POST `/v1/expert-profile` 不是管理员认证；静态 code 启动**不要自动开放热切**。 | 逐卡冻结实际槽计数和 owner 表，验证 clip cap、逐 panel byte parity、cold/hot 和 bulk 两端 cached views 的 rebind、epoch/旧 KV 失效、copy 第 j 步故障、回滚本身失败/排空。任何 UI/HTTP 入口不得绕过 guard/授权。 |

## 3. 合并顺序及每一步的停止线

1. **冻结候选：以已合 L19/L20 的 main 为基线。** 从 `9c2eb6b` 切专用集成分支（或跟随 L23 的专用分支），不再 merge 两个祖先；该对象的 `Memory::prefetch/add` 同时保 L20 image span fallback、分段 owner 和 L19 layer-0 poll，先在这个 resolution 上跑 image/无图与 A0/B25 parity。底座门仍缺整树 readback / A0 更高 caller reserve / 出窗生命周期；先补、再接 L18 功能。L20 本机 2/7/2 加 5 个选测不是合并树链接。见 `9c2eb6b:engine/target/memory.cpp:44–115,119–180,182–202`。
2. **保住 L19 的两个独立边界。** Engram 从 layer 0 前发布给四个 site，B25 front/back 共用一份只读 round；保大块 bulk per-site feed，不能把 512-row API 当 1024-token bulk。ViT 已在 main 是 encoder，不等于 HTTP 选了它；L20 暂走已签 CPU/保守 image 路径，native HIP adapter 的 ABI、双卡预算、图→语言 parity 和取消另签，未过不启新精度。L23 brief 的 7.3–10.4% low-m 和一键命令是下游目标，不是当下可发布跑分/900 秒入口。见 `9c2eb6b:control/briefs/L23-l18-merge-and-packaging.md:7–16`。
3. **接 L18 的 exact 回读，再接 overlap。** 先以 `HY4_GREEDY=host`、`HY4_OVERLAP=0` 守基线。接 tail-local compact + check，对同一 head buffer 逐行验证，**不继承独立 L18 默认 device/on**。在已存在的 L19 round 上接事件/纯 feature preparation，不叠 site I/O；用同 build 比各自开、同开与都关。记录 CPU stacks、pinned 加载/解码、AIO、两个 arch ISA/原生链接。low-m HYCB 只入隔离实验，stock W4 默认不动。
4. **最后 L21：优先静态 profile；morph 另验。** 两拓扑按实际 slot 约束装一张表，先接受 *global/cold code reload*。活树确有交换/失败回滚，需移植到 L20 57 GiB preflight、A0/B25 同安全 ABI、L16 image/工具 fence；上位服务的 `POST` 不在静态启动时开放。morph 若入版，独占空闲窗内拒新请求、等所有 reader/HIP event/旧 epoch，证明可读冷来源与交换 scratch，逐卡交付合法 owner，再 ACK 新 epoch；回滚失败必须退 worker/维护锁存，不能只靠 Python 标为 healthy。禁止默认给所有 VRAM 专家备份 RAM 镜像。L21 未提交/未签，不能签带 `--profile code` 的完整 v3。
5. **先验后晋级：同一 OID、同一 bundle。** 每步分别记录 CPU/mock、IR、原生链接/ISA、真权重与服务终态。回退到上一个已签 bundle/profile 要丢弃 KV/cache、重跑 G；H 未证释放不启第二份。最终只允许经批准 fast-forward main，合并、Git publish、部署与 24×7 启用是不同批准。

### 五条不可丢的合同，以及实际发现

- **57 GiB 同时约束 A0 和 B25。** `3e0dfac` 在 `Layout::reserve` 与 loader preflight 都夹 `min(caller,57*GiB)`（**61,203,283,968 B**），Target/DFly 后两拓扑查全机 ≥2 GiB 与各卡 ≥768 MiB；不是整个进程树限制。**新见回退点**：A0 分支直接给 `host_reserve` 赋固定值，会覆盖更高 caller reserve；`gpu_reserve[0]` 同类，不能借此吞掉站点保护。保留更强 caller reserve，别把 192 MiB extra 当全部常驻 charge；加上 beam、reader stack/页表、AIO 的两页×512 = **4 MiB** data arena（另计元数据、实际 owner 数）、并发 feature/pinned/HTTP/Vision 和交换临时区。不同阶段只有确证不重叠才能取 max。当前 cgroup 读取找不到控制文件会退回 `MemAvailable`；发布必须读真实挂载/祖先、缺控制器拒绝，外层整树 `MemoryMax≤57G / swap=0` 与加载前记账是两道门。 `3e0dfac:engine/target/layout.hpp:81–106`、`3e0dfac:engine/target/main.cpp:19–27,274–289,321–335`、`3e0dfac:engine/core/tier_loader.cpp:45–74,241–261`、`d741fc4:engine/core/engram.cpp:25–35`。 `04c04c7` 的 L20 台账中，4K FP32 A0 server 合成 charge **61,194,545,376 B**，只剩 **8,738,592 B（8.33 MiB）**；若 L21 两块原 W4 panel scratch 是与 serve 共存的新增 charge（**7,299,072 B**），单独之后仅余 **1,439,520 B**。不能重复计已有 workspace，也不能默许额外容得下；用最终同机版本重做 dry plan。该台账的 B25 32K/128K BF16 与 Q8_0 都拒，优先于 Wave 13 的较粗快照估算。
- **获批准的 9 物理核，不是 9 个 reader。** 候选 `build/safe` 可在 libgomp 前设 places，但 C++ 的 `verify_openmp` 实际仍在 Model/Target 之后。把拓扑、canary、singleton places 与上级 scope 验证前移，所有 TID/late thread（Python torch、readers、AIO、OMP、supervisor、native）实测 `Cpus_allowed_list`，发布入口都走 launcher/有效 cpuset；错拓扑、超集、被收紧到 8 核、默认 10 或未知 SMT 都不准当 9 核 PASS。历史 9 核为 `0-8,12-20`、避开 `9,11,21,23`，只作待复证候选，10 核单独签收。 `3e0dfac:engine/core/cpu_affinity.launch.cc:9–18`、`3e0dfac:engine/core/cpu_affinity.hpp:199–243`、`3e0dfac:engine/target/main.cpp:274–289,321–329`。
- **520 是持久 SWA，不是任何 prefill scratch 的上限。** L20 的 `capacity>4096` 持久 SWA 是 **512+8=520**，短容量线性、DSA/IndexPool 不随 SWA 取模。A0 bulk 先组 `512+chunk` staging、同步后写回持久环；chunk=128 时 **640 是 staging**。B25 owner-local tile ≤8，chunk 控 ACK。**L21 活树的旧布局直接把 640 计入长会话持久环**（`engine/target/layout.hpp:26–30`），不可恢复旧 ABI。保留 physical slots、raw prev2、IndexPool 选中、post-norm DFly taps、last/tip/lease/epoch 与高水位；测长环真实跨 wrap、accept 0..8、全/部分回退、错位图像和重算。短 `check8` 的 `max(512,prompt+gen)` 不是 4K/32K。初审 L20 A0 bulk 在 (last) 前漏验 tip；`08cd210` 已补 shape+finite，并用 4 B mask 的 bit 31 区分非有限 proxy 与正常裁宽，移植时保留并验失败 rewind/ACK。 `3e0dfac:engine/target/layout.hpp:24–37`、`3e0dfac:engine/prefill/engine.cpp:128–169,275–290`、`08cd210:engine/target/target.cpp:387–402`、`08cd210:engine/target/ops.hip:33–43`、`08cd210:engine/target/state.hpp:12–19`。
- **工具调用原子门不是「看见 EOS」。** 保留双 API 的整批解析/JSON Schema、唯一调用与回传 ID 双射；工具事件只在自然结束且 native `done <tip>` 合法后成组发，stop/length/abort/半关闭/坏 sibling/缺 done 无可执行工具或假成功终态；回放/缓存也须等成功交付再放。不可将 L18 提前返回预测当 native ACK。除了 849 边界的历史独立回归，联版用真实字节对两个 API 的基准和负例，SDK/版本白名单单签；L20 仍是无多租户认证的可信 loopback，`X-Hy-Session` 不是身份。 `3e0dfac:engine/server/parser.py:158–192`、`3e0dfac:engine/server/service.py:138–177,195–235`、`3e0dfac:engine/server/backend.py:110–130`。
- **64 B 是 exact head 数据报，不是 proxy 的 4 B mask，也不是整轮流量。** L18 用每行 8 B `GreedyKey`，IEEE FP32 排序、signed-zero 折叠、低 token ID 优先，非有限的全 1 key 优先失败；K8 的 full logits 是 **3,866,624 B**，compact 是 **64 B**（台账为 D2H 请求/mock）。**新见回退点**：L18 `readback::read` 在纯 full-only（没有 `predictions`、非 check）仍 D2H，却跳过 `host_best` 的逐行检查；若直接替换 L20 `forward()`，trace/raw full 路径不再拥有该 guard。统一成 tail 后等待、对全部已物化行做 shape/finite/low-ID 分类，事务完成才更新 history/high_water/capture/ACK；包括拒绝 suffix、A0 bulk tip，且 `StepStats` 为空也要验。用准确 k/epoch/写入见证防陈旧 packet，不能只凭 ID 在 vocab 内就信；对照路径仍双侧 finite 与有序 Top‑5，勿把只读 Top‑5 set 的旧 prefill wrapper 当发布闸。 `7225fe4:engine/target/greedy.hpp:9–35`、`7225fe4:engine/target/readback.hpp:16–42`、`3e0dfac:engine/target/target.cpp:339–348,441–461`、`3e0dfac:engine/target/compare.py:10–23,67–89`、`3e0dfac:engine/prefill/bench.py:81–101`。

**L19 的两个性能界线。** 页合并不保证实际少读：台账的历史 L7+fib 是 **7,828 原页→7,828 唯一页**；最坏 512 rows→1,024 pages，只有无阻挡的正常提交才可能一次 `io_submit`。按 `(fd, page)` 合并连续范围，保 scatter、partial-submit/EINTR/乱序/错误和页裂；`io_destroy` 当前析构不检查返回值，H 不能只用析构作为排空证据。记录 synchronized layer-0 之后还 pending 的轮/读数、各 site wait、实际块 IO，不把 profile poll 当 fast-path p95。ViT 的 CPU 舍入模型里，64×96 的 V26 单分量 BF16 / FP16 max abs **5.204376 / 0.160217**，均超 **0.01**；`fp16x2` 小图通过的只是模拟。台账的 2K 稠密算术下界是普通 padded **261.26 ms**、`fp16x2` **712.83 ms**（195 TFLOP/s 假设），都未计上传等，不许写 200–250 ms 或 1K<80 ms 已达。 `d741fc4:control/ledger/L19-vit-wmma-and-engram-prefetch.json:14–48`、`d741fc4:engine/core/engram.cpp:38–49,94–174`。

**L21：热集合差集不等于逐卡迁移。** 本机从 L5 原始固定捕获复算训练排序与 238 条留出 code token：A0 1,066/4,141 槽时 **73,371→109,378／156,128 routes**（46.994%→70.057%，逻辑 W4 **−0.552138 GB/token**）；B25 2,773/2,351 槽离线参考 **72,443→108,675**（46.400%→69.606%，**−0.555588 GB/token**）。不是实际 tok/s、容量或内存带宽结果。A0 按现存 order allocator 模型独立重放，两卡要进入 **818/3,097** 份，热集合新进仅 **3,015**，差额 **900** 是同在热集合但需变卡；B25 固定 layer owner 为 **1,590/1,401**，新进 **2,991**。按历史 L1 单卡 H2D 并假设理想并行/已有 RAM 来源，单向估算约 **0.797/0.892 s**（A0/B25），还没算 D2H/SSD/排空；不能承诺逐请求 200 ms。若要保留共有专家的旧卡，则那是另一张等热集合的 owner 表，也须签收。主树两份 ASCII 与活树二进制的 global/code 排序逐 ID 一致；bin 为 **293,888 B**、7 个小端 uint16 排列，**不是**能给 `HY4_EXPERT_ORDER` 的文本。活树 `code_zh` 是 70:30，主树 `code-zh.order` 等权，不能混用。见 `3e0dfac:engine/core/expert_plan.hpp:43–126`、`3e0dfac:engine/target/layout.hpp:122–137`、[R2 Wave 13](R2-wave13-domain-profiles-and-batching.md)、[L1 台账](../../control/ledger/L1-memory-tier-loader.json)。

## 4. 900 秒是分诊，不是发布窗口

保持 [总手册](R1-master-synthesis.md#4-授权现场900-秒恢复与验证) 的绝对时钟与 [Wave 13](R1-wave13-pre-unification-audit.md) 的 P0 拦截。T0 前已有同 SHA 已链接 prebuilt、测试输入/金标、profile/精度/锁、boot 证据接口和批准；现场再绑定本次 boot 与已授权 T0。**缺前提＝BLOCKED；具备前提且实跑违约＝FAIL；没有借窗、不重置 T0、不得用伪造峰值或跳过退出检查写 PASS。** 运行、等锁、READY 和整树清理都有独立界限；30 s 仅锁内。

| 秒 / 窗 | v3 在既有 R1 命令卡上的增量；没有预算就标未覆盖 |
|---|---|
| **0–120 G** | 核前/本 boot、RAS、健康 9 核与所有 TID/祖先控制器、双 BDF↔HIP、挂载/余量/温度、旧 owner 与 latch。Oak-ubuntu 与 oak-direct 的映射必须由站点证明；无证就只读取证/清理。 |
| **120–230 A** | A0、cascade=off、W4、host/exact 一次已签短 `check 9`。审 actual charge/limits、serial 逐 token、VRAM/DDR 余量；不要把 B25 新候选作为唯一对照。 |
| **230–330 B** | owner/map/真实 W4 panel m=1/multi 严格 parity，已签时做独立 L18 CPU 负例的短证据核对。混位/PPL 和大 U 性能出窗。 |
| **330–455 C** | 真 L9→Context→DFly、短同次 A0 bulk tip；L19 按同一 round 取 Engram 页数/各 site 等待。B25 可选已签 owner-local 对拍，冲突预算时保留 A0；长环/统计 SLA 出窗。 |
| **455–580 D** | 同权重 CPU 64×96→已链接 9070 XT small，必要时按另一预算补 VII；数值与语言输出分签。WMMA 只验已签模式，不在 900 秒内跑大图/SLA。 |
| **580–695 E** | 同一模型/input 比 B1/K1、已签 B2/B4/leaf，外加 L18 `check` 从同一 logits 证明尾卡 IDs。至少实际 K8、正确预算、真实 leaf hit/miss、全行 finite；四次 30 s 已大过窗长，选已签最短病例，余项出窗。 |
| **695–840 F** | 从同 bundle 起单个受监督 loopback 服务；models、Chat、Messages、inline 图按签收能力查完整终态。先关 batch 工具负例，不发真实工具调用；如果只签 global 不临时 morph 到 code。 |
| **840–900 H** | 停接单→native ACK、AIO/HIP drain→整树/cgroup、共享锁、温度/RAS 与两卡回到核准 idle；挂住就锁存，**不启动下一 owner**。 |

**为什么新版仍不能一键。** 初审 `3e0dfac` 的两份脚本与 L15 原件相同。`08cd210` 已提交 L20 原生 smoke 更新：上一 boot 缺日志会拒，有 cpuset/57 GiB/no-swap 检查，async charge/完整 chunks、ordered parity 和 **A0/B25 × cascade off/on 对照 unchunked A0** 的 JSONL 验证器。但只收 `exp/*`（独立审查的 `-PlanOnly -AlsoPublish main` 被拒），正常路径仍先 push、再 build/run；`-PlanOnly` 先于脏树拒绝，boot ID 只绑定采样和运行一致，`-ReviewedPreviousBoot` 不绑定批准证据。SSH connect 和单次 30 s timeout 不是 900 s 绝对窗。独立 Git/SSH **桩**显示 launcher 75 或 verifier 1 跳过事后 RAS/.release；成功 .release 也只拍 RAM/显存，**没有 ACK、整树/AIO/GPU/锁归还证明**。恢复 suite 跑的是本机 CPU/假 worker 夹具，不是签收真权重 HTTP。保留 probe，另补绝对 deadline 与不管 PASS/FAIL 都执行的 H 证据。 `08cd210:control/recover_and_verify.ps1:19–96`、`08cd210:control/recover_oak.sh:33–60,73–114,133–215`。

**新版仍有覆盖漏签，已判别复现。** 固定 `08cd210` 同时跑 cap/telemetry、cascade、无提案、ordered、matrix CLI 的 **5 个**离线用例通过。另给实际 `check()` 一条合成 `beam=2,swap=1`：最大实际 **V=3**、**swaps=hits=0**、双卡峰值写 **10¹⁵ B**，仍通过；源代码仅强制出现提案和 VRAM 为正，不比签收的物理容量，也不强制真实 K8/leaf。只签相应覆盖时才要求指定 hit/miss、K8、不可能峰值拒绝、时间与有效锁释放证据。 `08cd210:control/verify_recovery.py:21–48,53–91`。

**晋级与包装。** 一键动作应先验证已发布前 staging 的 OID 与本次 boot、复用 T0 执行 probe；只有所有宣称支持的必选 gate 与 H 都 PASS、原生/生命周期出窗另签、管理员批准后，才在窗外以已审核 remote 和精确 OID 非强推 fast-forward 到 `refs/heads/main`，读回远端；任一发生变化或缺证就不 push。不要用风险较高的旧脚本正常模式代替。准备窗新增 root README（链接一页命令卡、精确支持子集/拓扑、守卫前置、回退与错误码）、已安装包的真实 `--help`、锁定依赖和 native ABI 清单；`hy4-server` 必走已签 supervisor，无守卫不要启 unit。冷格式是真独立开关/真实已签混位权重的未来接线，不能用 `HY4_COLD=cpu` 伪装。CPU 微基准的 `$MIXED_TEST --bench` 已有同轮 W4/old/new HYCB 入口；为真实整模对照先签实际 cold 格式、相同 placement、质量与真实 PPL/greedy，才发完整 A/B。见 `7225fe4:engine/kernels/cold_mixedbit.test.cc:19–25,257–284,355–376`、`3e0dfac:engine/target/main.cpp:252–273,338–361`。

## 5. 本轮实测与未决

- 本机固定 `3e0dfac`：两条真实 Python `--help`；`--profile code` **exit 2**（argparse 在模型加载之前拒，L21 活树另有接线）。`test_compare` **2/2**、`DecodeTests` **7/7**、Messages 工具回放及缺 native done 两条 loopback **2/2**；固定 `08cd210` 的恢复判定 **5/5** 外加上述漏签负例。没有运行真 tokenizer/checkpoint/GPU；不冒充 `04c04c7` 台账原跑的 68 项整套 CPU/SDK 或 125 kernels/arch IR。
- L5 的原始路由哈希、完整 train-only 次序、每份 20,992 个 ID、两个文本 profile 与活动 7-bank（SHA‑256 `4eb4add59bef7303907ca12d4bb6d2466223c35555ff751fe54a7060e981478f`）、A0/B25 留出命中及逐卡差集已独立对拍，未运行 L21 的 C++ placement 或热切。
- 尚无同 SHA 的 v3 native 编译/链接、真权重 A0/B25/leaf/greedy、Vision 两架构、现场 AIO/SSD、boot/RAS、脚本 E2E 或 24×7 出窗签收。无需为赶 07:50 绕过安全门；先交有证据的审计和保守短提案。

## Sources

- 固定本地 Git 对象、行号、脚本和台账详见各节；[Wave 13 前置审计](R1-wave13-pre-unification-audit.md)、[R1 总手册](R1-master-synthesis.md)、[Wave 10 站点/运维边界](R1-wave10-client-handoff-ops.md#3-oak-ubuntu自启和自动恢复是-supervisor-合约不是-smoke-改名)；[晨间 Quickstart 草案](../MORNING-QUICKSTART.md)。
