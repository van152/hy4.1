# R2 Wave 14 — L5 分域热表、coding 冷读与会话间换表

范围：Hy4.1-flash-INT4，RX 9070 XT（G0）+ Radeon VII（VII）+ Ryzen 3900X / 60 GiB RAM。分析基线 `8190b21`。封稿在 `main` `21b1498` 上复核：L19 已合入、L22 新增工单；expert planner/装载 policy、路由、target decode 与 L5 输入相对基线不变，Engram I/O 已更新。本轮零 GPU、零 SSH、不打开 checkpoint；交付静态表和设计，不实施 [L21](../../control/briefs/L21-domain-hotset-profiles.md) 的运行时 API。

## 结论

1. **首选常驻 coding worker 冷启动用 `code.order`。** 同 5,207 槽，coding K1 **46.994% → 70.057%**（73,371 → 109,378 / 156,128），W4 冷读 **1.269011 → 0.716873 GB/token**。原 W4 payload/scales 不变；把专家分去不同设备不保证 FP32 归约逐位不变。
2. **混合流量别默认用纯 code。** `code+en` 在 code/en 为 **59.113% / 62.876%**，`code+zh` 在 code/zh 为 **58.970% / 66.726%**；未知五域混用仍以 `global` 为起点。已交付含 chat 在内的八份完整 order。
3. **组合吞吐只能给条件估价。** 5,207 槽、10c/40 GB/s、沿用 normal 残差、冷 HYCB 例和 G0 草稿成本：假定 AL8=3.8 / 6.0 时，组合最优是 **V4 / V7、28.495 / 37.956 tok/s**，每提交冷读 **0.560931 / 0.464493 GB**。修后 AL、真实错误分支冷并集、解包时延与质量均未实测；W2/W3 是有损轨。
4. **全量热集不是 200 ms 级切换。** `code→zh` 的热集 Δ 是 **8,270 IDs / 28,783.5 MiB / 2,128.5 ms（VII 等效）**，另有 **267** 个共同热专家 canonical owner 变更；按 G0/VII 历史逐向线速串行约 **2.844 s** payload。先用常驻表或小规模 owner-preserving 局部换表，真实 p95 放行前不逐会话换整表。

## 1. 数据、排序及加载契约

- [L5 台账](../../control/ledger/L5-expert-trace-and-hotset.json) 与 [冻结的 routes.npz](../../tracks/hotset/routes.npz)：60 请求，40 train / 20 test，每域 8 / 4；2,133 / 1,103 行。每行 41 个 MoE 层 × top-16 = 656 条路由，全库 **2,122,816 条路由**，不是 212 万 token。按请求隔离，滑窗不跨请求。第 0 层 dense，实际 12 DSA + 30 SWA。
- `c_d(l,e)` 为域 `d` 的训练计数，`n_d` 为训练行数。单域用 `c_d`；`global` 加总五域计数；`code-en` / `code-zh` 用精确整数 `n_b*c_code + n_code*c_b`，即两域的**每 token**收益等权，不直接拼接长短不等的语料池。给定同大小 panel 与容量，前缀最大化训练 K1 命中，不保证 K8 并集或时延最小。**留出不参与排名。**
- 排序 `(-score, 层内 rank, layer)`，同层同分小 logical ID 优先。每表恰好 20,992 个 ID，各出现一次，每行一个 ASCII 十进制 `(layer-1)*512+id`，不是 41 行固定 owner `.map`，也不是 logical ID→rank 的 `HY4_RANKS`。专家权重共 76,611,059,712 B；每个 panel 四块原 W4 values/scales，**3,649,536 B = 3.48046875 MiB**。GB/GB/s 均十进制，MiB/GiB 均二进制。
- [expert_plan.hpp](../../engine/core/expert_plan.hpp)：A0 `allocate_hot` 校验全排列并过滤有效层范围，取 `G0+VII` 基础前缀；在前缀内按层内 rank→layer round-robin 分 G0，余下归 VII。`plan_hot` 在选 G0 基准前扣回已含的 KV credit，允许 reinvest 才只往 G0 添整 panel，不挪 VII 基础 ID。B25 `plan_split` **先**按 layer owner（1…24 / 25…41）过滤，再耗用逐卡及逐层 quota；不是 A0 全局前缀。槽填满也必须读完整文件并拒绝尾部数据。
- [tier_loader.cpp](../../engine/core/tier_loader.cpp) / [layout.hpp](../../engine/target/layout.hpp)：装载时设 `HY4_EXPERT_ORDER=<绝对路径>`，可选 `HY4_BASE_SLOTS=<G0>,<VII>` 上限，A0 冻结基准可用 `HY4_REINVEST=0`。不要同时设 `HY4_EXPERT_MAP` / `HY4_RANKS`，也不要在 [run.sh](../../engine/target/run.sh) 开会自动生成 ranks 的 `HOT=1`。逐卡 HIP/sysfs 的较紧余量扣固定权重、KV、workspace、overhead 与 reserve 后才有实际槽数；训练排名不是 live fit。本轮未启动引擎。

| 域 | train 请求 / 行 | test 请求 / 行 | test 路由分母 |
|---|---:|---:|---:|
| code | 8 / 478 | 4 / 238 | 156,128 |
| math | 8 / 442 | 4 / 243 | 159,408 |
| zh | 8 / 316 | 4 / 157 | 102,992 |
| en | 8 / 388 | 4 / 206 | 135,136 |
| chat | 8 / 509 | 4 / 259 | 169,904 |
| 总计 | 40 / 2,133 | 20 / 1,103 | 723,568 |

### 工件及校验覆盖

[生成器](../../tracks/hotset/domain_profiles.py) 的 `--metrics` 检查现有工件并输出整数 JSON，只有加 `--write` 才重生。它固定 NPZ SHA-256 `62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9`，用现行 `analyze.py` 与独立 `lexsort` 双算，逐文件比对 ASCII 原始字节和全排列。

| order | SHA-256 |
|---|---|
| [global.order](../../tracks/hotset/profiles/global.order) | `862ae03425e9c9b123bf79c99afff768f2686c1cc19bbc3d74ae37d9c9cfa3b4` |
| [code.order](../../tracks/hotset/profiles/code.order) | `21c226bb85e732d04f5c2eb994288f8a108ac3e307189ef24a6619e3fb97f53c` |
| [math.order](../../tracks/hotset/profiles/math.order) | `511bf5e5e105b62cc3f2185095e016a295d3c01305b17919f289c3e37ceb8a0c` |
| [zh.order](../../tracks/hotset/profiles/zh.order) | `cd9a986837f5d3d7f1f5130c61dc6fb054a13cb2b655238c7019dbe622163ae4` |
| [en.order](../../tracks/hotset/profiles/en.order) | `15eeb03ecd6641034711855f2aeed9dede2b6752247c6e781e64bce21af71c0a` |
| [chat.order](../../tracks/hotset/profiles/chat.order) | `9eef83a7627f543adee93130e64c2f689dc93fc77391bb3af22fa73812ca349d` |
| [code-en.order](../../tracks/hotset/profiles/code-en.order) | `f73399c86fcc85f51448b06e289ff3a1efb229ae97d5d75453b6a8b3d918f07b` |
| [code-zh.order](../../tracks/hotset/profiles/code-zh.order) | `a6549a3e44258b17c582381b8e9a657ffff76f66f36bb4d24056e2521df9cf93` |

独立 CPU 复算不调用生成器的计数/owner 函数：直接读原 NPZ 的请求边界和 train 标志，重新聚合训练计数、用独立排序和逐层枚举复建 owner、用留出索引直接取命中，并用逐窗 unique 及 3×3 转移计数对拍。**八份文件（每份 114,842 B）、160 格命中矩阵、144 行冷窗统计和 84 对 A0 owner 转移全部一致。**

**C++ 覆盖：** 已对照实际 planner 的流解析、槽配额和 policy 分派源码。本机 PATH 和工作区未发现可用 C++17 编译器，当前尚未执行真实 `allocate_hot/plan_hot/plan_split`，不能把 Python 对拍写成原生测试 PASS。现成 CPU 入口 [test_kv.cpp](../../engine/target/test_kv.cpp) 的 `test_kv <order>` 打印 A0 533/4,223 基准 + 206 G0 reinvest 后的 owner，`test_kv b25 <order>` 打印 B25 2,773/2,351；host 编码为 2（生成器内部为 −1）。接到 C++17 工具链时优先跑原文件，再用 CPP planner 固定 1,066/4,141 对完整 owner，检查重复 ID、越界、截断、尾垃圾拒绝。那些是 CPU 测试，不用 GPU 或 checkpoint。

## 2. 五域全矩阵：专表、global、两种双语表

**A0、(1,066, 4,141)=5,207 槽，无 reinvest。** 与 [Wave 13](R2-wave13-domain-profiles-and-batching.md) 的总热容量相同，但卡归属用当前 round-robin 重算。单元格是 **K1 命中率（命中整数）**；各列分母见 §1。

| 训练 profile ↓ / 留出 → | code | math | zh | en | chat |
|---|---:|---:|---:|---:|---:|
| global | 46.994% (73371) | 58.449% (93172) | 63.884% (65795) | 61.330% (82879) | 63.818% (108429) |
| code | 70.057% (109378) | 41.956% (66881) | 26.215% (26999) | 26.577% (35915) | 28.481% (48391) |
| math | 35.759% (55830) | 71.692% (114282) | 37.839% (38971) | 42.415% (57318) | 40.539% (68877) |
| zh | 23.694% (36993) | 33.189% (52906) | 76.525% (78815) | 59.236% (80049) | 49.260% (83695) |
| en | 23.109% (36079) | 39.030% (62217) | 52.175% (53736) | 73.926% (99900) | 50.806% (86322) |
| chat | 24.728% (38607) | 35.049% (55871) | 57.492% (59212) | 53.659% (72512) | 74.075% (125857) |
| code-en | 59.113% (92292) | 43.335% (69080) | 46.132% (47512) | 62.876% (84968) | 43.499% (73907) |
| code-zh | 58.970% (92068) | 38.643% (61600) | 66.726% (68722) | 49.059% (66297) | 42.131% (71582) |

K1 每个冷路由触达一个 panel，`GB/token = B*(656*N - hits)/(10^9*N)`。这是逻辑 CPU 冷权重读量，不是 DDR 控制器计数或 GPU 实测。全局五域路由微平均 **423,646 / 723,568 = 58.54958%**。

| profile | code GB/tok | math GB/tok | zh GB/tok | en GB/tok | chat GB/tok |
|---|---:|---:|---:|---:|---:|
| global | 1.269011 | 0.994776 | 0.864661 | 0.925795 | 0.866236 |
| code | 0.716873 | 1.389632 | 1.766492 | 1.757819 | 1.712224 |
| math | 1.537988 | 0.677732 | 1.488197 | 1.378639 | 1.423559 |
| zh | 1.826838 | 1.599518 | 0.562005 | 0.975932 | 1.214760 |
| en | 1.840854 | 1.459679 | 1.144978 | 0.624248 | 1.177743 |
| chat | 1.802089 | 1.554988 | 1.017686 | 1.109459 | 0.620661 |
| code-en | 0.978873 | 1.356606 | 1.289658 | 0.888786 | 1.352681 |
| code-zh | 0.982308 | 1.468946 | 0.796622 | 1.219565 | 1.385443 |

- 五个对角专表相对 global 增 **23.062 / 13.243 / 12.642 / 12.595 / 10.258 pp**（code/math/zh/en/chat），各省 **0.552138 / 0.317044 / 0.302656 / 0.301547 / 0.245576 GB/token**。20 个留出请求的正确域专表都增命中，coding 四请求的增幅 **18.13–26.64 pp**。只据四请求/域，不能给分布外泛化承诺。
- 交叉域损失可以比命中收益大：纯 code 在 zh / en 分别只有 **26.215% / 26.577%**，而 global 为 **63.884% / 61.330%**。zh→en **59.236%**，en→zh **52.175%**，迁移并不对称。五域等权宏均值 global **58.895%**，此处比其余单表高；不是一张表能达到的逐域 oracle。
- 按两个已知域各半 **token**，code+en 等权命中 **60.994% vs global 54.162%**；code+zh **62.848% vs global 55.439%**。仅在假设混流只含题设两域、以 K1 命中作收益时，blend 优于两端纯表的 coding token 份额分别是 **23.48–76.84%（en）**、**21.74–78.51%（zh）**。这是留出上的线性交点而非在线分类规则；math/chat 掺入、DDR/卡负载不等或换表成本都会改变选择。

### 逐卡容量敏感性（不是启动证明）

更紧的两个 A0 场景和 B25 下同一批留出。整数见 `cases.w10.hits`、`cases.l13.hits`、`b25_hits`。L13 行是不消费 Q8 credit 的 533/4,223 基准，不冒充 739/4,223；B25 是 4 Ki BF16 S+ 布局的 2,773/2,351，不允许跨 owner 层借槽。这些不等于本轮启动或同 context/KV 的物理性能对照。

| 布局 / 槽 G0/VII | profile | code | math | zh | en | chat |
|---|---|---:|---:|---:|---:|---:|
| A0 1,011/4,016 | global | 45.882% | 57.473% | 63.007% | 60.360% | 62.741% |
| A0 1,011/4,016 | code | 69.100% | 40.989% | 25.441% | 25.668% | 27.394% |
| A0 1,011/4,016 | math | 35.015% | 70.845% | 36.564% | 41.234% | 39.392% |
| A0 1,011/4,016 | zh | 22.906% | 32.045% | 75.580% | 58.167% | 48.190% |
| A0 1,011/4,016 | en | 22.548% | 38.211% | 51.378% | 72.964% | 49.483% |
| A0 1,011/4,016 | chat | 24.210% | 34.372% | 56.423% | 52.347% | 73.116% |
| A0 1,011/4,016 | code-en | 58.013% | 42.371% | 45.314% | 61.782% | 42.722% |
| A0 1,011/4,016 | code-zh | 57.873% | 37.840% | 65.702% | 48.100% | 41.126% |
| A0 533/4,223 | global | 44.142% | 55.935% | 61.442% | 58.807% | 61.263% |
| A0 533/4,223 | code | 67.691% | 39.472% | 24.290% | 24.549% | 26.199% |
| A0 533/4,223 | math | 33.923% | 69.458% | 34.821% | 39.707% | 37.877% |
| A0 533/4,223 | zh | 21.913% | 30.674% | 74.345% | 56.516% | 46.590% |
| A0 533/4,223 | en | 21.627% | 36.868% | 49.985% | 71.303% | 47.791% |
| A0 533/4,223 | chat | 23.267% | 33.074% | 54.803% | 50.688% | 71.559% |
| A0 533/4,223 | code-en | 56.429% | 40.851% | 43.750% | 60.041% | 41.130% |
| A0 533/4,223 | code-zh | 56.290% | 36.529% | 64.013% | 46.845% | 39.674% |
| B25 2,773/2,351 | global | 46.400% | 58.144% | 63.349% | 60.815% | 63.105% |
| B25 2,773/2,351 | code | 69.606% | 41.669% | 25.815% | 26.083% | 28.027% |
| B25 2,773/2,351 | math | 35.253% | 71.245% | 36.710% | 42.029% | 40.247% |
| B25 2,773/2,351 | zh | 23.370% | 32.527% | 76.172% | 58.493% | 48.746% |
| B25 2,773/2,351 | en | 22.770% | 38.562% | 51.104% | 73.262% | 49.778% |
| B25 2,773/2,351 | chat | 24.349% | 34.611% | 57.087% | 53.151% | 73.631% |
| B25 2,773/2,351 | code-en | 58.360% | 42.955% | 45.521% | 62.234% | 43.233% |
| B25 2,773/2,351 | code-zh | 58.585% | 38.236% | 66.066% | 48.533% | 41.378% |

## 3. coding 专表 × 修后 DFly2.1 × 冷混位

### 精确的是 L5 滑窗工作量，不是修后接受率

对 coding 留出的每个请求，在原路由上枚举连续 `V=1…8` 滑窗。逐层去重得到 `U`（不同冷专家 panels）、`M`（真实活行）、`P`（旧模板补齐行）；表的 U/M/P 是所有 `N` 个窗口的整数和。**任何已送验的行都计费**，不能用接受前缀删掉已执行的行。真实 draft 错误分支会走其他 token 和路由，L5 没有 proposal、错误分支路由、激活或 logits；`U*B` 对下列参考路径精确，不是修后实际工作量。压缩列假定每个 cold panel 都使用 L12 固定分配；真正 HYCB 量化后需对触达 ID 求 `sum(packed_bytes[e])`。

| V | 窗 N | global U / M / P | code U / M / P | code-en U | code-zh U | global W4 GB/窗 | code W4 GB/窗 | code HYCB 例 GB/窗 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 238 | 82757 / 82757 / 82757 | 46750 / 46750 / 46750 | 63836 | 64060 | 1.269011 | 0.716873 | 0.467305 |
| 2 | 234 | 142545 / 162565 / 162565 | 85092 / 91751 / 91751 | 113975 | 114441 | 2.223176 | 1.327121 | 0.865105 |
| 3 | 230 | 193204 / 239612 / 248993 | 119117 / 135153 / 137302 | 157704 | 158382 | 3.065674 | 1.890095 | 1.232088 |
| 4 | 226 | 238121 / 313911 / 325086 | 150018 / 176897 / 180431 | 197026 | 197948 | 3.845271 | 2.422549 | 1.579177 |
| 5 | 222 | 278307 / 385454 / 412258 | 178386 / 217154 / 223886 | 232684 | 233876 | 4.575187 | 2.932550 | 1.911629 |
| 6 | 218 | 314342 / 454368 / 490072 | 204460 / 256020 / 266030 | 264961 | 266463 | 5.262397 | 3.422863 | 2.231248 |
| 7 | 214 | 346353 / 520559 / 562232 | 228126 / 293306 / 306344 | 294041 | 295746 | 5.906672 | 3.890439 | 2.536045 |
| 8 | 210 | 374854 / 583939 / 630544 | 249824 / 329156 / 344984 | 320359 | 322286 | 6.514491 | 4.341627 | 2.830159 |

- 同一层的一次读取可供该 panel 的 `m` 个行复用。V1 与 §2 一致；V8 的 unique 冷比例不是 K1 的 29.94%。生成器另外输出固定 **210 个 V8 起点**的 V1…8 `paired_code`，消除各宽尾部覆盖差，不消除 proposal-conditioned 选择偏差。
- [L12](../../control/ledger/L12-cold-mixedbit-and-10core-avx2.json) HYCB v1 合成固定分配含 metadata/对齐：`X=2,379,008 B`，`B/X=1.534057893×`；identity `3,655,936 B` 反比原 W4 大。只替换 host cold 读项，GPU hot 保持原 INT4-g128 与 BF16 scales 逐字节原样。W2/W3 有损；Windows 合成低 `m` 大并集 `U=115/128` 反慢，stock target 仍用 W4。DSA-only Q8_0 是另一个有损开关，这里不靠它提命中或吞吐。
- [L7 mspeed normal](../../control/ledger/L7-spec-e2e-and-sync-kill.json) 的 flat138：**59.791507 ms/K1**、**197.177728 ms/K8**，旧 K1 **16.724783 tok/s**，K8 **40.572534 positions/s**，均非本表新配置实测。另趟 fenced 的 sync 桶不混入，不再抵扣已有 sync-kill、GPU hot/shared 与 CPU 并行、Engram AIO。新合入的 [L19](../../control/ledger/L19-vit-wmma-and-engram-prefetch.json) 可在 embedding 前合并四站最多 512 行、1,024 页，分层按需收割；mock/cross-compile 不等于真实 SSD 等待。这里也不给 L19 新的残差折扣。
- 修后 [Target::append / capture / rewind](../../engine/target/target.cpp) 取最后**已提交输入**的 post-`model.norm` 行，与五个同源 taps 一起交给 DFly；末尾 correction/bonus 仍是 pending 输入。见 [decode](../../engine/target/decode.hpp)、[proposal](../../engine/runtime/proposal.hpp) 及 [Wave 9](R2-wave9-postbugfix-and-10core.md)。旧 L7 的 pre-RMSNorm 接受记录不可外推。[L6](../../control/ledger/L6-dfly-sub3ms.json) G0 h2048 eager p50 **4.72571 ms** 只作草稿成本代理（h64 3.93070 ms；VII h2048 9.86832 ms，不拿 G0 价格给 B25）。现无修后联合 `(接受前缀, 选择宽度, 冷并集, 墙钟)` 样本。

### 同钟条件模型、分项估价与盈亏门

`C(V)=1+min(L,V-1)`，`L` 为连续命中前缀，额外 1 是 correction 或全收 bonus。例子假设每步条件接受恒为 `p`，`E[C(V)] = sum_{j=0}^{V-1} p^j`；由假定 `AL8=E[C(8)]` 解 `p`，**不用固定 AL8 当每宽的分子**。相同 AL8 允许不同前缀曲线。线上须按已选 V 和 offer 内容联合统计；吞吐是总 commits / 外层 normal decode 墙钟，不平均逐窗 rates。V1 仅在真绕过草稿时免付；paid-V1 保留 `d`。

沿 [Wave 10](R2-wave10-lc-beam-and-50tps.md) 同钟代理，`u=U/N`，`m=M/N`，`g_V=b*u/1e9`，`b=B` 或 `X`。以下以 ms/窗计。

```text
T(V) = rho*S_V + 1000*g_V/beta + (12/n)*a_V*m/1000 + delta*u/1000 + d*I(paid)
GB/commit = g_V/E[C(V)]       tok/s = 1000*E[C(V)]/T(V)
```

`S_V` 由 L7 normal 墙钟减同趟 CPU 的 **29.412496–52.750863 ms** 两端插值；`rho=1` 为主场景，`rho<1` 仅假想未来净降暴露时间。用历史 12c / 46.4443 GB/s 顺读先扣 L7 实际 cold bytes 读项，再按 L5 flat138 的 `P/U` 校准 `a_V`（**12.501340–12.792736 μs/活行**）；新布局按实际 `M` 计。这是校准代理，不保证换 owner 后的残差、热卡路径或线性核数缩放。主场景 10c/40 GB/s，另有 9c/38 GB/s；`d=4.72571 ms`，mix 增量 `delta=5 µs/unique panel`（未测），W4 的 `delta=0`。单会话、无额外并发/cascade/L3 probe 优惠。

#### 分项：同宽比较及选宽后的提交收益

固定 V3、`AL8=3.8`，三行均付 DFly，**相同 2.3605 commits/窗**。这张表只改变 placement 或冷存储；不会把选宽差算进热表提速。

| V3 配置 | 残差 ms | DDR 读 ms | 活行代理 ms | 增量解包 ms | 草稿 ms | 总 ms/窗 | GB/窗 | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global W4 | 36.081 | 76.642 | 15.733 | 0.000 | 4.726 | 133.181 | 3.065674 | 17.724 |
| code W4 | 36.081 | 47.252 | 8.874 | 0.000 | 4.726 | 96.933 | 1.890095 | 24.352 |
| code HYCB 例 | 36.081 | 30.802 | 8.874 | 2.590 | 4.726 | 83.072 | 1.232088 | 28.415 |

接下来每条 DFly 行各自枚举 `V=1…8` 选条件最快；V1 不付 draft。主场景 `rho=1`，10c/40 GB/s。两个 AL8 都不是修后测量。

| 假定 AL8 | 配置 | V | E[C(V)] | GB/commit | ms/窗 | tok/s |
|---:|---|---:|---:|---:|---:|---:|
| 3.8 | global W4，串行 | 1 | 1.0000 | 1.269011 | 66.354 | 15.071 |
| 3.8 | code W4，串行 | 1 | 1.0000 | 0.716873 | 50.281 | 19.888 |
| 3.8 | code HYCB 例，串行 | 1 | 1.0000 | 0.467305 | 45.024 | 22.210 |
| 3.8 | global W4 + DFly | 3 | 2.3605 | 1.298763 | 133.181 | 17.724 |
| 3.8 | code W4 + DFly | 3 | 2.3605 | 0.800733 | 96.933 | 24.352 |
| 3.8 | global HYCB 例 + DFly | 3 | 2.3605 | 0.846619 | 110.699 | 21.323 |
| 3.8 | code HYCB 例 + DFly | 4 | 2.8153 | 0.560931 | 98.798 | 28.495 |
| 6 | global W4，串行 | 1 | 1.0000 | 1.269011 | 66.354 | 15.071 |
| 6 | code W4，串行 | 1 | 1.0000 | 0.716873 | 50.281 | 19.888 |
| 6 | code HYCB 例，串行 | 1 | 1.0000 | 0.467305 | 45.024 | 22.210 |
| 6 | global W4 + DFly | 7 | 5.4598 | 1.081846 | 239.030 | 22.842 |
| 6 | code W4 + DFly | 7 | 5.4598 | 0.712560 | 172.375 | 31.674 |
| 6 | global HYCB 例 + DFly | 7 | 5.4598 | 0.705219 | 195.715 | 27.897 |
| 6 | code HYCB 例 + DFly | 7 | 5.4598 | 0.464493 | 143.846 | 37.956 |

- **同一硬件价及 V1：** global W4 → code W4 将 **1.269011 → 0.716873 GB/commit**（节省 **0.552138**，其中无压缩），条件 **15.071 → 19.888 tok/s**。再把 code 的冷读按 HYCB 例变为 **0.467305 GB/commit**（再少 **0.249568**），加解包后 **22.210 tok/s**。V3 固定时，只换 profile 省 **1.175579 GB/窗、36.248 ms/窗**；只换 code 冷格式另省 **0.658006 GB/窗、13.861 ms/窗**。这些是模型内同宽差，不乘倍率。
- **再付草稿的组合：** 假定 AL8=3.8（`p=.769038`），最优 code HYCB 为 V4、**28.495 tok/s**，相对 global W4 V1 **1.891×**；但 0.560931 GB/commit 比同格式串行**多** 0.093625 GB/commit。把摊销残差带来的吞吐升误说成总冷读下降是错的；盲用 V8 反为 **24.014 tok/s / 0.744779 GB/commit**。V3 为 **28.415 tok/s** 且少读，可作为短宽保护对照。固定 210 起点的复算仍选 V4，**28.460 tok/s**，不是额外硬件验证。
- AL8=6.0（`p=.915783`）时组合选 V7，**37.956 tok/s / 0.464493 GB/commit**，比 global W4 V1 **2.519×**；此时较 code HYCB V1 少读约 **0.002812 GB/commit**。同一模型 AL8=2.0 时组合 V2 仅 **22.479 vs 22.210 tok/s**，严格 W4 code 则保持 V1。这三个结果是不同接受假设，不是区间置信界。即使 AL8 都是 3.8，仅从非增生存率推 V3 的提交均值仍可在 **1.8000–3.0000**，不能由 AL8 单点选宽。
- **门槛：** 组合下 V2 首次超过其自身串行时需 `p>.484092`（恒定 p 对应 AL8 > **1.932484**）；code W4 为 `.522481` / **2.082528**。如果已经付了草稿但 V1 才验，组合是 **49.750 ms/commit、20.101 tok/s**，不是未付草稿的 22.210。相同 `U/M` 时，5 µs 只是解包例，比 W4 多出的工作须小于 `(B-X)/(beta*1000)` μs/panel（40 GB/s 为 **31.7632 µs**），才有裸净读/解包收益；热暴露和验收变化会进一步移动门线。更一般地，若精确后续路不变，DFly 相对同配置串行少读的必要比较是 `E[C(V)] > u_V/u_1`，不是 `V>1`。
- `rho=1` 时，组合的 30/40/50 tok/s 需要 AL8 至少 **4.194076 / 6.329619 / 7.912024**（V4/8/8）；即使全收、模型上沿也只有 **50.556**。严格 W4 code 对应 **5.602643 / 7.603160 / 不达**。固定 AL8=6 时，组合要过 40/50，暴露残差系数分别须 **≤.851258 / ≤.310118**（枚举宽度条件下）；不能把名义热带宽或旧 sync-kill 当成已获得的折扣。

| coding + draft 允许绕过 + HYCB 参数变化 | AL8 | V | E[C(V)] | GB/commit | ms/窗 | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 5,207；9c/38；ρ=1，δ=5 | 3.8 | 3 | 2.3605 | 0.521970 | 85.679 | 27.550 |
| 5,027；9c/38；ρ=1，δ=5 | 3.8 | 3 | 2.3605 | 0.538319 | 87.092 | 27.103 |
| 5,027；9c/38；ρ=1，δ=5 | 6.0 | 7 | 5.4598 | 0.478663 | 152.460 | 35.811 |
| 4,756；10c/40；ρ=1，δ=5 | 3.8 | 3 | 2.3605 | 0.562065 | 86.339 | 27.340 |
| 5,207；10c/40；ρ=.5，δ=5 | 3.8 | 3 | 2.3605 | 0.521970 | 65.032 | 36.297 |
| 5,207；10c/40；ρ=.5，δ=5 | 6.0 | 6 | 4.8699 | 0.458168 | 106.149 | 45.878 |
| 5,207；10c/40；ρ=.25，δ=5 | 3.8 | 1 | 1.0000 | 0.467305 | 22.965 | 43.545 |
| 5,207；10c/40；ρ=.25，δ=5 | 6.0 | 5 | 4.2258 | 0.452369 | 82.091 | 51.477 |
| 5,207；10c/40；ρ=1，δ=0 | 3.8 | 4 | 2.8153 | 0.560931 | 95.479 | 29.486 |
| 5,207；10c/40；ρ=1，δ=10 | 6.0 | 7 | 5.4598 | 0.464493 | 149.176 | 36.600 |

放行需要三步、不可互代：

1. **原 W4 + FP32 KV、固定 topology 和 quota**：先在已验证安全核上做同 profile serial/check8，再换表 A/B；检查逐步 greedy、全 logits、margin/ties、prefix/KV rollback。原 top-16/gain/提交语义不动。**面板字节无损，不推出整机逐位 parity**：owner 改变可改变 FP32 分片归约先后。
2. **修后 DFly off/on**：用同 prompts、同 normal decode 边界，按已选 V 记 proposal、连续接受、送验行、实际冷 U/M、字节和草稿/外层墙钟。拒绝窗、paid-V1 照计；TTFT/首 token/prefill/重载另列。对 math/en/未知负载保留未查 Suffix、未付草稿的同配置串行对照。
3. **HYCB 另验质量**：用真权重冻结量化 manifest，做原 W4 对照（L12 的 L0 小样本无 greedy flip、平均 ΔNLL 门只是拒绝门），报生产访问加权压缩比、真实解包和质量。exact verify 相对某个近似 target，不保证复现原 W4/FP32 target。先固定 slot/format 消融；省下的是 RAM，不自动增加 VRAM slots。本轮没有这样的硬件结果。

## 4. 对称差与逐卡转移：A0，5,207 槽

令 `n_xy` 是旧 owner `x` → 新 owner `y` 的专家数，`x,y∈{H,0,1}`，H 为 host。等热槽有 `x_new=n_H0+n_H1=n_0H+n_1H`，热集 **`Δ=2*x_new`**。对卡 `d` 新入/腾退各 `q_d`，`q_0+q_1=x_new+n_01+n_10`。反向换表时两列跨卡方向互换，`q_d` 不变。默认 W4、同配额、无完整 host 镜像、无 P2P：共同热但 owner 变更需要**源卡 D2H + 目的卡 H2D**，不在热集对称差内。

- **VII 等效** `Δ*B/14.18e6` ms：假想单双方向都按 VII 价串行；对称差已含来/去两边，不能再乘二。该列不含共同热跨卡，单方向等效是该列一半。
- **逐卡**按 [L1 历史单流 pinned 实测](../../control/ledger/L1-memory-tier-loader.json) H2D/D2H：G0 **6.5056 / 6.5624 GB/s**、VII **14.1751 / 14.2759 GB/s**。每卡两方向各算 `q_d*B`；末列是四项相加的**串行 payload 参考**，未计 drain、launch、校验、DDR 同时竞争、SSD、publish，非墙钟。
- 两方向分别分批、两卡能满速并行且 staging/依赖允许时，参考 `max(T0_down,T1_down)+max(T0_up,T1_up)`；理想四向重叠也至少需表中最大的单方向时间（在所设的历史线速下）。单流数据不证明 full duplex 或并行。无 P2P 的跨卡额外对 DDR staging 写读；46.4443 GB/s 顺读和 20.2017 GB/s 单向 memcpy 并非组合速率。

| A→B | x_new | Δ IDs | Δ MiB | VII 等效 ms | q0 | q1 | 0→1 / 1→0 | G0 H2D/D2H ms | VII H2D/D2H ms | 串行 payload ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| global → code | 3015 | 6030 | 20987.2 | 1552.0 | 818 | 3097 | 300/600 | 458.9/454.9 | 797.4/791.7 | 2502.9 |
| global → math | 2432 | 4864 | 16929.0 | 1251.9 | 631 | 2644 | 320/523 | 354.0/350.9 | 680.7/675.9 | 2061.5 |
| global → zh | 2353 | 4706 | 16379.1 | 1211.2 | 579 | 2596 | 301/521 | 324.8/322.0 | 668.4/663.6 | 1978.8 |
| global → en | 2337 | 4674 | 16267.7 | 1203.0 | 555 | 2576 | 270/524 | 311.3/308.7 | 663.2/658.5 | 1941.8 |
| global → chat | 2019 | 4038 | 14054.1 | 1039.3 | 536 | 2311 | 319/509 | 300.7/298.1 | 595.0/590.8 | 1784.6 |
| global → code-en | 1773 | 3546 | 12341.7 | 912.6 | 502 | 2083 | 311/501 | 281.6/279.2 | 536.3/532.5 | 1629.6 |
| global → code-zh | 1860 | 3720 | 12947.3 | 957.4 | 488 | 2156 | 296/488 | 273.8/271.4 | 555.1/551.2 | 1651.4 |
| code → math | 3357 | 6714 | 23367.9 | 1728.0 | 869 | 3020 | 178/354 | 487.5/483.3 | 777.5/772.0 | 2520.3 |
| code → zh | 4135 | 8270 | 28783.5 | 2128.5 | 969 | 3433 | 111/156 | 543.6/538.9 | 883.9/877.6 | 2844.0 |
| code → en | 4180 | 8360 | 29096.7 | 2151.6 | 959 | 3486 | 93/172 | 538.0/533.3 | 897.5/891.2 | 2860.0 |
| code → chat | 3979 | 7958 | 27697.6 | 2048.2 | 958 | 3391 | 111/259 | 537.4/532.8 | 873.1/866.9 | 2810.1 |
| code → code-en | 2172 | 4344 | 15119.2 | 1118.0 | 536 | 2336 | 536/164 | 300.7/298.1 | 601.4/597.2 | 1797.4 |
| code → code-zh | 2149 | 4298 | 14959.1 | 1106.2 | 597 | 2303 | 596/155 | 334.9/332.0 | 592.9/588.7 | 1848.6 |
| math → zh | 3510 | 7020 | 24432.9 | 1806.8 | 906 | 3085 | 207/274 | 508.3/503.9 | 794.3/788.7 | 2595.0 |
| math → en | 3098 | 6196 | 21565.0 | 1594.7 | 863 | 2795 | 239/321 | 484.1/479.9 | 719.6/714.5 | 2398.2 |
| math → chat | 3374 | 6748 | 23486.2 | 1736.7 | 868 | 3023 | 181/336 | 486.9/482.7 | 778.3/772.8 | 2520.8 |
| math → code-en | 3149 | 6298 | 21920.0 | 1620.9 | 813 | 2879 | 292/251 | 456.1/452.1 | 741.2/736.0 | 2385.4 |
| math → code-zh | 3412 | 6824 | 23750.7 | 1756.3 | 840 | 3087 | 262/253 | 471.2/467.1 | 794.8/789.2 | 2522.3 |
| zh → en | 2354 | 4708 | 16386.0 | 1211.7 | 612 | 2375 | 236/397 | 343.3/340.4 | 611.5/607.2 | 1902.3 |
| zh → chat | 2537 | 5074 | 17659.9 | 1305.9 | 795 | 2643 | 540/361 | 446.0/442.1 | 680.5/675.7 | 2244.2 |
| zh → code-en | 3009 | 6018 | 20945.5 | 1548.9 | 706 | 2839 | 284/252 | 396.1/392.6 | 730.9/725.8 | 2245.4 |
| zh → code-zh | 2031 | 4062 | 14137.7 | 1045.4 | 392 | 2128 | 392/97 | 219.9/218.0 | 547.9/544.0 | 1529.8 |
| en → chat | 2645 | 5290 | 18411.7 | 1361.5 | 798 | 2675 | 515/313 | 447.7/443.8 | 688.7/683.8 | 2264.0 |
| en → code-en | 2038 | 4076 | 14186.4 | 1049.0 | 448 | 2132 | 448/94 | 251.3/249.1 | 548.9/545.0 | 1594.4 |
| en → code-zh | 3203 | 6406 | 22295.9 | 1648.7 | 691 | 3054 | 374/168 | 387.6/384.3 | 786.3/780.7 | 2338.9 |
| chat → code-en | 3144 | 6288 | 21885.2 | 1618.4 | 813 | 2951 | 288/332 | 456.1/452.1 | 759.8/754.4 | 2422.4 |
| chat → code-zh | 3031 | 6062 | 21098.6 | 1560.2 | 799 | 2913 | 307/374 | 448.2/444.3 | 750.0/744.7 | 2387.2 |
| code-en → code-zh | 1561 | 3122 | 10866.0 | 803.5 | 399 | 1629 | 284/183 | 223.8/221.9 | 419.4/416.4 | 1281.6 |

**最关键的三笔账：**

- **code→zh** 新进/退出各 4,135；另 111 个 G0→VII、156 个 VII→G0；W4 总 link payload **32.130515 GB**。VII 单方向至少约 **884 ms 参考**，两批理想重叠约 **1.762 s**，四项串行 **2.844 s**。**code→math** 新进/退出各 3,357，跨卡 **178+354**，两批约 **1.550 s**，四项串行 **2.520 s**。两者离 200 ms 都很远，不能用 Wave 13 的 80/20 尾或 L17 activation bridge 来报价。
- 如果目的仅是相同 hot **集合**，不是相同 canonical owner map，可保留所有共同热 owner，再按释放槽任意收新 ID。最低搬运次数是 `Δ`；每卡双向各 `q_d-n_(d→peer)`。code→zh 此时 **858/3,277** 换对，code→math **691/2,666**；节省跨卡 payload，但并非同一 owner map。保留共同 owner 也不消除 CPU↔GPU 分组变化的 numerics 风险。
- **global→code** 全表换好才获得 §3 的全部 K1 收益。以同模型 50.281 vs 66.354 ms/commit 为例、不计前缀重算，两卡两批参考约 **1.589 s / 99 tokens** 回本，串行 payload 参考 **2.503 s / 156 tokens**。这些是理想搬运账除以条件收益，不是生产 SLO。优先常驻 worker 直接在冷启动加载，不把这个账加到每个 coding 请求上。

### 5,027 / 4,756 槽及 B25 边界

相同 order 的 owner map 随 quota、拓扑、KV credit 变；不能跨部署缓存 Δ 表。两个 A0 备用档的 28 对整数均随生成器提供，重点方向如下。B25 同拓扑 layer owner 唯一，无 GPU→GPU 热 expert 换位，但仍得按较慢卡的实际 quota、DMA 和 RAM 计。A0→B25 是布局重建：固定权重、DFly/taps/KV 归属也变，不走会话换表。

| A0 基准 G0/VII | A→B | Δ IDs | q0 / q1 | 0→1 / 1→0 | VII 等效 ms |
|---|---|---:|---:|---:|---:|
| 1,011/4,016 | global → code | 5912 | 775 / 3034 | 275 / 578 | 1521.6 |
| 1,011/4,016 | code → math | 6548 | 822 / 2953 | 167 / 334 | 1685.3 |
| 1,011/4,016 | code → zh | 8102 | 917 / 3381 | 102 / 145 | 2085.2 |
| 533/4,223 | global → code | 5688 | 410 / 3027 | 198 / 395 | 1463.9 |
| 533/4,223 | code → math | 6292 | 443 / 3020 | 107 / 210 | 1619.4 |
| 533/4,223 | code → zh | 7772 | 475 / 3555 | 61 / 83 | 2000.3 |

## 5. Idle-window 协议：会话安全边界、局部优先

**现状：启动规划已存在，在线换表不存在。** [Model](../../engine/core/tier_loader.cpp) 固定 arena slices，[Routing](../../engine/target/routing.cpp) 有按设备构建的 pointer tables，[服务](../../engine/server/service.py) 仅允许一个活动序列。B25/cascade 已合并但 opt-in；A0/cascade off 默认。L17 的 IR、mock greedy、stub DMA legs 不证明 native parity 或真实时延。当前 A0 `Budget.host_limit` 默认 `SIZE_MAX`，有 live RAM/reserve 检查；B25 另设 57 GiB 规划帽。L12 的异步 reader ring/祖先 cgroup 检查没回接到活动 loader，不能假定已存在。

1. **选表与回本。** 显式接收下一会话标签，未知用 global。常驻 coding 冷启动选 code，双语用固定 code-en/code-zh。维护 generation、最短驻留与切换冷却；只有在估计 p95 换表代价加护栏低于定义的 idle/SLO，且可回本时才做。用同一配置 `t=总外层 decode ms/总 commits`，至少 `ceil((exposed_morph_ms+extra_prefill_ms)/(t_old-t_new))` 个提交且 `t_old>t_new`。prefix 重算、SSD 读与客户端等候都不能从总成本消失。默认不逐请求切 canonical。
2. **Prepare。** 从实际 `Placement.owner`（包括已经做过的 partial）计算转移，不把旧 profile 名当实际状态。固定拓扑、配额、rank/manifest、values/scales 原始指纹，先构造最终 owner、slot 置换及影子 pointer tables。W4 冷 panel 有 host 原件；若为 HYCB，提升必须从原 W4 checkpoint 或有预算的 W4 backing，**不能**从 W2/W3 无损重构。混位降级使用确定的 manifest/预打包；改变热冷身份可能改变近似 target。空差直接不动。
3. **预算与关 admission。** 各卡单独用 HIP/sysfs 较紧余量，计工作区、保留量、额外 pointer tables、pinned/event/reader ring 及 1–2 个原 panel 的 scratch（裸 **3,649,536–7,299,072 B**），phase peak 也要过。主存验 live MemAvailable、配置的规划帽及有效祖先 cgroup 剩余额，保留 CPU 读算和 OS margin；live 只为现存 payload 之外的增量留空间，不重复新增整模型。5,207 槽原 W4 裸 host 已是 **57,607,925,760 B / 53.6516 GiB**，57 GiB 仅余 **3.3484 GiB**、未扣 reserve；4 GiB reserve 单独已不满足此例。给 4,135 个 code→zh 的退出冷 panel 另留一份需 **15.090831 GB**，全量 spill 或镜像不能默认可行。固定 HYCB 例的裸 host **34.9736 GiB** 不是 W4 backing 或运行峰值。
4. **Drain，不靠 rewind。** admission 与 generation 串行；确认最后一个请求完成/取消、SSE 释放、两卡 expert/graph/桥接/transfer/KV、DFly 捕获、CPU cold workers、Engram AIO 以及 pinned slot 的 host 退休。L19 的 EngramReader 是单调用者、最多一个 outstanding round；被丢弃的 round 会在下次提交前 drain，但会话切换不能把旧 reader 的退休推迟到新生成的第一窗。流内依赖不是主机退休；`rewind(0)` 不是 drain。旧 generation 的 prefix/KV、Engram 历史、DFly borrowed taps 及捕获图失效，新会话按新表 prefill。见 [routing](../../engine/target/routing.cpp)、[memory](../../engine/target/memory.cpp) 和 [L9 延迟事件负例](../../GRAVEYARD.md)。
5. **有界原位搬运。** 保持 retained 物理位置，退出槽给 entrant；定长等槽映射分解为置换环。常见 RAM↔GPU 二元环：先 D2H 到独立 scratch、等退休校验，再 H2D 用仍完整的 RAM 原件填空出来的卡位，确认后复用 host slot。长环保留起点 panel，沿空位反向旋转；跨卡用第二份 scratch 做 D2H→H2D 并等 host 退休，无 P2P。一个专家的四个 tensor slices 未必物理连续；按原布局分别搬 values 和 scales，更新地址配对。对每个旧/新 ID、slot、event 和校验记 journal；目的地未验证不能成为唯一有效副本。只有能验 staging 峰值和故障恢复后，才允许双缓冲、方向并行。
6. **验收、原子发布、失败关闸。** 验占用唯一、B25 layer-local、逐卡 quota、host cold、hot 指纹与地址成对，全部 DMA 退休。仅在一次发布 `{generation,owner,pointers,profile manifest}` 后开 admission。短读、hash 不符、pin/enqueue/event/timeout、预算跌破：未破坏时弃 prepare；已搬运时仅在源副本及设备状态可证的情况下按 journal 逆转并重验，否则保持不可用、用原 checkpoint 受控重载。测试设备状态失效，不能声称无条件瞬间回滚或断电持久性。
7. **验收顺序。** 先 synthetic 四 tensor、延迟 DMA、短读/损坏/完不成 event、并发 admission 拒绝、prefix/cancel/cgroup 回压：无早重用、无半表服务、无超额镜像。仅以后获独立授权才用安全核测单/双方向成组吞吐、SSD promotion、p50/p95 drain+迁移+发布、双卡/host/cgroup 峰值；先原 W4/FP32 native serial/check8/greedy，再修后 DFly，再冷 mix 的质量门。此研究不授权重启和远端测试。

### 部分换表限额：200 ms 不能靠改单位得到

保留共同热 owner，只把 `old\new` 的低分专家换成训练边际为正的 `new\old` 候选，候选按 canonical 目的卡限制；不强行跨卡。用每卡**100 ms 各方向**、按该卡慢方向的历史带宽，整数上限 G0/VII **178/388**。这是期待卡间顺利重叠约 200 ms 才能用的 **payload 上限例**，四方向串行约 398 ms，没算任何 drain、hash 或发布；不许当 200 ms SLA。若按全串行计且每卡每向均分 50 ms，则裸上限 **89/194**，仍需预先扣 margin；实际以测得的 p95 反推更小预算。

| 从 code 到 | G0/VII 交换对 | 留出目标域原 hit | partial | 完整目标 | 训练边际计数 | 捕获目标域增量 |
|---|---:|---:|---:|---:|---:|---:|
| zh | 178 / 388 | 26999 | 43429 | 78815 | 37647 | 31.7% |
| math | 178 / 388 | 66881 | 88488 | 114282 | 44815 | 45.6% |
| en | 178 / 388 | 35915 | 55049 | 99900 | 41310 | 29.9% |
| chat | 178 / 388 | 48391 | 73596 | 125857 | 53536 | 32.5% |

partial 是 566 个换对、两向 **4,131,274,752 B**，没有增加稳态槽数，也不要求全尾 RAM 镜像。它只保证这个冻结训练目标的边际为正，不从四个留出反选候选或承诺下一请求收益。先用这个约束验证 drain、发布及故障恢复；如果连局部都过不了 SLO，回退到固定表/冷启动换表。

## 6. 复算

从仓库根目录运行：

```powershell
python -B tracks/hotset/domain_profiles.py --metrics
```

附录直接读同一生成器整数工作量及原台账；打印分项、选宽、盈亏门和反事实条件，`p`、`delta`、`rho` 不是 observation。

```powershell
python -B -c "from pathlib import Path; f=chr(96)*3; d=Path('docs/research/R2-wave14-domain-matrix-and-morph.md').read_text(encoding='utf-8'); exec(d.split(f+'python\n# wave14_price\n',1)[1].split('\n'+f,1)[0])"
```

```python
# wave14_price
import json
import subprocess
import sys
from pathlib import Path

B, X = 3649536, 2379008
WIDTHS = tuple(range(1, 9))
root = Path.cwd()
metrics = json.loads(subprocess.check_output(
    [sys.executable, "-B", "tracks/hotset/domain_profiles.py", "--metrics"], text=True))
mspeed = json.loads((root / "control/ledger/L7-spec-e2e-and-sync-kill.json").read_text(
    encoding="utf-8"))["target_runs"]["mspeed"]
draft_ms = json.loads((root / "control/ledger/L6-dfly-sub3ms.json").read_text(
    encoding="utf-8"))["dfly"]["A8"]["gpu0_h2048"]["after_us"][0] / 1000
cold = json.loads((root / "control/ledger/L12-cold-mixedbit-and-10core-avx2.json").read_text(
    encoding="utf-8"))["cold"]["bytes"]
assert (B, X) == (cold["raw"], cold["example"])
S, A = [], []
for v, tag in ((1, "decode_k1"), (8, "verify_k8")):
    r = mspeed[tag]
    n, u, _, padded = metrics["legacy"][v - 1]
    calls = r["tokens"] // v
    S.append((r["wall_us"] - r["cpu_us"]) / calls / 1000)
    A.append((r["cpu_us"] / (r["cold_bytes"] / B) - B / (46.4443 * 1000)) / (padded / u))
    assert A[-1] > 0

def lerp(edge, v):
    return edge[0] + (edge[1] - edge[0]) * (v - 1) / 7

def curve(pack, name, paired=False):
    return metrics["cases"][pack]["paired_code" if paired else "curves"][name]

def parts(v, rec, *, mix=False, n=10, beta=None, rho=1., delta=5., draft=draft_ms, paid1=False):
    windows, u, m, _ = rec
    u, m = u / windows, m / windows
    b = X if mix else B
    g = b * u / 1e9
    return (rho * lerp(S, v), 1000 * g / (beta or {9: 38., 10: 40.}[n]),
            12 / n * lerp(A, v) * m / 1000, (delta * u / 1000 if mix else 0.),
            draft if v > 1 or paid1 else 0., g)

def ascend(pred, lo, hi):
    if not pred(hi):
        return None
    if pred(lo):
        return lo
    for _ in range(64):
        m = (lo + hi) / 2
        if pred(m):
            hi = m
        else:
            lo = m
    return hi

def reward(v, p):
    return sum(p ** j for j in range(v))

def parameter(al):
    return ascend(lambda p: reward(8, p) >= al, 0., 1.)

def model(rows, v, p, **kw):
    x = parts(v, rows[v - 1], **kw)
    c = reward(v, p)
    t = sum(x[:5])
    return dict(v=v, c=c, t=t, r=1000*c/t, g=x[-1]/c, cost=x[:5], gwin=x[-1])

def best(rows, p, *, vmin=1, **kw):
    return max((model(rows, v, p, **kw) for v in WIDTHS if v >= vmin), key=lambda x: x["r"])

def compare(pack, al, n=10, rho=1., delta=5.):
    p = parameter(al)
    glob, code = curve(pack, "global"), curve(pack, "code")
    k = dict(n=n, rho=rho, delta=delta)
    return {name: (best(rr, p, mix=mix, **k) if spec else model(rr, 1, p, mix=mix, **k))
            for name, rr, mix, spec in (
                ("global_w4", glob, False, False), ("code_w4", code, False, False),
                ("code_mix", code, True, False), ("global_w4_spec", glob, False, True),
                ("code_w4_spec", code, False, True), ("global_mix_spec", glob, True, True),
                ("code_mix_spec", code, True, True))}

q = {"S": S, "A": A, "p": {al: parameter(al) for al in (2, 3.8, 6, 8)}}
q["l5"] = {al: compare("l5", al) for al in q["p"]}
q["cases"] = {f"{pack}/{n}/{al}/{rho}/{delta}": compare(pack, al, n, rho, delta)
              for pack, n, al, rho, delta in (
                  ("l5", 9, 3.8, 1., 5.), ("l5", 9, 6, 1., 5.),
                  ("w10", 9, 3.8, 1., 5.), ("w10", 9, 6, 1., 5.),
                  ("l5", 10, 3.8, .5, 5.), ("l5", 10, 6, .5, 5.),
                  ("l5", 10, 3.8, .25, 5.), ("l5", 10, 6, .25, 5.),
                  ("l5", 10, 3.8, 1., 0.), ("l5", 10, 6, 1., 10.),
                  ("l13", 10, 3.8, 1., 5.))}
c = curve("l5", "code")
g = curve("l5", "global")
cp = curve("l5", "code", paired=True)
gp = curve("l5", "global", paired=True)
q["reads"] = [[B*gr[1]/gr[0]/1e9,B*cr[1]/cr[0]/1e9,X*cr[1]/cr[0]/1e9]
              for gr,cr in zip(g,c)]
q["paired_reads"] = [[B*gr[1]/gr[0]/1e9,B*cr[1]/cr[0]/1e9,X*cr[1]/cr[0]/1e9]
                     for gr,cr in zip(gp,cp)]
q["samewidth38"] = {nm: [model(rows,v,parameter(3.8),mix=mix) for v in WIDTHS]
                    for nm, rows, mix in (("g4",g,False),("c4",c,False),("cx",c,True))}
q["paired_opt"] = {al: {nm: best(rows,parameter(al),mix=mix)
                        for nm,rows,mix in (("g4",gp,False),("c4",cp,False),("cx",cp,True))}
                   for al in (3.8,6)}
q["gates"] = {}
for nm, rows, mix in (("g4",g,False),("c4",c,False),("cx",c,True)):
    r1 = model(rows, 1, 0., mix=mix)["r"]
    def marker(p):
        return best(rows, p, vmin=2, mix=mix)["r"] >= r1
    z = ascend(marker, 0., 1.)
    # Exact for the model: global optimum over width, cannot exceed AL8=8.
    goals = {}
    for rho in (1., .5, .25):
        goals[rho] = {}
        for rate in (30, 40, 50):
            th = ascend(lambda p: best(rows,p,mix=mix,rho=rho)["r"] >= rate, 0., 1.)
            goals[rho][rate] = None if th is None else (reward(8,th),best(rows,th,mix=mix,rho=rho)["v"])
    q["gates"][nm] = (z, reward(8,z), best(rows,z,vmin=2,mix=mix)["v"], goals)

q["limits"] = {v: dict(zip(("even", "geo", "front"),
    (1+(v-1)*(3.8-1)/7, reward(v,parameter(3.8)), min(v,3.8)))) for v in WIDTHS}
q["mix_unpack_break_even_us"] = (B-X)/(40.*1000)
q["example"] = {
    "paid1": model(c, 1, parameter(3.8), mix=True, paid1=True),
    "rho_gate": {al: {goal: max(
        (1000*reward(v,parameter(al))/goal - sum(parts(v, c[v-1], mix=True)[1:5])) / lerp(S,v)
        for v in WIDTHS) for goal in (30, 40, 50)} for al in (3.8,6)}
}
print(json.dumps(q,separators=(",", ":")))
```

版本证据：[CHARTER](../../CHARTER.md)、[SCOREBOARD](../../SCOREBOARD.md)、[GRAVEYARD](../../GRAVEYARD.md)、[L13](../../control/ledger/L13-grand-unification-v1.json)、[L17](../../control/ledger/L17-vram-cascade-and-b25.json)、[Wave 12](R2-wave12-overlap-and-pruning.md)、[Wave 13](R2-wave13-domain-profiles-and-batching.md)。没有新硬件结果写入台账。
