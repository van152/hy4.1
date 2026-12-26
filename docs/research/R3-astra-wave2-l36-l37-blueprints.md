# R3 · Wave 2｜L36 冷专家校准压缩与 L37 紧凑树验证

**先做两个能否决项目的实验，不先做两个生产实现。** L36 先看同一组面板能否同时保住排序、净省 15 GiB、跑赢新 W4；L37 先看正确的父子二元组是否可达、能否省整轮且付得起弃支。两者独立对照，不能靠合并后总分掩盖单项回退。

|下发顺序|本阶段最小产物|什么时候不要往下做|
|---|---|---|
|L36.0 → .1|164 个原生试包、实际 owner 字节表、分层干预；胜出配方才做 CPU 全包与拒绝筛|硬保护后预算无解、打包过慢、排序失守或 CPU 对新 W4 无速度空间：不接生产 loader|
|L37.A|保留 B1 的串行 shadow、原 ID 跨度单链、按真父节点算覆盖和并集成本|zh 或 en 连乐观上界都不足、或冻结的因果选择器付不起分支：不改 MLA|
|L37.B|先 5 行，再按证据放宽到 8 行；一次 target 事务、每个 MoE 层一次冷并集|多一次 target、任何错误祖先或状态污染、逐 ID 不同：立即关树|

**范围与版本。** 续 [Wave 1](R3-astra-wave1-live-frontier.md)，按本轮委托编号。现场编号与本文相反：`L37-calibrated-cold-compression` 取本文 **§1 / L36**，`L36-live-stack-bench-and-tree-spec` 取 **§2–3 / L37**。按任务名交接，不重复开发。

冷压缩现授权仅 packer、cold kernels 与 mixedbit bench，变长 loader、target 计费和正式 checker 另交集成负责人；未获权不能以 CPU 结果代替 live。树若只获 `hybrid/draft_lc/proposal/decode/spec` 五处权限，先交 A 的可做部分，完整 LC 采集与 B 要另行取得下列文件所有权。

源码行号以 `b46543f` 为起点，已对照 `main f11c037`（含 L33、L34）；`decode.hpp` 的 gate/付费/提交现见 :100–126,244–343，`main.cpp` 的策略开关现见 :318–378。L35 `44ce5ed` 是观察到的分支快照。落地前锁定实际合并 SHA、二进制、权重、tokenizer、owner 与编译选项。共享的 `decode.hpp/main.cpp` 和评测 schema 串行交接。本文只做只读核查、离线复算和设计，**没有跑 GPU、改默认值或构建新缓存**。下文新接口、开关、阈值均为提案，不是现有 CLI 或已通过的结果。

## 1. L36｜先把失败模式和预算钉死

### 1.1 要修的是小间距排序，不是均值 PPL

[实测：L30](../../control/ledger/L30-cold-mixedbit-live-unlock.json) `quality_cpu.global`，A0 模拟热槽 [1312,4305]，42 层 L0 F32 加原生 CPU MoE，W4 和固定 Example 各自路由。每域仅 **1 段 49 ID、48 个标签**。间距与扰动来自 [Wave 1 §3](R3-astra-wave1-live-frontier.md) 的同 ID 回放：固定教师前二 ID，`δ=(z'₁−z'₂)−(z₁−z₂)`。

|域|Top-1 同意|有序 Top-5 全同|ΔNLL，nat/标签|教师前二 gap 中位|RMS(δ)|
|---|---:|---:|---:|---:|---:|
|code|47/48|10/48|−0.001775|8.053|0.715|
|zh|37/48|4/48|−0.197729|1.703|1.235|
|math|47/48|9/48|−0.037040|3.291|1.019|
|en|42/48|4/48|+0.007553|2.707|0.953|

- **173/192，只有 27/192 有序前五相同**；最大绝对差 6.591823，最大行相对 L2 0.507952。总 PPL 比 0.94436 不能抵销排序失败。中文冷路由占比 28.10%、gain² 份额 21.03%，均最低；11 次翻转全在 `gap≤2`，四域 19 次翻转都有前二逆序。说明冲击相对间距大，不证明是哪一层或哪个投影造成。沿旧扰动方向缩到约 0.025 才让中文有序前五到 45/48；不是对新量化器的「40 倍」结论。
- 8 个匹配前缀的 DFly 首轮均值 3.25→2.625 **全部**来自 code-24 的 8→3（第 3 个 draft 347→3660），不是中文导致，也不是 rollout。q/r-global 64 个数组同字节，不能把误差归给 v6 调度。固定 Example 的 GU=(922,461,153)、D=(921,460,155) 按未校准 W3 误差挑 W4 再挑 W2；不能把 `Mode::Calibrated` 的独立逐行 price 当成全局预算。
- **本轮回放**：`build-l30/r-global/trace/routes-{1..41}.npz` 按层拼接 SHA-256 `201486078b844dbe8cf636cf56d501c47010c3d2bff009e1c30c9572eafc82bc`。按 `E_i=Σ_t x_ti² Σ_{e∈cold(t)} a_te²`，每层前 16 输入通道的能量占比跨层中位依表序仅 4.42/4.10/4.24/4.45%，中文最大 L41 5.87%；中文与 code/math/en 前 16 交集中位 1/1/2。**不选固定全局 16 列特例**；用按层、专家、投影的行保护。15,375 个冷专家里 4,826 未见、13,765 不足 8 次，文件只有 `ids,x,gains`，不能拿来当 GU 训练集。复算 K1/K8 冷 jobs 47,070/31,659 与账本相符。

### 1.2 起跑配方 C0：只降冷权重，D 禁 W2

层号按引擎 0…41，0 为 dense；热专家、共享分支、router、R、attention、DFly 均不动。每个 GU 行号同时决定一对 Gate/Up，二者 **scale 与 z 分开**；D 为输出行。下表是每专家各投影 1,536 行的 **bank 数**，不是固定行号或每 64 行共用一个位宽。用 64 的倍数减少 v6 的 stripe 尾巴。早晚层多留 W4 是待证伪先验。

|冷专家分层（低曝光优先）|GU2 / GU3 / GU4|D2 / D3 / D4|raw = A256，B|A4096，B|global [1197,4125] 个数|
|---|---|---|---:|---:|---:|
|I：训练 visits <8，原码 identity|0 / 0 / 1536|0 / 0 / 1536|3,655,936|3,657,728|1,641|
|E：1–5、37–41|832 / 576 / 128|0 / 1152 / 384|2,622,208|2,625,536|3,611|
|S：6–9、33–36|1088 / 384 / 64|0 / 1344 / 192|2,466,304|2,469,888|2,850|
|M：10–32|1280 / 192 / 64|0 / 1408 / 128|2,381,056|2,383,872|7,568|

**预算复算**（B 为字节，GiB=2³⁰，`Ak(x)=ceil(x/k)·k`）。用 [a70r_pack.py:40–71](../../engine/kernels/a70r_pack.py) 的真实 `panel_size`，不按平均 bit 比例猜：

```text
每 bank: n 行，b bit，g = 12*n*(GU ? 2 : 1)
raw = 256 + Σbank [A64(2n) + A64(16*b*g) + A64(2g) + (b<4 ? A64(g) : 0)]
arena = A4096(Σcold A256(raw))           disk = 4096 + A4096(64*N) + Σcold A4096(raw)
net = N*3649536 - arena - H              合格: arena ≤ N*3649536 - H - 15*2^30
```

`H` 仅指相对 W4 的**额外常驻**目录、索引、padding 以外的分配器损耗、常驻 staging 等，算例预扣 64 MiB，不是实测豁免；峰值另算。按 [domain_profiles.py:29–113](../../tracks/hotset/domain_profiles.py) 读 `routes.npz`（SHA-256 `62acbc94b0a63584ca53ae8fb01f2b3dc49a900fd187d72b72afc80456fb40d9`），`train_profiles(train)[0]['global']` 取全域计数，40 请求 2,133 行；profile 的 `independent_order` 与归一 LF 后的 `.order` 对齐，`owner_a0(order,slots)==−1` 取冷。仅为**曝光代理**，实包换成训练真实 visits、实际 owner 和实付 H。

|profile / GPU0,GPU1 热槽|N 冷|arena B|净省 GiB|距 15 GiB 还可支出 B|
|---|---:|---:|---:|---:|
|global 1197,4125|15,670|40,516,984,832|15.463806|498,008,064|
|code 1197,4125|15,670|40,497,848,320|15.481628|517,144,576|
|global 1550,4030（L33）|15,412|39,882,153,984|15.178123|191,258,624|
|code 1550,4030|15,412|39,858,053,120|15.200569|215,359,488|
|global 1312,4305（L30 质量）|15,375|39,790,575,616|15.137653|147,804,160|
|global 1187,4079|15,726|40,654,155,776|15.526394|565,211,136|
|global 913,4127|15,952|41,209,159,680|15.777657|835,002,368|
|code 1006,4125（L34 32K frozen）|15,861|40,967,319,552|15.693588|744,734,720|
|code 1058,4125（L34 32K reinvest）|15,809|40,835,899,392|15.639240|686,379,008|
|global 1667,4125|15,200|39,361,232,896|**14.942703**|**−61,521,920**|

第一行 owner 的 int8 C 序 SHA 前缀 `89044128a6569c93`，原 W4 57,188,229,120 B，ΣA256=40,516,982,272 B，arena 上限 41,014,992,896 B，拟议磁盘 40,564,473,856 B。全 W3 即使不留 identity、不扣 H 也只省 12.0113 GiB；D 全 W4、GU 全 W2，留同样 1,641 个 I 和 H 只省 14.7752。**不能承诺全保 D 或只用 W3/4。** 每升 64 行，GU 2→3、GU 3→4、D 3→4 分别多 24,576 / 23,040 / 11,520 B。第一行余量若只换一种，最多 20,264 / 21,614 / 43,229 块；只换 M→I 最多 390 个。不可叠加，尤其 L33 的 global 仅剩 182.40 MiB。不能靠主动减热槽、把冷 W4 留在文件映射或重复计入 KV credit 凑数。

### 1.3 训练与快速拟合：一次收集、一次搜网格

**数据契约。** 起试取 code/zh/math/en/chat 各 8 个独立训练文档，每个 64 个有标签位置；另各 4×64 开发，盲测见 §4。按文档/近重复族先切分再冻结 SHA、顺序、seed、词表与 checkpoint；排除 L0 金标、L29/L30 回归、热表留出、正式 A/B 和 needles。长度超采集器限制则按其实际支持的上下文分块并记录边界，不把重叠上下文重复计数。若实测 visits 对应的原始分层表已超过预算，先从预留训练池等量加一批，严禁补盲测。记录曝光直方图、每域冷 gain² 质量占比、未见与低曝光比例。非有限源、重复路由或错 shape 直接 BLOCKED；无样本、总有效能量为零或覆盖不足归 I。

- 参考 [oracle/text.py:149–173](../../oracle/text.py) 采完整 42 层 W4 F32；训练 hook 按 [mixedbit_oracle.py:98–110](../../bench/mixedbit_oracle.py) 的稳定 `sigmoid+bias` 取前 16、低 ID 优先，再按 ID 升序，gain `a=3.998·sigmoid/Σ入选 sigmoid`（沿用分母保护），不用未排序 `topk` 冒充生产。逐层分片保存 `request,domain,t,layer,e,rank,a,x[1536],G/U[3072],y4[1536]`，及教师 logits 前六 ID/值、router 16/17 gap、post-norm hidden 和五个 taps 的诊断抽样。每层仅保存一次 token 的 x，按 (t,rank) 引用。
- 每个 (层,专家,域) 取至多 6 次曝光，按固定 seed 对 (doc,t,rank) 哈希取最小 6，另留该专家跨域 `|a|·max|h|` 和 `|a|·max(|dg|,|du|)·max|x|` 各最大一条，去重，平局按 doc、t、rank。至多 32 条。随机池做拟合，极值额外用于保护和联合回放；真实 visits 不随采样缩小。每域 `N_d` 为训练标签数，`n_ed/k_ed` 为该专家域内曝光数/取样数，缺域不伪造零误差样本。
- 固定教师降序 `z`，定义 `r_t=1+min(4,1/max(.25,z1−z2)²)+min(4,1/max(.25,z5−z6)²)`，`w_t=(n_ed/k_ed)·r_t/(5·Σ_{s∈域d}r_s)`。分母取全域标签，不只该专家。另以 `r=1` 做消融；域归一与截断防个别近 tie 或高频域吞掉预算。排序还要量前五内部所有相邻 gap。

**拟议 C0 代价。** `D` 为原 W4 down，`R` 为本层 `routed_expert_up_proj`。用 [cold_mixedbit.py:93–141](../../engine/kernels/cold_mixedbit.py) 同一 clipped SwiGLU，FP64 统计；R 的列平方范数每层一次，不显式对每个专家做大矩阵 `R·D`。

```text
g=min(G,10), u=clip(U,-10,10), s=sigmoid(g), h=g*s*u
dg=s*(1+g*(1-s))*u*1[G≤10]       du=g*s*1[|U|≤10]
ρ_i=Σ_k R_ki²                     ν_j=Σ_i ρ_i D_ij²
I_G[j,i]=ν_j Σ_t w_t (a_t dg_tj)² x_ti²      I_U 同式换 du
I_D[i,j]=ρ_i Σ_t w_t (a_t h_tj)²
```

`ν` 是 `‖R·D[:,j]‖²` 的**对角近似**，忽略相关性和跨专家抵消；D 的输入统计所有输出行共享。按 64 行 × 128 输入 tile 累加，行内用 `I←.99 I+.01 mean(I_row)` 缩尾防未观测列，零能量行原样保护。不要在线乘激活逆尺度。用同统计另按域累计所选码的行误差，供最坏域检查，**不为每个域各搜一遍 scale**。

**组拟合与数值契约**（[cold_mixedbit.pack.cc:48–91,138–236](../../engine/kernels/cold_mixedbit.pack.cc)）。每 128 权重一组，按教师 nibble `c∈[0,15]` 加权成 `hist[c]=ΣI`，`v_c=s4(c−8)`。对 GU 试 b=2,3；D 仅试 3；W4 误差记 0、原码原 BF16 字不变。每个 b 最小化 `Σ_c hist[c]·(s·(q_c−z)−v_c)²`：

1. 比例 `{.5,.75,1,1.25,1.5,2,2.5,3,4,6,8}`，`s=BF16_RNE(float(abs(s4)·ratio))`，仅正 normal；枚举 `z=0…M, M=2^b−1`。`q=clip(RNE(clip(v_c/s,−M,M))+z,0,M)`，**先 RN-even 再加 z**，平局按 (scale 字,z) 小者。全零或 s4=0 取 s=0、z=中点、全码=z。源非有限停止，无合法低位解锁 W4。
2. 以 (原 BF16 字含符号,b) 缓存 16 项映射与平方差表；沿 c 升序 FP64 同序累加，向量化跨组/候选，不重排求和。采用 nearest-even、gradual underflow、无 fast-math、`-ffp-contract=off`；与 Python `_fit_tile` 和标量 C++ 逐组对照 tie、负 scale、零、上下界和原码。只输出每组最优 `u16 scale,u8 z` 与每行 E2/E3；按原 nibble 重建码，无须存全量候选权重。
3. GU 代价是同 ID 两行共 24 组之和，D 为 12 组。对 I 直接复制原字。按第一行预算的 14,029 个非 I，合计 775,747,584 组，1,292,912,640 个组×位宽选择；3 B/选择的中间结果约 3.612 GiB，**不含**分数、训练或索引，分层流到新工作目录，不能常驻推理进程。第二遍仅查表重编码，不再做网格搜索。

### 1.4 行分配、层间交易与停工顺序

1. **硬保护。** 每专家 GU/D 分别把无低位解、零能量行锁 W4。对其余行，计算 `risk_i=max_d E3_{i,d}/max(Σ_j E3_{j,d},1e−30)`（只取已见域），取前 32；在两条极值样本上以单样本未平滑 I 给同一 W3 映射计误差，各再取前 16，零风险不补，平局小 ID。锁集合取并集，GU 锁整对。先占表中 W4；超额向上取整到 64，从 W3 再从 W2 转入 W4。锁后重算所有面板和目录；无解不解锁、不偷偷给 D 上 W2。
2. **精确解固定配额。** 移除锁行，扣 W4 名额。GU 按 `(E2−E3)/(16·24)` 稳定升序，对每个切点用前缀最小 n2 个 E2、后缀最小 n3 个 E3 的堆和，最小总和处回填，其余 W4；同价选最早切点、同误差小原 ID。交换任意倒置的 W2/W3 不会增价，W4 可在任一边。D 只取最小 n3 个 E3，其余 W4。空集单独处理，不给 [allocate:160–189](../../engine/kernels/a70r_pack.py) 塞 Inf。复杂度每投影 O(n log n)。**精确性只针对固定配额的可加代理**，不针对全网 NLL。
3. **先判保护方向。** C0 为锁后表；对每层仅替换该层的 GU-only、D-only、joint，其他层 W4。开销分级：先在开发集缓存 W4 输入做 41×3 局部回放，按域报告 `Σw a²‖R(D_b h_b−D₄ h₄)‖² / max(Σw a²‖R y₄‖²,1e−30)`；再对各投影最坏两层和各分层一层对照，做从该层起至 logits 的冻结 ID/gain 与独立重路由两跑。记录归一化前后误差、router 16/17 翻转、hidden、KV、前五交换、ΔNLL、DFly 首错；冻结与重路由之差只诊断放大，不能代替最终质量。若 GU 与 D 误差抵消，不把收益相加。
4. **只允许一个预注册的改良版 C1。** 每个非 I 面板从 C0 分别尝试 GU 2→3、GU 3→4、D 3→4 各 0/1 个 64 行块，另加 I；去掉非法项。每项按步骤 2 重解，保留各域分数。设 `B_d` 为域 d 所有冷专家的训练 `Σw a²‖R y₄‖²`，`C(p)=Σ_d E_{p,d}/max(B_d,1e−30)`，E 是投影行误差之和。去掉字节更多且 C 不降者。按 `min_p [C(p)+λ·A256(raw_p)]` 每专家独立选，平价取小面板再按六元组字典序。λ 从 0 起，若超支，用最大正收益/字节以上作右端，二分 48 步保留可行端；按剩余正收益/字节降序补离散升级，每步重算本专家下一项并检查**页对齐后**总额，平手按 (层,e,配额)。这只是有限菜单的预算启发式；C0 已超支则本轮 C1 无解。
5. **校验对角近似再冻结。** 每层取 C1 与次优可行项价差最小的 4 个专家，算真实 `R(D_b h_b−y₄)`（含极值），候选若在有样本域的最坏归一化局部误差变差，回退该专家到 C0，不二次花余款。开发集只在 C0/C1 中选一次：先最小化最坏域有序前五失败率，再 Top-1 失败率、最大行相对 L2、字节。训练权重、锁行、目录与选项冻结；回归、盲测不得反调。空域/样本单薄单列，不把零记录当零风险。

**成本先行。** 先在每层可降位的冷专家按 visits 四分位各取一例，共 164（缺档记明），与同样本原生 Example 做 9 核交错配对，至少 3 轮。报采集、拟合、Pareto、编码、写入、验证的秒数、组/s、读写 B、峰值 RSS，按各层实际数量外推。拟合+生成预计 >同样本 Example 的 2 倍，或跑不完保护检查，先停做全包；23.855 s 是 L30 **已有整包的校验**，不是打包基准。按层保留有源签名的已完成分片，限制并发和 scratch。可先对训练分层小样本做局部误差与 m=1…8 计时；通过后才分层生成最终候选一次，60 s 筛前必须已经有完整、审计过的 CPU 候选。生产只重封装已核对的 payload，不再次拟合。

### 1.5 两层格式：v1 面板不变，变长外壳必须另版

**继续喂给 v6 的是原 [HYCB v1](../../engine/kernels/cold_mixedbit.cpp)（:150–211）。** little-endian，头 `<4s4HI4HI` = `HYCB,1,64,layer,id,raw,1536,128,6,0,64`，28…63 清零。64 起六个 32 B 目录，顺序 GU2,GU3,GU4,D2,D3,D4；每个 `u16 n,u8 bits,u8 down,u32 ids,codes,scales,zeros`，尾 12 B 零。偏移相对面板，256 起各 bank 连续存 `u16` 严升行号、每组 `16·b` B 低位在先的码（8 个码占 b B）、每组 `u16` BF16、仅低位每组 `u8 z`；每流补零至 64 B，空流偏移 0。GU 每行先 Gate 12 组再 Up 12 组，W4 隐式 z=8。两投影 ID 各恰覆盖 0…1535。`cold::validate(ptr,raw,l,e)` 只传 raw，最大 3,655,936 B。无需新列侧表、在线反量化整面板或 residual pass。

**不要原地改 L30**。[mixedbit_cache.hpp:7–95](../../engine/core/mixedbit_cache.hpp) 与 [pack_mixedbit.cc](../../engine/core/pack_mixedbit.cc) 的 `cold.hycb` 无全局头，全放 20,992 条，索引 `(l−1)*512+id`，payload 2,379,008、stride 2,379,776，尾有 160 B 的四 tensor Stamp 和 CRC32C，合计 49,956,257,792 B，与 placement 无关。Python 的 `manifest.json+cold.bin` 也不是它。保留旧 reader 与开关，拟新增 `HY4_COLD_FORMAT=calib_v1` + `HY4_COLD_CACHE=<新文件>`（现场计划名 `cold_cal.hycb`，扩展名不决定 ABI），只存静态 A0 冷集；禁止自动探测后降级、覆盖旧缓存、运行时 morph 或 GPU 冷流送。

**拟议 HYCD/1 外壳**（小端、无指针；未列字节及所有 padding 为零）。验收用冻结清单提供期望哈希，不能仅相信文件自报：

|位置|内容与约束|
|---|---|
|4 KiB header|0 magic `HYCD`；4/6 `u16` version=1/header=4096；8/12 `u32` entry=64/N；16/24/32/40 `u64` dir=4096/data起点/文件长/arena；48/52/56/60 `u32` layers=41/experts=512/topology=0/inner=1|
|header 64…319|依序八个 32 B SHA-256：checkpoint manifest、41 层 Stamp（层升序，每层 20×LE u64，含源文件 identity 与 slice offset）、owner[41,512] 行主序 int8、热专家原字节流（键升序）、训练清单、配方含锁行及工具版本、目录含补零、header 自身（本字段置零计算）|
|每条 64 B|0/2 `u16` layer/id；4 `u32` raw；8 `u64` file_off；16 `u64` arena_off；24/28/32/36 `u32` A4096(raw)/A256(raw)/CRC32C(raw)/train_count；40 六个 `u16` counts；52 `u32` flags（bit0=identity，其余 0）；56…63 零|
|payload|`data=4096+A4096(64N)`；按 (layer,id) 严升且与 `owner==-1` 完全相等；file_off 从 data、arena_off 从 0 分别按各自跨度前缀和，不留洞。文件只读到末条页尾，arena 总数末尾才页对齐。|

- 规划前检查版本、哈希、键、counts→raw、各加乘溢出、对齐、范围、零尾、无重叠、无截断/多余字节；全量 audit 逐面板 CRC32C（沿用原初值和终异或）、内层 validate、外内键/配额一致、I 和热原字节复核。正式加载按同一打开文件与每条完成事件复核 CRC 和面板；前后比源 Stamp 和文件身份，变化拒绝。新 inode `O_EXCL`、对齐 `O_DIRECT`、pwrite、fsync、全验、link 无覆盖发布并 fsync 父目录；reuse 同样全验。校验和防误损，不替代可信清单。
- [tier_loader.cpp](../../engine/core/tier_loader.cpp) :139–189,257–282,392–438,605–608,708,810–838,890,944–958：把 `shape/host_bytes`、预检、arena 布局、ReadJob/CopySpan、完成计数和 `cold_panel` 一并接到 `ColdDesc{key,file_off,io_len,arena_off,raw}`。按描述符携键，不再 `offset/stride` 反推。最大 3,657,728 B 页读能放入 `expert_plan.hpp` 的 4 MiB reader chunk；只复制 raw，清 arena 尾。区分 encoded / arena / disk / 临时 staging / charge / RSS，禁止按 max_stride 常驻或留第二份 W4。
- [cold_mixedbit.cpp:22–151,261–310](../../engine/kernels/cold_mixedbit.cpp) 的 v6 先原封不动：W2 广播、W3 行尾 `p+44` 高 24 bit 安全取数、bank 分流、64 行 stripe、m=1…8、原 ID 散写、FMA 与 rank 合并顺序、peer 洞、正常 target 的 `rounded=nullptr` 都不变。预填充也走 CPU grouped，另测 QDQ 路径。不宣称混位与 W4 数值相等。
- `engine/target/{cold.hpp,state.hpp,routing.cpp:208–242,target.cpp:402–404,decode.hpp:102–137,main.cpp:74,167,196}`：每层遍历真实 `c.jobs`，按 (l,e) 加 `raw` 到 `StepStats.cold_bytes`，一个 m>1 job 只计一次；另记各 bank、m、预估字节和实付时间。预测可用训练时按宽度的访问加权均值并用已结束轮更新，不可用未来路由。维护 `layout.hpp`、`main.cpp`、`prefill/{main.cpp,dispatch.cpp}`、`server/__main__.py` 的静态/CPU 限制；改 `bench/{mixedbit_cpu.cc,mixedbit_resident.cc,ab_runner.py}` 的固定尺寸假设。**另起协议**，不能冒填 gate 8 的 2,379,008 或称达到 A70R 1.700×（第一行仅约 1.41×）。

### 1.6 拒绝筛和速度悬崖

**按此顺序交接：**

1. `engine/kernels/{cold_mixedbit.pack.cc,cold_mixedbit.hpp,cold_mixedbit.py,a70r_pack.py}`：加 `fit_groups → allocate_counts → encode_frozen`、`--mode C0|C1`、逐专家 counts/锁列表、原码 SHA 和 `preflight/read_panel/forward` 同一目录适配器。现有 `quota(mode,layer,seen)` 只有固定 Example 和 A65/A70R 的 seen 二分，不能只加个枚举。用 `test_a70r_pack.py/cold_mixedbit.test.cc` 对拍小规模穷举、全 I、空 bank、边界 64、随机置换、坏码/错 owner/旧签名/越界/CRC/短读。离线 slab 与最终 HYCD 提取的 raw 逐条同哈希，签名换文件后重新审计。
2. **60 s 仅拒绝**，按 [a70r_pack.py:488–669](../../engine/kernels/a70r_pack.py) 和 [R2 Wave 16](R2-wave16-layer-adaptive-bits.md)。计时外先全量 audit，匹配 CPU-only `.so`、L0 `full.npz`、同 owner 和热表；每个目录先跑 `identity`，42 层 IDs `[802,8778,299,12749,341]`，logits SHA-256 `9c5a3dc606f71f2842796ae6b97c75b3854f3698d05061dd275f2e0f936d9e89`。绑定 checkpoint/teacher/IDs/owner/hot/lib/脚本/manifest/文件身份。先做同 owner Example 自己的 `identity→screen`，取 ≤60 s 的 `NOT_REJECTED` JSON 作为候选 `screen <目录> --owner … --topology A0 --lib … --teacher … --baseline …` 的控制；缺失或不符 BLOCKED，不能拿 L30 四域 REJECT 改签。
3. **一进程树只试一个候选**，4 个已核验物理核（如 0–3），OMP/MKL=4、interop/OpenBLAS=1、GPU 不可见。外部 monotonic 绝对 60 s 截止，含启动、imports、预检、读盘、全网、评分、输出和排空；内部 58 s 收结果，超时 TERM、59.8 s 未退 KILL、60 s 止。604,160 logits 全有限、确有 `0<mixed_touches≤cold_touches`、5 行 Top-1 零翻转、4 个 next-token 标签平均 `ΔNLL≤ln(1.01)`。rc=0 `NOT_REJECTED` 才前进；1 REJECT；2/BAD JSON/无触达 BLOCKED；124/未排空 UNVERIFIED。Torch `codec.expand+linear` 只作数值筛，不算 v6 性能。
4. **42 层快拒绝**：`bench/mixedbit_{oracle,gate,al,replay}.py` 复用 L30 固定四域 49 IDs，global 与 code 各跑 W4、I、Example、冻结候选；先同路由、再独立重路由，Top-1 **每域 48/48**、有序前五 ≥45/48，且按点估计满足 §4 的逐行误差与损失上限（不对单文档报置信界）。重点复查 code-24/48 与 zh 小 gap。每格式 K1/K8 同路由输出必须严格一致，原 q-code 曾触发 assertion，不删检查、不采失败轮。DFly 匹配前缀和完整 rollout 分列。失败停在离线层。
5. **实测旧基准**：L30 `cold_cpu.global_v6` 在同路由 41 层仅计冷调用，W4/HYCB 时间比 K1/K8 为 1.0691/1.0372，双方 `-ffp-contract=off`。新 [L33](../../control/ledger/L33-avx2-w4-and-k8-hotset-turbo.json) `resident_cpu.standard_repeat.rows.global` 为 48,053→43,333.39 μs/token、228,105.56→180,655.78 μs/轮，非隔离、非 HIP。**若**旧相对时间可迁移，旧 HYCB 对新 W4 仅约 0.964/0.821×；跨实验压力测试，不是配对结果。
6. **新预算与停工线**：L5 20 留出请求各自滑窗、每层去重后，global [1550,4030] 的原 W4 逻辑读数 1,039,953,530,880 / 4,863,076,061,184 B 与 L33 一致；C0 读数比 0.68108/0.68380，code 同域 0.69284/0.69453。取 [L31](../../control/ledger/L31-live-server-vit-and-b25-diag.json) q1（overlap=1，非独占临界路径）CPU 时间/墙钟 f≈.4664/.7133，仅按 L33 时间因子 r 更新 `f'=fr/(1−f+fr)`，整机 1.05× 需 `S_cold≥f'/(f'−1+1/1.05)≈1.121/1.077`，即候选逻辑 B/s 至少为新 W4 的 76.36%/73.67%（只作无重叠等价近似；实机须重新测可缩短部分）。**不是 DRAM 实测或承诺**。接 `tracks/hotset/panel_cpu.{py,cpp}` 的常驻同输入回放，global/code、standard/code/dfly、K1/K8、m=1…8、稀疏 mask/空/满、grouped，交错计内核和含计划的 cold wall。任一主宽度稳定不快于新生产 W4 则停止速度立项；若只差吞吐，至多单独试一轮等值的 singleton 均分/宽桶优先调度再测，不重复 L30 已退化的激进交错。只达内存门不能叫突破。通过才接生产并做 §4。

## 2. L37 · Phase A｜先审计可达性，再花一行验证预算

### 2.1 三条可复现的反例

[实测：L29](../../control/ledger/L29-a0-dfly-live-sprint.json) 的 `qc/qz/qe`，A0 [1197,4125]、512 FP32 KV、chunk=0、post-norm DFly dynamic FP8、B1、device greedy、单队列、overlap=0。对 `engine/target/build/{qc,qz,qe}.log` 原字节核账本 SHA（前缀 `e779205df0f5/7a91b5aee2ee/a0999d7348c9`），核 serial IDs、每轮 anchor、首个 target、width/commit。17 个输出含一个 prefill tip，**只计 16 个 decode**。

|online|tok/s|AL|轮 / 验证行|总冷 jobs|CPU μs/job|其余 ms/轮|
|---|---:|---:|---:|---:|---:|---:|
|qc code|30.0867|4.000|4 / 18|3,134|99.13|55.28|
|qz zh|14.1093|1.455|11 / 25|6,159|97.30|48.61|
|qe en|16.0721|1.333|12 / 19|3,867|115.83|45.63|

**qc 的两个错误不是同一招能修。** prompt 为 `def fibonacci(n):\n    if n <= 1:\n`，prompt IDs `[2345,7779,46866,4363,3894,326,762,312,9548,220,16,926]`。serial `[454,1315,312,198,326,1315,7779,46866,4363,516,220,16,8,803,7779,46866,4363]`。

- pos12，anchor=454，七猜 `[1315,312,198,326,373,312,297]`，第 5 个 ` for`（373，.8333）应是 ` return`（1315）。V5 已靠 bonus 发出 1315；**不升到至少 V6，改第 5 猜没有收益**。prompt 没有 return；可来自代码词表或本候选较早的 1315，不得伪称从 prompt 复制或把未验草稿写入历史。裸词 return/for 是 3956/2238，不是带空格 ID。
- pos17，anchor=1315，首猜 220（空格，.970688），应为 7779。prompt[1:4] 的 `[7779,46866,4363]` 恰是 ` fib` + `onacci` + `(n`。原 V3 仅提交 1，107.945 ms、546 jobs。原 target `[7779,16,843]` 的后两个是在**错误祖先**下算的，不能拿来验证新路径。V3 等行替换至多试前两个 ID；吃完整三猜需 V4。pos18 原链可连中七个，跳过此起点不一定更快。
- qz/qe 各 11 个付费起点，未按宽度截断的首步均 5/11，连续两步仅 1/11、2/11。各 6 次首错的正确 ID 都没在此前已缓存历史中出现；如中文 pos23 的 `73280→34356`（散射→光线），不能用置信度或复制宽度替代候选覆盖。`el4` 8 次预留仅一次中 sibling，62 行、AL 1.60、8.60 tok/s；[decode.hpp:262–306](../../engine/target/decode.hpp) 的 `swap_leaf` 命中后 rewind 再 `greedy({sibling})`，不是一轮共用 MoE。`bc2` 的 B1/B2/B4/B4-swap 都 AL4，26.77/26.47/24.25/23.85 tok/s，不能全程盲开 B4。

**本轮离线反事实。** `i=pos−prompt_len`，真值取 `serial_ids[i+1:]`。在 online+legacy 已知起点取最长连续命中 h，未知起点只给保底 1；复制上界另允许从 prompt 或严格早于 pos 的历史任一位置连续取至多 7 个已知 ID（不越来源尾）。`D[16]=0; D[i]=1+min D[i+j]`，`1≤j≤min(8,16−i,1+h)`。这是带先知选宽的观测支持集回放，**不是模型上限**。

|16 个计时 token 的最少轮数|qc|qz|qe|
|---|---:|---:|---:|
|原链可任意裁宽|4|10|10|
|再给任意 prompt / 历史复制|4|10|10|
|仅把已观测首错变成必中兄弟、兄弟无孩子|—|8|8|
|达到 AL≥2.5 所需|≤6|≤6|≤6|

单改 pos17 函数名仍最少 4 轮；强行吃满 4、未知后续按 1 算变 5，不能报作真实退化。若 pos12 能把第 5 猜改为 1315，乐观路径 `(12,6)→(18,8)→(26,2)` 只用 3 轮。后两轮借用 legacy 的 195.438+101.611 ms，想超 30.0867/35/40/45 tok/s 首轮仅剩 234.75/160.09/102.95/58.51 ms；这是假设后两轮价格不变的预算，不是 3 轮实测。

### 2.2 A0 审计：shadow 不改变 target 的输入（A0 拓扑不变）

**接线。** [spec.cpp:6–15](../../engine/target/spec.cpp) → `DFly::propose` → [dfly.hip:247–339](../../engine/runtime/dfly.hip) 的 `correction` → [draft_lc.hpp:52–69,129–248](../../engine/runtime/draft_lc.hpp)。七个 base query 共用本次五层 DFly，LC 用 slot hidden 和上一个 ID 的 embedding。现有 `target MODEL audit N ID...` 路径做 post/pre 两份，不是需要的 top-4 数据。拟加独立 `HY4_L37=shadow`：

1. 同权重、同 KV、同位置、同 `PrefixLease`，teacher 用 W4 **串行每次只喂 anchor**，保留 post-norm、五个共享层 {25,29,33,37,41} 的 KV/selected；每个真实起点都采，不只原策略选中的付费轮。保留七步未剪 B1 IDs/confidence 作为 control。另标 `would_pay, would_bypass, suffix_hit, original_V`，不让 shadow 时间反馈进策略。标签在串行完成后 join；训练文件不把未来 ID 放进决策字段。
2. dynamic FP8 slot0 做 `correction<4,1>`；根只一行，从 corrected base 取四个安全 ID。slot1 用 `correction<4,5>`：四个真 parent + 最后一 lane 原 greedy。`lc_out` 前四写 candidates，末 lane 写 base；`shortlist/normalize_candidates` 后、`prune` 或下次复用 `BeamScratch<4>.row` **前**把根与四个条件行拷出，记 parent ID 和 lane 到 path 的映射。不能只读 `winner[1]`，更不能把根 top-4 与同一条 greedy 的第二步 top-4 做笛卡尔积。子行保存条件 logp，另记联合 `logp(root_id)+logp(child|root_id)`；按 `lc_beam.hpp:20–49` 同分先早 parent 后低 ID。slot2…6 继续 B1，若需审计其局部 top-4，另读对应 greedy corrected base，不改变父 ID。若注入根不在四个 parent 中，只能接复制自身的后续，或另计补算 LC 费用。
3. 以全部 120,832 个 corrected logits 算 `logZ`，`logp_i=l_i−logZ`，`H=logZ−Σp_i l_i`（可用 peak-shift 的 sum 与一阶矩）。特别 ID 入分母，候选仅 `unsigned(id)<120000`；平局低 ID。记录 top4 IDs/logp、gap12、top4 质量和、剩余质量、H、w_conf、invalid。w_conf 是 sigmoid 头而非熵。对样本导出全行与 CPU FP64 核算，B1 IDs/置信度对原 B1、每父行对单父 LC；非有限、错 lane、额外串行提交立即停。L35 的 B1 有批量 confidence/低秩 scratch 和 `greedy_gate`，混合 B4→B1 时**单独保存**前两槽的 greedy low/置信度，不能让末槽批处理读被分支覆盖的 x。保留 launch bounds，复查两架构 spills。
4. 拟 `proposal.hpp::Audit2{root, child[4], greedy[7], version}` + 独立 device buffer 一次异步回传；关审计不扩默认 `DraftResult`、无新同步、无常驻分支缓冲。逐 anchor 输出 `request/position/prefix_hash/owner/KV/anchor/cap/epoch`、上述候选、来源/长度、分项 μs 和字节；真值、rank、首错、EOS/尾截断、路由来自离线 join。保留 failed/none，按域、slot、置信桶、gap、熵、标点/脚本、历史拒绝率和置信区间展示。不让审计版吞吐参与 A/B。

### 2.3 A1：等行单链优先，复制不等于免费 CPU

**边界。** [hybrid.hpp:1–95,156–175,220–263](../../engine/runtime/hybrid.hpp) 的 `SuffixIndex` 每请求 8,192、3-gram bucket 近期 4 处，精确向后扩到 8 阶，anchor 参与 key、不作复制源。保留 `order≥6 && shared≥3` 的免 DFly 链、L34 付费前旁路与 `cost.select(perfect,q,draft_ms)`。不为注入唤醒已跳过的草稿。仅原本付费的轮，取 **一次** 原 B1 后构造候选。A1 的「零额外」只指 **不加 DFly/LC 前向、target 调用、验证行或读回**；哈希、建表、排序、cache miss 和同宽换 token 引起的不同并集仍全计时。

- 预填时用 tokenizer 同版本的 ID→原始 bytes 表建请求私有 `SpanIndex`；扫描 ASCII 标识符 `[A-Za-z_][A-Za-z0-9_]*`，保留前导空格及跨 token 的 `(`、首参边界，起止只落在**已有 token 边界**。索引 `def/class` 后声明、出现次数、最近位置，存源位置/长度，不用字符串再编码。保留最近 64 个不同声明、128 个重复标识符；每个至多 7 IDs。中文/英文另按原 ID 保留 2…8 阶后缀的近期 4 个位置和后续跨度；每请求 8,192 token 环，声明 ID 另拷一份防过期。只索引可见 prompt 和已提交输入，不跨媒体、特殊 ID、文档或请求。前缀复用/回退从保留的原始序列重建，取消即丢弃。
- 触发：精确后缀匹配取最长、最近两条；代码形态在行首缩进、赋值或 `return` 后取最多两条最近声明/重复名；行首有同缩进分支且候选为控制关键字时，另从已出现词形、冻结的常用关键字表（按空白变体核 ID）取至多两条替换。可检查 **当前候选的假设前缀**，如 pos12 前四猜出现过 return，但绝不向持久索引插入。按 (起始 slot,ID 序列) 去重，保留 B1 加最多六条替代。遇非文本立刻截断；注入后要么接完整同源跨度，要么结束并交 target 给 bonus；**不拼另一 parent 后缀**。
- 先定原版 V。枚举每个替代与原 B1 的合法前缀，长度 ≤V−1；主消融严格等 V，长度不足的替代剔除，另报允许缩短版。pos12 的 V6 是**单列付费选宽实验**，不是 A1 免费增益。已付费时不重复扣 draft；未付费先算全价。`rerank` 如用原 beam，只取 `winner[V−2]` 的整条路径，不能截最深 winner 冒充其他深度。
- **可直接实现的选择器**：按 parent 前缀建去重 trie，每个父节点的互斥孩子加 NONE 类；以同前缀串行标签做带 L2 的条件 softmax（标准化非布尔特征，平均交叉熵 + `10⁻³‖θ‖²/2`，训练固定 seed，开发集只校准一个温度）。特征为 slot、来源位、token 类、连续后缀阶/长度、距离/次数、缩进/声明、B1 一致长度、此前同请求拒绝率及相同祖先才可用的 w_conf。A1 **不读** shadow 才有的 logp/H；付费 A2/B 才加父条件 logp、gap、H、rank、缺失位。若真 parent 不成立，不训练该节点；真 ID 不在列表记 NONE。原 `OnlinePrior` 只学习 B1 自己相同前缀至首错，树胜链不要污染它。
- 节点到达率 `π(root)=1, π(v)=π(parent)·p(v|parent)`，期望提交 `R=Σ_{v已放入}π(v)`，计入 anchor，EOS/预算截断。按 `R−λ·T_ms` 选，`λ=max(目标 tok/s,因果基线 tok/s)/1000`；T 用历史同 profile、N、形状、来源、长度桶的预估全价，不读此轮未来路由。等价取原链再取窄；预注册切换余量 0.05 token，低于此不换。无模型/特征分布缺失时保持原策略。比较 B1、+span、+关键字、+二者、另计费的 LC 二槽单链 A2，逐项记录挽回、误替换、实际轮数和 wall。若单链已达标且树无可测增益，到此为止。

### 2.4 从 A 到 B 的硬门：覆盖、因果 rollout、实付并集三关

**A→B 不看单轮命中截图。** 拟 `bench/dfly_frontier.py`，每域训练、开发、盲测文档互斥；开发至少 zh/en/code/math 各 16 个独立 prompt ×32 个可打分 anchor，另测 structured/chat；预定长度，提前 EOS 留在 rollout，二步分母另报可用行数，缺样补独立请求。未够 HOLD。先做不改 target 的 A0/A1，再做有价的 A2。

1. **覆盖上界。** 分开算 raw LC4、复制、并集、实际 5/8 行选择、原 B1。`P1=P(y1∈根孩子)`，`P12=P(y1∈根孩子 且 y2∈该真父亲的孩子)`，分母相同，不拿 `P(2|1)` 代替联合概率。纯二步树 `E[C]=1+P1+P12`，AL 2.5 必须 `P1≥.75`，若 `P1=.85` 则 `P12≥.65`。例如 512 个同样可打两步的起点必须至少有 384 个首中，且首中数加双中数至少 768。这是同一起点分布下的必要条件，不用于否定混合长链。全 anchor 上枚举允许的根/孩子、原链和 copy 的合法形状，逐个用真值沿边走，重做 §2.1 DP（只放入**实际允许**的提交长度，终点为该请求真实 EOS/余额）。单列先知最少轮、先知最短时与两者兼得的 Pareto 前沿；不能把不同路径的 AL、时间拼起来。
2. **立即停树的条件。** 对 zh、en 分别看：若 raw top-4 连二步上限都不足，先停纯 LC 树，只允许已存在的 copy 集合做一次并集复核；若合法并集 + B1 的乐观 rollout 任一域 `AL<2.5`、或相对冻结的最强单链 **AL 增量 <0.40**，停止该双域树项目。不能用增宽到 16 行、反复调温或丢掉 NONE 行续命。仅一个域有潜力须另立单域实验，默认回 B1/L34。下一研究方向是仅改 draft 的父条件两步头，用 W4 串行标签蒸馏，不动 target。
3. **因果复演。** 在每个可能的串行起点先冻结可见特征、候选与价格，选择后才揭示 target；下一起点跳真实提交数，更新预算、suffix、历史价格和 bypass。拒绝行不能当未来标签。按请求 bootstrap，冻结策略对两域都须点估 AL≥2.5、相对单链增量下界 >0，且预测速度下界 ≥22 tok/s 并优于 serial 和 L34 最佳因果控制，否则不进 B。计入所有旁路、短尾和被替掉的原链叶子；top-4 先知好、因果排序差就只修 A，不改 attention。
4. **上树前拿到真实分支费用。** 诊断模式下按各节点合法 `prefix+path(v)` 独立 teacher-force，原 `RouteFn`（chunk=0）取末行 41 层 IDs/gains，按 (request,P,path) 关联，包含错枝。可用离线独立前缀/重放，**不是生产树或其墙钟**。在同一选定形状把这些行合并交给真实 Plan/常驻 CPU 重放，比较同起点等 N 长链、胜链与树的每层并集、交叠、m 迁移和时间；另测 LC 二槽、N 行线性基价及预留树额外费用。未采到的分支不能假设免费；缺成本样本 HOLD。若乐观价格的同一路径也够不到 22 或不胜控制则停；过线仅允许做 B5 原型。

**避免因果选择器偷看路由。** 先用训练请求为每个 `(owner,KV,长度桶,N,形状)` 定价，长度桶按 L≤512、≤2048、≤32772、更长分，跨界取较贵者。以同 N 线性全轮墙钟为基价，加配对的 `CPU并集树−CPU并集线性`、`LC二槽−B1`、span/排序增量与树额外开销；各差项用训练中位数，CPU 节省先不抵扣。树额外开销按 0/4/8 ms 做压力表，进入原型用 4 ms 档，冻结价格与选择器后才算开发 rollout。开发集可用已选路径的真实 Plan 回放核成本，但不把该次路由喂回选择器；有 B5 后改用整轮实测回归，重做准入。没有合规同 N 样本的桶退链。

**价格检查。** 上表 `J=cold_bytes/3649536, p=cpu_us/J, F=(wall_us−cpu_us)/(1000·rounds)`。仅在 L29 无 overlap 锚点取 `ms/轮≈F+p·J_round/1000+Δms`。AL=2.5 时：

|目标 tok/s|可花 ms/轮|zh jobs 上限，Δ=0 / 4 ms|en jobs 上限，Δ=0 / 4 ms|
|---:|---:|---:|---:|
|22|113.64|668 / 627|587 / 552|
|25|100.00|528 / 487|469 / 434|
|28|89.29|418 / 376|376 / 342|

向下取整，Δ=4 ms 是**假设**。本轮 L5 同 [1197,4125]、各域自己的 owner，留出同起点真相邻 K1…5 的冷 jobs 均值：zh 141 窗 `149.69/266.45/375.03/479.32/579.99`，en 190 窗 `166.93/293.60/409.72/518.24/621.49`。K2/K3 各半作 2.5 行代理，25 tok/s、Δ=4 时只余约 166/83 jobs 给弃支，真相邻 K3→5 中位却增 199/205。**相邻不是兄弟**，这只是为何必须测。对实际分支用 `ΔR > 目标 tok/s·Δwall_ms/1000`，例如 100 jobs×0.10 ms+4 ms 在 25 tok/s 须多赚 >0.35 token/轮。合并 L33–35、不同 owner/KV 或 overlap 后重测 p、F 与临界路径，不将嵌套 GPU/CPU 计时相加。

## 3. L37 · Phase B｜一个 target tile，只有胜链入缓存

### 3.1 形状和事务

**B5 先只做下表。** B8 仍最多两步，候选空间为至多 4 个根孩子、各自至多 4 个条件孩子，树内同父 ID 唯一，绝不跨父去重。B8 枚举每个根孩子「不放/只放自己/带 1…4 个按条件概率排序的孩子」，最多 6⁴ 个组合；剪掉总行数 >8 的和不可达子树，按 §2.3 计入全价，先与最佳普通长链竞争。例 `parent=[−1,0,0,0,0,1,2,3]` 是 8 行，不代表每个根都有第二步。强连续链、code/math/structured 初始都走原策略。先做等预算对照，再测明确付费的扩行；5 行是物理成本，**最多提交 3**。

|物理 v|输入|parent|depth|可见的新行（含自己）|ancestor mask，bit v|
|---:|---|---:|---:|---|---|
|0|anchor|−1|0|0|0x01|
|1|a|0|1|0,1|0x03|
|2|b|0|1|0,2|0x05|
|3|a1|1|2|0,1,3|0x0b|
|4|b1|2|2|0,2,4|0x15|

拟 `TreePlan{P,epoch,N,id[8],parent[8],depth[8],mask[8],path[8][3]}`，`P=target.length()` 是已缓存输入数，anchor 尚未入 KV。校验唯一根、父在前、深度递增、无孤儿/重复兄弟、掩码由父重建；候选和 anchor 均为文本，剩余输出、KV 都至少 `1+max_depth`；v1 保守要求 `N≤min(8,剩余输出,capacity−P)`，不足退链，决不把 N 当实际推进长度。纯文本、A0、greedy、单请求；禁 B25、image、sampling、cascade、图捕获、换表、leaf_swap 并用。保留普通 `Target::greedy/append_impl` 对照；[target.cpp:494–518](../../engine/target/target.cpp) 在 forward **之前**插入所有线性 history，不能传 BFS IDs 进去再 rewind。

```text
verify_tree(plan) -> {argmax[N], won[], emitted[], stats}
  校验 lease、P、预算；等待 draft 消费完旧 capture；使旧 lease 失效，last=0
  begin private TreeTxn：committed prefix 只读；预取全树 Engram
  一次 embed N；42 层各对 N 行做完整 layer；一次 head N；读回并校验全部行
  v=0
  loop:
      won.push(v); y=argmax[v]; emitted.push(y)
      if y==EOS or 已到输出界 or 没有 id==y 的直接孩子: break
      v=child(v,y)
  gather_and_publish(won)；history 与 suffix 只追加 id[won]；输出只追加 emitted
  断言 len(won)==len(emitted)==C，length==P+C==prompt.size+output.size-1==suffix.size
```

例 `argmax[0]=b, argmax[2]=b1, argmax[4]=x`，提交输入 `[anchor,b,b1]`，输出 `[b,b1,x]`；x 是下一轮 **pending anchor**，不提前写 KV。根全错只写 anchor，仍发出正确的修正 ID。EOS=120025 由 target 产生即停；pad=120002、draft mask=120009、媒体 120120/120124 不拿来扩树。其他输出合法性与原串行一致。

### 3.2 祖先隔离：KV、位置、池化、Engram 缺一不可

**一个地址解析器**。对每行 `q_v=P+depth[v], L_v=q_v+1`；同深度同位置，不是 `P+v`。`path[v][d]` 为 v 在深度 d 的唯一祖先（含自身）。保留绝对 ID 到最后一次 load；新行 scratch 与历史槽分空间，不能让两个兄弟写同一个 ring slot。

```text
resolve(v,j):
  j<0 或 j≥L_v       → masked
  j<P                 → committed(j)  // SWA 物理 j%rows；DSA 物理 j
  否则                 → staged(path[v][j-P])，验证 mask，禁止其他行
```

|组件与落点|必须实现的语义|
|---|---|
|位置 / KV：`target/{context.hpp:18–71,120–137,ops.hip:128–135,target.cpp:123–188}`、[kv.hpp](../../engine/kv.hpp)|新 `rotate_rows(abs_pos[])`；Q、KV 最后 64 维的相邻 pair 用现表 `cos,sin(q·θ^(−j/32))`，SWA θ=10⁴、DSA θ=10⁷，index Q 同 DSA，pool 用组首 `4g`。norm 与旋转顺序不变。树禁 `LayerState::project` 直接写持久 FP32；逐节点在 scratch 按原格式编码，**当前行也从同格式读**。FP32/BF16 stride 2304/1152 B；Q8 只对 DSA 512 latent 先 BF16 再按原 `pack_block` 16×32 signed codes+FP16 scale，旋转 64 维 BF16，672 B；SWA 仍 BF16。提交复制已编码行，不再次量化。|
|SWA / dense DSA：[mla.hip:110–205,234–296](../../engine/kernels/mla.hip)、`target/layout.hpp:23–45`|实际 `dsa(l)=l==0 或 l%4==1`，12 DSA、30 SWA。SWA 按逻辑升序 `[max(0,L−512),L)`，dense DSA 在 `L≤2048` 按 `[0,L)`，尾补 −1。先裁各自窗口再 resolve；容量 >4096 时 SWA ring 520、DSA token-key recent 12，DSA KV 始终线性。原 `splits` 的 `p.length−(gridDim.z−1−blockIdx.z)` 及 `mla(batch>1)` 的限制不能套用。新 `mla_tree` 按行传 L、selected 和双视图，保留 64 元 split、单 tile Single、sink、masked split、merge 及 FP32 归约次序；可按相同 n/路径类型分 launch，不能据全树最大 L 改短行数值路径。|
|DSA 池化：[indexer.hip:6–67,136–251](../../engine/kernels/indexer.hip)、`target/context.hpp:35–71`|先按节点算 128 维 token-key projection+norm，即使 dense 也要推进。`g0=floor(P/4), g=floor(q/4)`。早于 g0 的完整组只读共享；跨界组按该节点路径取已提交的 0…3 个 carry 与自己的新行，**只在 q%4=3 的节点封组**，每个分支独立存。沿用 value/gate projection、intra-group APE、四项 gate softmax、pool norm 和组首 RoPE。后代通过路径找到封组祖先。深度 ≤2，沿一条路径最多新封一个组。|
|DSA 选择|仅 `L>2048` 稀疏：只评分 `[0,g)` 的完整组，当前刚封好的组**不给自己**，只给后代/未来轮。共享 pooled 加路径上的封组覆盖行；不能按 BFS 共享最后一份 pooled。`g>8192` 才走 long score（首个 L=32773），否则 short_score，复用原 radix cutoff、低组号破 tie。选最高 511 组，**按组号升序**展成 2,044 个绝对 ID，最后四槽放 `[4g,q]`，不足 −1。注意同一树会跨 2048 和长短 score 阈值。selected 存绝对 ID，仅 MLA load 时 resolve；禁提交 scratch ID。|
|Engram：[engram.cpp:59–103](../../engine/runtime/engram.cpp)、`runtime/{engram_io.hpp,cache.hpp:32–40}`、`target/memory.cpp:72–150`|`before[0]=runtime::before(history,P)`，缺项 pad。`before[v]=after[parent[v]]`，用当前原 ID 与该份 prev/prev2 调原 `hash`，再在副本 push 得 after[v]。压缩表映射后前 8 头 bi、后 8 头 tri；sites {1,11,21,31} 按 (层,物理行,头) 一次 AIO submit，逐层 collect，trace 同样按父链。保留原 96 维块 BF16→E4M3FN QAT、norm 与四 iHC 分支注入；不可沿 BFS push、跳 Engram 或传空 history 冒充 exact。|

**边界手算**：P=2047 时根 q=2047，补齐组 511；a、b 的 L=2049，各自只取 512 个早组里的 511 个，加自己绝对 ID 2048。P=2046 时 a/b 分别封同号 511 组，a1/b1 在 L=2049 的候选池各看自己的版本；二者最后一个有效 selected ID 同为 2048，却必须 resolve 到不同物理行。P=511 时根还能看 0，两个孩子都只能从 1 开始看。**只做过索引模型检查**：对 B5、`[−1,0,0,0,1,1,2,3]`、`[−1,0,0,0,0,1,2,3]` 三形状和 32 个 P（1…8、61…64、509…512、518…520、2044…2048、4094…4096、32769…32772、131069），独立逐路径列表与父指针回溯核对 672 节点、221,604 次 SWA 地址访问、375 次路径完整组枚举、216 个稀疏节点，索引不符 0。负控把 q 错写为 `P+v` 则有 **480/672** 个位置错误。P=131069 是地址压力算例，保守准入会退链。**不验证 HIP、浮点、真实选组或并发**。

### 3.3 MoE、回传与发布

- **一次完整 forward，不等于一个 HIP kernel。** 新 `Run.tree` 只影响位置、查询可见性、Engram 与状态写入。保留 `Stage::layer` 的 Engram→iHC→attention→route→FFN→iHC。层 0 dense；1…41 每层对全部物理行一次 [Routing::apply](../../engine/target/routing.cpp)（:77–97,180–289）。`choose` 同 §1.3，按节点独立取 16 路。沿用 [moe.hpp:26–56](../../engine/kernels/moe.hpp) `Plan(N,ids,slots)`，route=`v*16+rank`，每个 owner 一份 Plan，同层同 owner 同专家仅一个 job，存所有 row/rank，m=1…8 按原桶。CPU **一次** `cold[layer].run(c,…)`（无冷任务记空），保持 peer/CPU/home 加法顺序与 mask 洞，禁止每条枝各跑一次。trace 记录物理 v→q,parent，不能把旧 `position+b` 当绝对位置。
- 逐层验 `J=Σ_l |∪_v cold(l,v)|`、`Σjobs m=冷路由数`，三 owner hits 合计 `41·N·16`；记 m 直方图、每层交并、叶子替换前后 ΔJ、同 job 增行和分桶迁移。W4 逻辑 B=`3649536·J`；若以后组合 L36 改按真面板加和。并集复用**不等于** m 增加无成本，FFN、hot、DMA、attention 和 AIO 同样按真实 N 计。
- [readback.hpp:16–45](../../engine/target/readback.hpp) / `greedy.hpp`：一次全 N 行 `GreedyKey` D2H，纯 device 模式 8N B（5→40、8→64），另计 draft/路由传输。±0 同分、低 ID 优先；任意行任意非有限项包括弃支均失败。check 模式同一 logits 再传全词表核对，不用于速度。
- **提交**：先 gather 到不别名的连续缓冲，再沿 won 深度写绝对 `P…P+C−1` 的各层 KV、token-key recent、已封 pooled；未封 carry 留在 recent。把各胜行所有 DSA 的 selected、`a.mix` collapsed、`a.branch` post-norm 一起压到槽 0…C−1（不能只拷叶），同 stream 完成/显式 event 后再发布 history、high_water、last=C、新 epoch 和 suffix。`Target::capture` 仍从 `selection(i,last−1)` 与最后胜行取五 taps，`length>2048` 必须有 selected。回退保留 `reusable(n)` 的长窗 `n≥high_water−8` 与 last 缩短语义，旧 PrefixLease 一律失效。异常、取消、ACK 失败排空 reader/producer、两卡流和 pinned DMA，失效全部借用并 `rewind(0)`、清请求索引；不在已开始的树轮重跑线性分支。
- **显存下账**：8 行 ×42 层 KV scratch，FP32/BF16/Q8 为 774,144/387,072/340,992 B；若另备 `2·12·8·128·4` 的 key+pooled、`12·8·2048·4` selected 和 `2·8·3072·4` capture，合计 1,855,488/1,468,416/1,422,336 B。另报对齐、descriptor、scores、LC candidates、staging 和峰值，不能把上式当全量测量。不复制整段历史。

### 3.4 接口、熔断与必须能抓错的测试

拟 `HY4_L37=off|shadow|span|lc2slot|tree5|tree8`（默认 off），`HY4_L37_DOMAINS=zh,en` 限树；A1 代码实验显式单开。编入 `runtime/{proposal.hpp,hybrid.hpp,dfly.hpp,dfly.hip,draft_lc.hpp,lc_beam.hpp}`、`target/{spec.cpp,decode.hpp,main.cpp,test_decode.cpp}`。B 再授权 `target/{target.hpp,target.cpp,runtime.hpp,state.hpp,context.hpp,layout.hpp,ops.hpp,ops.hip,memory.cpp,routing.cpp}`、`runtime/{engram_io.hpp,engram.cpp}`、`kernels/{gpu.hpp,mla.hip,indexer.hip}`。不必重写 MoE 数值核。未知枚举、显式冲突启动拒绝；没有清单/域不符/余额不足/成本不合适在**开事务前**走原链。

- 还原开关：`HY4_L37=off HY4_LC_BEAM=1 HY4_LC_LEAF_SWAP=0 HY4_VEFF=online HY4_GREEDY=device HY4_OVERLAP=0`，禁 cascade，保留已验 L34 付费前旁路。off 不分配树/审计缓冲、不走额外分支 kernel。shadow 只离线。L34 `HY4_DRAFT=auto` 按其 `DraftGate` 仅用付费轮的 `bonus=.5·bonus+.5·(C−1)` 更新，≤.25 延迟 4→8→16，强 suffix 可照旧免付费；不能为收 top4 破坏旁路。
- **运行时止损提案**：只在已验 profile/长度桶、预测净收益 >0.05 token 时树验。每请求连续 2 个树轮 C=1，暂停树 8 轮；累计 8 个树轮后最近 8 轮 `ΣC/Σwall` 不及冻结同桶单链价的 97%，本请求余下关树；成本超预报 1.25 倍连续两轮同样关。不得为了估价另跑 baseline。任何非有限、越界、错输出、重复 forward、stale epoch 属硬故障，停止并隔离本构建，不默默吞错。L36 还原则新进程 `HY4_COLD_FORMAT=w4`、取消 cache 参数、重新规划；W4 放不下就拒绝该上下文，不能热切或开 swap。
- **独立证据格式** `tree-round-v1`：`request,P,epoch_before/after,mode,shape,N,ids,parent,depth,mask,argmax,won,emitted,C,reason,forward_count,plans_by_layer,cold_jobs,m[8],cold_bytes,head_bytes,LC/verify/commit/wall_us`，附节点路径哈希与 per-layer owner/rank 摘要。现有 [ab_runner.py:601–652](../../bench/ab_runner.py) 验线性 `len(proposed)=v−1,m=v,h=0` 与 prefix-match，不适合树。新 checker 从 parent+argmax 独立还原路径、停止、计数、字节和 epoch；N 是物理执行量，C 才是推进量。缺弃支日志、伪装线性、多次 verifier 或多次同层冷扫描均拒绝。
- **对拍矩阵**：同一合法前缀、同 KV 下，对每个 v 单独串行喂 `path(v)`，比末行完整 logits、argmax、路由 ID/gain、Engram hash、KV/pooled/selected、下一轮 DFly 七猜和继续至少 8 步；胜链外也要验。交换兄弟物理顺序、只改另一枝 token、共享末 ID 不同父、错根/错子/全中/EOS/余量、相同分数/±0/NaN/Inf、空冷/全冷/同专家 m 增长、rewind 后跨组重封、取消及 ACK 失败均覆盖。重跑 §3.2 边界含环绕多圈、32K/128K、FP32/BF16/已准入 Q8；未验窗明确禁用。负控故意改成 `P+v`、共用兄弟 pooled、按 BFS push、把 bonus 入 KV、漏一条弃支或重复提交，测试必须逐项失败。

## 4. 两条路线的验收合同

### 4.1 冻结对照，不拼最好数字

先在同一合并 SHA 重建生产 W4、A0、原 profile/order、post-norm B1、device greedy、普通线性链，`GPU_MAX_HW_QUEUES=1` 仅限实验进程，overlap=0；记录实际 slots、owner SHA、chunk、KV、graph、draft、冷策略和编译选项。先过 L0 full/extended 原控制（最大绝对差 ≤2.5e−5、有序前五 5/5 与 8/8），重跑 L29 五提示只作回归，再进独立请求。L33 CPU 加速、L34 默认 Q8 和 L35 分支优化都不能自动转成端到端数字。

|实验|A → B 唯一变量|晋级条件（同时满足）|
|---|---|---|
|L36|生产 W4 → 已冻结的 C0 或 C1；同热原字节、同 CPU cold 策略、同 KV、同 owner。先 FP32 短窗，BF16/Q8 各自同格式复验|global、code 各自 K1 tok/s、固定 K8 pos/s、完整投机 decoded tok/s 的配对比下界 **均 ≥1.05**；各域 rollout AL 比下界 ≥0.98；实付净省 **≥15 GiB**，峰值距 57 GiB ≥1 GiB。报计划、charge、稳定 RSS 及峰值各自的 A−B，不能仅乘面板数。另报 memory-only（下界 ≥.97），不算速度通过。|
|L37|同 W4 同 KV 的原 B1、L34 auto/always 与 serial，先在开发集冻结最快因果单链；逐项比较 span、二槽、B5、B8，禁止同时换 cache|zh、en **分别**完整 rollout AL≥2.5、decoded ≥22 tok/s（25、28 另报），对 serial、冻结单链和 L34 最佳因果对照速度比下界均 >1；code/math/structured 各下界 ≥1.00，chat 单列。至少覆盖每目标域 16 请求、64 个树轮和 32 个真实分叉宽轮，另报拒绝枝数、命中非首选的根/子数；未触发不能称通过。全输出 ID、EOS、停止、长度与同 KV 串行 100% 一致。|
|KV 独立对照|W4 BF16 → W4 Q8 frozen，同槽不再投资；Q8 再投资另测|先通过 KV 本身的质量与速度（下界 ≥1.02），再组合各项重跑。不得用同 Q8 的无损投机对照证明 Q8 相对 BF16 无损。|

主端点使用 [R2 Wave 17](R2-wave17-ab-protocol.md) 与 [ab_runner.py:44–74,143–158,373–518,1015–1052](../../bench/ab_runner.py) 的统计逻辑。新增变长几何、K1/K8、树和 structured 用**独立版本计划与 checker**，保留旧 fixture；现有 `hycb` 固定长度、`lc2/lc4` 线性，不能直接签收。预注册独立 prompts、固定生成上限/停止规则、seed、plan hash、计时点和 A/A 漂移哨兵，进程重载、分块随机 ABBA/BAAB；单域 ≥16 偶数测量块，五域 ≥25 且 5 整除，额外 structured 单域验。按协议成对整块/整文档重采样 100,000 次，`α=1/240`，L/U 指下/上界，speed 的 sign-flip p≤α；两路线另要求 TTFT、ITG p95 比上界各 ≤1.10。不要在看结果后移动停止点。

`AL=Σ实际提交/Σ轮数`（包含 bypass K1），`decoded tok/s=Σ实际提交/Σdecode wall 秒`，prefill tip 不入分子，计草稿、查询、同步、验证、发布；K8 是一次验 8 个物理位置的 pos/s，不是产出。逐域报请求数、有效标签/行、尾截断、分位、失配首例、总 wall、冷热 hit、jobs/m、DMA、队列等待、RSS 与各卡峰值。server 另做真实流式 TTFT/ITG、取消与复用，不拿 CLI 代 SSE。

### 4.2 质量不可互抵

固定教师强制同前缀，分别保留锁路由诊断与双臂独立重路由；正式以完整重路由为准。用全词表 120,832，FP64 稳定 logsumexp，稳定降序且低 ID 破 tie；有序 Top-5 是五个 ID **及顺序全部相同**。同一标签 t 的 `ℓ=logsumexp(z)−z[label]`。每个域单独判：

- **委托四域门**：code、zh、math、en 各 Top-1 ≥98.5%，`U((mean ℓ_B−mean ℓ_A)/mean ℓ_A)≤1%`，每次成对文档重采样重算分母。`ΔNLL=mean(ℓ_B−ℓ_A)` 是 nat/标签，`expm1(ΔNLL)` 才是相对 PPL；另验下表，非二选一。
- **仓库五域门**：另含 chat，每域 ≥40 独立文档 ×256 个真实 next-token 标签，和训练、调参、速度请求、回归不重合。所有实际执行行（含两臂、弃支、被拒行）必须有合法祖先前缀的 shadow，计数逐条对账，核有限、逐行误差、Top-1 和有序 Top-5 同意率；不能拿错误分支的 logits 对串行真续写算 NLL。树与串行比较时每个物理节点各自重放；可流式归约并绑定原始证据哈希，审计流量不算速度。

|质量类|全局 max abs / 最大行相对 L2|文档 Top-1 / 有序 Top-5 下界|ΔNLL 区间要求|每个 needle 格 n / 丢失上界|
|---|---|---|---|---|
|L36 冷压缩|.50 / .020|.99 / .93|U≤ln(1.01)|≥200 / .03|
|Q8 对 BF16|.25 / .012|.995 / .97|U≤ln(1.005)|≥300 / .02|
|L37 同格式无损|.01 / .0005|1 / 1|L≥−ln(1.001)，U≤ln(1.001)|≥600 / .01，答案逐字相同且零丢失|

长窗分开测 **能装、实际长输入完成、能召回**。32,768 / 131,072 × 10/50/90% × positive/changed/absent 共 18 格，输入 `cap−32`，真实位置偏差 ≤1%，changed 不能答旧值，absent 要 `NOT_FOUND`。逐格双臂召回下界 ≥.90（absent ≥.95），丢失上界按「A 对 B 错」的配对概率算，不用新增命中抵消。L30 32K/128K Q8 的 34.8721/35.3723 GiB 是 **CPU-only**，没有 HIP 热权重/KV 或推理；[L34](../../control/ledger/L34-q8kv-and-spec-server.json) 的 code 32K CLI [1006,4125]→[1058,4125] 也只是 mock HIP 规划。没有合法同槽 W4 对照或经核准的同值金标，只能 `CAPACITY_FEASIBLE / QUALITY_BLOCKED`；无现场配对不得报长窗加速。

### 4.3 现场红线与交接

仅供获准后续 builder：oak-direct，ROCm 10.2，3900X 9 健康物理核 `HY4_SAFE_CORES=9`、`taskset -c 0-8,12-20`，筛选另限其中 4 个物理核；RX 9070 XT gfx1201 / Radeon VII gfx906 分卡计。按现场已批准的唯一独占锁协议，锁前及锁内分别核两卡 VRAM <3072 MiB、busy ≤30%，未获锁、launcher/metadata 冲突就 BLOCKED，不绕锁、不修现场。单次实验保守限制含加载 ≤30 s，超过授权时限的格子拆成独立合规试次或留空，不截断样本算成功。主存 ≤57 GiB、MemAvailable ≥2 GiB、两卡各按 HIP/物理空闲的较小值预留 ≥768 MiB、零 swap；安全越界 STOP。测试负载不能干扰在跑任务。

每个 builder 交：版本与配方/策略哈希、逐格原始证据索引、分母和未跑原因、同一候选的预算/质量/性能门表、失败首例和关回对照的复跑。**质量失败 REJECT，协议或权限不满足 BLOCKED，样本或置信度不足 HOLD；只有所有要求在同一冻结方案上同时成立才可提议晋级。** 目前 C0/C1 的质量与速度、真实 top-4 父子覆盖、分支路由和树墙钟均未测得。
