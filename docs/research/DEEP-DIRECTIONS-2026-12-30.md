# 深挖方向排序：本机设备极限优化（2026-12-30）

> 前提：先完成 Phase 1 社区机制落地（Engram E0/E1、CRF/AsyncPromo、EXPDEC 微核、Q3_K_S llama.cpp 基线）；随后按本排序做 Phase 2 深挖。只针对 gpu-host 本机硬件。

## 第一梯队：能改变物理天花板的

### 1. 冷专家字节压缩 / GSQ-RCO Q3_K_S 混合精度（最高上限，长线）
- 物理：当前 72.07 GiB（76.61 GB）专家仅约 27% 驻 GPU，其余走 DDR4 46.4 GB/s；冷路径是 4K/Agent 主成本之一。
- Q3_K_S 骨架 68.67 GB（对比旧骨架约 88.7 GB，−20 GB/−22.6%），专家按 bpw 估算约 61.05 GB（−20.3%），冷专家流量约 2.394→1.908 GB/token（−20%）；同时释放约 15–20 GB RAM。
- 路线：先用 llama.cpp 官方包拿质量/速度基线；若成立，把 Q2_K/Q3_K/IQ4_XS 用于自研冷专家（先热专家保留现有 W4/FP6 也可，但最好全模型一致格式）。先做单层 AVX2 微核（3900X 无 AVX512，必须测 Q3_K 解包是否比 W4A8 每字节更慢），再评估全量移植。
- 天花板估算：冷路径若占 30–50% 轮次时间，字节 −20% 可换约 6–10% 端到端；叠加 +~15–20GB RAM 做 Engram/热页缓存后可能更高；90–100 tok/s 必须靠这类路径，而不是继续抠同构微核。
- 风险：Q3_K/Q2_K 解包复杂、AVX2 指令开销可能抵消带宽收益；有损质量需在数字/否定/代码/工具参数/长文 needle 上过关。

### 2. 提高每轮接受长度 AL：结构化草稿 + DFly 深度优化（第二高上限，算法红利大）
- 物理：当前 A≈2.2 提交/轮；若 T 不变，A=3.0 就是 74.4×(3/2.2)≈101 tok/s；即使在 4K 上 T 因更宽验证慢 10%，仍约 92。
- 最有前途的子方向：ΔArray（重复 JSON 对象模板外推）、ΔPatch（真实 Agent 局部改动后的后续接续）、LCT 并行草稿校正、三元组请求内索引；已有离线证据：compact JSON tape 平均推进 1.88→6.76，ΔPatch 使 JSON/命令轮数降约 6%，Basalt 同模型 structured 169 vs conversation/prose 88 也说明结构化草稿的杠杆。
- 同时深挖 DFly 本身：D-W8/D-GU（1.0–1.43 ms/轮）和草稿头/权重压缩，让更宽 K 的边际成本下降；但先固定 plan 验 hidden/head/LC/winner，再量 live AL，防止数值变化反噬。
- 适用范围：对 Agent/代码/JSON 是最大机会；普通散文/长文收益较小，需要分域评估，不要用一个平均值掩盖退化。
- 风险：结构化外推必须严格逐 token 校验、来源权限隔离、协议 token 不走捷径、失败立即回退原路；不能用未验证输出换速度。

### 3. Engram 架构级改造：从“稳基线”升级为“部分常驻 + 更早预发”
- 当前 126.72 GB BF16 Engram 在 SSD O_DIRECT 上按需读，98→660 ms 慢轮是稳定性最大漏洞；E0 常驻 producer / E1 乱序 feature 先落地是 Phase 1 必做。
- 深挖方向：若 Q3_K_S 或其它优化腾出 15–20 GB RAM，做受控 Engram 热行/特征 LRU 或页缓存（参考 Strata PLE 全表驻留 8K prompt +22.5%）——注意表 126.72 GB 放不下，只能部分缓存，必须独立限流不挤占 57GiB/768MiB 守卫；可试 Z0 式无损 W12 压缩 Engram 表（126.7→~95GB）或 E4M3 有损（Basalt 59GiB，需 parity/质量验证）来减少 SSD 读取。
- 更远的 E2/E-next 预测页票只适合结构化重复输出（ΔArray 连续 ≥15 token），普通散文不值得推测读盘。

## 第二梯队：确定且可信的关键路径收益（现有自研蓝图做深）

### 4. P-cross / P-pair（优先）> H-flat/H-x > D-W8/D-GU > HC-edge（单臂深挖）
- P-cross 预算 1.40–3.14 ms/轮（保留 8 波并行、XOR16 −87.5%、LDS 写 −75%、激活请求 −50%），直接基于 FP6+Z0 旗舰基线单臂验证；先固定 K/形状测 pack+mm+reduce 全链与 VGPR/spill，再自适应。
- H-flat/H-x（VII Wave64 单行双输出/激活共享）与 D-W8/D-GU（DFly）按关键路径证据逐项上；先确认 VII/DFly 是当时 last-finisher，否则收益不落到墙钟。4–7 ms/轮乐观相加可在 85–97 tok/s 上限，但必须按单臂实测折算，L81b/L81c 已证明打包合流会回退。
- HC-edge 只在解除 `!accelerated` 资格且避开 LoRA 过期 U-SS 后单独试；否则放弃。

### 5. Gate-first / 校准裁剪 / 动态专家缩减（无新格式的字节削减）
- L42 已有 gate-first W4 cold 跳过，实测冷段约 −29%；R5 的 CATS/FloE/SLBF 思路可在本机校准：按 tile/神经元贡献上界只读必要 Up/Down，目标冷字节 −30–50%，只对通过误差界的 job 生效，高影响 job 保留全 W4。
- 结合现有 `HY4_COLD_FORMAT=mixedbit`/HYCB/A70R 已有基础，若质量门通过，可能比移植全新 GGUF 格式更快见效；但属于有损/近似，必须在数字、否定、代码、工具参数、长文 needle 上严格门禁。
- PowerInfer/REAP 的热冷神经元/专家缩减思想可参考，但不要照搬其它模型的稀疏率；hy4 已有 top-K prune/route_budget，可继续校准阈值与高置信回退。

### 6. Agent Prefill / TTFT 深度优化
- Agent 冷 TTFT 约 22s，是用户体验大头；L79/L79b 的 DSA Q8 直读、IndexPool 批量打分、W64 单波分块、N3 MLA 原生 K 重排、J160 延迟索引等已有蓝图/分支但未全合入。深挖方向是把这些按单臂验收进主线，并看 prefill 关键路径（2048-row/chunk512、DSA 64 CTA、计算/Engram 重叠）。
- 收益方向：TTFT/长上下文 prefill 20–40%，同时保持 4K decode 零回退；若产品更看重 Agent 交互，这比继续追 4K 峰值更值。

## 第三梯队：有条件/探索项

- **多请求共享冷专家（R6）**：若未来要并发服务，C=2–4 个就绪投机链按层共享一次冷专家 dispatch，冷字节按专家并集而非行数和增长，乐观可把聚合吞吐推到 200–350 tok/s；但需要多 slot 协议、KV/Engram 隔离、回滚生命周期，工程量大，单用户场景无收益。
- **KV offload/更低比特 KV/Hadamard**：长上下文 Q8 KV 占 VRAM 时，可把冷 prefix KV 放 RAM/SSD 换更多热专家槽；但当前 L64 94K 硬死机未闭环，先不做高压长上下文。
- **DFly 草稿头共享/压缩**：Basalt 文档称其将 DFly 部分权重 Q4/Q8 化约省 1.03GiB 并约 +7%；本机 DFly 已是 FP8+INT4 LC，本地可试共享 target BF16 head 或进一步压缩草稿权重以腾 VRAM，但需 proposal-only 验证命中与质量，收益中等。

## 不建议深挖

- 同容量动态专家换入/通用 CRF cache 作为单 4K 主路线：真实 trace 回放收益小且 H2D 成本高；只作为跨域/Agent 长输出的受控补充，必须先过 trace+ABBA 门槛。
- 在没有逐轮关键路径证据前继续写新微核或并行开多 lane；打包合流未消融的改动。
- 通用多硬件/多格式/多后端适配：本机专用即可（质量与安全守卫保留）。
- 没有质量门槛的激进近似（跳层、降精度、裁剪）换取峰值 tok/s。

## 一句话建议

**如果只押一个长线：GSQ-RCO Q3_K_S 混合精度冷专家（减 20% 字节 + 释放 ~15–20GB RAM）；同时用 CPU 离线时间做结构化草稿 ΔArray/ΔPatch 以抬高 AL；GPU 单线先完成 Engram E0/E1 把 75+ 锁死，再单臂 P-cross。**