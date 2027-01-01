# Hy4.1 原生 GGUF Agent 实验记录

这里按实验编号收录 L82–L106。各文中的构建、运行命令均从**仓库根目录**执行。历史速度极限见 [L102 验证结论](L102-agent-closeout.md)，采样接口修复见 [L105 采样复盘](L105-sampling-postmortem.md)，**当前健康默认与质量债清偿见 [L106 质量重平衡](L106-quality-rebalance.md)**。

## 常用入口

- 模型准备：[原始 GGUF 专家与模型目录](L82-native-gguf.md) · [Agent 环境与 DSH 设置](L83-agent.md)。
- 运行与复测：[Windows 回环启动器](../../control/start_gguf_agent.ps1) · [原生基准](../../scripts/agent_bench.sh) · [DSH 流式客户端回放](../../control/bench_dsh_agent.cjs)。
- 结果复核：[L101 的设备与客户端测试](L101-agent-bridge.md) · [跨阶段复盘](../research/AGENT-BREAKTHROUGH-2026-12-31.md) · [60 条脱敏请求计时](../research/agent-timing-L82-L101.csv)。

原生 worker 和 Desktop 流式适配器分别计时。首 token 可能是思考；工具就绪要等完整参数。比较速度时，应固定显存布局、提示和缓存长度、完整输出摘要与验证工作量。记录中的工具返回为模拟值，不包含实际执行工具或 GUI 绘制的耗时。

## L82–L83 · 模型与启动

- [L82 · GSQ-RCO 原生专家路径](L82-native-gguf.md)
- [L83 · 原生 GSQ-RCO 的长上下文 Agent 路径](L83-agent.md)

## L84–L89 · 预填充、双卡与工具回放

- [L84 · 减少长提示词重复解包，区分首 token 和有效响应](L84-cold-prefill.md)
- [L85 · 按 Wave32 访问顺序排列 Agent 的 BF16 注意力权重](L85-mla-tiles.md)
- [L86 · 合并解码专家投影，保持验证输出不变](L86-mixed-grid.md)
- [L87 · 避免 Radeon VII 在连续验证间隙反复长等待](L87-vii-gap.md)
- [L88 · 原生 GGUF 预填充流水线与 CPU 四行投影](L88-prefill.md)
- [L89 · 原生 Agent 分条计算、异步合并与可复用的 Desktop 回放](L89-agent-stripes.md)

## L90–L96 · 验证与生成

- [L90 · 原生 GGUF Agent 验证路径，保留完整输出](L90-agent-verify.md)
- [L91 · 原生 GGUF 长提示首 token 与双卡预填充](L91-agent-prefill.md)
- [L92 · 减少原生 Agent 验证中的小核调度](L92-agent-fusion.md)
- [L93 · 跨分块驻留专家与稀疏注意力](L93-agent-tiles.md)
- [L94 · 原生 Agent 的精确选路与一次生成驻留任务](L94-agent-routing.md)
- [L95 · 原生 Agent 的主卡投影与提交重叠](L95-agent-matrix.md)
- [L96 · Agent 滑动窗口图回放与 DFly 输入复用](L96-agent-replay.md)

## L97–L102 · 读表、长尾与最终验证

- [L97 · 首站 Engram 并行读取与请求内线程复用](L97-agent-engram.md)
- [L98 · 跨相邻预填充分块合并 Engram 读取，复用冷专家中间区](L98-agent-carry.md)
- [L99 · 消除实测的双卡周期性队列驱逐](L99-agent-pages.md)
- [L100 · 原生 Agent 的 DFly 连续读与动态图回放](L100-draft-replay.md)
- [L101 · 原生 Agent 的连续 HC 验证、共享激活和 Q2_K 解包](L101-agent-bridge.md)
- [L102 · Agent 验证收尾与冷提示对照](L102-agent-closeout.md)

## L103 · 远程视觉塔（可选）

- [L103 · RTX 2060 远程视觉塔（E 节点）](L103-vision-rtx2060.md)：`--vision` 默认 `auto` 探测笔记本 2060，探测不到回退本地 CPU 塔；`--vision-url off` 强制本地。
- [L104 · DSH 接入视觉 Hy4 与 2060 FP16 混合精度](L104-dsh-vision.md)：DSH 新增 `hy4-oak` 渠道（文本+图片）、移除千问；`start_gguf_agent.ps1 -Vision` 以 204800 容量启动视觉 worker；2060 默认 FP16 混合精度（2.04 GiB）。

## L105–L106 · 采样修复与质量债清偿

- [L105 · 为什么改了温度，Hy4 仍按贪心解码？](L105-sampling-postmortem.md) · [实测数据](../../control/ledger/spec-sampling.json)。
- [L106 · 偿还 L82–L102 有损加速质量债与 llama.cpp 对照](L106-quality-rebalance.md)：`Q2_K` FP32 查表修复（误差降 4×）、恢复默认 FP8 主干与 `DSA=2048`（8-query 分片保住 `pipe=1`）、解码恢复 100% 精确路由（DFly 接受率 37% → 78%）、对齐官方 `0.9/1.0/1.0` 采样并默认关闭强制合思考与 LoRA。

## 文件边界

这里存放可复核的实验记录，代码仍在仓库原有目录。模型目录 `var/`、本机归档 `_archive/`、参考环境 `.ref/` 和嵌套工作树 `wt/` 均不随仓库发布。回放所需模型、ROCm 和机器配置须单独准备。
