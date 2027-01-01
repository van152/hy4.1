# L105 复盘：为什么改了温度，Hy4 仍按贪心解码？

2027-01-01 · 基线 `0f2ace6` · 候选代码 `7e696a6` · [实测数据](../../control/ledger/spec-sampling.json)

**问题不在于保留了贪心模式，而在于服务从“明确拒绝非零温度”变成了“接受请求，却丢掉采样参数”。** 调用方看见成功响应，实际没法通过调温改变解码策略。我们又用固定回放验收了速度和工具格式，却没有验收同一个任务在拿到真实工具结果后能否结束。

## 为什么之前没改

| 时间与提交 | 当时能证明的事 | 没有覆盖的事 |
|---|---|---|
| 12-26 · `ab881f5`、`689a751` | 最初的 Chat 服务只支持 `temperature=0`；设备端返回贪心 ID，便于逐位核对串行和投机输出。 | 两条路径选出相同 token，不代表这串 token 能回答问题。 |
| 12-26 · `e03b76f` | 清理旧测试时，`test_codec.py` 中把 `temperature=1` 和 `top_p=.7` 列为非法输入的用例也被删除。 | 原先的限制失去了回归检查。要扩展能力，应该把“必须拒绝”替换为“必须生效”，而不是只去掉报错。 |
| 12-27 · `4c79a0e` | 为兼容客户端，Chat 接受了 0–2 的温度。 | 校验后的 `temp` 没写入 `Chat`，后端请求和验证器也没接入；Chat 的 `top_p` 被忽略。旧 Messages 则会拒绝 `top_p`。 |
| [L101 / L102](L102-agent-closeout.md) | 40 个请求通过固定回放的内容、工具参数和缓存检查。 | [回放脚本](../../control/bench_dsh_agent.cjs) 给工具返回固定占位文本，然后进入下一条用户任务；它不会发现读完同一个文件又反复读的问题。 |

发现复读后，归档试验 `c47ab5a` 给每轮最后一个 token 加了惩罚，却在此之前按未惩罚的贪心结果接受草稿。例如草稿首位是 A，原始最高分是 A，惩罚后最高分是 B；旧验证器仍会提交 A。改末位撤不回这个决定。该试验还将相对峰值阈值当作 `top_p`，并逐轮把整行 logits 拷回主机。

**应该最先做的检查**是追踪一次非默认参数：收到什么、传给 worker 什么、验证器实际用了什么。若其中一层不支持，就明确拒绝请求。先换权重或调惩罚值，无法修复中间已经丢掉的参数。

## 最小复现：不加载模型就能发现断点

在基线和候选版本的仓库根目录分别执行，使用装好[服务依赖](../../engine/server/requirements.txt)的 Python。只比较解析结果，不比较两次随机回答是否碰巧相同。

```bash
HY4_AGENT=1 python -B - <<'PY'
from engine.server.codec import Invalid, parse

m = dict(model="probe", messages=[dict(role="user", content="hi")],
         reasoning_effort="high", max_tokens=4096)
a = parse(dict(m, temperature=0), "probe")
b = parse(dict(m, temperature=0.6, top_p=0.95, repetition_penalty=1.08, seed=42), "probe")
print("same Chat:", a == b, "same template:", a.template == b.template)
print("sampling:", getattr(b, "sampling", None))
try:
    parse(dict(m, top_p=1.5), "probe")
except Invalid:
    print("bad top_p: rejected")
else:
    print("bad top_p: accepted")
PY
```

| 结果 | `0f2ace6` | `7e696a6` |
|---|---|---|
| 提示模板相同 | 是 | 是，采样不应改变提示词 |
| 解析出的两个 `Chat` 完全相同 | 是，均无采样信息 | 否，第二个保留了采样参数和种子 |
| `top_p=1.5` | 被接受 | 被拒绝，HTTP 层返回 400 |

## 实战中要分开判定的三种故障

1. **思考逐字复读。** 贪心可能不断选回同一段高分文本。INT4 与 GSQ-RCO 各做一次贪心和一次采样对照（36 token 输入，输出上限 1,536）。四次都以 `length` 结束，思考中均未发现重复的连续 64 字符片段。这个小样本既不能给量化定因，也不能排除短句或换词重复。
2. **工具没有进展。** 200K 容量、high、带 LoRA 的一次只读探索，前两步已拿到目录和清单，之后仍重复查询，完成八步后人工停止。关闭 LoRA 的两次实战分别在第 3、7 步自然结束。任务和随机轨迹不完全相同，不能把 LoRA 定为唯一原因。
3. **思考耗尽输出预算。** 原题不带工具、`seed=42`、输出上限 4,096。只加采样时思考有 12,703 个字符，正文为零；加入回答预留后，在第 2,730 个思考 token 之后提交关闭标记，得到 2,509 个正文字符。**两次都是 `length`**，后者有正文，但仍非完整回答。

终版另跑了一次真实的 DSH headless 只读探索：`glob` 列目录 → `read` 读清单 → 引用证据并 `stop`。三个请求均未触发预算上限，服务端耗时合计 24.07 秒，首 token 后加权解码 87.90 tok/s。前一版自由探索末轮的实际输入是 40,004 token；204,800 是容量，不是已验证的输入长度。这些任务与 L102 的固定回放不同，不能直接用速度差估算采样开销。

## 修了什么，如何防止回退

- `c379b5b`：从 [API 解析](../../engine/server/codec.py) 到 [worker 协议](../../engine/server/worker.hpp) 传递请求级参数。首 token 也采样；[逐行验证](../../engine/target/decode.hpp)按各自的假设前缀抽样，首个不匹配处纠正、回滚后缀。随机数按输出位置取用。
- [设备端采样](../../engine/target/sampling.hip)先对最近 96 个生成 token 的不同 ID 施加惩罚，再按概率降序累计至 `top_p`，在保留集合内抽样。归档试验每行回传 `120832 × 4 = 483328` 字节，原贪心快速路径为 8 字节；新采样路径每行回传原始最大值和抽样结果共 16 字节。这里仅计解码验证行，不含预填充。`ad8f119` 另排除了不可回填的占位符。
- `7e696a6`：仅自动预设的 Chat 在有效输出上限 `N ≥ 512` 时为正文或工具预留 `min(N//3, 2048)` 个 token。必要时在提交前选择一次思考关闭标记，不注入用户消息，不伪造 EOS。Messages 仍用自己的思考预算。

**复测时明确策略。** 先用 `temperature=0` 单独建立贪心对照，再显式传 `temperature=0.6, top_p=0.95, repetition_penalty=1.08` 测纯采样。最后在 `HY4_AGENT=1`、high 下省略温度测自动预设；`HY4_THINK_RESERVE=0` 可单独关闭回答预留。开 `HY4_SERVER_STATS=1` 核对原生参数、`head_bytes / verify_rows`（有验证行时）和 `think_capped`。显式温度不会自动补齐其余预设值。

**合入前检查清单**（`make check` 只查语法，其余测试须分别运行）：

- [ ] `make check`、`python -B -m unittest -v engine.server.test_sampling`、`make -C engine/target -j9 agent-check`。核对非默认请求之后的贪心请求没有继承参数，草稿拒绝后的随机位置不漂移。
- [ ] 构建 `make -C engine/target -j9 build/check_sampling`。确认服务已退、两卡空闲后执行下方命令，逐行对比 CPU 参考。
- [ ] 用固定提示和多个种子，分别做短问答、指定清单的两步只读探索、未指定文件名的自由探索。记录真实工具名和参数是否重复、是否拿到新证据、可见正文长度、`finish_reason`、上限触发与耗时；将人工停止、`length` 和自然结束分列。不要只报最快的一次。

```bash
flock -x -w 20 /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock \
  taskset -c 0-11 env OMP_NUM_THREADS=12 LD_LIBRARY_PATH=/mnt/z/aiproject/qwen4-infra2/rocm102/lib \
  timeout 35s engine/target/build/check_sampling
```
