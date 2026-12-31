# L103：RTX 2060 远程视觉塔（E 节点）

2026-12-31。主分支（main）上的视觉编码器外置方案：把 SigLIP2 27 层 ViT 放到
Windows 笔记本的 RTX 2060 上跑，Ubuntu 侧的 `hy4-server` 通过 1 GbE 直连调用。
文本 token 路径、A0/B25 布局、双卡热专家与文字请求均未改动。

## 结论

- **图片请求默认优先笔记本**：`--vision` worker 未显式给 `--vision-url` /
  `HY4_VISION_URL` 时按 `auto` 处理——依次探测 `http://192.168.137.1:8765`
  （有线直连）与 `http://192.168.1.8:8765`（Wi-Fi），探测到健康服务就用 2060；
  都不通时启动日志提示并回退到原来的本地 CPU `Tower`。`--text-only` 不探测。
  显式 `--vision-url off` 或 `HY4_VISION_URL=off` 强制本地 CPU 塔。
  （候选列表可用 `HY4_VISION_AUTO_URLS=url1,url2` 覆盖。）
- 2060 实测可用显存 4.80 GiB（总 5.78 GiB）；本方案 FP32 模式整卡占用
  3.11 GiB，FP16 模式 2.09 GiB，不挤占两张 AMD 卡的显存槽位。
  （2027-01-01 更新见 [L104](L104-dsh-vision.md)：启动脚本默认改为
  `--precision fp16` 混合精度，整卡 2.04 GiB。）
- 2060 是 Turing（sm_75），没有 BF16 张量核：4096³ BF16 GEMM 仅 3.2 TFLOPS
  （MAGMA FP32 模拟），FP16 为 30.5 TFLOPS。ViT 走 FP16 张量核 + FP32
  残差/归一化/累加。
- 默认精度 FP32（与 CPU 特征 maxabs≈1e-5–6e-5）；`--precision fp16` 是快约
  2.7–6.6 倍（按图大小）的近似模式，由 2060 服务端选择，Ubuntu 客户端无需改。

## 权重准备

视觉权重从 mmproj 抽取。`/mnt/z/llmmodel/hy4.1` 现已保存：

- `mmproj-Hy4.1-flash-BF16.gguf`（1,044,397,760 B，来自
  `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`）
- `Hy4.1-flash-vit-BF16.safetensors`（933,307,384 B，441 个张量，`vit.*` 命名）

转换脚本 `scripts/mmproj_to_vit.py`（需要 numpy 与 gguf；oak 上 gguf 在 uv 离线缓存里）：

```bash
cd /tmp   # 避开仓库里的 .venv，uv 才能解析离线缓存
uv run --offline --no-project --with numpy --with gguf python \
    /run/media/oak/10C65D94C65D7B44/hy4flashinfar/scripts/mmproj_to_vit.py \
    --mmproj /mnt/z/llmmodel/hy4.1/mmproj-Hy4.1-flash-BF16.gguf \
    --out /mnt/z/llmmodel/hy4.1/Hy4.1-flash-vit-BF16.safetensors
```

映射与一致性（与 `Hy4.1-flash-INT4` 的 `vit.*` 分片逐位对比）：

- `v.patch_embd.*` → `vit.embeddings.patch_embedding.*`；`v.blk.N.{attn_q,attn_k,attn_v,attn_out,ln1,ln2,ffn_up,ffn_down}`
  → `vit.layers.N.{self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,input_layernorm,post_attention_layernorm,mlp.dense_h_to_4h,mlp.dense_4h_to_h}`
- `mm.{0,2}.*` → `vit.perceive.proj.{0,2}.*`；`mm.pre_norm.weight` → `vit.perceive.norm.weight`；
  `v.image_newline` → `vit.perceive.image_newline`
- mmproj 里 F32 的 norm/bias/patch/position 张量，转回 BF16 后与原始 BF16 逐位相等。
- mmproj 的 `v.position_embd.weight` 只有 16384 行，就是原表 `[1:]`（原表第 0 行是
  未使用的 CLS 行）；转换时补一行 0，恢复 `[16385, 1152]`，因此现有 `Tower` 与
  `GpuTower` 无需改动位置编码切片。

## 代码改动

| 文件 | 作用 |
|---|---|
| `engine/vision/gpu_tower.py` | `GpuTower(read, device, precision="fp16"\|"fp32")`，27 层前向与 `Tower.encode` 同图；FP16 用 contiguous QKV + `scaled_dot_product_attention`（sm_75 memory-efficient 内核）；FP32 全部走 SDPA 精确 math 内核，N>1024 按 1024 查询行分块（不一次性物化 N² 分数矩阵；OOM 时回退分块 online-softmax） |
| `engine/vision/remote_server.py` | 2060 侧 HTTP/1.1 keep-alive 服务：`GET /health`、`POST /encode`；像素 u8（无损）/f32/f16；服务端 precision=fp16 且客户端接受时回传 f16 特征；`--model --host --port --precision fp32\|fp16 --token --warmup` |
| `engine/vision/remote.py` | `RemoteTower` 客户端（`encode` 契约同 `Tower`）：keep-alive 长连接、断线自动重连一次、u8 自动无损判定、256 MiB 客户端特征缓存（LRU，`HY4_VISION_CACHE_MB=0` 关闭）、`resolve_auto_url()`/`tower_from_env()` |
| `engine/server/__main__.py` | `--vision-url` 缺省为 `auto`（仅 `--vision` worker）；`off` 强制本地；启动时健康检查失败只打 WARNING |
| `bin/hy4-server` | 包装脚本放行 `--vision-url URL` / `--vision-url=URL` 并导出 `HY4_VISION_URL` |
| `engine/vision/__main__.py` | `--remote URL` 单图 `.npz` 核对 |
| `scripts/mmproj_to_vit.py` | mmproj → `vit.*` safetensors 转换 |
| `scripts/check_gpu_vision.py` | 在 GPU 机器上对比 `GpuTower` 与 CPU `Tower` 并计时 |
| `scripts/bench_vision_remote.py` | 从 oak 侧测远程视觉塔的冷/热/缓存耗时与 fixture |
| `scripts/sync_vision2060.sh`、`scripts/vision2060.bat` | 笔记本运行目录同步与启动 |

协议（HTTP/1.1 keep-alive，单请求单图，仅可信局域网）：

- `POST /encode`，头 `X-Hy4-Height`、`X-Hy4-Width`（32 的倍数，32..2048）、
  `X-Hy4-Pixels: u8|f32|f16`（默认 f32）、`X-Hy4-Accept-Features: f16, f32`、
  可选 `X-Hy4-Token`。
- `u8` 正文为 HWC RGB 原始 8 位（3 B/像素）；服务端用与 `preprocess` 完全相同的
  FP32 归一化步骤还原，客户端仅在像素恰好落在 8 位网格上时才用 u8（逐位验证，
  否则自动退回 f32）。这样真实 PNG/JPEG 的像素上传从 8.4 MB（992×704）降到 2.1 MB。
- 响应头 `X-Hy4-Rows`、`X-Hy4-Cols: 3072`、`X-Hy4-Features: f16|f32`、
  `X-Hy4-Precision`、`X-Hy4-Encode-Ms`；正文为小端特征 `[rows, 3072]`；非 200
  返回 `{"error": ...}`。空闲连接 300 s 回收。
- 客户端缓存键为 (precision, 高度, 宽度, blake2b(载荷))；命中时若距上次健康
  检查超过 30 s 会先刷新 `/health`，精度切换会清空缓存。

## 运行

笔记本侧运行目录固定为 `E:\hy4-vision`（由 `scripts/sync_vision2060.sh` 同步）：
`code\`（`engine/vision` 等同步副本）、`model\Hy4.1-flash-vit-BF16.safetensors`、
`venv\`（Python 3.12 + torch 2.11.0+cu128 + numpy/Pillow/safetensors/gguf）。
同步后在 Git Bash 执行 `bash E:\hy4-vision\sync_vision2060.sh` 更新代码，
运行 `E:\hy4-vision\vision2060.bat` 启动（默认 FP32；追加 `--precision fp16`
约快 3–6 倍；未注册开机自启，重启后需重新运行）。

Ubuntu（`--vision` worker 自动探测 2060；`off` 强制本地 CPU 塔；远程不可达时
图片请求返回 503 `Target unavailable`）：

```bash
HY4_SAFE_CORES=12 bin/hy4-server --model /path/to/model --vision --max-ctx 32768 --forever
# 显式直连：HY4_VISION_URL=http://192.168.137.1:8765 或 --vision-url URL
```

单图/基准自测（服务需在运行）：

```bash
cd /run/media/oak/10C65D94C65D7B44/hy4flashinfar
.venv/bin/python -m engine.vision --remote http://192.168.137.1:8765 \
    --image /tmp/testimg.png --out /tmp/remote.npz
.venv/bin/python scripts/bench_vision_remote.py --url http://192.168.137.1:8765 \
    --image /tmp/testimg.png --fixtures
```

## 实测（2026-12-31，RTX 2060 6 GB + 3900X，笔记本↔oak 1 GbE 直连）

直线精度（`scripts/check_gpu_vision.py`，相对 CPU `Tower`，同权重）：

|fixture|FP32 maxabs / relL2|FP16 maxabs / relL2|
|---|---:|---:|
|64×96|9.0e-6 / 3.8e-6|2.2e-3 / 1.2e-3|
|256×288|2.4e-5 / 7.0e-6|1.0e-1 / 1.3e-2|
|512×512|6.0e-5 / 1.2e-5|1.3e-2 / 2.6e-3|

远程链路（1000×700 PNG 经 preprocess 变为 992×704；CLI 每次新进程，
“稳态”为同一进程第二次起）：

|输入|本地 CPU `Tower`|远程 FP32|远程 FP16|
|---|---:|---:|---:|
|1000×700 PNG（992×704）稳态|17.9 s|**0.91 s**（服务端 0.80 s）|**0.38 s**（服务端 0.27 s）|
|同上，首次调用|—|1.13 s|0.68 s|
|64×96 fixture|0.81 s|—|0.14 s|
|256×288 fixture|1.86 s|—|0.31 s|
|1024×1024 fixture|未测（N² 增长）|1.7–1.9 s（服务端约 1.4 s）|0.74 s（服务端 0.53 s）|
|1536×1536 fixture|—|6.3 s（服务端 5.57 s）|—|
|2048×2048 fixture|L11 记录 >900 s|**15.8 s**（服务端 14.58 s）|5.25 s（服务端 4.39 s）|

- 远程输出 vs 本地 CPU（同权重）：FP32 992×704 maxabs 4.8e-5 relL2 4.0e-6；
  FP16 992×704 maxabs 1.4e-2 relL2 1.55e-3，64×96 relL2 1.25e-3，
  256×288 relL2 1.32e-2。
- 客户端缓存命中：992×704 约 6–9 ms（FP32/FP16 均为返回本地特征拷贝）。
- 2060 显存：FP32 服务（含基线占用）3.11 GiB / 5.78 GiB，FP16 2.09 GiB；启动
  `load_s` 约 0.95–1.60 s（512×512 热身）。
- `engine.server.vision.prepare` 实测（1000×700 PNG，远程 FP16，容量 100000）：
  709 token 中 704 个图像槽位展开正确，features `(704,3072)` float32 连续；
  远程端口关闭时抛 `RuntimeError`，`Service` 映射为 503。
- 断线重连：伪造一个每次响应都 `Connection: close` 的服务，连续 3 次 encode
  均成功（客户端按需重连）。`resolve_auto_url()` 在服务运行时返回
  `http://192.168.137.1:8765`，候选不可达时返回空串（触发本地 CPU 回退）。

## 本轮迭代记录（相对 L103 初版）

|优化|效果（实测）|
|---|---|
|无损 u8 像素 + keep-alive + 客户端缓存|992×704 FP32 1.63→1.29 s；缓存命中 6 ms；输出 SHA 与 f32 像素路径一致|
|FP32 N≤4096 改用 SDPA 精确 math 内核|服务端 992×704 FP32 1.18→0.80 s，1024² 2.50→1.41 s；远程 992×704 FP32 1.29→0.91 s，1024² 2.79→1.67 s；relL2 仍约 4e-6–1.2e-5|
|FP16 QKV 转 contiguous 后进 SDPA|GPU 端 2048² 4.21→4.13 s，1024² 0.443→0.434 s（约 2%）|
|FP16 服务回传 f16 特征（客户端接受时）|2048² 下行 51.1→25.6 MB；远程 2048² FP16 5.51→5.25 s；992×704 FP16 0.71→0.38 s（累计含 u8/keep-alive/缓存/contiguous）|
|`--vision` 默认 auto 探测 + `off` 开关|服务不在时仍回退本地 CPU 塔（离线探测仅 0.03 s），无需改启动命令|
|FP32 大图改分块 SDPA math（1024 行/块）|服务端 2048² FP32 29.1→14.58 s（远程 30.1→15.8 s），1536² 直测 9.73→5.13 s（远程 6.3 s）；相对旧分块实现 maxabs 2.0e-4、relL2 1.8e-5（FP32 归约顺序差异），1024² 输出逐位不变；测试进程内 PyTorch 峰值分配 2.78 GiB（含 1.8 GiB 权重）|
|笔记本登录自启任务|注册 `Hy4Vision2060`（`scripts/install_vision2060_task.ps1 register`），下次登录自动运行 `vision2060.bat`|

尝试后未采用：

- f16 传像素：256×288 仅像素量化就让特征 relL2 升到 1.2e-2，不如 u8 无损路径。
- QKV 合并单个 GEMM：与三次 GEMM 耗时相同（0.39 vs 0.44 ms @1024；2.94 vs 2.99 ms @16384）。
- head_dim 补 80/96/128：attn 119 ms → 113.5 ms（≤5%），且 n=16=72×2 已对齐，
  不如直接 contiguous（同水平）省事。
- 分块手写注意力（baddbmm+softmax）：N=16384 时 552 ms，比 SDPA 113 ms 慢 5×。
- 加大启动热身（1024）：64×96/704×992 的“首次该形状”额外 0.2–0.3 s 仍在
  （按形状的 kernel/分配器热身），未改默认热身 512。
- FP16 激活拆分模拟 fp16x2（xh@W + xl@W）：256×288 relL2 0.0137 反而略差于
  base 0.0132（GEMM 输出舍入到 FP16 主导误差），未做成精度档。

## 边界与后续

- 每个新形状的**首次**请求比稳态慢（小/中图约 +0.1–0.3 s），服务端只做
  512×512 热身；重复同一尺寸后进入稳态。
- 单实例串行（服务端 `lock`）；`--host 0.0.0.0` 仅用于可信直连，可加
  `--token`（客户端 `HY4_VISION_TOKEN`）。
- FP32 模式 2048² 已降到约 15.8 s（分块 SDPA math），但仍慢于 FP16 的 5.3 s；
  交互式大图建议 `--precision fp16`，需要与 CPU 对齐精度时用默认 FP32。
- 登录自启任务 `Hy4Vision2060` 已注册（状态 Ready，下次登录生效）；当前会话的
  服务如未运行，重新执行 `E:\hy4-vision\vision2060.bat` 即可。
- 后续可做：按形状预热、缓存持久化/跨进程共享、FP16 更高精度但低开销的
  实现（现有 GEMM 输出舍入受限于 FP16 累加器返回类型）。
