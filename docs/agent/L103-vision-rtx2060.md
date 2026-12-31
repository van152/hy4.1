# L103：RTX 2060 远程视觉塔（E 节点）

2026-12-31。主分支（main）上的视觉编码器外置方案：把 SigLIP2 27 层 ViT 放到
Windows 笔记本的 RTX 2060 上跑，Ubuntu 侧的 `hy4-server` 通过 1 GbE 直连调用。
文本 token 路径、A0/B25 布局、双卡热专家与默认启动行为均未改动。

## 结论

- 这是一次实验，不是默认路径。未设置 `HY4_VISION_URL` / `--vision-url` 时，服务端
  仍然走原来的本地 CPU `Tower`，行为与 L102 一致。
- 2060 实测可用显存 4.80 GiB（总 5.78 GiB），本方案默认 FP32 模式占用后整卡
  3.12 GiB，FP16 模式 2.09 GiB，均无需挤占两台 AMD 卡的显存槽位。
- 2060 是 Turing（sm_75），没有 BF16 张量核：4096³ BF16 GEMM 仅 3.2 TFLOPS
  （MAGMA FP32 模拟），FP16 为 30.5 TFLOPS。因此 ViT 走 FP16 张量核 + FP32
  残差/归一化/累加；这与本机 `HipTower` 的 fp16 近似思路一致，精度对比见下表。
- 默认精度为 FP32（与 CPU 路径几乎一致），`--precision fp16` 是大图快 3–5 倍的
  近似模式；由 2060 服务端选择，Ubuntu 客户端无需改动。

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
| `engine/vision/gpu_tower.py` | `GpuTower(read, device, precision="fp16"\|"fp32")`，27 层前向与 `Tower.encode` 同图；FP32 模式复用 CPU 的分块 online-softmax 注意力，避免 N×N 矩阵；FP16 模式用 `scaled_dot_product_attention`（sm_75 上走 memory-efficient 内核） |
| `engine/vision/remote_server.py` | 2060 侧 HTTP/1.1 服务：`GET /health`、`POST /encode`；参数 `--model --host --port --precision fp32\|fp16 --token --warmup` |
| `engine/vision/remote.py` | `RemoteTower` 客户端（`encode` 契约与 `Tower` 相同）与 `tower_from_env()`；协议见文件头 |
| `engine/server/__main__.py` | 新增 `--vision-url`（默认 `HY4_VISION_URL`）；启动时打印健康检查，失败只打 WARNING 不阻止启动；把 `tower` 传入 `Service` |
| `bin/hy4-server` | 包装脚本放行 `--vision-url URL` / `--vision-url=URL` 并导出 `HY4_VISION_URL` |
| `engine/vision/__main__.py` | 新增 `--remote URL`，可用 `.npz` 单图核对远程输出 |
| `scripts/mmproj_to_vit.py` | mmproj → `vit.*` safetensors 转换 |
| `scripts/check_gpu_vision.py` | 在 GPU 机器上对比 `GpuTower` 与 CPU `Tower` 并计时 |

协议（HTTP/1.1，单请求单图，仅可信局域网）：

- `POST /encode`，头 `X-Hy4-Height`、`X-Hy4-Width`（32 的倍数，32..2048）、
  `X-Hy4-Pixels: f32|f16`（默认 f32）、可选 `X-Hy4-Token`；正文为小端 HWC RGB
  归一化像素 `[-1,1]`。
- 响应头 `X-Hy4-Rows`、`X-Hy4-Cols: 3072`、`X-Hy4-Precision`、`X-Hy4-Encode-Ms`；
  正文为小端 float32 特征 `[rows, 3072]`；非 200 返回 `{"error": ...}`。
- 客户端只把 32 位像素直接交给服务端；**不要用 f16 传像素**：实测 256×288 时
  仅像素量化就让特征误差升到 relL2≈1.2e-2（与直接 f16 计算相当）。

## 运行

笔记本（Windows，Python 3.12，torch 2.11.0+cu128；代码为仓库 `engine/vision/*.py`
的同步副本，模型为 `Hy4.1-flash-vit-BF16.safetensors`）：

```bash
python -m engine.vision.remote_server \
    --model /path/to/Hy4.1-flash-vit-BF16.safetensors \
    --host 0.0.0.0 --port 8765 --precision fp32
# hy4-vision ready: http://0.0.0.0:8765
```

笔记本侧运行目录固定为 `E:\hy4-vision`（由 `scripts/sync_vision2060.sh` 同步）：
`code\`（`engine/vision` 等同步副本）、`model\Hy4.1-flash-vit-BF16.safetensors`、
`venv\`（Python 3.12 + torch 2.11.0+cu128 + numpy/Pillow/safetensors/gguf）。
同步后在 Git Bash 执行 `bash E:\hy4-vision\sync_vision2060.sh` 更新代码，
运行 `E:\hy4-vision\vision2060.bat` 启动（等价于上面的命令，可追加
`--precision fp16`；未注册开机自启，重启后需重新运行 `vision2060.bat`）。

Ubuntu（`--vision` 才能接收图片；远程不可达时图片请求返回 503 `Target unavailable`）：

```bash
HY4_VISION_URL=http://192.168.137.1:8765 HY4_SAFE_CORES=12 bin/hy4-server \
    --model /path/to/model --vision --max-ctx 32768 --forever
# 或: bin/hy4-server --vision --vision-url http://192.168.137.1:8765 ...
```

单图自测（服务需在运行）：

```bash
cd /run/media/oak/10C65D94C65D7B44/hy4flashinfar
.venv/bin/python -m engine.vision --remote http://192.168.137.1:8765 \
    --image /tmp/testimg.png --out /tmp/remote.npz
.venv/bin/python -m engine.vision --model /mnt/z/llmmodel/hy4.1/Hy4.1-flash-vit-BF16.safetensors \
    --image /tmp/testimg.png --out /tmp/local.npz
```

## 实测（2026-12-31，RTX 2060 6 GB + 3900X，笔记本↔oak 1 GbE 直连）

直线精度（`scripts/check_gpu_vision.py`，相对 CPU `Tower`，同权重）：

|fixture|FP32 maxabs / relL2|FP16 maxabs / relL2|
|---|---:|---:|
|64×96|8.0e-6 / 3.7e-6|2.2e-3 / 1.2e-3|
|256×288|2.6e-5 / 7.2e-6|1.0e-1 / 1.3e-2|
|512×512|5.5e-5 / 1.1e-5|1.3e-2 / 2.6e-3|

远程链路（`engine.vision --remote` 的 `tower_s`，含 HTTP、传输与服务端计算；
1000×700 PNG 经 preprocess 变为 992×704）：

|输入|本地 CPU `Tower`|远程 FP32|远程 FP16|
|---|---:|---:|---:|
|64×96 fixture|0.81 s|—|0.175 s|
|256×288 fixture|1.86 s|0.33 s|0.32 s|
|1024×1024 fixture|未测（N² 增长）|2.79 s（服务端 2.50 s）|0.81 s|
|2048×2048 fixture|L11 记录 >900 s|30.2 s（服务端 29.07 s）|5.51 s|
|1000×700 PNG（992×704）|17.9 s|1.65 s|0.71 s|

- 远程输出 vs 本地 CPU（同权重）：64×96 maxabs 1.0e-5 relL2 4.2e-6；
  256×288 maxabs 2.9e-5 relL2 7.4e-6；992×704 PNG maxabs 4.3e-5 relL2 3.5e-6
  （均为 FP32 服务）；FP16 服务 992×704 relL2 1.5e-3、64×96 1.2e-3、256×288 1.3e-2。
- 2048×2048 时客户端总耗时与 95 MB/s 实测带宽相符：50.3 MB 像素上传 + 51.1 MB
  特征回传约 1.1 s，其余为服务端计算。
- 2060 显存：FP32 服务（含基线占用）3.12 GiB / 5.78 GiB，FP16 2.09 GiB。
- 启动：权重读取 + 512×512 热身约 1–2 s（`load_s` 1.15–1.60）。
- `engine.server.vision.prepare` 实测（1000×700 PNG，远程 FP16，容量 100000）：
  709 token 中 704 个图像槽位展开正确，features `(704,3072)` float32 连续；
  远程端口关闭时抛 `RuntimeError`，`Service` 映射为 503。

## 边界与后续

- 2060 显存只有 4.80 GiB 可用，服务按单实例设计；并发请求在服务端串行化
  （锁），图片请求本来也只在单个序列的 prefill 前发生。
- 默认 `--host 127.0.0.1`；跨机必须显式 `--host 0.0.0.0`，仅用于可信直连
  （192.168.137.0/24），可加 `--token`（客户端 `HY4_VISION_TOKEN`）。
- 服务端 `--precision fp16` 需要重新启动；不提供按请求切换，避免同一部署混用精度。
- 未做（后续优化方向）：像素/特征 f16 传输（须实测精度门）、keep-alive 与
  多线程重叠、图像哈希缓存、fp16x2 补偿、远程预处理（当前 Ubuntu 本地
  `preprocess` 在 992×704 约 35 ms）。本轮只完成兼容接入与实测基线。
