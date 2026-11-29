# AI 流回放服务器

把离线数据集当作"边缘 AI 服务"，通过 WebSocket 按协议 v1（见 `docs/AI_STREAM_PROTOCOL.md`）实时推送 3D 轨迹与前景掩膜，用于联调浏览器端的实时 AI 流接入，也可配合 `tools/eval` 做留出相机评估。

## 运行
```bash
python tools/ai-sim/replay_server.py --config public/demo-nvidia-w16/park_cameras_w16.json
# 另开终端
npm run dev
# 浏览器打开 http://localhost:5173/?aiStream=ws://localhost:8765 ，加载 NVIDIA 预设
```
可选参数：`--port 8765`、`--latency-ms 0`、`--jitter-ms 0`、`--drop 0.0`、`--mask-hz 15`、`--mask-size 320x180`、`--seed 1`。Ctrl-C 退出。

## 模拟了什么
- `hello`：`clock = media`、`replay = true`；之后每个连接先等浏览器上报 `clock`（视频循环播放位置）再开始推送，并持续跟随该位置（含循环回绕与 seek）。
- `tracks`：数据集 `tracks_*.json` 的每一帧（15 Hz），yaw / 2D 框已按协议约定还原。
- `masks`：掩膜图集视频每路瓦片缩小为 `--mask-size` 的二值图，行程编码，`--mask-hz` 频率。
- 每条消息独立延迟 `latency ± jitter`（不小于 0），并以 `--drop` 概率丢弃；抖动会造成乱序，客户端缓冲需容忍。
- 未模拟：epoch 时钟、`detections`。
