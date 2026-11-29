# 实时 AI 流协议 v1

边缘 AI 服务通过 WebSocket 把 3D 轨迹与前景掩膜实时推送给浏览器，替代配置里的两个离线文件（`scene.tracksUrl`、`scene.maskAtlasUrl`）。所有消息均为 JSON 文本帧。

## 接入方式
- URL 参数：`http://localhost:5173/?aiStream=ws://host:8765`，或相机配置的 `scene.aiStreamUrl`。存在时不再加载 `tracksUrl` / `maskAtlasUrl`。
- GUI「练习 7：实时 AI 流」：填写地址后点「连接 / 断开」；「AI 时间偏移(ms)」滑块；「状态」「结果延迟(ms)」每 0.5 秒刷新。

## 服务端 -> 客户端
### hello（连接后首条）
```json
{"type":"hello","protocol":1,"clock":"media","replay":true,"mediaDuration":20.0,"cameras":["camera","camera_01"],"maskSize":[320,180]}
```
- `clock`：`media` 时 `t` 为视频媒体时间线上的秒数（文件 / HLS，即 `requestVideoFrameCallback` 的 `mediaTime`）；`epoch` 时 `t` 为帧采集时刻，自 Unix 纪元起的毫秒（实时相机，需 NTP 对时）。
- `replay`：为 true 时客户端每 500 ms 上报播放位置（见下）。
- `cameras` / `maskSize`：掩膜图集的相机顺序与单路掩膜分辨率；无掩膜可为空 / null。

### tracks
```json
{"type":"tracks","t":3.2,"objects":[{"id":626,"cls":"robot","p":[7.7,0,1.9],"s":[0.59,1.66],"yaw":1.54,"b":{"camera":[0.39,0.00,0.41,0.09]}}]}
```
- `p`：脚点，相机配置的世界坐标系（米，Y 向上）。`s`：[占地直径, 身高]（米）。`yaw`：绕 +Y，0 = 朝向 +Z（three.js 约定）。
- `b`：每路相机的 2D 框，归一化 0..1，原点在图像左上角（u 向右、v 向下），可只给部分相机。
- `cls`：`person` / `robot` / `agv` / 其他。

### masks
```json
{"type":"masks","t":3.2,"camId":"camera","size":[320,180],"rle":[1200,300,...]}
```
二值前景掩膜，自左上角起行优先；`rle` 为交替游程长度，**首段是 0 的个数**（可为 0）。尺寸与 `maskSize` 不同时客户端最近邻重采样。

### detections
```json
{"type":"detections","t":3.2,"camId":"camera","dets":[{"id":1,"cls":"person","conf":0.9,"bbox":[0.1,0.2,0.2,0.6]}]}
```
给没有 3D 融合的服务使用的逐相机 2D 检测。**当前版本不消费**：客户端只计数，并提示一次「收到 2D 检测流，当前版本仅消费 3D 轨迹」（浏览器端 3D 融合是后续工作）。

## 客户端 -> 服务端
`{"type":"clock","mediaTime":T}`：仅当 hello 的 `replay` 为 true 时发送（连接后与每 500 ms），让回放服务器跟随浏览器的循环播放位置。

## 坐标与内部约定
协议 -> 应用内部（在客户端边界转换，下游不变）：`yaw_内部 = yaw - PI/2`；框 `[u0, v0, u1, v1]` -> `[u0, 1 - v1, u1, 1 - v0]`（沿用数据集 v 翻转约定）。

## 时钟对齐
浏览器按「主帧时钟 + AI 时间偏移」在轨迹缓冲上取样：
- `media`：主 MP4 的媒体时间（循环播放，`getMasterMp4Time`）。
- `epoch`：首个正在播放的实时流当前呈现帧的采集时刻：`performance.timeOrigin + metadata.captureTime + (now - rvfcNow)`；浏览器没有给出 `captureTime` 时退回 `Date.now() - liveLatencyMs`（默认 300 ms）。
- 「AI 时间偏移」只用于补偿时间戳本身的系统性偏差（AI 服务与视频流的时钟不一致），不用于补偿结果晚到：晚到 0.3 秒以内由外推覆盖。实测在 150 ms 延迟、±50 ms 抖动、2% 丢包下保持 0 即可，把偏移设为 -150 ms 各项指标反而变差。只有当目标与画面存在固定错位时才调节，调到两者重合为止。

## 缓冲、外推与失效
- 保留最近 10 s 的帧；乱序帧按时间插入，重复时间戳替换；新帧时间比最新帧早 2 s 以上视为回放循环重启，先清空缓冲。
- 取样时刻落在缓冲内：相邻两帧插值；比最新帧新不超过 0.3 s：用最后两帧线性外推；0.3~1.0 s：保持最后一帧；超过 1.0 s、缓冲为空、或早于最老帧：无目标。
- 掩膜每路保留 1 s，取与时钟最接近且相差不超过 0.15 s 的一帧，否则该路掩膜视为不可用。
- 断线自动重连（2 s 起指数退避，上限 16 s）；断线期间缓冲自然过期，约 1 s 后目标消失。

## 用回放服务器测试
```bash
python tools/ai-sim/replay_server.py --config public/demo-nvidia-w16/park_cameras_w16.json
node tools/eval/capture.mjs --url "http://localhost:5173/?aiStream=ws://localhost:8765" --out .tmp_eval/stream
```
可用 `--latency-ms / --jitter-ms / --drop` 模拟网络。详见 `tools/ai-sim/README.md`。

## 尚未覆盖
2D 检测流融合；`epoch` 时钟的端到端验证（需要真实 WebRTC 源，目前仅有单元测试覆盖时间线 / 缓冲逻辑）。
