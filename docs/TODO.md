# 后续优化与高阶演进待办清单 (`TODO.md`)

本文档记录 `cam3d-fusion-playground` v3.0 阶段之后的潜在改进方向，按**实施优先级与投入产出比**分为三个层次，可根据后续接入真实监控或业务演示需求按需推进。

---

## 一、近期高性价比打磨项（接入真实视频 / 现场验收刚需）

- [x] **球机 PTZ 巡航同步刷新调度器空间包围球**
  - **已实现**：[src/main.js](../src/main.js) 主循环在球机姿态/变焦更新时按低频节流同步调用 `scheduler.refreshCameraBounds(ptzItem)`，保证 30 路多相机调度下视锥剔除与评分始终与球机实时朝向一致。
- [x] **深度图 32-bit 浮点精度 + 斜率自适应偏移（Slope-Scaled Depth Bias）**
  - **已实现**：[src/utils/multiProjector.js](../src/utils/multiProjector.js) 已采用 `FloatType` 深度纹理，[src/shaders/injectMultiProjection.js](../src/shaders/injectMultiProjection.js) 按表面法线夹角动态缩放 `slopeBias = uDepthBias * clamp(1.35 - ndotv, 0.35, 2.2)`，兼顾正面紧致贴合与侧面抗斑马纹。
- [x] **「一键切入监控第一视角（Fly-to）+ 2D 原画画中画（PIP）」同屏验收模式**
  - **已实现**：新增监控第一视角平滑飞入（Fly-to）与一键还原自由视角，同步弹出右下角 2D 原画画中画（PIP）浮窗，内置 `50% 叠画` 对比开关与暂停/单帧步进/进度条控制，配合 4× 局部放大镜与逐点重投影连线回显，全面满足真实模型与多路视频实操标定验收需求。

---

## 二、交互完善与大型模型性能优化项

- [ ] **交互式多边形电子围栏绘制与配置持久化**
  - **方案**：复用射线采点机制，支持在地面点击绘制/编辑任意多边形电子围栏及光墙高度，并随 `park_cameras.json` 一并导入导出。
- [ ] **大型精细模型射线求交加速（BVH）**
  - **方案**：针对 30 万～50 万面以上的精细园区 `.glb` / 倾斜摄影模型，引入 `three-mesh-bvh`（或空间包围盒预筛）加速 [src/utils/pointPicker.js](../src/utils/pointPicker.js) 与 [src/utils/bboxProjector.js](../src/utils/bboxProjector.js) 的逐帧求交性能。
- [ ] **Vite 生产构建分包优化**
  - **方案**：在 [vite.config.js](../vite.config.js) 中配置 `build.rollupOptions.output.manualChunks`，将 `three` 拆分为独立 vendor chunk，消除大体积 bundle 警告并提升浏览器静态缓存复用率。

---

## 三、生产环境对接与图形学高阶演进项

- [~] **真实 AI 推理流接入与媒体帧级同步（PTS 对齐）**
  - **已实现**：协议 v1（[docs/AI_STREAM_PROTOCOL.md](AI_STREAM_PROTOCOL.md)）的 3D 轨迹与前景掩膜实时接入（`aiStreamClient` / `trackTimeline` / `liveMaskAtlas`）、帧时钟对齐与 AI 时间偏移、断线重连，附回放服务器 `tools/ai-sim/`。**仍待**：2D 检测流的浏览器端 3D 融合；使用真实 WebRTC 源的 epoch 时钟端到端验证。
  - **原方案**：接入 WebSocket / MQTT 实时推送的边缘 AI 检测框与局部跟踪 ID，结合 `video.requestVideoFrameCallback` 获取解码帧 `mediaTime`，与 AI 队列插值对齐以消除 WebRTC 传输抖动导致的框画错位。
- [ ] **精确偏心内参非对称投影矩阵（Off-Center Frustum）**
  - **方案**：直接依据标定内参 `(fx, fy, cx, cy, width, height)` 构造非对称投影矩阵替代对称视场角近似放大，最大化 `1024×1024` 深度图的有效像素利用率。
- [x] **消除动态目标“墙面拉长鬼影”（3D Video Billboard 立牌抠像）**
  - **已实现**：新增「前景融合模式」（`动静分离 + 3D 视频立牌` / `原始视频直投` / `纯静态背景`），背景层采用时域中值静态底图消除躺地 V 字双影，前景通过 `VideoBillboardManager` 实时运动检测、跨镜去重并在唯一三维落脚点竖起带背景差分抠像的 3D 视频立牌。
- [x] **多视角自由视点前景融合（视点相关投影 + 像素归属判定）**
  - **已实现**：新增前景融合模式「多视角自由视点融合」（[src/utils/freeViewpointFusion.js](../src/utils/freeViewpointFusion.js)）。每帧在 GPU 上生成各路相机的前景抠像图集（背景差分 + AI 掩膜三分图），在目标落脚点竖起承载面片并按真实标定回投各路实时视频，以视点相关权重选用最贴近当前观察方向的相机（面片法向取相机方向与观察方向的角平分线，宽度不失真）；结合外部 3D 轨迹做像素归属判定与多相机一致性表决以剔除目标间重影，低矮目标（AGV）改用水平面片，并叠加接触阴影。
  - **后续补充**：① 目标标签（[src/utils/targetBadges.js](../src/utils/targetBadges.js)）与立牌模式共用，自由视点下只显示标签（接触阴影已标出落脚点）；② 每个目标由 CPU 选定主相机（分数边际 + 400 ms 保持滞回，切换时 180 ms 紧凑交叉淡化，微弧度竖直柱面承载几何 + 远近动态 `renderOrder` 深度排序消除透明描边切口）；③ 无外部 3D 轨迹时采用混合定位（[src/utils/groundGrid.js](../src/utils/groundGrid.js) + [src/utils/occupancyLocator.js](../src/utils/occupancyLocator.js) + [src/utils/asyncPixelReader.js](../src/utils/asyncPixelReader.js)）：WebGL2 PBO 双缓冲异步无阻塞像素读回，结合 GPU/CPU 双重射线排他解释（Explain-Away）过滤多视线交叉幻影峰，并提取上下半身颜色外观特征融入卡尔曼 + 匈牙利跟踪防止近距串号；④ 跨相机自动色彩匹配（[src/utils/autoColorMatcher.js](../src/utils/autoColorMatcher.js)）联动实时帧自动曝光增益 `uLiveGain`，配合 [src/utils/videoStreamManager.js](../src/utils/videoStreamManager.js) 在线静止掩膜自适应背景更新与多路视频 PLL 锁相环平滑时钟对齐。
  - **已知局限**：人群密集时两路 / 多路相机交汇仍会产生幻影峰（EPFL Terrace 约 8 人同框时可见轨迹可达 15~20 条，人少时 5~10 条，约 3 个新 ID/秒）；单相机区域靠单目落脚点，位置误差大、人形遮挡时可能漏检，视觉定位的目标不分类型，统一标为"目标"；切换主相机时面片朝向仍会在 0.3 秒内转过较大角度（最大约 18°/30 ms，已无翻面跳变）；占据度定位依赖抠像质量，抠像漏检的身体部位会让目标整体丢失。
- [x] **留出相机量化评估（`npm run eval`）**
  - **已实现**：[tools/eval/capture.mjs](../tools/eval/capture.mjs) 依次把 NVIDIA 预设的每一路相机从融合中剔除、把主观察相机锁定到它的位姿并抓图（依赖开发态 `window.__fusion` 接口与本机 Chrome），[tools/eval/score.py](../tools/eval/score.py) 再与该相机真实画面比较：静态场景给出覆盖率 / PSNR / SSIM / 清晰度比，动态前景给出漏画率、可见区漏画率、重影占比、轮廓 IoU（附"真实帧上限"）。先 `npm run dev`，再 `npm run eval`，结果与对照图写入 `.tmp_eval/latest/`。
  - **当前基线（6 路留一）**：静态 PSNR 19.82 dB / SSIM 0.812 / 清晰度比 0.65；自由视点 可见区漏画 4.8% / IoU 0.451，立牌 可见区漏画 15.5% / IoU 0.367（IoU 上限 0.68）。自适应融合（hybrid，接管角度 50°）漏画 12.3% / 可见区漏画 3.7% / 重影 3.6% / IoU 0.494。
  - **由评估定位并修复**：槽位重排后深度图未重绘导致遮挡错位（箱顶画面漏到地面）；立牌采用被画面边界截断的视角时把半个人拉伸成整张立牌。
  - **由评估得出的结论**：静态误差主要来自代理模型与实物的几何偏差，重叠区混合权重与纹理过滤只能改善清晰度；自由视点在新视角下的形变来自平面承载片的视差，调节朝向 / 弧度 / 时间偏移的收益都在噪声内。
- [ ] **延迟贴花投影（Deferred Projective Decals）+ WebGL2 `sampler2DArray`**
  - **方案**：基于场景主深度缓冲与视锥包围盒执行屏幕空间延迟投影贴花，配合 `sampler2DArray` 批量采样纹理，零侵入兼容倾斜摄影 `3D Tiles` 并突破前向渲染同屏 4 路采样器限制（扩展至 16～32 路）。
