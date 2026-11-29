import assert from 'node:assert/strict';
import * as THREE from 'three';

import { createPracticeScene } from '../src/scene/createPracticeScene.js';
import { BBoxProjector, collectWalkableMeshes, projectCameraPointToPixel } from '../src/utils/bboxProjector.js';
import { MultiCamTracker3D } from '../src/utils/multiCamTracker3D.js';
import { CameraScheduler } from '../src/utils/cameraScheduler.js';
import { MultiProjectorManager } from '../src/utils/multiProjector.js';
import { PTZController } from '../src/utils/ptzController.js';
import { Geofence3D, TargetVisualManager } from '../src/utils/geofenceAndVisuals.js';
import { VideoStreamManager, computeClockSyncAction, updateAdaptiveBackgroundRgba } from '../src/utils/videoStreamManager.js';
import { extractForegroundBlobsFromRgba, sampleBoxAppearance, smoothValueAdaptive, computeMaskAtlasTiles, extendClippedCrop } from '../src/utils/videoBillboard.js';
import { resolveCardPose, selectPrimaryCamera, selectPresentation, presentationVideoWeight } from '../src/utils/freeViewpointFusion.js';
import { extractOccupancyPeaks, prunePhantomPeaks } from '../src/utils/occupancyLocator.js';
import { RecordedTrackTimeline, LiveTrackTimeline } from '../src/utils/trackTimeline.js';
import { decodeMaskRle, LiveMaskAtlas } from '../src/utils/liveMaskAtlas.js';
import { trackObjectFromProtocol } from '../src/utils/aiStreamClient.js';
import { solveColorGains } from '../src/utils/autoColorMatcher.js';
import { solveCameraPnP } from '../src/utils/webCalibrator.js';

// Polyfill 最小 DOM 环境供 Three.js CanvasTexture / VideoStreamManager 在 Node 下运行
if (typeof globalThis.document === 'undefined') {
  const mockCtx = {
    clearRect() {}, beginPath() {}, roundRect() {}, fill() {}, stroke() {}, fillText() {},
    set fillStyle(_) {}, set strokeStyle(_) {}, set lineWidth(_) {}, set font(_) {},
    set textAlign(_) {}, set textBaseline(_) {}
  };
  globalThis.document = {
    hidden: false,
    addEventListener() {},
    removeEventListener() {},
    createElement(tag) {
      if (tag === 'video') {
        return {
          paused: true,
          muted: false,
          loop: false,
          playsInline: false,
          autoplay: false,
          crossOrigin: '',
          srcObject: null,
          play() { this.paused = false; return Promise.resolve(); },
          pause() { this.paused = true; },
          removeAttribute() {},
          load() {},
          canPlayType() { return ''; }
        };
      }
      return { width: 256, height: 64, getContext: () => mockCtx };
    }
  };
}

// ==========================================
// 1. 第一阶段回归：正逆畸变往返 & 地面反投影
// ==========================================
{
  const intr = { width: 1920, height: 1080, fx: 1300, fy: 1300, cx: 980, cy: 525, fovY: 45, near: 0.5, far: 50 };
  const dist = { k1: -0.35, k2: 0.08, p1: 0.01, p2: -0.01 };
  const cam = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 50);
  cam.position.set(-10, 8.5, 11);
  cam.lookAt(-1, 2.5, -6);
  cam.updateMatrixWorld(true);

  const groundPt = new THREE.Vector3(1.2, 0, -1.5);
  const viewPos = groundPt.clone().applyMatrix4(cam.matrixWorldInverse);
  const px = projectCameraPointToPixel(viewPos, intr, dist);
  assert.ok(px);

  const proj = new BBoxProjector(cam, intr, dist);
  const undist = proj._undistortPixel(px.u, px.v);
  const reErrPx = Math.hypot(
    (undist.xn - viewPos.x / -viewPos.z) * intr.fx,
    (undist.yn - viewPos.y / viewPos.z) * intr.fy
  );
  assert.ok(reErrPx < 1e-3, `正逆畸变往返误差过大: ${reErrPx}`);

  const newDist = { k1: -0.42, k2: 0.12, p1: 0, p2: 0 };
  const pxNew = projectCameraPointToPixel(viewPos, intr, newDist);
  proj.setCalibration(intr, newDist);
  const hit = proj.projectToPlane([pxNew.u - 20, pxNew.v - 80, pxNew.u + 20, pxNew.v], 0);
  assert.ok(hit && hit.distanceTo(groundPt) < 0.01);
  console.log(`[PASS] 1. 正逆畸变往返误差 ${reErrPx.toExponential(2)} px`);
}

// ==========================================
// 2. 第一阶段回归：PTZ 基准隔离 & 电子围栏解耦
// ==========================================
{
  const cam = new THREE.PerspectiveCamera(38, 16 / 9, 0.5, 55);
  cam.position.set(0, 12, 15);
  cam.lookAt(0, 2, -4);
  cam.updateMatrixWorld(true);
  const expectedBase = cam.matrixWorld.clone();

  const ptz = new PTZController(
    cam,
    { width: 1920, height: 1080, fx: 1500, fy: 1500, cx: 960, cy: 540, fovY: 38, depthFovScale: 1.15 },
    { k1: -0.15, k2: 0.03, p1: 0, p2: 0 },
    { videoLatencyMs: 0 }
  );
  ptz.pushOnvifData({ pan: 0.8, tilt: -0.5, zoom: 0.9 });
  ptz.update(0.2);
  const exportedBase = ptz.getBaseMatrixWorld();
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(exportedBase.elements[i] - expectedBase.elements[i]) < 1e-6);
  }

  const fence = new Geofence3D([[-2, -2], [2, -2], [2, 2], [-2, 2]], 2.5);
  fence.group.visible = false;
  fence.enabled = true;
  const mgr = new TargetVisualManager(new THREE.Group(), 10);
  assert.deepEqual(mgr.updateTargets([{ globalId: 7, cls: 'person', x: 0.5, y: 0, z: 0.5 }], fence), [7]);
  fence.enabled = false;
  assert.deepEqual(mgr.updateTargets([{ globalId: 7, cls: 'person', x: 0.5, y: 0, z: 0.5 }], fence), []);
  console.log('[PASS] 2. PTZ 安装基准导出隔离 & 电子围栏显隐解耦');
}

// ==========================================
// 3. 第二阶段：3D 地形/高台/斜坡网格射线反投影
// ==========================================
{
  const sceneRoot = createPracticeScene();
  sceneRoot.updateMatrixWorld(true);
  const walkable = collectWalkableMeshes(sceneRoot);
  assert.ok(walkable.length >= 3, '应收集到地面、平台、斜坡三个可行走网格');

  const intr = { width: 1920, height: 1080, fx: 1300, fy: 1300, cx: 960, cy: 540, fovY: 45, near: 0.5, far: 55 };
  const dist = { k1: -0.2, k2: 0.04, p1: 0, p2: 0 };
  const cam = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 55);
  cam.position.set(10, 8.5, 11);
  cam.lookAt(5, 1.0, -2);
  cam.updateMatrixWorld(true);

  const proj = new BBoxProjector(cam, intr, dist, walkable);

  // 平台顶面中心 (7.0, 0.8, -2.5)
  const platPt = new THREE.Vector3(7.0, 0.8, -2.5);
  const pxPlat = projectCameraPointToPixel(platPt.clone().applyMatrix4(cam.matrixWorldInverse), intr, dist);
  const hitPlat = proj.projectToScene([pxPlat.u - 20, pxPlat.v - 80, pxPlat.u + 20, pxPlat.v], 0);
  assert.ok(hitPlat && Math.abs(hitPlat.y - 0.8) < 0.01 && hitPlat.distanceTo(platPt) < 0.02, `平台命中偏差: ${hitPlat?.y}`);

  // 斜坡中点 (7.0, 0.4, 2.0)
  const rampPt = new THREE.Vector3(7.0, 0.4, 2.0);
  const pxRamp = projectCameraPointToPixel(rampPt.clone().applyMatrix4(cam.matrixWorldInverse), intr, dist);
  const hitRamp = proj.projectToScene([pxRamp.u - 20, pxRamp.v - 80, pxRamp.u + 20, pxRamp.v], 0);
  assert.ok(hitRamp && Math.abs(hitRamp.y - 0.4) < 0.01 && hitRamp.distanceTo(rampPt) < 0.02, `斜坡命中偏差: ${hitRamp?.y}`);
  console.log(`[PASS] 3. 3D 地形/高台网格反投影 (平台 y=${hitPlat.y.toFixed(4)}m, 斜坡 y=${hitRamp.y.toFixed(4)}m)`);
}

// ==========================================
// 4. 第二阶段：卡尔曼滤波 + 匈牙利匹配双目标交叉 0 ID Switch
// ==========================================
{
  const tracker = new MultiCamTracker3D({ personThreshold: 1.5 });
  let seed = 42;
  const noise = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 4294967296 - 0.5) * 0.25;
  };

  let idA = null;
  let idB = null;
  let switches = 0;

  for (let step = 0; step < 30; step++) {
    const t = step * 0.1; // 100ms 步长
    const nowMs = 1000 + step * 100;
    // 目标 A 从 (-4, -3) 走到 (+4, +3); 目标 B 从 (-4, +3) 走到 (+4, -3)，在 (0, 0) 交叉
    const ax = -4 + t * 2.6;
    const az = -3 + t * 2.0;
    const bx = -4 + t * 2.6;
    const bz = 3 - t * 2.0;

    const obs = [];
    // 第 15 帧模拟目标 B 短暂单帧漏检（依靠卡尔曼预测接续）
    obs.push({ camId: 'cam_01', localTrackId: 101, cls: 'person', x: ax + noise(), y: 0, z: az + noise(), distToCam: 12 });
    obs.push({ camId: 'cam_02', localTrackId: 201, cls: 'person', x: ax + noise(), y: 0, z: az + noise(), distToCam: 14 });

    if (step !== 15) {
      obs.push({ camId: 'cam_01', localTrackId: 102, cls: 'person', x: bx + noise(), y: 0.4, z: bz + noise(), distToCam: 12 });
      obs.push({ camId: 'cam_02', localTrackId: 202, cls: 'person', x: bx + noise(), y: 0.4, z: bz + noise(), distToCam: 14 });
    }

    const tracks = tracker.update(obs, nowMs);
    const tA = tracks.reduce((best, tr) => (!best || Math.hypot(tr.x - ax, tr.z - az) < Math.hypot(best.x - ax, best.z - az) ? tr : best), null);
    const tB = tracks.reduce((best, tr) => (!best || Math.hypot(tr.x - bx, tr.z - bz) < Math.hypot(best.x - bx, best.z - bz) ? tr : best), null);

    if (step === 0) {
      idA = tA.globalId;
      idB = tB.globalId;
      assert.notEqual(idA, idB);
    } else {
      if (tA.globalId !== idA) switches++;
      if (step !== 15 && tB.globalId !== idB) switches++;
    }
  }
  assert.equal(switches, 0, `双目标交叉发生 ID Switch: ${switches} 次`);
  console.log('[PASS] 4. 卡尔曼滤波 + 匈牙利匹配双目标交叉 0 次 ID Switch');
}

// ==========================================
// 5. 第二阶段：视线焦点感知调度 & 流媒体自动休眠
// ==========================================
{
  const scene = new THREE.Scene();
  const mgr = new MultiProjectorManager(scene);
  const mainCam = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 200);
  mainCam.position.set(0, 28, 45);
  const focusTarget = new THREE.Vector3(20, 0, -10);
  mainCam.lookAt(focusTarget);
  mainCam.updateMatrixWorld(true);

  const scheduler = new CameraScheduler(mgr, mainCam, new THREE.Group(), () => focusTarget);

  const mkCam = (id, pos, target) => {
    const c = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 40);
    c.position.set(...pos);
    c.lookAt(...target);
    c.updateMatrixWorld(true);
    return {
      id, name: id, type: 'fixed', camera: c,
      intrinsics: { width: 1920, height: 1080, fx: 1300, fy: 1300, cx: 960, cy: 540, fovY: 45 },
      distortion: { k1: 0, k2: 0, p1: 0, p2: 0 },
      texture: mgr.sharedUniforms.uVideoTex.value[0]
    };
  };

  // 6 个离主相机更近但拍向左侧 (-15, 0, -10) 的相机（超过 MAX_CAMS=6 容量以验证焦点抢占）
  for (let i = 1; i <= 6; i++) {
    scheduler.registerCamera(mkCam(`cam_near_miss_${i}`, [-10 - i, 8, 25], [-16, 0, -10]));
  }
  // 1 个覆盖视线焦点 (20, 0, -10) 的远端相机
  scheduler.registerCamera(mkCam('cam_focus_hit', [20, 8, 8], [20, 0, -10]));

  scheduler.update(1000, true);
  assert.ok(scheduler.activeIds.has('cam_focus_hit'), '视线焦点所在监控必须入选 Top 槽位');

  // 流媒体休眠/恢复测试
  const streamMgr = new VideoStreamManager();
  const fakeFile = {};
  globalThis.URL.createObjectURL = () => 'blob:mock-cam';
  globalThis.URL.revokeObjectURL = () => {};
  const entry = streamMgr.bindLocalFile('cam_focus_hit', fakeFile);
  assert.equal(entry.video.paused, false);

  streamMgr.syncActiveCameras(new Set(['cam_focus_hit']), 1000, 3000);
  streamMgr.syncActiveCameras(new Set(), 5000, 3000);
  assert.equal(entry.video.paused, true, '滑出槽位超过 3s 应自动暂停视频解码');

  streamMgr.syncActiveCameras(new Set(['cam_focus_hit']), 6000, 3000);
  assert.equal(entry.video.paused, false, '重新进入激活槽位应自动恢复播放');
  streamMgr.disposeAll();
  console.log('[PASS] 5. 视线焦点感知调度 & 流媒体槽位自动休眠/恢复');
}

// ==========================================
// 6. 第二阶段：Web 端 RANSAC + DLT + LM PnP 求解器（含广角畸变与 80px 误点剔除）
// ==========================================
{
  const intr = { width: 1920, height: 1080, fx: 1300, fy: 1300, cx: 960, cy: 540 };
  const dist = { k1: -0.28, k2: 0.09, p1: 0.0, p2: 0.0 };

  const trueCam = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 60);
  trueCam.position.set(-10, 8.5, 11);
  trueCam.lookAt(-1, 2.5, -6);
  trueCam.updateMatrixWorld(true);

  const pts3D = [
    [-9, 8, -4],
    [9, 8, -4],
    [-9, 0, -4],
    [9, 0, -4],
    [-3, 5.5, 1],
    [3.5, 2.4, 2],
    [7.0, 0.8, -2.5],
    [0.0, 0.0, 0.0]
  ];

  const pts2D = pts3D.map(([x, y, z]) => {
    const viewPos = new THREE.Vector3(x, y, z).applyMatrix4(trueCam.matrixWorldInverse);
    const px = projectCameraPointToPixel(viewPos, intr, dist);
    assert.ok(px, '合成测试控制点应在视野内');
    return [px.u, px.v];
  });

  // 故意在第 8 个点注入 80px 误点击外点
  pts2D[7] = [pts2D[7][0] + 80, pts2D[7][1] - 45];

  const result = solveCameraPnP({ pts3D, pts2D, intrinsics: intr, distortion: dist, useRansac: true });
  assert.equal(result.inlierCount, 7, `RANSAC 应识别 7 个内点并剔除 1 个外点，实际: ${result.inlierCount}`);
  assert.ok(!result.inliers.includes(7), '第 8 个 80px 偏移外点应被剔除');
  assert.ok(result.reprojectionErrorPx < 0.5, `重投影误差过高: ${result.reprojectionErrorPx} px`);

  const posErr = result.position.distanceTo(trueCam.position);
  assert.ok(posErr < 0.05, `还原相机位置误差过大: ${posErr} m`);
  console.log(
    `[PASS] 6. Web RANSAC+LM PnP 标定 (内点 ${result.inlierCount}/8, 误差 ${result.reprojectionErrorPx} px, 位姿误差 ${posErr.toExponential(2)} m)`
  );
}

// ==========================================
// 7. 前景融合模式：运动前景检测、上下部件合并与地面暗影抑制
// ==========================================
{
  const w = 160, h = 90;
  const bg = new Uint8ClampedArray(w * h * 4);
  const vid = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h * 4; i += 4) {
    bg[i] = 110; bg[i + 1] = 115; bg[i + 2] = 122; bg[i + 3] = 255;
    vid[i] = 110; vid[i + 1] = 115; vid[i + 2] = 122; vid[i + 3] = 255;
  }

  const paintRect = (arr, x1, y1, x2, y2, r, g, b) => {
    for (let y = y1; y <= y2; y++) {
      for (let x = x1; x <= x2; x++) {
        const p = (y * w + x) * 4;
        arr[p] = r; arr[p + 1] = g; arr[p + 2] = b; arr[p + 3] = 255;
      }
    }
  };

  // 绘制地面投射暗影（同色度、亮度减半）-> 应被 Cucchiara 阴影抑制完全过滤
  paintRect(vid, 20, 50, 45, 70, 55, 58, 61);
  // 绘制橙色身体 (x: 70..76, y: 46..62) + 间隔 4 格的黄色安全帽 (x: 71..75, y: 39..42) -> 应合并为 1 个检测框
  paintRect(vid, 70, 46, 76, 62, 245, 110, 25);
  paintRect(vid, 71, 39, 75, 42, 250, 225, 30);

  const blobs = extractForegroundBlobsFromRgba(vid, bg, w, h, 1280, 720);
  assert.equal(blobs.length, 1, `应过滤暗影并合并身体+安全帽为 1 个前景框，实际: ${blobs.length}`);
  const [u1, v1, u2, v2] = blobs[0];
  assert.ok(u1 > 500 && u2 < 650 && v1 < 330 && v2 > 490, `检测框范围异常: ${blobs[0]}`);
  console.log(`[PASS] 7. 前景融合检测（暗影抑制 + 部位合并）-> bbox=[${blobs[0].map((n) => Math.round(n)).join(', ')}]`);
}

// ==========================================
// 8. 自由视点融合：承载面片朝向（相机方向与观察方向的角平分线）与尺寸解算
// ==========================================
{
  const person = { x: 0, y: 0, z: 0, width: 0.7, height: 1.7 };
  const camA = { x: 10, y: 6, z: 0 };
  const camB = { x: 0, y: 6, z: 10 };
  const angleOf = (n) => THREE.MathUtils.radToDeg(Math.atan2(n[1], n[0]));

  assert.equal(resolveCardPose(person, [], camA), null, '没有任何相机看到目标时不应生成面片');

  // 观察者与相机 A 同向：面片正对相机 A，此时画面与该路原始视频逐像素一致
  const atCamA = resolveCardPose(person, [{ pos: camA, weight: 1 }, { pos: camB, weight: 0 }], { x: 8, y: 5, z: 0 });
  assert.ok(Math.abs(angleOf(atCamA.normal)) < 1, `面片应正对相机 A，实际法向角 ${angleOf(atCamA.normal)}°`);

  // 观察者偏离唯一相机 60°：法向应取两者角平分线 (30°)，保证目标宽度不失真
  const off60 = resolveCardPose(person, [{ pos: camA, weight: 1 }], { x: 5, y: 3, z: 5 * Math.sqrt(3) });
  assert.ok(Math.abs(angleOf(off60.normal) - 30) < 1, `法向应为 30° 角平分线，实际 ${angleOf(off60.normal)}°`);

  // 观察者绕到唯一相机的正对面：面片正反面等价，应正对观察者而非侧立成一条线
  const behind = resolveCardPose(person, [{ pos: camA, weight: 1 }], { x: -8, y: 3, z: 0 });
  assert.ok(Math.abs(Math.abs(angleOf(behind.normal)) - 180) < 1, `面片应正对背面观察者，实际 ${angleOf(behind.normal)}°`);

  // 主纹理相机权重全部给相机 B：法向落在 B 与观察者之间
  const nearB = resolveCardPose(person, [{ pos: camA, weight: 0 }, { pos: camB, weight: 1 }], { x: 2, y: 5, z: 8 });
  assert.ok(angleOf(nearB.normal) > 75 && angleOf(nearB.normal) < 90, `法向应靠近相机 B，实际 ${angleOf(nearB.normal)}°`);

  // 两路相机各占 0.5 权重：法向落在两路各自角平分线之间
  const viewerMid = { x: 5, y: 3, z: 5 };
  const nA = angleOf(resolveCardPose(person, [{ pos: camA, weight: 1 }], viewerMid).normal);
  const nB = angleOf(resolveCardPose(person, [{ pos: camB, weight: 1 }], viewerMid).normal);
  const nMix = angleOf(resolveCardPose(person, [{ pos: camA, weight: 0.5 }, { pos: camB, weight: 0.5 }], viewerMid).normal);
  assert.ok(nMix > Math.min(nA, nB) - 1e-6 && nMix < Math.max(nA, nB) + 1e-6, `混合法向 ${nMix}° 应介于 ${nA}° 与 ${nB}° 之间`);

  // 直立目标：检测框宽度按身高比例封顶；提供真实占地宽度时直接采用
  const wide = resolveCardPose({ ...person, width: 2.4 }, [{ pos: camA, weight: 1 }], camA);
  assert.ok(wide.bodyRadius < 0.45 && !wide.flat, `直立目标躯干半径应受身高约束，实际 ${wide.bodyRadius}`);
  const exact = resolveCardPose({ ...person, width: 2.4, footprint: 0.52 }, [{ pos: camA, weight: 1 }], camA);
  assert.ok(Math.abs(exact.bodyRadius - 0.31) < 1e-6, `应采用真实占地宽度，实际 ${exact.bodyRadius}`);

  // 低矮目标（AGV）改用盖在顶面高度的水平面片
  const agv = resolveCardPose({ x: 0, y: 0, z: 0, width: 0.4, height: 0.2, footprint: 1.43 }, [{ pos: camA, weight: 1 }], camB);
  assert.ok(agv.flat && Math.abs(agv.height - 0.2) < 1e-9 && agv.bodyRadius > 0.7, 'AGV 应使用水平面片并覆盖完整占地');

  console.log(`[PASS] 8. 自由视点融合面片解算（角平分线朝向 ${angleOf(off60.normal).toFixed(1)}° + 水平面片 + 尺寸先验）`);
}

// ==========================================
// 9. 自由视点融合：按目标选择主相机（分数边际 + 保持时长滞回）
// ==========================================
{
  const cands = (a, b) => [{ camId: 'A', score: a }, { camId: 'B', score: b }];

  const init = selectPrimaryCamera(cands(0.2, 0.6), undefined, 1000);
  assert.deepEqual(init, { camId: 'B', prevCamId: null, switchMs: 1000 }, '首次应直接选最高分且不淡入');

  const state = { camId: 'A', prevCamId: null, switchMs: 1000 };
  assert.equal(selectPrimaryCamera(cands(0.5, 0.57), state, 5000), state, '分数差未超过边际不应切换');
  assert.equal(selectPrimaryCamera(cands(-1, 0.9), state, 1300), state, '保持时长未满即使分数差很大也不应切换');

  const switched = selectPrimaryCamera(cands(0.2, 0.5), state, 1400);
  assert.deepEqual(switched, { camId: 'B', prevCamId: 'A', switchMs: 1400 }, '保持时长已满且领先边际应切换并记录前一路相机');

  const lost = selectPrimaryCamera([{ camId: 'B', score: 0.1 }], state, 1050);
  assert.deepEqual(lost, { camId: 'B', prevCamId: null, switchMs: 1050 }, '当前相机消失应立即切换且不淡入');

  console.log('[PASS] 9. 自由视点主相机选择（边际 + 保持时长滞回 + 相机丢失立即切换）');
}

// ==========================================
// 10. 占据度峰值提取：平滑 + 局部极大 + NMS + 加权质心细化
// ==========================================
{
  const cols = 64;
  const rows = 64;
  const cellSize = 0.1;
  const data = new Uint8Array(cols * rows * 4);
  const sigma = 1.5; // 单元
  const addBlob = (cx, cy, peak, nCams, heightCount) => {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = peak * Math.exp(-((c - cx) ** 2 + (r - cy) ** 2) / (2 * sigma * sigma));
        const i = (r * cols + c) * 4;
        data[i] = Math.max(data[i], Math.round(v * 255));
        if (v > 0.1) {
          data[i + 1] = Math.round((nCams / 6) * 255);
          data[i + 2] = Math.round((heightCount / 8) * 255);
        }
      }
    }
  };
  const A = { c: 20, r: 30 };
  const B = { c: 27.4, r: 30.3 }; // 与 A 相距 0.74 m，落在小数单元位置
  addBlob(A.c, A.r, 1.0, 3, 7);
  addBlob(B.c, B.r, 1.0, 2, 6);
  addBlob(50, 12, 0.35, 1, 2);

  const peaks = extractOccupancyPeaks(data, cols, rows, { cellSize });
  assert.equal(peaks.length, 2, `应恰好检出 2 个峰，实际 ${peaks.length}`);
  const near = (p, t) => Math.hypot(p.col - t.c, p.row - t.r) * cellSize;
  const pa = peaks.find((p) => near(p, A) < 0.3);
  const pb = peaks.find((p) => near(p, B) < 0.3);
  assert.ok(pa && pb, '两个峰应分别落在两个目标附近');
  assert.ok(near(pa, A) < 0.05, `A 质心误差 ${near(pa, A).toFixed(3)} m`);
  assert.ok(near(pb, B) < 0.05, `B 质心误差 ${near(pb, B).toFixed(3)} m`);
  assert.equal(pa.nCams, 3);
  assert.equal(pa.heightCount, 7);
  assert.equal(pb.nCams, 2);
  assert.equal(pb.heightCount, 6);
  assert.ok(pa.area > 0.1 && pa.area < 1.5, `面积应为合理的人体占地，实际 ${pa.area}`);

  console.log(`[PASS] 10. 占据度峰值提取（2 峰，质心误差 ${near(pa, A).toFixed(3)} / ${near(pb, B).toFixed(3)} m，弱峰被忽略）`);
}

// ==========================================
// 11. 自动色彩匹配：由两两对数颜色比解出各路相机增益（仅 a-b、b-c 配对，孤立相机增益为 1）
// ==========================================
{
  // 相机观测亮度倍率（逐通道）：a 为基准，b 偏亮 25%，c 偏暗 20%
  const mult = { a: [1.0, 1.0, 1.0], b: [1.25, 1.1, 1.25], c: [0.8, 0.9, 0.8] };
  const pairOf = (x, y, weight) => ({ a: x, b: y, logRatio: mult[x].map((m, ch) => Math.log(m / mult[y][ch])), weight });
  const gains = solveColorGains(['a', 'b', 'c', 'iso'], [pairOf('a', 'b', 120), pairOf('b', 'c', 80)]);

  for (let ch = 0; ch < 3; ch++) {
    const corrected = ['a', 'b', 'c'].map((id) => gains.get(id)[ch] * mult[id][ch]);
    const spread = Math.max(...corrected) / Math.min(...corrected) - 1;
    assert.ok(spread < 0.02, `通道 ${ch} 校正后三路相机应一致，相对差 ${(spread * 100).toFixed(2)}%`);
    const geoMean = Math.cbrt(['a', 'b', 'c'].reduce((p, id) => p * gains.get(id)[ch], 1));
    assert.ok(Math.abs(geoMean - 1) < 0.01, `通道 ${ch} 增益几何均值应为 1，实际 ${geoMean}`);
  }
  assert.deepEqual(gains.get('iso'), [1, 1, 1], '没有任何配对的相机增益应为 1');

  console.log(`[PASS] 11. 自动色彩匹配求解（增益 b=${gains.get('b').map((g) => g.toFixed(3))}，孤立相机 [1,1,1]）`);
}

// ==========================================
// 12. 占据度贪心射线排他去幻影（prunePhantomPeaks）：剔除交叉假峰并保护已跟踪成熟目标
// ==========================================
{
  const cellSize = 0.1;
  const toGrid = (wx, wz) => ({ col: wx / cellSize + 50, row: wz / cellSize + 50 });
  const cellToWorld = (col, row) => ({ x: (col - 50) * cellSize, y: 0, z: (row - 50) * cellSize });

  const cams = [
    { x: -6, y: 3.2, z: 6 },
    { x: 6, y: 3.2, z: 6 },
    { x: 0, y: 3.5, z: 9 }
  ];

  // 真实目标 A (-2, 2) 与 B (2, 2) 均被 3 路相机同时看到；
  // cam[0]->A 与 cam[1]->B 的视线在后方 (0, 0) 精确交汇形成 2 路交叉幻影峰
  const gA = toGrid(-2, 2);
  const gB = toGrid(2, 2);
  const gGhost = toGrid(0, 0);

  const peakA = { col: gA.col, row: gA.row, score: 0.95, nCams: 3, heightCount: 7, area: 0.28 };
  const peakB = { col: gB.col, row: gB.row, score: 0.92, nCams: 3, heightCount: 7, area: 0.28 };
  const peakGhost = { col: gGhost.col, row: gGhost.row, score: 0.84, nCams: 2, heightCount: 6, area: 0.24 };

  const kept = prunePhantomPeaks([peakGhost, peakA, peakB], cams, cellToWorld);
  assert.equal(kept.length, 2, `应剔除后方交叉幻影峰并保留 2 个真实目标，实际保留 ${kept.length}`);
  assert.ok(!kept.includes(peakGhost), '交叉幻影峰必须被射线排他规则剔除');

  // 若 (0, 0) 处已存在稳定跟踪中的成熟目标，则即使短暂落入前人视线阴影也予以保留
  const keptWithMature = prunePhantomPeaks(
    [peakGhost, peakA, peakB],
    cams,
    cellToWorld,
    [{ x: 0.1, y: 0, z: -0.05, radius: 0.32, height: 1.7 }]
  );
  assert.equal(keptWithMature.length, 3, '存在成熟轨迹背书的目标不应被误删');

  console.log('[PASS] 12. 占据度贪心射线排他去幻影（剔除视线交叉幻影峰 + 成熟轨迹保护）');
}

// ==========================================
// 13. 跨镜颜色外观亲和度（Appearance ReID）：无固定局部 ID 下的近距交汇防串号
// ==========================================
{
  const tracker = new MultiCamTracker3D({ personThreshold: 0.9 });
  const appOrange = [0.95, 0.32, 0.1, 0.2, 0.22, 0.25];
  const appBlue = [0.12, 0.55, 0.95, 0.85, 0.88, 0.92];
  let seq = 1;
  let idOrange = null;
  let idBlue = null;
  let swaps = 0;

  for (let step = 0; step < 12; step++) {
    const nowMs = 2000 + step * 100;
    // 两人在 step=5..6 贴近到 0.36m 擦肩而过，且每帧观测均为全新自增 ID（模拟占据度峰值无局部 ID 场景）
    const xO = -1.5 + step * 0.3;
    const zO = -0.18;
    const xB = 1.5 - step * 0.3;
    const zB = 0.18;

    // 在最接近的第 5 帧故意注入微幅横向位置扰动，考验颜色外观亲和度的抗串号能力
    const jitter = step === 5 ? 0.14 : 0;
    const obs = [
      { camId: 'occ', localTrackId: seq++, cls: 'target', x: xO, y: 0, z: zO + jitter, distToCam: 1, appearance: appOrange },
      { camId: 'occ', localTrackId: seq++, cls: 'target', x: xB, y: 0, z: zB - jitter, distToCam: 1, appearance: appBlue }
    ];

    const snaps = tracker.update(obs, nowMs);
    assert.equal(snaps.length, 2);
    // 通过 tracker 内部轨迹外观确认各自归属
    const trO = snaps.find((s) => Math.hypot(s.x - xO, s.z - zO) <= Math.hypot(s.x - xB, s.z - zB));
    const trB = snaps.find((s) => s !== trO);
    if (step === 0) {
      idOrange = trO.globalId;
      idBlue = trB.globalId;
    } else if (step >= 8) {
      if (trO.globalId !== idOrange || trB.globalId !== idBlue) swaps++;
    }
  }
  assert.equal(swaps, 0, `携带外观颜色特征后近距擦肩不应发生 ID 交换，实际交换: ${swaps}`);

  // 验证 sampleBoxAppearance 能正确提取上橙下蓝特征
  const w = 40, h = 40;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = (y * w + x) * 4;
      rgba[p] = y < 20 ? 240 : 30;
      rgba[p + 1] = 80;
      rgba[p + 2] = y < 20 ? 20 : 220;
      rgba[p + 3] = 255;
    }
  }
  const feat = sampleBoxAppearance(rgba, w, h, [0, 0, 400, 400], 400, 400);
  assert.ok(feat && feat[0] > 0.8 && feat[5] > 0.8, `上下半身颜色采样异常: ${feat}`);
  console.log('[PASS] 13. 跨镜颜色外观亲和度追踪（无局部 ID 近距擦肩 0 次串号）');
}

// ==========================================
// 14. 多路视频锁相环（PLL）时钟同步 & 在线双速率静止掩膜背景更新
// ==========================================
{
  // A. PLL 时钟同步：微漂移平滑调速、跨循环边界环绕计算与大偏差硬跳转
  const locked = computeClockSyncAction(5.01, 5.02, 20);
  assert.equal(locked.mode, 'locked');
  assert.equal(locked.playbackRate, 1.0);

  // 主时钟已循环到 0.05s，从机仍在 19.95s（落后 0.10s）-> 应加速追赶而非反向倒退
  const wrapCatchup = computeClockSyncAction(19.95, 0.05, 20);
  assert.equal(wrapCatchup.mode, 'rate');
  assert.ok(wrapCatchup.playbackRate > 1.02 && wrapCatchup.playbackRate <= 1.08, `跨环加速倍率异常: ${wrapCatchup.playbackRate}`);

  // 从机超前 0.08s -> 应微幅减速
  const slowDown = computeClockSyncAction(8.08, 8.0, 20);
  assert.equal(slowDown.mode, 'rate');
  assert.ok(slowDown.playbackRate < 0.98 && slowDown.playbackRate >= 0.92);

  // 失步 0.9s -> 硬跳转追齐
  const hardSeek = computeClockSyncAction(4.1, 5.0, 20);
  assert.equal(hardSeek.mode, 'seek');
  assert.ok(Math.abs(hardSeek.targetTime - 5.0) < 1e-6);

  // B. 在线双速率自适应背景更新：运动区零污染，新静止托盘自动沉降进底图
  const bg = new Uint8ClampedArray([100, 100, 100, 255, 100, 100, 100, 255]);
  const prev = new Uint8ClampedArray(bg);
  const counts = new Uint8Array(2);

  for (let tick = 0; tick < 12; tick++) {
    // 像素 0：持续闪烁变化（模拟行人不断走过）；像素 1：新放下的黄色托盘保持静止 (200, 180, 60)
    const movingVal = tick % 2 === 0 ? 20 : 230;
    const curr = new Uint8ClampedArray([movingVal, movingVal, movingVal, 255, 200, 180, 60, 255]);
    updateAdaptiveBackgroundRgba(bg, curr, prev, counts, { settleTicks: 6, settleAlpha: 0.35 });
  }
  assert.equal(bg[0], 100, `运动行人经过的像素绝不能污染背景底图，实际 bg[0]=${bg[0]}`);
  assert.equal(counts[0], 0);
  assert.ok(bg[4] > 180 && bg[6] < 70, `长期静止的新托盘应自动融合沉降进背景，实际 RGB=[${bg[4]},${bg[5]},${bg[6]}]`);

  console.log('[PASS] 14. 多路视频 PLL 平滑时钟同步 & 在线静止掩膜自适应背景更新');
}

// ==========================================
// 15. 立牌自适应死区平滑滤波（smoothValueAdaptive）：压制微抖并快速响应真实运动
// ==========================================
{
  const deadband = 0.06;
  // 微小抖动（<= deadband）：单步变化必须受到强压制（< 20% 抖动幅值）
  const jitter = 0.04;
  const microFiltered = smoothValueAdaptive(1.0, 1.0 + jitter, deadband);
  assert.ok(
    Math.abs(microFiltered - 1.0) < jitter * 0.2,
    `微小抖动响应过大，未起到防闪烁平滑效果: ${microFiltered - 1.0}`
  );

  // 真实快速移动（> 3 * deadband）：单步响应必须敏捷（>= 45% 目标位移）
  const largeStep = 0.5;
  const macroFiltered = smoothValueAdaptive(1.0, 1.0 + largeStep, deadband);
  assert.ok(
    macroFiltered - 1.0 >= largeStep * 0.45,
    `大幅移动响应过慢，可能造成拖尾: ${macroFiltered - 1.0}`
  );

  console.log(
    `[PASS] 15. 立牌自适应死区平滑滤波（微抖单步=${((microFiltered - 1.0) / jitter * 100).toFixed(1)}%，大步响应=${((macroFiltered - 1.0) / largeStep * 100).toFixed(1)}%）`
  );
}

// ==========================================
// 16. AI 掩膜多网格布局映射与防撞色前景提取（方案一核心回归）
// ==========================================
{
  const tiles2x1 = computeMaskAtlasTiles(['c0', 'c1'], [2, 1]);
  assert.deepEqual(tiles2x1.get('c0'), [0, 0, 0.5, 1]);
  assert.deepEqual(tiles2x1.get('c1'), [0.5, 0, 0.5, 1]);

  const tiles2x2 = computeMaskAtlasTiles(['t0', 't1', 't2', 't3'], [2, 2]);
  assert.deepEqual(tiles2x2.get('t0'), [0, 0.5, 0.5, 0.5]);
  assert.deepEqual(tiles2x2.get('t3'), [0.5, 0, 0.5, 0.5]);

  const tiles2x3 = computeMaskAtlasTiles(['a', 'b', 'c', 'd', 'e', 'f'], [2, 3]);
  assert.ok(Math.abs(tiles2x3.get('a')[1] - 2 / 3) < 1e-6);
  assert.ok(Math.abs(tiles2x3.get('f')[1]) < 1e-6);

  // 人物与地板完全同色（vid === bg，diff = 0），仅依靠 AI 掩膜仍应检出完整人体框
  const w = 160, h = 90;
  const identical = new Uint8ClampedArray(w * h * 4);
  const maskRgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h * 4; i += 4) {
    identical[i] = 120; identical[i + 1] = 120; identical[i + 2] = 120; identical[i + 3] = 255;
    maskRgba[i + 3] = 255;
  }
  for (let y = 30; y <= 70; y++) {
    for (let x = 72; x <= 84; x++) {
      const p = (y * w + x) * 4;
      maskRgba[p] = 240; maskRgba[p + 1] = 240; maskRgba[p + 2] = 240;
    }
  }
  const noMaskBlobs = extractForegroundBlobsFromRgba(identical, identical, w, h, 1280, 720, 30, null);
  assert.equal(noMaskBlobs.length, 0, '无掩膜且完全同色时差分应检出 0 框');

  const withMaskBlobs = extractForegroundBlobsFromRgba(identical, identical, w, h, 1280, 720, 30, maskRgba);
  assert.equal(withMaskBlobs.length, 1, '融合 AI 掩膜后即使人物与地面完全同色也应完整检出 1 个前景框');
  const [u1, v1, u2, v2] = withMaskBlobs[0];
  assert.ok(u1 < 590 && u2 > 665 && v1 < 250 && v2 > 550, `掩膜保底前景框范围异常: ${withMaskBlobs[0]}`);

  console.log(`[PASS] 16. AI 掩膜多网格映射（2x1/2x2/2x3）与防撞色前景检出 -> bbox=[${withMaskBlobs[0].map((n) => Math.round(n)).join(', ')}]`);
}

// ==========================================
// 17. 实操工作台：相机动态启用/禁用/删除 & PnP 逐点重投影误差回显
// ==========================================
{
  const scene = new THREE.Scene();
  const mgr = new MultiProjectorManager(scene);
  const mainCam = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 200);
  mainCam.position.set(0, 12, 20);
  mainCam.lookAt(0, 0, 0);
  mainCam.updateMatrixWorld(true);

  const scheduler = new CameraScheduler(mgr, mainCam, new THREE.Group(), () => new THREE.Vector3(0, 0, 0));
  const c1 = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 50);
  c1.position.set(-5, 6, 8);
  c1.lookAt(0, 0, 0);
  c1.updateMatrixWorld(true);
  const c2 = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 50);
  c2.position.set(5, 6, 8);
  c2.lookAt(0, 0, 0);
  c2.updateMatrixWorld(true);

  const intr = { width: 1920, height: 1080, fx: 1300, fy: 1300, cx: 960, cy: 540, fovY: 45 };
  scheduler.registerCamera({ id: 'c1', name: 'C1', type: 'fixed', camera: c1, intrinsics: intr, distortion: {}, texture: mgr.sharedUniforms.uVideoTex.value[0] });
  scheduler.registerCamera({ id: 'c2', name: 'C2', type: 'fixed', camera: c2, intrinsics: intr, distortion: {}, texture: mgr.sharedUniforms.uVideoTex.value[0] });

  scheduler.update(1000, true);
  assert.equal(scheduler.activeIds.size, 2);

  scheduler.setCameraEnabled('c1', false);
  assert.equal(scheduler.activeIds.has('c1'), false, '禁用相机后应立即移出激活槽位');
  assert.equal(scheduler.activeIds.has('c2'), true);

  assert.equal(scheduler.removeCamera('c1'), true);
  assert.equal(scheduler.logicalCameras.length, 1, '移除相机后逻辑池数量应减少');

  // 检验 solveCameraPnP 返回的逐点重投影数组与外点识别
  const pts3D = [
    [-2, 2, -2], [2, 2, -2], [-2, 0, -2], [2, 0, -2],
    [-1, 1.5, 1], [1.5, 1, 1.5], [1.5, 0.5, -1], [0, 0, 0]
  ];
  const pts2D = pts3D.map(([x, y, z]) => {
    const vp = new THREE.Vector3(x, y, z).applyMatrix4(c2.matrixWorldInverse);
    const px = projectCameraPointToPixel(vp, intr, {});
    assert.ok(px, '测试控制点应在视野内');
    return [px.u, px.v];
  });
  pts2D[7] = [pts2D[7][0] + 85, pts2D[7][1] - 40];
  const res = solveCameraPnP({ pts3D, pts2D, intrinsics: intr, distortion: {}, useRansac: true });
  assert.equal(res.reprojectedPts2D.length, 8);
  assert.equal(res.pointErrorsPx.length, 8);
  assert.ok(res.pointErrorsPx[0] < 0.5, `内点重投影误差过大: ${res.pointErrorsPx[0]}`);
  assert.ok(res.pointErrorsPx[7] > 70, `外点应暴露高误差以便界面标红提示，实际: ${res.pointErrorsPx[7]}`);

  console.log(`[PASS] 17. 实操工作台（相机开关与删除 + PnP 逐点误差回显 内点=${res.pointErrorsPx[0]}px / 外点=${res.pointErrorsPx[7]}px）`);
}

// ==========================================
// 18. 立牌裁切框被画面边界截断时按预期包围盒延伸
// ==========================================
{
  const full = extendClippedCrop([0.2, 0.3, 0.3, 0.7], [0.19, 0.28, 0.31, 0.72]);
  assert.deepEqual(full.crop, [0.2, 0.3, 0.3, 0.7], '未触边的裁切框不应改变');
  assert.equal(full.visibleFrac, 1);

  const bottomClipped = extendClippedCrop([0.4, 0.0, 0.5, 0.5], [0.39, -0.3, 0.51, 0.52]);
  assert.deepEqual(bottomClipped.crop, [0.4, -0.3, 0.5, 0.5], '底边触边应延伸到预期底边');
  assert.ok(Math.abs(bottomClipped.visibleFrac - 0.5 / 0.8) < 1e-9, `visibleFrac 实际 ${bottomClipped.visibleFrac}`);

  const touching = extendClippedCrop([0.0, 0.2, 0.1, 0.6], [0.02, 0.18, 0.11, 0.61]);
  assert.deepEqual(touching.crop, [0.0, 0.2, 0.1, 0.6], '预期框未越过边界时触边的边保持不变');
  assert.equal(touching.visibleFrac, 1);

  console.log(`[PASS] 18. 立牌截断裁切延伸（底边截断可见比例 ${bottomClipped.visibleFrac.toFixed(3)}）`);
}

// ==========================================
// 19. 自适应融合：视频 / 替身呈现状态机（滞回 + 最短切换间隔 + 交叉淡化）
// ==========================================
{
  const T = 50;
  assert.deepEqual(selectPresentation(30, true, undefined, 1000, T), { mode: 'video', switchMs: 1000, fresh: true });
  assert.equal(selectPresentation(70, true, undefined, 1000, T).mode, 'avatar', '首帧角度过大应为替身');
  assert.equal(selectPresentation(10, false, undefined, 1000, T).mode, 'avatar', '无相机首帧应为替身');

  const video = { mode: 'video', switchMs: 1000, fresh: true };
  assert.equal(selectPresentation(60, true, video, 1300, T), video, '未满 500 ms 不应切换');
  const toAvatar = selectPresentation(60, true, video, 1500, T);
  assert.deepEqual(toAvatar, { mode: 'avatar', switchMs: 1500, fresh: false });

  assert.equal(selectPresentation(45, true, toAvatar, 3000, T), toAvatar, '滞回带内（T-10 .. T）不应回切视频');
  assert.equal(selectPresentation(35, true, toAvatar, 1700, T), toAvatar, '未满 500 ms 不应回切');
  assert.equal(selectPresentation(35, true, toAvatar, 2000, T).mode, 'video', '角度小于 T-10 且满 500 ms 应回切视频');

  const lost = selectPresentation(10, false, { mode: 'video', switchMs: 1000, fresh: false }, 1100, T);
  assert.deepEqual(lost, { mode: 'avatar', switchMs: 1100, fresh: false }, '相机丢失应立即切为替身');

  assert.equal(presentationVideoWeight(video, 5000), 1);
  assert.equal(presentationVideoWeight({ mode: 'avatar', switchMs: 1000, fresh: true }, 5000), 0);
  assert.equal(presentationVideoWeight(toAvatar, 1500), 1);
  assert.equal(presentationVideoWeight(toAvatar, 1625), 0.5);
  assert.equal(presentationVideoWeight(toAvatar, 1750), 0);
  assert.equal(presentationVideoWeight(toAvatar, 2000), 0);
  let prev = 1;
  for (let t = 1500; t <= 1750; t += 10) {
    const w = presentationVideoWeight(toAvatar, t);
    assert.ok(w <= prev + 1e-12, '淡出权重应单调下降');
    prev = w;
  }
  assert.ok(Math.abs(presentationVideoWeight({ ...toAvatar, mode: 'video' }, 1625) - 0.5) < 1e-12);

  console.log('[PASS] 19. 自适应融合呈现状态机（滞回 + 500 ms 间隔 + 250 ms 淡化 + 相机丢失立即切换）');
}

// ==========================================
// 20. 录制轨迹时间线：取样与旧实现的索引完全一致（含回绕）
// ==========================================
{
  const frames = Array.from({ length: 30 }, (_, i) => [{ id: 1, p: [i, 0, 0] }]);
  const data = { fps: 15, duration: 2, frames };
  const tl = new RecordedTrackTimeline(data);
  for (const t of [0, 0.01, 0.5, 1.234, 1.99, 2.0, 2.5, 7.77]) {
    const fFloat = (t % 2) * 15;
    const idx0 = Math.floor(fFloat) % 30;
    const idx1 = (idx0 + 1) % 30;
    const b = tl.bracket(t);
    assert.equal(b.list0, frames[idx0]);
    assert.equal(b.list1, frames[idx1]);
    assert.ok(Math.abs(b.frac - (fFloat - Math.floor(fFloat))) < 1e-12);
  }
  assert.equal(new RecordedTrackTimeline({ fps: 15, duration: 2, frames: [] }).bracket(1), null);
  console.log('[PASS] 20. 录制轨迹时间线 bracket 与旧索引一致（含回绕）');
}

// ==========================================
// 21. 实时轨迹时间线：插值 / 乱序 / 重复 / 外推 / 保持 / 失效 / 循环重启 / 窗口裁剪 / epoch 毫秒
// ==========================================
{
  const mk = (x) => [{ id: 1, p: [x, 0, 0] }];
  const tl = new LiveTrackTimeline();
  assert.equal(tl.bracket(1), null, '空缓冲应返回 null');

  tl.push(1.2, mk(2));
  tl.push(1.0, mk(0)); // 乱序
  tl.push(1.1, mk(1));
  tl.push(1.1, mk(1.5)); // 重复帧替换
  assert.deepEqual(tl.frames.map((f) => f.t), [1.0, 1.1, 1.2]);
  let b = tl.bracket(1.05);
  assert.ok(Math.abs(b.frac - 0.5) < 1e-9 && b.list0[0].p[0] === 0 && b.list1[0].p[0] === 1.5);
  b = tl.bracket(1.2);
  assert.ok(b.frac >= 0 && b.frac <= 1);

  b = tl.bracket(1.2 + 0.2); // 外推
  assert.ok(b.frac > 1 && b.list0[0].p[0] === 1.5 && b.list1[0].p[0] === 2, `外推 frac ${b.frac}`);
  b = tl.bracket(1.2 + 0.6); // 保持
  assert.ok(b.frac === 0 && b.list0 === b.list1 && b.list0[0].p[0] === 2);
  assert.equal(tl.bracket(1.2 + 1.5), null, '超过失效时间应为 null');
  assert.equal(tl.bracket(0.9), null, '早于最老帧应为 null');
  assert.ok(Math.abs(tl.lagSec(1.5) - 0.3) < 1e-9);

  tl.push(-0.9, mk(9)); // 比最新帧早 2 s 以上：循环重启，缓冲清空
  assert.deepEqual(tl.frames.map((f) => f.t), [-0.9]);

  const h = new LiveTrackTimeline({ horizonSec: 10 });
  for (let t = 0; t <= 20; t += 1) h.push(t, mk(t));
  assert.equal(h.frames[0].t, 10, '超出窗口的旧帧应被裁掉');

  const ep = new LiveTrackTimeline();
  ep.clock = 'epoch';
  const base = 1_700_000_000_000;
  ep.push(ep.clockToSec(base), mk(0));
  ep.push(ep.clockToSec(base + 100), mk(1));
  b = ep.bracket(ep.clockToSec(base + 50));
  assert.ok(Math.abs(b.frac - 0.5) < 1e-6);

  console.log('[PASS] 21. 实时轨迹时间线（插值 / 乱序 / 外推 / 保持 / 失效 / 重启 / 裁剪 / epoch）');
}

// ==========================================
// 22. 掩膜行程解码与协议轨迹转换
// ==========================================
{
  const m = decodeMaskRle([0, 3, 2, 1], 3, 2); // 前导 0 长游程交替：3 个 255，2 个 0，1 个 255... 总长 6
  assert.deepEqual(Array.from(m), [255, 255, 255, 0, 0, 255]);
  const m2 = decodeMaskRle([2, 2, 2], 3, 2);
  assert.deepEqual(Array.from(m2), [0, 0, 255, 255, 0, 0]);
  assert.equal(decodeMaskRle([6], 3, 2).every((v) => v === 0), true);
  assert.equal(decodeMaskRle([0, 6], 3, 2).every((v) => v === 255), true);
  assert.equal(m2.length, 6);

  const o = trackObjectFromProtocol({ id: 7, cls: 'person', p: [1, 0, 2], s: [0.5, 1.7], yaw: 1.0, b: { cam: [0.1, 0.2, 0.3, 0.9] } });
  assert.ok(Math.abs(o.yaw - (1.0 - Math.PI / 2)) < 1e-12);
  assert.deepEqual(o.b.cam.map((v) => +v.toFixed(6)), [0.1, 0.1, 0.3, 0.8]);
  assert.equal(o.id, 7);
  console.log('[PASS] 22. 掩膜行程解码与协议轨迹转换（yaw - PI/2、框 v 翻转）');
}

// ==========================================
// 23. 实时掩膜图集：取容差内最近的掩膜，无则不可用
// ==========================================
{
  const atlas = new LiveMaskAtlas(['a', 'b', 'c'], [4, 2]);
  assert.equal(atlas.getTile('a'), null, '尚无掩膜应不可用');
  atlas.push('a', 1.00, [4, 2], [0, 8]); // 全白
  atlas.push('a', 1.20, [4, 2], [8]); // 全黑
  atlas.update(1.02);
  assert.ok(atlas.getTile('a'), '容差内应可用');
  assert.equal(atlas.getTile('b'), null);
  const px = (x, y) => atlas.texture.image.data[(y * atlas._atlasW + x) * 4];
  // 相机 a 在左上瓦片：顶行 = 数据最高行
  assert.equal(px(0, atlas._atlasH - 1), 255);
  atlas.update(1.19); // 最近的是全黑
  assert.equal(px(0, atlas._atlasH - 1), 0);
  atlas.update(1.6); // 超出 0.15 s 容差
  assert.equal(atlas.getTile('a'), null);
  console.log('[PASS] 23. 实时掩膜图集（最近帧选取 + 容差外不可用）');
}
