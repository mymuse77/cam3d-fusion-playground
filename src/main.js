import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import GUI from 'lil-gui';

import { createPracticeScene } from './scene/createPracticeScene.js';
import { injectMultiProjection } from './shaders/injectMultiProjection.js';
import { disposeObject3D } from './utils/disposeUtils.js';
import { MultiProjectorManager, syncDepthCameraFromIntrinsics, MAX_CAMS } from './utils/multiProjector.js';
import { CameraScheduler } from './utils/cameraScheduler.js';
import { PTZController } from './utils/ptzController.js';
import { PointPicker } from './utils/pointPicker.js';
import { BBoxProjector, collectWalkableMeshes } from './utils/bboxProjector.js';
import { MultiCamTracker3D } from './utils/multiCamTracker3D.js';
import { Geofence3D, TargetVisualManager } from './utils/geofenceAndVisuals.js';
import { VideoStreamManager } from './utils/videoStreamManager.js';
import { VideoBillboardManager } from './utils/videoBillboard.js';
import { Avatar3DManager } from './utils/avatar3dManager.js';
import { FreeViewpointFusion } from './utils/freeViewpointFusion.js';
import { TargetBadges } from './utils/targetBadges.js';
import { GroundGrid } from './utils/groundGrid.js';
import { OccupancyLocator } from './utils/occupancyLocator.js';
import { AutoColorMatcher } from './utils/autoColorMatcher.js';
import { RecordedTrackTimeline } from './utils/trackTimeline.js';
import { AiStreamClient } from './utils/aiStreamClient.js';
import { mountWebCalibratorModal } from './utils/webCalibrator.js';
import { createTestCanvasTexture, generateMockYoloDetections } from './utils/mockData.js';

// ==========================================
// 1. 初始化渲染器、场景、光照与主观察相机
// ==========================================
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x14181f);
scene.add(new THREE.AmbientLight(0xffffff, 0.85));
const dirLight = new THREE.DirectionalLight(0xffffff, 1.4);
dirLight.position.set(20, 35, 20);
scene.add(dirLight);

const mainCamera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 400);
mainCamera.position.set(16, 15, 24);
const controls = new OrbitControls(mainCamera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 2, -2);

// 辅助对象分组（Pass 1 深度图渲染时统一隐藏，防止污染深度缓冲）
const helperGroup = new THREE.Group();
scene.add(helperGroup);
const yoloVisualGroup = new THREE.Group();
yoloVisualGroup.visible = false;
scene.add(yoloVisualGroup);

// 3D 多边形电子围栏（覆盖园区中央区域）
const geofence = new Geofence3D([
  [-2.5, -3.5],
  [2.5, -3.5],
  [2.5, 1.5],
  [-2.5, 1.5]
], 2.5);
geofence.group.visible = false;
scene.add(geofence.group);

const targetVisualMgr = new TargetVisualManager(yoloVisualGroup, 45);
const billboardMgr = new VideoBillboardManager();
scene.add(billboardMgr.group);
const badges = new TargetBadges();
scene.add(badges.group);
const avatarMgr = new Avatar3DManager();
scene.add(avatarMgr.group);
const alarmBanner = document.getElementById('alarm-banner');
const statusBar = document.getElementById('status-bar');
const streamCamSelect = document.getElementById('stream-cam-select');
const camEnabledToggle = document.getElementById('cam-enabled-toggle');
const foregroundModeSelect = document.getElementById('foreground-mode-select');
const pipPanel = document.getElementById('pip-panel');
const pipTitle = document.getElementById('pip-title');
const pipCanvas = document.getElementById('pip-canvas');
const pipCtx = pipCanvas?.getContext('2d');
const pipPlayBtn = document.getElementById('btn-pip-play');
const pipSeek = document.getElementById('pip-seek');
const pipTimeEl = document.getElementById('pip-time');

// ==========================================
// 2. 初始化多路投影管理器、视线焦点调度器与流生命周期管理器
// ==========================================
const projectorMgr = new MultiProjectorManager(scene);
const scheduler = new CameraScheduler(projectorMgr, mainCamera, helperGroup, () => controls.target);
const freeViewMgr = new FreeViewpointFusion(projectorMgr.sharedUniforms);
scene.add(freeViewMgr.group);
const groundGrid = new GroundGrid();
const occupancyLocator = new OccupancyLocator(groundGrid, freeViewMgr.matteUniforms);
const colorMatcher = new AutoColorMatcher(groundGrid, projectorMgr.sharedUniforms, projectorMgr);

function updateStatusBar(extraMsg = '') {
  const base = `激活槽位: ${scheduler.slotMap.length} / ${MAX_CAMS} (池总数: ${scheduler.logicalCameras.length})`;
  statusBar.textContent = extraMsg ? `${base} | ${extraMsg}` : base;
}

const streamMgr = new VideoStreamManager({
  onTextureChange(camId, texture) {
    const item = scheduler.getCameraById(camId);
    if (!item) return;
    item.texture = texture;
    const slot = scheduler.getSlotIndexById(camId);
    if (slot >= 0) {
      projectorMgr.sharedUniforms.uVideoTex.value[slot] = texture;
      projectorMgr.sharedUniforms.uIsVideoTex.value[slot] = texture?.isVideoTexture ? 1.0 : 0.0;
    } else {
      scheduler.update(performance.now(), true);
    }
  },
  onStatus(msg) {
    updateStatusBar(msg);
  }
});
streamMgr.setMaxAnisotropy(renderer.capabilities.getMaxAnisotropy());

function injectSceneMaterials(root) {
  root.traverse((child) => {
    if (!child.isMesh) return;
    if (child.geometry && !child.geometry.attributes.normal) {
      child.geometry.computeVertexNormals();
    }
    const mats = Array.isArray(child.material) ? child.material : [child.material];
    mats.forEach((m) => injectMultiProjection(m, projectorMgr.sharedUniforms));
  });
}

let activeParkModel = createPracticeScene();
injectSceneMaterials(activeParkModel);
scene.add(activeParkModel);
let walkableMeshes = collectWalkableMeshes(activeParkModel);
groundGrid.setWalkableMeshes(walkableMeshes);

// ==========================================
// 3. 初始化 3D 采点工具（练习 4）
// ==========================================
const pickerListEl = document.getElementById('picker-list');
const pointPicker = new PointPicker(mainCamera, renderer.domElement, activeParkModel, (pts) => {
  pickerListEl.innerHTML = pts.length
    ? pts.map((p, i) => `#${i + 1}: [${p.x}, ${p.y}, ${p.z}]`).join('<br/>')
    : '尚未采点（建议采集 6 个以上不共面的点）';
});
scene.add(pointPicker.markerGroup);

document.getElementById('btn-copy-pts').onclick = async () => {
  if (!pointPicker.points.length) return alert('请先按住 Shift + 左键点击模型采点');
  await navigator.clipboard.writeText(pointPicker.toPythonString());
  alert(`已复制 ${pointPicker.points.length} 个 3D 点到剪贴板！`);
};
document.getElementById('btn-undo-pt').onclick = () => pointPicker.undo();
document.getElementById('btn-clear-pts').onclick = () => pointPicker.clear();

const hiddenInDepthPass = [helperGroup, pointPicker.markerGroup, yoloVisualGroup, geofence.group, billboardMgr.group, badges.group];
scheduler.onSlotsChanged = () => projectorMgr.renderAllDepthMaps(renderer, hiddenInDepthPass);

// ==========================================
// 4. 配置加载与热重载机制
// ==========================================
const bboxProjectors = new Map();
const tracker3D = new MultiCamTracker3D({ personThreshold: 1.8 });
let currentConfig = null;
let aiClient = null;
const aiStreamUrlField = { url: 'ws://localhost:8765', status: '未连接', lagMs: '-', offsetMs: 0 };

function disposeAiClient() {
  aiClient?.dispose();
  aiClient = null;
  billboardMgr.setLiveMaskAtlas(null);
}

/**
 * 连接实时 AI 流：轨迹时间线立即挂到立牌管理器（缓冲为空时无目标），掩膜图集在 hello 到达后挂接
 */
function startAiClient(url) {
  disposeAiClient();
  billboardMgr.setExternalTracks(null);
  billboardMgr.setMaskAtlas(null);
  aiClient = new AiStreamClient({
    url,
    onStatus: (msg) => updateStatusBar(msg),
    onHello: (hello, client) => {
      billboardMgr.setLiveMaskAtlas(client.maskAtlas);
      updateStatusBar(`[AI 流] hello: 时钟=${hello.clock}，回放=${hello.replay}，相机 ${hello.cameras?.length ?? 0} 路`);
    }
  });
  billboardMgr.setExternalTracks(aiClient.timeline);
}

/**
 * 加载预设自带的离线轨迹与掩膜图集；两者都没有的预设保持纯视觉检测路径。
 * 轨迹读回之前不动立牌管理器上已挂的时间线；期间若换了预设或重新连上 AI 流，读回的结果作废
 */
function loadRecordedArtifacts(config) {
  if (config.scene?.tracksUrl) {
    fetch(config.scene.tracksUrl)
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null)
      .then((data) => {
        if (currentConfig !== config || aiClient) return;
        billboardMgr.setExternalTracks(data ? new RecordedTrackTimeline(data) : null);
      });
  }

  if (config.scene?.maskAtlasUrl) {
    billboardMgr.setMaskAtlas(config.scene.maskAtlasUrl, config.scene.maskCamOrder, config.scene.maskAtlasGrid);
  }
}
let ptzItem = null;

function refreshStreamCameraSelect(cameras) {
  const prev = streamCamSelect.value;
  streamCamSelect.innerHTML = '';
  cameras.forEach((c) => {
    const opt = document.createElement('option');
    opt.value = c.id;
    opt.textContent = `${c.name} (${c.id})`;
    streamCamSelect.appendChild(opt);
  });
  if (prev && cameras.some((c) => c.id === prev)) {
    streamCamSelect.value = prev;
  }
}

function selectActiveCamera(camId) {
  const item = scheduler.getCameraById(camId);
  if (!item) return;
  if (streamCamSelect.value !== camId) streamCamSelect.value = camId;
  if (camEnabledToggle) camEnabledToggle.checked = item.enabled !== false;
  if (tuneState.selectedId !== camId) {
    tuneState.selectedId = camId;
    camSelectCtrl.updateDisplay();
  }
  loadSelectedCamToGui();
  if (pipPanel?.classList.contains('open') && pipTitle) {
    pipTitle.textContent = `原画对照: ${item.name || item.id}`;
  }
}

streamCamSelect.onchange = () => selectActiveCamera(streamCamSelect.value);

async function applyCamerasConfig(config) {
  currentConfig = config;
  scheduler.clearAll();
  bboxProjectors.clear();
  streamMgr.disposeAll();
  billboardMgr.clear();
  badges.clear();
  avatarMgr.clear();
  freeViewMgr.clear();
  occupancyLocator.clear();
  colorMatcher.clear();
  disposeAiClient();
  ptzItem = null;

  if (config.scene?.glbUrl) {
    try {
      await loadSceneModelFromUrl(config.scene.glbUrl, false);
    } catch (err) {
      console.error('场景 GLB 加载失败:', err);
      alert('预设场景 GLB 加载失败: ' + err.message);
    }
  }

  const aiStreamUrl = new URLSearchParams(location.search).get('aiStream') || config.scene?.aiStreamUrl;
  aiStreamUrlField.url = aiStreamUrl || aiStreamUrlField.url;
  if (aiStreamUrl) {
    startAiClient(aiStreamUrl);
  } else {
    loadRecordedArtifacts(config);
  }

  const colors = ['#00e5ff', '#ff9f1c', '#a855f7'];
  config.cameras.forEach((cfg, idx) => {
    const intr = { ...cfg.intrinsics };
    const dist = { k1: 0, k2: 0, p1: 0, p2: 0, ...(cfg.distortion || {}) };
    const colorAdjust = { brightness: 0, contrast: 1, saturation: 1, ...(cfg.colorAdjust || {}) };

    const cam = new THREE.PerspectiveCamera(
      intr.fovY * (intr.depthFovScale || 1.0),
      intr.width / intr.height,
      intr.near || 0.5,
      intr.far || 60
    );
    syncDepthCameraFromIntrinsics(cam, intr);

    if (cfg.extrinsics?.matrixWorldRowMajor) {
      const m = new THREE.Matrix4().set(...cfg.extrinsics.matrixWorldRowMajor);
      m.decompose(cam.position, cam.quaternion, new THREE.Vector3());
    } else if (cfg.position && cfg.target) {
      cam.position.set(...cfg.position);
      cam.lookAt(...cfg.target);
    }
    cam.updateMatrixWorld(true);

    if (cfg.extrinsics?.reprojectionErrorPx > 3.0) {
      console.warn(`[标定精度提示] ${cfg.id} 重投影误差偏高: ${cfg.extrinsics.reprojectionErrorPx} px`);
    }

    const canvasAsset = createTestCanvasTexture(cfg.id.toUpperCase(), colors[idx % colors.length]);
    const ptzCtrl = cfg.type === 'ptz' ? new PTZController(cam, intr, dist, cfg.ptz) : null;

    const item = scheduler.registerCamera({
      id: cfg.id,
      name: cfg.name || cfg.id,
      type: cfg.type || 'fixed',
      enabled: cfg.enabled !== false,
      camera: cam,
      intrinsics: intr,
      distortion: dist,
      colorAdjust,
      texture: canvasAsset.texture,
      ptzController: ptzCtrl,
      rawConfig: cfg
    });

    if (cfg.stream?.url) {
      streamMgr.bindStreamUrl(
        cfg.id,
        cfg.stream.url,
        cfg.stream.type || 'auto',
        cfg.stream.autoSuspend !== false,
        cfg.stream.bgUrl || ''
      );
    } else {
      streamMgr.bindCanvas(cfg.id, canvasAsset);
    }

    if (cfg.type === 'ptz') ptzItem = item;
    bboxProjectors.set(cfg.id, new BBoxProjector(cam, intr, dist, walkableMeshes));
  });

  groundGrid.setCoverageCameras(scheduler.logicalCameras.map((item) => item.camera));
  scheduler.update(performance.now(), true);
  streamMgr.syncActiveCameras(scheduler.activeIds, performance.now());
  updateStatusBar();
  refreshTuneCameraOptions();
  refreshStreamCameraSelect(scheduler.logicalCameras);
  syncTuneRangesToScene();
  if (scheduler.logicalCameras[0]) selectActiveCamera(scheduler.logicalCameras[0].id);
}

fetch('/config/park_cameras.json')
  .then((r) => r.json())
  .then(applyCamerasConfig);

// JSON 热重载上传
document.getElementById('json-upload').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    applyCamerasConfig(data);
    alert(`已热重载配置，共加载 ${scheduler.logicalCameras.length} 路监控`);
  } catch (err) {
    alert('JSON 解析失败: ' + err.message);
  }
};

// ==========================================
// 5. 多路本地视频 / 远程流接入与离线 Draco GLB 上传
// ==========================================
document.getElementById('video-upload').onchange = (e) => {
  const file = e.target.files[0];
  const targetId = streamCamSelect.value || scheduler.logicalCameras[0]?.id;
  if (!file || !targetId) return;
  streamMgr.bindLocalFile(targetId, file);
};

document.getElementById('btn-bind-stream').onclick = () => {
  const url = document.getElementById('stream-url-input').value.trim();
  const targetId = streamCamSelect.value || scheduler.logicalCameras[0]?.id;
  if (!url || !targetId) return alert('请先输入有效的流地址（MP4 / .m3u8 / WHEP）');
  streamMgr.bindStreamUrl(targetId, url, 'auto', true);
};

document.getElementById('btn-reset-canvas').onclick = () => {
  const targetId = streamCamSelect.value || scheduler.logicalCameras[0]?.id;
  if (!targetId) return;
  const idx = scheduler.logicalCameras.findIndex((c) => c.id === targetId);
  const colors = ['#00e5ff', '#ff9f1c', '#a855f7'];
  const asset = createTestCanvasTexture(targetId.toUpperCase(), colors[Math.max(idx, 0) % colors.length]);
  streamMgr.bindCanvas(targetId, asset);
  updateStatusBar(`[${targetId}] 已恢复动态测试画布`);
};

// 新增 / 删除 / 单路开关监控相机
let customCamCounter = 1;
document.getElementById('btn-add-cam').onclick = () => {
  while (scheduler.getCameraById(`cam_custom_${customCamCounter}`)) customCamCounter++;
  const camId = `cam_custom_${customCamCounter++}`;
  const box = new THREE.Box3().setFromObject(activeParkModel);
  const span = box.isEmpty() ? 40 : Math.max(box.getSize(new THREE.Vector3()).length(), 40);
  const far = Math.max(60, Math.round(span * 1.5));
  const intr = {
    width: 1920,
    height: 1080,
    fx: 1300,
    fy: 1300,
    cx: 960,
    cy: 540,
    fovY: 45,
    depthFovScale: 1.15,
    near: 0.5,
    far
  };
  const dist = { k1: 0, k2: 0, p1: 0, p2: 0 };
  const colorAdjust = { brightness: 0, contrast: 1, saturation: 1 };
  const cam = new THREE.PerspectiveCamera(intr.fovY * intr.depthFovScale, 16 / 9, intr.near, intr.far);
  cam.position.copy(mainCamera.position);
  cam.lookAt(controls.target);
  syncDepthCameraFromIntrinsics(cam, intr);
  cam.updateMatrixWorld(true);

  const colors = ['#00e5ff', '#ff9f1c', '#a855f7'];
  const asset = createTestCanvasTexture(camId.toUpperCase(), colors[scheduler.logicalCameras.length % colors.length]);
  scheduler.registerCamera({
    id: camId,
    name: `自定义监控 ${customCamCounter - 1}`,
    type: 'fixed',
    enabled: true,
    camera: cam,
    intrinsics: intr,
    distortion: dist,
    colorAdjust,
    texture: asset.texture
  });
  streamMgr.bindCanvas(camId, asset);
  bboxProjectors.set(camId, new BBoxProjector(cam, intr, dist, walkableMeshes));
  groundGrid.setCoverageCameras(scheduler.logicalCameras.map((item) => item.camera));
  scheduler.update(performance.now(), true);
  streamMgr.syncActiveCameras(scheduler.activeIds, performance.now());
  refreshTuneCameraOptions();
  refreshStreamCameraSelect(scheduler.logicalCameras);
  selectActiveCamera(camId);
  updateStatusBar(`已新增相机 [${camId}]（初始位姿已对齐当前观察视角）`);
};

document.getElementById('btn-del-cam').onclick = () => {
  const targetId = streamCamSelect.value || tuneState.selectedId;
  if (!targetId) return;
  if (scheduler.logicalCameras.length <= 1) {
    return alert('至少需保留 1 路监控相机');
  }
  scheduler.removeCamera(targetId);
  streamMgr.releaseCamera(targetId);
  bboxProjectors.delete(targetId);
  if (ptzItem?.id === targetId) ptzItem = null;
  groundGrid.setCoverageCameras(scheduler.logicalCameras.map((item) => item.camera));
  streamMgr.syncActiveCameras(scheduler.activeIds, performance.now());
  projectorMgr.renderAllDepthMaps(renderer, hiddenInDepthPass);
  refreshTuneCameraOptions();
  refreshStreamCameraSelect(scheduler.logicalCameras);
  if (scheduler.logicalCameras[0]) selectActiveCamera(scheduler.logicalCameras[0].id);
  updateStatusBar(`已移除监控 [${targetId}]`);
};

if (camEnabledToggle) {
  camEnabledToggle.onchange = (e) => {
    const targetId = streamCamSelect.value || tuneState.selectedId;
    if (!targetId) return;
    scheduler.setCameraEnabled(targetId, e.target.checked);
    streamMgr.syncActiveCameras(scheduler.activeIds, performance.now());
    updateStatusBar(`[${targetId}] 已${e.target.checked ? '启用' : '禁用'}投影`);
  };
}

// 静态背景底图手动上传与一键重采
document.getElementById('bg-upload').onchange = (e) => {
  const file = e.target.files[0];
  const targetId = streamCamSelect.value || scheduler.logicalCameras[0]?.id;
  if (!file || !targetId) return;
  streamMgr.bindLocalBackgroundFile(targetId, file);
};

document.getElementById('btn-resample-bg').onclick = () => {
  const targetId = streamCamSelect.value || scheduler.logicalCameras[0]?.id;
  if (!targetId) return;
  streamMgr.resetAutoBackground(targetId);
};

// 一键飞入监控第一视角（Fly-to）+ 原画 PIP 验收浮窗控制
let savedFreeView = null;
let flyAnim = null;
let preHalfOpacity = null;

function openPipPanel(camId) {
  if (!pipPanel) return;
  const item = scheduler.getCameraById(camId);
  pipPanel.classList.add('open');
  if (!pipUserPlaced) layoutPipPanel();
  if (pipTitle) pipTitle.textContent = `原画对照: ${item?.name || camId}`;
}

document.getElementById('btn-fly-cam').onclick = () => {
  const camId = streamCamSelect.value || tuneState.selectedId;
  const item = scheduler.getCameraById(camId);
  if (!item) return;
  if (!savedFreeView) {
    savedFreeView = {
      pos: mainCamera.position.clone(),
      target: controls.target.clone(),
      fov: mainCamera.fov
    };
  }
  item.camera.updateMatrixWorld(true);
  const dir = new THREE.Vector3(0, 0, -1).applyQuaternion(item.camera.quaternion);
  const lookDist = Math.min((item.camera.far || 40) * 0.35, 14);
  flyAnim = {
    startMs: performance.now(),
    durationMs: 450,
    fromPos: mainCamera.position.clone(),
    toPos: item.camera.position.clone(),
    fromTarget: controls.target.clone(),
    toTarget: item.camera.position.clone().addScaledVector(dir, lookDist),
    fromFov: mainCamera.fov,
    toFov: item.intrinsics.fovY || 45
  };
  openPipPanel(item.id);
  updateStatusBar(`[${item.id}] 已切入监控第一视角验收（可搭配右侧工具栏旁的原画 PIP 与 50% 叠画核对）`);
};

document.getElementById('btn-exit-fly').onclick = () => {
  if (!savedFreeView) return;
  flyAnim = {
    startMs: performance.now(),
    durationMs: 450,
    fromPos: mainCamera.position.clone(),
    toPos: savedFreeView.pos.clone(),
    fromTarget: controls.target.clone(),
    toTarget: savedFreeView.target.clone(),
    fromFov: mainCamera.fov,
    toFov: savedFreeView.fov
  };
  savedFreeView = null;
  updateStatusBar('已恢复自由观察视角');
};

document.getElementById('btn-toggle-pip').onclick = () => {
  if (!pipPanel) return;
  if (pipPanel.classList.contains('open')) {
    pipPanel.classList.remove('open');
  } else {
    openPipPanel(streamCamSelect.value || tuneState.selectedId);
  }
};

document.getElementById('btn-pip-close').onclick = () => {
  pipPanel?.classList.remove('open');
};

document.getElementById('btn-pip-half').onclick = () => {
  if (preHalfOpacity === null) {
    preHalfOpacity = state.opacity;
    state.opacity = 0.5;
  } else {
    state.opacity = preHalfOpacity;
    preHalfOpacity = null;
  }
  projectorMgr.sharedUniforms.uOpacity.value = state.opacity;
  f1.controllersRecursive().forEach((c) => c.updateDisplay());
};

if (pipPlayBtn) {
  pipPlayBtn.onclick = () => {
    const vid = streamMgr.getVideoElement(streamCamSelect.value || tuneState.selectedId);
    if (!vid) return;
    if (vid.paused) vid.play().catch(() => {});
    else vid.pause();
  };
}

const stepPipFrame = (deltaSec) => {
  const camId = streamCamSelect.value || tuneState.selectedId;
  const vid = streamMgr.getVideoElement(camId);
  if (!vid || !Number.isFinite(vid.duration)) return;
  vid.pause();
  vid.currentTime = THREE.MathUtils.clamp(vid.currentTime + deltaSec, 0, Math.max(vid.duration - 0.01, 0));
  const item = scheduler.getCameraById(camId);
  if (item?.texture) item.texture.needsUpdate = true;
};

document.getElementById('btn-pip-prev').onclick = () => stepPipFrame(-1 / 30);
document.getElementById('btn-pip-next').onclick = () => stepPipFrame(1 / 30);

if (pipSeek) {
  pipSeek.oninput = () => {
    const camId = streamCamSelect.value || tuneState.selectedId;
    const vid = streamMgr.getVideoElement(camId);
    if (!vid || !Number.isFinite(vid.duration) || vid.duration <= 0) return;
    vid.currentTime = (parseFloat(pipSeek.value) / 100) * vid.duration;
    const item = scheduler.getCameraById(camId);
    if (item?.texture) item.texture.needsUpdate = true;
  };
}

// 配置支持 Draco 压缩的 GLTFLoader（使用本地静态解码器，支持纯内网）
const dracoLoader = new DRACOLoader();
dracoLoader.setDecoderPath('/draco/');
const gltfLoader = new GLTFLoader();
gltfLoader.setDRACOLoader(dracoLoader);

function refitActiveParkModel(recenter = false) {
  if (!activeParkModel) return;
  if (recenter) {
    activeParkModel.position.set(0, 0, 0);
    activeParkModel.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(activeParkModel);
    if (!box.isEmpty()) {
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      activeParkModel.position.set(-center.x, -box.min.y, -center.z);

      const maxDim = Math.max(size.x, size.y, size.z, 10);
      controls.target.set(0, size.y * 0.3, 0);
      mainCamera.position.set(maxDim * 0.9, maxDim * 0.7, maxDim * 1.1);
      controls.update();
    }
  }
  activeParkModel.updateMatrixWorld(true);
  walkableMeshes = collectWalkableMeshes(activeParkModel);
  groundGrid.setWalkableMeshes(walkableMeshes);
  bboxProjectors.forEach((proj) => proj.setWalkableMeshes(walkableMeshes));
  projectorMgr.renderAllDepthMaps(renderer, hiddenInDepthPass);
  syncTuneRangesToScene();
}

function loadSceneModelFromUrl(url, autoCenter = false) {
  return new Promise((resolve, reject) => {
    gltfLoader.load(
      url,
      (gltf) => {
        scene.remove(activeParkModel);
        disposeObject3D(activeParkModel);

        activeParkModel = gltf.scene;
        const scaleSelect = document.getElementById('glb-scale-select');
        if (scaleSelect) scaleSelect.value = '1';

        injectSceneMaterials(activeParkModel);
        scene.add(activeParkModel);
        pointPicker.targetRoot = activeParkModel;
        refitActiveParkModel(autoCenter);
        resolve(activeParkModel);
      },
      undefined,
      reject
    );
  });
}

function restoreDefaultPracticeScene() {
  scene.remove(activeParkModel);
  disposeObject3D(activeParkModel);
  activeParkModel = createPracticeScene();
  const scaleSelect = document.getElementById('glb-scale-select');
  if (scaleSelect) scaleSelect.value = '1';
  injectSceneMaterials(activeParkModel);
  scene.add(activeParkModel);
  pointPicker.targetRoot = activeParkModel;
  refitActiveParkModel(false);
}

const glbScaleSelect = document.getElementById('glb-scale-select');
if (glbScaleSelect) {
  glbScaleSelect.onchange = () => {
    const s = parseFloat(glbScaleSelect.value) || 1;
    activeParkModel.scale.setScalar(s);
    refitActiveParkModel(document.getElementById('glb-auto-center').checked);
    updateStatusBar(`已调整模型单位缩放: ${s}x`);
  };
}

document.getElementById('btn-rotate-glb').onclick = () => {
  activeParkModel.rotation.y += Math.PI / 2;
  refitActiveParkModel(document.getElementById('glb-auto-center').checked);
  updateStatusBar(`模型已顺时针旋转 +90°`);
};

document.getElementById('btn-load-blender').onclick = async () => {
  try {
    const res = await fetch('/demo-blender/park_cameras_blender.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await applyCamerasConfig(await res.json());
    updateStatusBar('已加载 Blender 5.3 成套实景与双路 MP4');
  } catch (err) {
    alert('加载 Blender 5.3 套组失败，请先运行 blender-tools/generate_blender_suite.py: ' + err.message);
  }
};

document.getElementById('btn-load-dirty').onclick = async () => {
  try {
    const res = await fetch('/demo-blender-dirty/park_cameras_dirty.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await applyCamerasConfig(await res.json());
    updateStatusBar('已加载实景脏数据压测套组 (广角畸变+色差+模实偏差)');
  } catch (err) {
    alert('加载实景脏数据压测套组失败，请先运行 blender-tools/generate_dirty_suite.py: ' + err.message);
  }
};

document.getElementById('btn-load-epfl').onclick = async () => {
  try {
    const res = await fetch('/demo-epfl-terrace/park_cameras_terrace.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await applyCamerasConfig(await res.json());
    // 实景模式下默认隐藏视锥体线框、微调羽化与透明度以获得最佳视觉观感
    state.showHelpers = false;
    helperGroup.visible = false;
    state.feather = 0.08;
    projectorMgr.sharedUniforms.uFeather.value = 0.08;
    state.opacity = 0.96;
    projectorMgr.sharedUniforms.uOpacity.value = 0.96;
    f1.controllersRecursive().forEach((c) => c.updateDisplay());

    controls.target.set(0, 0.8, -0.5);
    mainCamera.position.set(7.2, 6.2, 7.8);
    controls.update();
    updateStatusBar('已加载 EPFL Terrace 真实 4 路室外露台数据集');
  } catch (err) {
    alert('加载 EPFL Terrace 实景数据集失败，请先运行 scripts/prepare_epfl_terrace.py: ' + err.message);
  }
};

/**
 * NVIDIA PhysicalAI-SmartSpaces 预设（由 scripts/prepare_nvidia_warehouse.py 或 scripts/prepare_nvidia_scene.py 生成）：
 * 统一隐藏视锥线框、降低掠射角阈值与深度偏移，使货架 / 桌面侧面贴图完整
 */
async function loadNvidiaPreset({ configUrl, target, eye, label, script }) {
  try {
    const res = await fetch(configUrl);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await applyCamerasConfig(await res.json());
    state.showHelpers = false;
    helperGroup.visible = false;
    state.grazingThreshold = 0.04;
    projectorMgr.sharedUniforms.uGrazingThreshold.value = 0.04;
    state.depthBias = 0.0015;
    projectorMgr.sharedUniforms.uDepthBias.value = 0.0015;
    state.feather = 0.08;
    projectorMgr.sharedUniforms.uFeather.value = 0.08;
    state.opacity = 0.96;
    projectorMgr.sharedUniforms.uOpacity.value = 0.96;
    f1.controllersRecursive().forEach((c) => c.updateDisplay());

    controls.target.set(...target);
    mainCamera.position.set(...eye);
    controls.update();
    updateStatusBar(`已加载 ${label}`);
  } catch (err) {
    alert(`加载 ${label} 失败，请先运行 ${script}: ${err.message}`);
  }
}

document.getElementById('btn-load-nvidia').onclick = () =>
  loadNvidiaPreset({
    configUrl: '/demo-nvidia-w16/park_cameras_w16.json',
    target: [0.5, 0.8, 3.0],
    eye: [-9.5, 9.5, 11.5],
    label: 'NVIDIA Warehouse_016 实景数据集 (6路池 / Top-4动态调度)',
    script: 'scripts/prepare_nvidia_warehouse.py'
  });

document.getElementById('btn-load-nvidia-lab').onclick = () =>
  loadNvidiaPreset({
    configUrl: '/demo-nvidia-lab000/park_cameras_lab000.json',
    target: [-0.6, 0.8, 0.2],
    eye: [-8.5, 9.0, 8.5],
    label: 'NVIDIA Lab_000 实验室数据集 (6路)',
    script: 'scripts/prepare_nvidia_scene.py --scene val/Lab_000 --slug lab000 --cams Camera_0000,Camera_0001,Camera_0003,Camera_0006,Camera_0008,Camera_0009'
  });

document.getElementById('btn-load-default').onclick = async () => {
  restoreDefaultPracticeScene();
  const res = await fetch('/config/park_cameras.json');
  await applyCamerasConfig(await res.json());
  updateStatusBar('已恢复内置默认园区场景');
};

let lastGlbUrl = null;
document.getElementById('glb-upload').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  if (lastGlbUrl) URL.revokeObjectURL(lastGlbUrl);
  lastGlbUrl = URL.createObjectURL(file);

  try {
    await loadSceneModelFromUrl(lastGlbUrl, document.getElementById('glb-auto-center').checked);
  } catch (err) {
    alert('GLB 加载失败: ' + err.message);
  }
};

// ==========================================
// 6. GUI 控制台：画质调优 + 可视化微调导出 + 6 大练习
// ==========================================
const state = {
  foregroundMode: 'billboard',
  billboardThreshold: 0.095,
  enableOcclusion: true,
  enablePCF: true,
  avatarTakeoverDeg: 50,
  blendSharpness: projectorMgr.sharedUniforms.uBlendSharpness.value,
  depthBias: 0.0025,
  grazingThreshold: 0.12,
  opacity: 0.9,
  feather: 0.05,
  showHelpers: true,
  ptzAutoPatrol: false,
  ptzLatencyMs: 300,
  stressTest30Cams: false,
  enableMockYolo: false,
  enableGeofenceAlarm: true,
  showGeofence: false,
  autoColorMatch: true,
  adaptiveBackground: true
};

const GUI_TITLE = '数字孪生 v3.0 实操控制台';
const gui = new GUI({ title: `${GUI_TITLE}（点击收起）` });
gui.onOpenClose((changed) => {
  if (changed === gui) gui.title(`${GUI_TITLE}（点击${gui._closed ? '展开' : '收起'}）`);
});

// 左侧面板展开 / 收起（状态栏始终保留）
const uiBar = document.getElementById('ui-bar');
const uiToggleBtn = document.getElementById('btn-toggle-ui');
uiToggleBtn.onclick = () => {
  const collapsed = uiBar.classList.toggle('collapsed');
  uiToggleBtn.textContent = collapsed ? '展开' : '收起';
};

// 原画 PIP 浮窗：默认贴在右侧工具栏左边（工具栏层级更高，重叠会被盖住）；
// 用户拖动或缩放过之后保持用户摆放的位置，只在窗口变化时限制在可视区域内
let pipUserPlaced = false;

function placePipPanel(left, top) {
  const w = pipPanel.offsetWidth;
  const h = pipPanel.offsetHeight;
  pipPanel.style.left = `${Math.round(THREE.MathUtils.clamp(left, 0, Math.max(0, window.innerWidth - w)))}px`;
  pipPanel.style.top = `${Math.round(THREE.MathUtils.clamp(top, 0, Math.max(0, window.innerHeight - h)))}px`;
}

function layoutPipPanel() {
  if (!pipPanel?.classList.contains('open')) return;
  if (pipUserPlaced) {
    placePipPanel(pipPanel.offsetLeft, pipPanel.offsetTop);
    return;
  }
  const guiLeft = gui.domElement.getBoundingClientRect().left;
  placePipPanel(guiLeft - 12 - pipPanel.offsetWidth, window.innerHeight - 16 - pipPanel.offsetHeight);
}
new ResizeObserver(layoutPipPanel).observe(gui.domElement);
window.addEventListener('resize', layoutPipPanel);

pipPanel?.querySelector('.pip-header').addEventListener('pointerdown', (e) => {
  if (e.button !== 0 || e.target.closest('button')) return;
  const header = e.currentTarget;
  const dx = e.clientX - pipPanel.offsetLeft;
  const dy = e.clientY - pipPanel.offsetTop;
  header.setPointerCapture(e.pointerId);
  const onMove = (ev) => {
    pipUserPlaced = true;
    placePipPanel(ev.clientX - dx, ev.clientY - dy);
  };
  const onUp = () => {
    header.removeEventListener('pointermove', onMove);
    header.removeEventListener('pointerup', onUp);
    header.removeEventListener('pointercancel', onUp);
  };
  header.addEventListener('pointermove', onMove);
  header.addEventListener('pointerup', onUp);
  header.addEventListener('pointercancel', onUp);
});

// 右下角拖动缩放（CSS resize）后视为用户摆放；首次打开的尺寸变化不算
let pipLastSize = null;
if (pipPanel) {
  new ResizeObserver(() => {
    if (!pipPanel.classList.contains('open')) return;
    const size = `${pipPanel.offsetWidth}x${pipPanel.offsetHeight}`;
    if (pipLastSize && pipLastSize !== size) pipUserPlaced = true;
    pipLastSize = size;
  }).observe(pipPanel);
}

/** 画布像素尺寸跟随显示尺寸与原画宽高比，放大后保持清晰、不拉伸 */
function fitPipCanvas(src) {
  const srcW = src.videoWidth || src.width;
  const srcH = src.videoHeight || src.height;
  if (!srcW || !srcH) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const scale = Math.min(pipCanvas.clientWidth / srcW, pipCanvas.clientHeight / srcH, 1920 / srcW) * dpr;
  const w = Math.max(16, Math.round(srcW * scale));
  const h = Math.max(9, Math.round(srcH * scale));
  if (pipCanvas.width !== w || pipCanvas.height !== h) {
    pipCanvas.width = w;
    pipCanvas.height = h;
  }
}

const f1 = gui.addFolder('练习 1：投影画质、PCF 与去拉伸');
const fgModeCtrl = f1
  .add(state, 'foregroundMode', {
    '动静分离 + 3D 视频立牌(AI增强)': 'billboard',
    '动静分离 + 多视角自由视点融合': 'freeview',
    '动静分离 + 自适应融合（近相机真实视频 / 远视角替身）': 'hybrid',
    '动静分离 + 3D 立体数字替身': 'avatar3d',
    '原始视频直投 (含双影)': 'raw',
    '纯静态背景 (无前景)': 'clean_bg'
  })
  .name('前景融合模式')
  .onChange((mode) => applyForegroundMode(mode));
f1.add(state, 'billboardThreshold', 0.05, 0.30, 0.005)
  .name('前景抠像阈值')
  .onChange((v) => {
    billboardMgr.keyThreshold = v;
    freeViewMgr.keyThreshold = v;
  });

function applyForegroundMode(mode) {
  state.foregroundMode = mode;
  streamMgr.setForegroundMode(mode);
  billboardMgr.setVisible(mode === 'billboard');
  avatarMgr.setVisible(mode === 'avatar3d' || mode === 'hybrid');
  freeViewMgr.setVisible(mode === 'freeview' || mode === 'hybrid');
  if (mode !== 'billboard' && mode !== 'freeview' && mode !== 'hybrid' && mode !== 'avatar3d') badges.clear();
  if (foregroundModeSelect && foregroundModeSelect.value !== mode) {
    foregroundModeSelect.value = mode;
  }
  fgModeCtrl.updateDisplay();
}

if (foregroundModeSelect) {
  foregroundModeSelect.onchange = (e) => applyForegroundMode(e.target.value);
}
applyForegroundMode(state.foregroundMode);
f1.add(state, 'enableOcclusion').name('开启深度遮挡').onChange((v) => (projectorMgr.sharedUniforms.uEnableOcclusion.value = v));
f1.add(state, 'avatarTakeoverDeg', 20, 90, 1).name('替身接管角度(°)');
f1.add(state, 'blendSharpness', 0.25, 16, 0.25).name('重叠区择优锐度').onChange((v) => (projectorMgr.sharedUniforms.uBlendSharpness.value = v));
f1.add(state, 'enablePCF').name('PCF 3×3 软边缘').onChange((v) => (projectorMgr.sharedUniforms.uEnablePCF.value = v));
f1.add(state, 'depthBias', 0.0001, 0.02, 0.0002).name('深度偏移 Bias').onChange((v) => (projectorMgr.sharedUniforms.uDepthBias.value = v));
f1.add(state, 'grazingThreshold', 0.0, 0.5, 0.02).name('掠射角淡出阈值').onChange((v) => (projectorMgr.sharedUniforms.uGrazingThreshold.value = v));
f1.add(state, 'opacity', 0, 1, 0.05).name('融合透明度').onChange((v) => (projectorMgr.sharedUniforms.uOpacity.value = v));
f1.add(state, 'feather', 0, 0.2, 0.005).name('边缘羽化').onChange((v) => (projectorMgr.sharedUniforms.uFeather.value = v));
f1.add(state, 'showHelpers').name('显示视锥体线框').onChange((v) => (helperGroup.visible = v));
f1.add(state, 'autoColorMatch').name('自动色彩匹配（跨相机）').onChange((v) => colorMatcher.setEnabled(v));
f1.add(state, 'adaptiveBackground').name('在线自适应背景更新').onChange((v) => (streamMgr.adaptiveBackgroundEnabled = v));

const tuneState = {
  selectedId: 'cam_fixed_01',
  posX: 0, posY: 8, posZ: 10,
  yawDeg: 0, pitchDeg: 0, rollDeg: 0,
  fovY: 45, near: 0.5, far: 60,
  k1: 0, k2: 0,
  brightness: 0, contrast: 1, saturation: 1,
  exportJson: () => exportUpdatedParkJson()
};

const fTune = gui.addFolder('练习 2 & 4：相机微调与 JSON 导出');
let camSelectCtrl = fTune
  .add(tuneState, 'selectedId', ['cam_fixed_01'])
  .name('选中相机')
  .onChange((id) => selectActiveCamera(id));
const posXCtrl = fTune.add(tuneState, 'posX', -40, 40, 0.1).name('位置 X').onChange(applyGuiToSelectedCam);
const posYCtrl = fTune.add(tuneState, 'posY', 0.2, 40, 0.1).name('位置 Y').onChange(applyGuiToSelectedCam);
const posZCtrl = fTune.add(tuneState, 'posZ', -40, 40, 0.1).name('位置 Z').onChange(applyGuiToSelectedCam);
const nearCtrl = fTune.add(tuneState, 'near', 0.1, 10, 0.1).name('近裁剪 Near').onChange(applyGuiToSelectedCam);
const farCtrl = fTune.add(tuneState, 'far', 5, 200, 1).name('远视距 Far').onChange(applyGuiToSelectedCam);
const tuneCtrls = [
  posXCtrl,
  posYCtrl,
  posZCtrl,
  fTune.add(tuneState, 'yawDeg', -180, 180, 0.5).name('水平角 Yaw(°)').onChange(applyGuiToSelectedCam),
  fTune.add(tuneState, 'pitchDeg', -89, 89, 0.5).name('俯仰角 Pitch(°)').onChange(applyGuiToSelectedCam),
  fTune.add(tuneState, 'rollDeg', -45, 45, 0.5).name('滚转角 Roll(°)').onChange(applyGuiToSelectedCam),
  fTune.add(tuneState, 'fovY', 10, 100, 0.5).name('视场角 FOV(°)').onChange(applyGuiToSelectedCam),
  nearCtrl,
  farCtrl,
  fTune.add(tuneState, 'k1', -0.6, 0.6, 0.01).name('径向畸变 k1').onChange(applyGuiToSelectedCam),
  fTune.add(tuneState, 'k2', -0.3, 0.3, 0.01).name('径向畸变 k2').onChange(applyGuiToSelectedCam),
  fTune.add(tuneState, 'brightness', -0.4, 0.4, 0.02).name('画面亮度').onChange(applyGuiToSelectedCam),
  fTune.add(tuneState, 'contrast', 0.5, 1.8, 0.05).name('画面对比度').onChange(applyGuiToSelectedCam),
  fTune.add(tuneState, 'saturation', 0.0, 2.0, 0.05).name('画面饱和度').onChange(applyGuiToSelectedCam)
];
fTune.add(tuneState, 'exportJson').name('一键导出 park_cameras.json');

function syncTuneRangesToScene() {
  const box = new THREE.Box3().setFromObject(activeParkModel);
  const size = box.isEmpty() ? new THREE.Vector3(40, 20, 40) : box.getSize(new THREE.Vector3());
  const center = box.isEmpty() ? new THREE.Vector3() : box.getCenter(new THREE.Vector3());
  const span = Math.max(size.x, size.y, size.z, 35);
  const half = Math.max(40, Math.ceil(span * 1.2));
  posXCtrl.min(Math.floor(center.x - half)).max(Math.ceil(center.x + half));
  posZCtrl.min(Math.floor(center.z - half)).max(Math.ceil(center.z + half));
  posYCtrl.min(0.2).max(Math.max(40, Math.ceil(box.max.y + span * 0.6)));
  farCtrl.min(10).max(Math.max(200, Math.ceil(span * 3.0)));
}

function refreshTuneCameraOptions() {
  const ids = scheduler.logicalCameras.map((c) => c.id);
  if (!ids.length) return;
  camSelectCtrl = camSelectCtrl.options(ids).onChange((id) => selectActiveCamera(id));
  if (!ids.includes(tuneState.selectedId)) tuneState.selectedId = ids[0];
  camSelectCtrl.updateDisplay();
  loadSelectedCamToGui();
}

function loadSelectedCamToGui() {
  const item = scheduler.getCameraById(tuneState.selectedId);
  if (!item) return;
  const e = new THREE.Euler().setFromQuaternion(item.camera.quaternion, 'YXZ');
  tuneState.posX = +item.camera.position.x.toFixed(2);
  tuneState.posY = +item.camera.position.y.toFixed(2);
  tuneState.posZ = +item.camera.position.z.toFixed(2);
  tuneState.pitchDeg = +THREE.MathUtils.radToDeg(e.x).toFixed(1);
  tuneState.yawDeg = +THREE.MathUtils.radToDeg(e.y).toFixed(1);
  tuneState.rollDeg = +THREE.MathUtils.radToDeg(e.z).toFixed(1);
  tuneState.fovY = +(item.intrinsics.fovY || 45).toFixed(1);
  tuneState.near = +(item.intrinsics.near || item.camera.near || 0.5).toFixed(2);
  tuneState.far = +(item.intrinsics.far || item.camera.far || 60).toFixed(1);
  tuneState.k1 = item.distortion.k1 || 0;
  tuneState.k2 = item.distortion.k2 || 0;
  tuneState.brightness = item.colorAdjust.brightness ?? 0;
  tuneState.contrast = item.colorAdjust.contrast ?? 1;
  tuneState.saturation = item.colorAdjust.saturation ?? 1;
  tuneCtrls.forEach((c) => c.updateDisplay());
}

function applyGuiToSelectedCam() {
  const item = scheduler.getCameraById(tuneState.selectedId);
  if (!item) return;

  item.camera.position.set(tuneState.posX, tuneState.posY, tuneState.posZ);
  item.camera.rotation.set(
    THREE.MathUtils.degToRad(tuneState.pitchDeg),
    THREE.MathUtils.degToRad(tuneState.yawDeg),
    THREE.MathUtils.degToRad(tuneState.rollDeg),
    'YXZ'
  );

  const fovRad = THREE.MathUtils.degToRad(tuneState.fovY);
  const fy = (item.intrinsics.height * 0.5) / Math.tan(fovRad * 0.5);
  item.intrinsics.fovY = tuneState.fovY;
  item.intrinsics.fx = fy;
  item.intrinsics.fy = fy;
  item.intrinsics.near = tuneState.near;
  item.intrinsics.far = tuneState.far;
  syncDepthCameraFromIntrinsics(item.camera, item.intrinsics);

  item.distortion.k1 = tuneState.k1;
  item.distortion.k2 = tuneState.k2;
  item.colorAdjust.brightness = tuneState.brightness;
  item.colorAdjust.contrast = tuneState.contrast;
  item.colorAdjust.saturation = tuneState.saturation;

  scheduler.refreshCameraBounds(item);
  if (item.ptzController) {
    item.ptzController.syncBaseFromCamera(item.intrinsics, item.distortion);
  }
  bboxProjectors.get(item.id)?.setCalibration(item.intrinsics, item.distortion);

  const slot = scheduler.getSlotIndexById(item.id);
  if (slot >= 0) {
    projectorMgr.setCalibration(slot, item.intrinsics, item.distortion, item.colorAdjust, item.colorGain);
    projectorMgr.renderSingleDepthMap(renderer, slot, hiddenInDepthPass);
  }
}

function exportUpdatedParkJson() {
  const out = {
    schemaVersion: '3.0.0',
    scene: currentConfig?.scene || { coordinateSystem: 'threejs-y-up', unit: 'meter' },
    cameras: scheduler.logicalCameras.map((item) => {
      let matrixWorld;
      let intrOut = item.intrinsics;
      let distOut = item.distortion;
      if (item.ptzController) {
        matrixWorld = item.ptzController.getBaseMatrixWorld();
        intrOut = item.ptzController.baseIntrinsics;
        distOut = item.ptzController.baseDistortion;
      } else {
        item.camera.updateMatrixWorld(true);
        matrixWorld = item.camera.matrixWorld;
      }
      const e = matrixWorld.elements;
      const rowMajor = [
        e[0], e[4], e[8], e[12],
        e[1], e[5], e[9], e[13],
        e[2], e[6], e[10], e[14],
        e[3], e[7], e[11], e[15]
      ].map((v) => +v.toFixed(6));

      return {
        ...(item.rawConfig || {}),
        id: item.id,
        name: item.name,
        type: item.type,
        enabled: item.enabled !== false,
        intrinsics: intrOut,
        distortion: distOut,
        colorAdjust: item.colorAdjust,
        extrinsics: { matrixWorldRowMajor: rowMajor }
      };
    })
  };

  const blob = new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'park_cameras.json';
  a.click();
  URL.revokeObjectURL(url);
}

// 挂载 Web 端 2D/3D 联合标定弹窗
mountWebCalibratorModal({
  getSelectedCamera: () => scheduler.getCameraById(tuneState.selectedId) || scheduler.logicalCameras[0],
  getCaptureSource: (camId) => streamMgr.getCaptureSource(camId),
  getPoints3D: () => pointPicker.points,
  onIntrinsicsResize(camItem, w, h) {
    const sx = w / (camItem.intrinsics.width || w);
    const sy = h / (camItem.intrinsics.height || h);
    camItem.intrinsics.width = w;
    camItem.intrinsics.height = h;
    camItem.intrinsics.fx *= sx;
    camItem.intrinsics.fy *= sy;
    camItem.intrinsics.cx *= sx;
    camItem.intrinsics.cy *= sy;
    syncDepthCameraFromIntrinsics(camItem.camera, camItem.intrinsics);
    bboxProjectors.get(camItem.id)?.setCalibration(camItem.intrinsics, camItem.distortion);
  },
  onApplyCalibration(camItem, result) {
    camItem.camera.position.copy(result.position);
    camItem.camera.quaternion.copy(result.quaternion);
    camItem.camera.updateMatrixWorld(true);

    scheduler.refreshCameraBounds(camItem);
    if (camItem.ptzController) {
      camItem.ptzController.syncBaseFromCamera(camItem.intrinsics, camItem.distortion);
    }
    bboxProjectors.get(camItem.id)?.setCalibration(camItem.intrinsics, camItem.distortion);
    loadSelectedCamToGui();

    const slot = scheduler.getSlotIndexById(camItem.id);
    if (slot >= 0) {
      projectorMgr.renderSingleDepthMap(renderer, slot, hiddenInDepthPass);
    }
    updateStatusBar(`[${camItem.id}] Web PnP 标定完成 (${result.reprojectionErrorPx} px)`);
  }
});

// 文件夹 3：球机 PTZ 巡航与变焦（练习 3）
const f3 = gui.addFolder('练习 3：球机 PTZ 巡航与光学变焦');
f3.add(state, 'ptzAutoPatrol').name('开启球机自动巡航(含变焦)');
f3.add(state, 'ptzLatencyMs', 0, 1000, 50).name('视频延迟补偿(ms)').onChange((v) => {
  if (ptzItem?.ptzController) ptzItem.ptzController.videoLatencyMs = v;
});

// 文件夹 4：大园区调度与 AI 业务闭环（练习 5 & 6）
const f7 = gui.addFolder('练习 7：实时 AI 流');
f7.add(aiStreamUrlField, 'url').name('AI 流地址 (ws://)');
f7.add({ toggle: () => {
  if (aiClient) {
    disposeAiClient();
    // 预设带离线轨迹时，已断开的实时时间线先留着（1 秒内自然失效），等离线轨迹读回再替换：
    // 中间若出现"无外部轨迹"的空档，主循环会临时启动纯视觉定位并卡顿数秒
    if (!currentConfig?.scene?.tracksUrl) billboardMgr.setExternalTracks(null);
    if (currentConfig) loadRecordedArtifacts(currentConfig);
    updateStatusBar(
      currentConfig?.scene?.tracksUrl || currentConfig?.scene?.maskAtlasUrl
        ? '[AI 流] 已断开，已恢复当前预设的离线轨迹与掩膜'
        : '[AI 流] 已断开'
    );
  } else {
    startAiClient(aiStreamUrlField.url.trim());
  }
} }, 'toggle').name('连接 / 断开');
f7.add(aiStreamUrlField, 'offsetMs', -500, 500, 10).name('AI 时间偏移(ms)');
const aiStatusCtrl = f7.add(aiStreamUrlField, 'status').name('状态').disable();
const aiLagCtrl = f7.add(aiStreamUrlField, 'lagMs').name('结果延迟(ms)').disable();
setInterval(() => {
  const st = aiClient?.stats;
  aiStreamUrlField.status = !aiClient
    ? '未连接'
    : st.connected
      ? `已连接 轨迹 ${st.tracksPerSec}/s 掩膜 ${st.masksPerSec}/s`
      : `重连中 (第 ${st.reconnects} 次)`;
  aiStreamUrlField.lagMs = st && Number.isFinite(st.lagMs) ? st.lagMs.toFixed(0) : '-';
  aiStatusCtrl.updateDisplay();
  aiLagCtrl.updateDisplay();
}, 500);

const f5 = gui.addFolder('练习 5 & 6：30路调度与 AI 闭环');
f5.add(state, 'stressTest30Cams').name('注入 27 路虚拟监控(共30路)').onChange((v) => {
  if (!v || scheduler.logicalCameras.length >= 30 || !scheduler.logicalCameras.length) return;
  const baseTex = scheduler.logicalCameras[0].texture;
  for (let i = 4; i <= 30; i++) {
    const cam = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 30);
    const angle = (i / 27) * Math.PI * 2;
    cam.position.set(Math.cos(angle) * 32, 9, Math.sin(angle) * 32);
    cam.lookAt(0, 2, 0);
    cam.updateMatrixWorld(true);
    scheduler.registerCamera({
      id: `cam_stress_${i}`, name: `虚拟监控 ${i}`, type: 'fixed', camera: cam, texture: baseTex,
      intrinsics: { width: 1920, height: 1080, fx: 1300, fy: 1300, cx: 960, cy: 540, fovY: 45, depthFovScale: 1.0 },
      distortion: { k1: 0, k2: 0, p1: 0, p2: 0 }
    });
  }
  scheduler.update(performance.now(), true);
  updateStatusBar();
});
f5.add(state, 'enableMockYolo').name('开启模拟 YOLO 跨镜追踪').onChange((v) => {
  yoloVisualGroup.visible = v;
  if (!v) {
    alarmBanner.style.display = 'none';
    geofence.setAlarmState(false);
  }
});
f5.add(state, 'enableGeofenceAlarm').name('开启电子围栏越界检测').onChange((v) => {
  geofence.enabled = v;
  if (!v) {
    alarmBanner.style.display = 'none';
    geofence.setAlarmState(false);
  }
});
f5.add(state, 'showGeofence').name('显示 3D 电子围栏光墙').onChange((v) => {
  geofence.group.visible = v;
});

// ==========================================
// 7. 主渲染循环
// ==========================================
const clock = new THREE.Clock();
let frameCount = 0;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  const elapsed = clock.getElapsedTime();
  frameCount++;

  if (flyAnim) {
    const t = Math.min(1, (now - flyAnim.startMs) / flyAnim.durationMs);
    const e = 1 - Math.pow(1 - t, 3);
    mainCamera.position.lerpVectors(flyAnim.fromPos, flyAnim.toPos, e);
    controls.target.lerpVectors(flyAnim.fromTarget, flyAnim.toTarget, e);
    mainCamera.fov = THREE.MathUtils.lerp(flyAnim.fromFov, flyAnim.toFov, e);
    mainCamera.updateProjectionMatrix();
    if (t >= 1) flyAnim = null;
  }

  controls.update();
  if (evalPoseLock) {
    mainCamera.position.copy(evalPoseLock.position);
    mainCamera.quaternion.copy(evalPoseLock.quaternion);
    mainCamera.updateMatrixWorld(true);
  }
  streamMgr.update(elapsed, now);
  billboardMgr.aiTimeOffsetSec = aiStreamUrlField.offsetMs / 1000;
  if (aiClient) {
    aiClient.tick(now, streamMgr.getMasterFrameClock(aiClient.timeline.clock, now));
  }
  if (state.foregroundMode === 'billboard') {
    billboardMgr.update(now, scheduler.logicalCameras, bboxProjectors, streamMgr, mainCamera);
    badges.update(billboardMgr.tracks, { rings: true });
  } else if (state.foregroundMode === 'avatar3d') {
    // 外部真值轨迹，或无外部轨迹时（Blender / EPFL 实景）由视觉检测器提供实时落脚点
    let tracks = billboardMgr.updateTracks(now, scheduler.logicalCameras, bboxProjectors, streamMgr);
    if (!billboardMgr.hasExternalTracks) tracks = tracks.map((tr, idx) => ({ ...tr, id: idx + 1, cls: 'person' }));
    avatarMgr.update(dt, now, tracks);
    badges.update(tracks, { rings: true });
  }

  // A. 视线焦点感知动态调度（仅槽位变更时重绘深度图，并联动流媒体休眠/恢复）
  if (scheduler.update(now)) updateStatusBar();
  colorMatcher.update(renderer, scheduler.slotMap, streamMgr, now);
  if (state.foregroundMode === 'freeview' || state.foregroundMode === 'hybrid') {
    // 自由视点融合依赖槽位与相机一一对应，须在调度器刷新槽位之后执行
    billboardMgr.syncMaskClock(now, streamMgr);
    let tracks;
    if (billboardMgr.hasExternalTracks) {
      // updateTracks 同时负责把 AI 掩膜视频时钟对齐到主 MP4，须先于 prepare 使用掩膜
      tracks = billboardMgr.updateTracks(now, scheduler.logicalCameras, bboxProjectors, streamMgr);
      freeViewMgr.prepare(renderer, scheduler.slotMap, streamMgr, billboardMgr);
    } else {
      freeViewMgr.prepare(renderer, scheduler.slotMap, streamMgr, billboardMgr);
      tracks = occupancyLocator.update(renderer, now, () =>
        billboardMgr.detectFootObservations(scheduler.logicalCameras, bboxProjectors, streamMgr)
      );
    }
    const hybrid = state.foregroundMode === 'hybrid';
    const placed = freeViewMgr.update(tracks, scheduler.slotMap, mainCamera, now, hybrid ? { avatarTakeoverDeg: state.avatarTakeoverDeg } : {});
    if (hybrid) avatarMgr.update(dt, now, placed, (tr) => 1 - (freeViewMgr.videoWeights.get(tr.id) ?? 0));
    badges.update(placed, { rings: false });
  }
  if (frameCount % 30 === 0) {
    streamMgr.syncActiveCameras(scheduler.activeIds, now);
  }

  // B. 球机 PTZ 巡航（含 Pan + 光学变焦 Zoom 联动内参与畸变）
  if (ptzItem?.ptzController) {
    if (state.ptzAutoPatrol && frameCount % 6 === 0) {
      ptzItem.ptzController.pushOnvifData({
        pan: Math.sin(elapsed * 0.55) * 0.8,
        tilt: Math.sin(elapsed * 0.3) * 0.2,
        zoom: (Math.sin(elapsed * 0.4) + 1) * 0.35
      });
    }
    const ptzUpdate = ptzItem.ptzController.update(dt);
    if (ptzUpdate) {
      ptzItem.helper.update();
      ptzItem.intrinsics = ptzUpdate.intrinsics;
      ptzItem.distortion = ptzUpdate.distortion;
      if (frameCount % 12 === 0) {
        scheduler.refreshCameraBounds(ptzItem);
      }
      bboxProjectors.get(ptzItem.id)?.setCalibration(ptzUpdate.intrinsics, ptzUpdate.distortion);
      const slot = scheduler.getSlotIndexById(ptzItem.id);
      if (slot >= 0) {
        projectorMgr.setCalibration(slot, ptzUpdate.intrinsics, ptzUpdate.distortion, ptzItem.colorAdjust, ptzItem.colorGain);
        if (frameCount % 2 === 0) {
          projectorMgr.renderSingleDepthMap(renderer, slot, hiddenInDepthPass);
        }
      }
    }
  }

  // C. YOLO 2D 反投影（3D 地形网格求交） + 卡尔曼滤波与匈牙利跨镜追踪 + 电子围栏告警（练习 6）
  if (state.enableMockYolo && frameCount % 3 === 0) {
    const detMap = generateMockYoloDetections(elapsed, scheduler.logicalCameras);
    const observations = [];
    for (const [camId, dets] of detMap.entries()) {
      const proj = bboxProjectors.get(camId);
      if (!proj) continue;
      for (const d of dets) {
        const hit = proj.projectToScene(d.bbox, 0);
        if (hit) {
          observations.push({
            camId,
            localTrackId: d.trackId,
            cls: d.cls,
            x: hit.x,
            y: hit.y,
            z: hit.z,
            distToCam: hit.distanceTo(proj.camera.position)
          });
        }
      }
    }
    const tracks = tracker3D.update(observations, now);
    const alarmIds = targetVisualMgr.updateTargets(tracks, geofence);
    const hasAlarm = alarmIds.length > 0;
    geofence.setAlarmState(hasAlarm);
    alarmBanner.style.display = hasAlarm ? 'block' : 'none';
    if (hasAlarm) {
      alarmBanner.textContent = `电子围栏越界告警：目标 ID #${alarmIds.join(', #')} 闯入核心禁区！`;
    }
  }

  if (pipPanel?.classList.contains('open') && pipCtx && frameCount % 4 === 0) {
    const camId = streamCamSelect.value || tuneState.selectedId;
    const src = streamMgr.getCaptureSource(camId);
    if (src) {
      fitPipCanvas(src);
      pipCtx.drawImage(src, 0, 0, pipCanvas.width, pipCanvas.height);
    }
    const vid = streamMgr.getVideoElement(camId);
    if (vid && Number.isFinite(vid.duration) && vid.duration > 0) {
      if (pipSeek) pipSeek.value = ((vid.currentTime / vid.duration) * 100).toFixed(1);
      if (pipTimeEl) pipTimeEl.textContent = `${vid.currentTime.toFixed(1)}/${vid.duration.toFixed(1)}s`;
      if (pipPlayBtn) pipPlayBtn.textContent = vid.paused ? '播放' : '暂停';
    } else if (pipTimeEl) {
      pipTimeEl.textContent = '实时流';
    }
  }

  if (evalCapture && evalCapture.due(now)) {
    const job = evalCapture;
    evalCapture = null;
    const restore = job.probe ? applyCoverageProbe() : null;
    renderer.render(scene, mainCamera);
    restore?.();
    job.resolve({
      png: renderer.domElement.toDataURL('image/png'),
      width: renderer.domElement.width,
      height: renderer.domElement.height,
      camTimes: readSlotMediaTimes()
    });
    if (job.probe) renderer.render(scene, mainCamera);
    return;
  }

  renderer.render(scene, mainCamera);
}

// ==========================================
// 9. 开发态自动化接口（window.__fusion）：供 tools/eval 留出相机量化评估脚本驱动，生产构建不注册
// ==========================================
let evalPoseLock = null;
let evalCapture = null;
const coverageProbeTex = new THREE.DataTexture(new Uint8Array([255, 0, 255, 255]), 1, 1);
coverageProbeTex.needsUpdate = true;

/**
 * 各激活槽位视频当前已呈现帧的媒体时间（秒）；没有 requestVideoFrameCallback 时退回 currentTime
 */
function readSlotMediaTimes() {
  const times = {};
  for (const item of scheduler.slotMap) {
    const vid = streamMgr.getVideoElement(item.id);
    if (!vid) continue;
    times[item.id] = { mediaTime: vid._mediaTime ?? vid.currentTime, paused: vid.paused };
  }
  return times;
}

/**
 * 覆盖度探针：把所有槽位的投影纹理临时换成纯品红并关闭调色，渲染结果中纯品红的像素即"被视频投影完全覆盖"。
 * 返回恢复函数
 */
function applyCoverageProbe() {
  const u = projectorMgr.sharedUniforms;
  const saved = {
    tex: u.uVideoTex.value.slice(),
    isVideo: u.uIsVideoTex.value.slice(),
    adjust: u.uColorAdjust.value.map((v) => v.clone()),
    gain: u.uColorGain.value.map((v) => v.clone()),
    opacity: u.uOpacity.value
  };
  for (let i = 0; i < MAX_CAMS; i++) {
    u.uVideoTex.value[i] = coverageProbeTex;
    u.uIsVideoTex.value[i] = 0.0;
    u.uColorAdjust.value[i].set(0, 1, 1, 0);
    u.uColorGain.value[i].set(1, 1, 1);
  }
  u.uOpacity.value = 1.0;
  return () => {
    for (let i = 0; i < MAX_CAMS; i++) {
      u.uVideoTex.value[i] = saved.tex[i];
      u.uIsVideoTex.value[i] = saved.isVideo[i];
      u.uColorAdjust.value[i].copy(saved.adjust[i]);
      u.uColorGain.value[i].copy(saved.gain[i]);
    }
    u.uOpacity.value = saved.opacity;
  };
}

if (import.meta.env.DEV) {
  window.__fusion = {
    /** 相机池清单（含内参与畸变，评估脚本据此判断能否与原始画面逐像素对齐） */
    cameras: () =>
      scheduler.logicalCameras.map((item) => ({
        id: item.id,
        enabled: item.enabled !== false,
        intrinsics: { ...item.intrinsics },
        distortion: { ...item.distortion }
      })),
    /** 各相机流是否处于"正在播放且带静态底图"的可用状态，以及外部轨迹是否就绪 */
    status: () => ({
      slots: scheduler.slotMap.map((item) => item.id),
      live: Object.fromEntries(
        scheduler.logicalCameras.map((item) => {
          const pair = streamMgr.getLiveForegroundPair(item.id);
          return [item.id, !!(pair && pair.bgTexture && pair.videoEl.readyState >= 2)];
        })
      ),
      externalTracks: billboardMgr.hasExternalTracks,
      foregroundMode: state.foregroundMode
    }),
    setCameraEnabled: (camId, enabled) => {
      scheduler.setCameraEnabled(camId, enabled);
      streamMgr.syncActiveCameras(scheduler.activeIds, performance.now());
    },
    setForegroundMode: (mode) => applyForegroundMode(mode),
    /** 把主观察相机锁定到指定监控相机的位姿与视场角（绕过轨道控制器，保留滚转角） */
    lockPoseToCamera: (camId) => {
      const item = scheduler.getCameraById(camId);
      if (!item) return false;
      item.camera.updateMatrixWorld(true);
      evalPoseLock = {
        position: item.camera.getWorldPosition(new THREE.Vector3()),
        quaternion: item.camera.getWorldQuaternion(new THREE.Quaternion())
      };
      mainCamera.fov = item.intrinsics.fovY;
      // 沿用监控相机自身的近裁剪面：相机常嵌在墙体 / 立柱模型内部，过近的裁剪面会只看到墙体内侧
      if (item.intrinsics.near) mainCamera.near = item.intrinsics.near;
      mainCamera.updateProjectionMatrix();
      return true;
    },
    /** 隐藏 / 恢复不属于融合画面本身的叠加物（视锥线框、目标标签与光环、采点标记） */
    setOverlaysVisible: (visible) => {
      helperGroup.visible = visible;
      badges.group.visible = visible;
      pointPicker.markerGroup.visible = visible;
    },
    /**
     * 抓取主画布的一帧 PNG。
     * @param {{probe?: boolean, atMediaTime?: number}} opts probe = 覆盖度探针帧；
     *   atMediaTime = 等到各槽位视频已呈现帧的媒体时间中位数首次落入 [t, t + 0.25) 秒时再抓
     */
    capture: ({ probe = false, atMediaTime = null } = {}) =>
      new Promise((resolve) => {
        evalCapture = {
          probe,
          resolve,
          due: () => {
            if (atMediaTime === null) return true;
            const ts = Object.values(readSlotMediaTimes())
              .filter((t) => !t.paused)
              .map((t) => t.mediaTime)
              .sort((x, y) => x - y);
            if (!ts.length) return false;
            const median = ts[Math.floor(ts.length / 2)];
            return median >= atMediaTime && median < atMediaTime + 0.25;
          }
        };
      })
  };
}

animate(performance.now());

window.addEventListener('resize', () => {
  mainCamera.aspect = window.innerWidth / window.innerHeight;
  mainCamera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
