import * as THREE from 'three';
import { MAX_CAMS } from './multiProjector.js';
import { MultiCamTracker3D } from './multiCamTracker3D.js';
import { AsyncPixelReader } from './asyncPixelReader.js';
import { SCREEN_QUAD_VERT } from '../shaders/freeViewpointShaders.js';
import {
  OCCUPANCY_FRAG,
  OCCUPANCY_SAMPLE_COUNT,
  OCCUPANCY_NO_GROUND,
  MAX_OCCLUDERS
} from '../shaders/occupancyShaders.js';

const PASS_INTERVAL_MS = 100;
// 两路相机交汇出的占据斑沿视线拉长，同一个人常出现 2~3 个相距 0.5~0.6 米的峰：定位用的 NMS 半径比算法默认值更大
const PEAK_NMS_RADIUS = 0.75;
// 占地大的目标（AGV、托盘车）会在占据斑里出现多个相距较远的峰：按较强峰的占地面积放大抑制半径
const BIG_PEAK_BASE_RADIUS = 0.35;
const BIG_PEAK_RADIUS_PER_SQRT_AREA = 0.45;
// 已稳定的轨迹附近（该距离内）只允许最近的一个占据峰认领它，其余的是同一人的副峰 / 幻影，不另起新轨迹
const MATURE_HITS = 5;
const DUPLICATE_RADIUS = 1.0;
const TRACK_VISIBLE_MS = 300;
const SAMPLE_BASE_HEIGHT = 0.15;
const SAMPLE_STEP = 0.25;
const SMOOTH_LERP = 0.25;
// 占地面积过小，或既矮又不够大的峰是抠像噪点（占地大的矮目标如 AGV 予以保留）
const MIN_PEAK_AREA = 0.12;
const MIN_PEAK_HEIGHT_COUNT = 3;
const LOW_PEAK_MIN_AREA = 0.4;

/**
 * 纯算法：从占据度读回数据中提取地面峰值
 * @param {Uint8Array} data RGBA（R = 占据度，G = 看见的相机数 / MAX_CAMS，B = 连续被占据层数 / 8），第 0 行即读回的首行
 * @param {number} cols
 * @param {number} rows
 * @param {{cellSize:number, threshold?:number, nmsRadius?:number, refineRadius?:number, maxPeaks?:number}} opts
 * @returns {Array<{col:number, row:number, score:number, nCams:number, heightCount:number, area:number}>}
 *   col / row 为小数网格索引（整数 = 单元中心）
 */
export function extractOccupancyPeaks(data, cols, rows, opts) {
  const { cellSize, threshold = 0.5, nmsRadius = 0.5, refineRadius = 0.25, maxPeaks = 24 } = opts;

  const smooth = new Float32Array(cols * rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let sum = 0;
      let n = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= rows) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const cc = c + dc;
          if (cc < 0 || cc >= cols) continue;
          sum += data[(rr * cols + cc) * 4];
          n++;
        }
      }
      smooth[r * cols + c] = sum / n / 255;
    }
  }

  const candidates = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = smooth[r * cols + c];
      if (v < threshold) continue;
      let isMax = true;
      for (let dr = -1; dr <= 1 && isMax; dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= rows) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const cc = c + dc;
          if (cc < 0 || cc >= cols || (dr === 0 && dc === 0)) continue;
          if (smooth[rr * cols + cc] > v) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) candidates.push({ col: c, row: r, value: v });
    }
  }
  candidates.sort((a, b) => b.value - a.value);

  const nmsCells = nmsRadius / cellSize;
  const kept = [];
  for (const cand of candidates) {
    if (kept.length >= maxPeaks) break;
    if (kept.every((k) => Math.hypot(k.col - cand.col, k.row - cand.row) >= nmsCells)) kept.push(cand);
  }

  const refineCells = refineRadius / cellSize;
  const areaCells = 1.0 / cellSize;
  return kept.map((k) => {
    let wSum = 0;
    let cSum = 0;
    let rSum = 0;
    let maxB = 0;
    const rMin = Math.max(0, Math.floor(k.row - refineCells));
    const rMax = Math.min(rows - 1, Math.ceil(k.row + refineCells));
    const cMin = Math.max(0, Math.floor(k.col - refineCells));
    const cMax = Math.min(cols - 1, Math.ceil(k.col + refineCells));
    for (let r = rMin; r <= rMax; r++) {
      for (let c = cMin; c <= cMax; c++) {
        if (Math.hypot(c - k.col, r - k.row) > refineCells) continue;
        maxB = Math.max(maxB, data[(r * cols + c) * 4 + 2]);
        const v = smooth[r * cols + c];
        if (v < threshold) continue;
        wSum += v;
        cSum += v * c;
        rSum += v * r;
      }
    }
    const col = wSum > 0 ? cSum / wSum : k.col;
    const row = wSum > 0 ? rSum / wSum : k.row;

    let areaCount = 0;
    const aRMin = Math.max(0, Math.floor(row - areaCells));
    const aRMax = Math.min(rows - 1, Math.ceil(row + areaCells));
    const aCMin = Math.max(0, Math.floor(col - areaCells));
    const aCMax = Math.min(cols - 1, Math.ceil(col + areaCells));
    for (let r = aRMin; r <= aRMax; r++) {
      for (let c = aCMin; c <= aCMax; c++) {
        if (Math.hypot(c - col, r - row) <= areaCells && smooth[r * cols + c] >= threshold) areaCount++;
      }
    }

    return {
      col,
      row,
      score: k.value,
      nCams: Math.round((data[(k.row * cols + k.col) * 4 + 1] / 255) * MAX_CAMS),
      heightCount: Math.round((maxB / 255) * OCCUPANCY_SAMPLE_COUNT),
      area: areaCount * cellSize * cellSize
    };
  });
}

/**
 * 纯算法：同帧贪心射线排他去幻影（Greedy Ray Explain-Away）
 * 按多相机支持数与占据分从高到低确认真实目标；若后续弱峰的相机视线穿过前方已确认目标的躯干柱体，
 * 扣除被遮挡相机后剩余独立支持相机数不足 2 路（且附近无成熟轨迹背书），则判定为多视线交叉幻影峰并剔除。
 * @param {Array<{col:number, row:number, score:number, nCams:number, heightCount:number, area:number}>} peaks
 * @param {Array<{x:number, y:number, z:number, canSee?:(wx:number, wy:number, wz:number)=>boolean}>} camViews
 * @param {(col:number, row:number)=>{x:number, y:number, z:number}} cellToWorldFn
 * @param {Array<{x:number, y:number, z:number, radius:number, height:number}>} [matureBlockers=[]]
 */
export function prunePhantomPeaks(peaks, camViews, cellToWorldFn, matureBlockers = []) {
  if (!peaks.length || !camViews.length) return peaks;

  const ordered = [...peaks].sort((a, b) => b.nCams * 0.35 + b.score - (a.nCams * 0.35 + a.score));
  const blockers = matureBlockers.map((b) => ({ ...b }));
  const kept = [];

  for (const peak of ordered) {
    const { x, y, z } = cellToWorldFn(peak.col, peak.row);
    const height = THREE.MathUtils.clamp(
      SAMPLE_BASE_HEIGHT + SAMPLE_STEP * (peak.heightCount - 1) + SAMPLE_STEP * 0.5,
      0.3,
      2.1
    );
    const radius =
      peak.heightCount * SAMPLE_STEP >= 1.2
        ? 0.32
        : THREE.MathUtils.clamp(Math.sqrt(peak.area / Math.PI), 0.28, 0.9);
    const midY = y + height * 0.5;

    const nearMature = matureBlockers.some((m) => Math.hypot(m.x - x, m.z - z) < 0.7);
    if (!nearMature && blockers.length > 0) {
      let blockedCams = 0;
      for (const cam of camViews) {
        if (cam.canSee && !cam.canSee(x, midY, z)) continue;
        const dx = x - cam.x;
        const dz = z - cam.z;
        const len2 = dx * dx + dz * dz;
        if (len2 < 1e-6) continue;
        const len = Math.sqrt(len2);

        let rayBlocked = false;
        for (const b of blockers) {
          const s = ((b.x - cam.x) * dx + (b.z - cam.z) * dz) / len2;
          if (s <= 0.02) continue;
          const behindDist = (1 - s) * len;
          if (behindDist <= Math.max(b.radius + 0.55, 0.85)) continue;
          const gap = Math.hypot(cam.x + dx * s - b.x, cam.z + dz * s - b.z);
          if (gap > b.radius + 0.14) continue;
          const yAt = cam.y + (midY - cam.y) * s;
          if (yAt < b.y - 0.05 || yAt > b.y + b.height + 0.1) continue;
          rayBlocked = true;
          break;
        }
        if (rayBlocked) blockedCams++;
      }
      if (blockedCams > 0 && peak.nCams - blockedCams < 2) {
        continue;
      }
    }

    kept.push(peak);
    blockers.push({ x, y, z, radius, height });
  }
  return kept;
}

/**
 * 在线多视角占据度定位：每 100 ms 在地面网格上渲染一遍"各相机前景支持度的一票否决占据图"，
 * 经 WebGL2 PBO 异步无阻塞读回、射线排他去幻影后提取落脚点观测，再经卡尔曼 + 匈牙利跟踪赋予稳定 ID。
 */
export class OccupancyLocator {
  /**
   * @param {import('./groundGrid.js').GroundGrid} groundGrid
   * @param {object} matteUniforms 来自 FreeViewpointFusion.matteUniforms 的共享 uniform 引用
   */
  constructor(groundGrid, matteUniforms) {
    this._grid = groundGrid;
    this._matteUniforms = matteUniforms;
    this._liveOn = matteUniforms.uLiveOn;
    this._occluderVecs = Array.from({ length: MAX_OCCLUDERS }, () => new THREE.Vector4());
    this._occluderHeights = new Array(MAX_OCCLUDERS).fill(0);
    this._material = new THREE.ShaderMaterial({
      vertexShader: SCREEN_QUAD_VERT,
      fragmentShader: OCCUPANCY_FRAG,
      uniforms: {
        uProjCamPos: { value: Array.from({ length: MAX_CAMS }, () => new THREE.Vector3()) },
        ...matteUniforms,
        uOccluders: { value: this._occluderVecs },
        uOccluderHeights: { value: this._occluderHeights },
        uOccluderCount: { value: 0 },
        uHeightTex: { value: null },
        uGridOrigin: { value: groundGrid.origin },
        uGridSize: { value: groundGrid.size }
      },
      depthTest: false,
      depthWrite: false
    });
    this._quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this._material);
    this._quad.frustumCulled = false;
    this._quadScene = new THREE.Scene();
    this._quadScene.add(this._quad);
    this._quadCam = new THREE.Camera();

    this._target = null;
    this._pixels = null;
    this._asyncReader = new AsyncPixelReader();
    this._gridStamp = null;
    this._tracker = new MultiCamTracker3D({ personThreshold: 0.9, maxAgeMs: 600 });
    this._lastPassMs = -Infinity;
    this._obsCounter = 0;
    this._infoOfTrack = new Map(); // 全局 id -> 最近一次匹配到的观测信息 { height, width, claimsPixels }
    this._smoothed = new Map(); // 全局 id -> { height, width }
    this._tracks = [];
    this._tmpView = new THREE.Vector4();

    /** 最近一次通道结果，仅供调试输出 */
    this.lastPeaks = [];
    this.lastFootObservations = [];
  }

  clear() {
    this._tracker = new MultiCamTracker3D({ personThreshold: 0.9, maxAgeMs: 600 });
    this._asyncReader.dispose();
    this._lastPassMs = -Infinity;
    this._infoOfTrack.clear();
    this._smoothed.clear();
    this._tracks = [];
    this.lastPeaks = [];
    this.lastFootObservations = [];
  }

  _syncTarget() {
    const g = this._grid;
    if (this._target && this._target.width === g.cols && this._target.height === g.rows && this._gridStamp === g.heightTexture) return;
    this._target?.dispose();
    this._asyncReader.dispose();
    this._target = new THREE.WebGLRenderTarget(g.cols, g.rows, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      generateMipmaps: false
    });
    this._pixels = new Uint8Array(g.cols * g.rows * 4);
    this._gridStamp = g.heightTexture;
    this._material.uniforms.uHeightTex.value = g.heightTexture;
  }

  _collectMatureBlockers() {
    const list = [];
    for (const track of this._tracker.tracks.values()) {
      if (track.hits < MATURE_HITS) continue;
      const info = this._smoothed.get(track.globalId) || this._infoOfTrack.get(track.globalId);
      if (!info || !info.claimsPixels) continue;
      list.push({
        x: track.x,
        y: track.y,
        z: track.z,
        radius: THREE.MathUtils.clamp(info.width * 0.5, 0.28, 0.95),
        height: info.height
      });
      if (list.length >= MAX_OCCLUDERS) break;
    }
    return list;
  }

  _uploadOccluders(blockers) {
    for (let i = 0; i < blockers.length; i++) {
      const b = blockers[i];
      this._occluderVecs[i].set(b.x, b.y, b.z, b.radius);
      this._occluderHeights[i] = b.height;
    }
    this._material.uniforms.uOccluderCount.value = blockers.length;
  }

  _buildActiveCamViews() {
    const u = this._material.uniforms;
    const activeCount = u.uActiveCams?.value ?? 0;
    const liveOn = u.uLiveOn?.value ?? [];
    const camPositions = u.uProjCamPos?.value ?? [];
    const viewMats = u.uProjViewMatrix?.value ?? [];
    const intrs = u.uIntrinsics?.value ?? [];
    const dists = u.uDistortion?.value ?? [];
    const views = [];

    for (let i = 0; i < activeCount && i < MAX_CAMS; i++) {
      if ((liveOn[i] ?? 0) < 0.5) continue;
      const pos = camPositions[i];
      const vm = viewMats[i];
      const intr = intrs[i];
      const dist = dists[i];
      if (!pos || !vm || !intr || !dist) continue;

      views.push({
        x: pos.x,
        y: pos.y,
        z: pos.z,
        canSee: (wx, wy, wz) => {
          this._tmpView.set(wx, wy, wz, 1.0).applyMatrix4(vm);
          if (this._tmpView.z >= -0.05) return false;
          const xn = this._tmpView.x / -this._tmpView.z;
          const yn = this._tmpView.y / this._tmpView.z;
          const r2 = xn * xn + yn * yn;
          if (r2 > 2.5) return false;
          const radial = 1 + dist.x * r2 + dist.y * r2 * r2;
          const xDist = xn * radial + 2 * dist.z * xn * yn + dist.w * (r2 + 2 * xn * xn);
          const yDist = yn * radial + dist.z * (r2 + 2 * yn * yn) + 2 * dist.w * xn * yn;
          const uCoord = xDist * intr.x + intr.z;
          const vCoord = 1 - (yDist * intr.y + intr.w);
          return uCoord > 0 && uCoord < 1 && vCoord > 0 && vCoord < 1;
        }
      });
    }
    return views;
  }

  _kickPass(renderer, nowMs, matureBlockers) {
    this._syncTarget();
    this._uploadOccluders(matureBlockers);
    const g = this._grid;
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = true;
    renderer.setRenderTarget(this._target);
    renderer.render(this._quadScene, this._quadCam);
    const mode = this._asyncReader.beginRead(renderer, this._target, g.cols, g.rows, this._pixels, nowMs);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;
    return mode;
  }

  /**
   * 该世界位置所在格子是否有地面且恰好只被一路相机看见（单相机区域，占据度不可信，改用单目落脚点）
   */
  _isSingleCamCell(x, z) {
    const g = this._grid;
    const col = Math.floor((x - g.origin.x) / g.cellSize);
    const row = Math.floor((z - g.origin.y) / g.cellSize);
    if (col < 0 || col >= g.cols || row < 0 || row >= g.rows) return false;
    if (g.heights[row * g.cols + col] < OCCUPANCY_NO_GROUND * 0.5) return false;
    return Math.round((this._pixels[(row * g.cols + col) * 4 + 1] / 255) * MAX_CAMS) === 1;
  }

  _suppressBigObjectPeaks(peaks) {
    const kept = [];
    for (const peak of peaks) {
      const shadowed = kept.some((k) => {
        const radius = Math.max(PEAK_NMS_RADIUS, BIG_PEAK_BASE_RADIUS + BIG_PEAK_RADIUS_PER_SQRT_AREA * Math.sqrt(k.area));
        return Math.hypot(k.col - peak.col, k.row - peak.row) * this._grid.cellSize < radius;
      });
      if (!shadowed) kept.push(peak);
    }
    return kept;
  }

  _dropDuplicatePeaks(observations, infoByKey) {
    for (const track of this._tracker.tracks.values()) {
      if (track.hits < MATURE_HITS) continue;
      let nearest = null;
      let nearestDist = Infinity;
      const near = [];
      for (const obs of observations) {
        const d = Math.hypot(obs.x - track.x, obs.z - track.z);
        if (d >= DUPLICATE_RADIUS) continue;
        near.push(obs);
        if (d < nearestDist) {
          nearestDist = d;
          nearest = obs;
        }
      }
      for (const obs of near) {
        if (obs === nearest) continue;
        observations.splice(observations.indexOf(obs), 1);
        infoByKey.delete(`${obs.camId}:${obs.localTrackId}`);
      }
    }
  }

  _consumePixels(passMs, passRan, matureBlockers, getFootObservations) {
    const g = this._grid;
    let peaks = [];
    if (passRan && this._pixels) {
      const rawPeaks = extractOccupancyPeaks(this._pixels, g.cols, g.rows, {
        cellSize: g.cellSize,
        nmsRadius: PEAK_NMS_RADIUS
      });
      const suppressed = this._suppressBigObjectPeaks(rawPeaks);
      peaks = prunePhantomPeaks(
        suppressed,
        this._buildActiveCamViews(),
        (col, row) => {
          const { x, z } = g.cellToWorld(col, row);
          return { x, y: g.sampleHeight(col, row), z };
        },
        matureBlockers
      );
    }
    this.lastPeaks = peaks;

    const allFootObs = passRan ? getFootObservations() : [];
    const observations = [];
    const infoByKey = new Map();

    for (const peak of peaks) {
      if (peak.nCams < 2) continue;
      if (peak.area < MIN_PEAK_AREA || (peak.heightCount < MIN_PEAK_HEIGHT_COUNT && peak.area < LOW_PEAK_MIN_AREA)) continue;
      const { x, z } = g.cellToWorld(peak.col, peak.row);
      const y = g.sampleHeight(peak.col, peak.row);

      // 聚合邻近单目检测框的颜色外观特征，增强双人交叉时的匈牙利指派区分度
      let appearance = null;
      let appCount = 0;
      for (const fo of allFootObs) {
        if (!fo.appearance || Math.hypot(fo.x - x, fo.z - z) > 0.95) continue;
        if (!appearance) {
          appearance = [...fo.appearance];
          appCount = 1;
        } else {
          for (let k = 0; k < appearance.length; k++) appearance[k] += fo.appearance[k];
          appCount++;
        }
      }
      if (appearance && appCount > 1) {
        for (let k = 0; k < appearance.length; k++) appearance[k] /= appCount;
      }

      const localTrackId = this._obsCounter++;
      observations.push({ camId: 'occ', localTrackId, cls: 'target', x, y, z, distToCam: 1, appearance });
      infoByKey.set(`occ:${localTrackId}`, {
        height: THREE.MathUtils.clamp(
          SAMPLE_BASE_HEIGHT + SAMPLE_STEP * (peak.heightCount - 1) + SAMPLE_STEP * 0.5,
          0.3,
          2.1
        ),
        width:
          peak.heightCount * SAMPLE_STEP >= 1.2
            ? 0.6
            : THREE.MathUtils.clamp(2 * Math.sqrt(peak.area / Math.PI), 0.5, 2.0),
        claimsPixels: true
      });
    }

    this._dropDuplicatePeaks(observations, infoByKey);

    this.lastFootObservations = [];
    if (passRan) {
      for (const obs of allFootObs) {
        if (!this._isSingleCamCell(obs.x, obs.z)) continue;
        const localTrackId = this._obsCounter++;
        observations.push({
          camId: obs.camId,
          localTrackId,
          cls: 'target',
          x: obs.x,
          y: obs.y,
          z: obs.z,
          distToCam: obs.distToCam,
          appearance: obs.appearance || null
        });
        infoByKey.set(`${obs.camId}:${localTrackId}`, { height: obs.height, width: obs.width, claimsPixels: false });
        this.lastFootObservations.push(obs);
      }
    }

    const snapshots = this._tracker.update(observations, passMs);
    const newInfo = new Map();
    for (const [key, info] of infoByKey) {
      const gid = this._tracker.localToGlobal.get(key);
      if (gid === undefined) continue;
      // 同一目标既有占据度峰又有落脚点观测时以占据度为准
      if (!newInfo.has(gid) || info.claimsPixels) newInfo.set(gid, info);
    }
    for (const [gid, info] of newInfo) this._infoOfTrack.set(gid, info);

    const alive = new Set(snapshots.map((s) => s.globalId));
    for (const id of this._infoOfTrack.keys()) if (!alive.has(id)) this._infoOfTrack.delete(id);
    for (const id of this._smoothed.keys()) if (!alive.has(id)) this._smoothed.delete(id);

    this._tracks = [];
    for (const snap of snapshots) {
      if (passMs - snap.lastSeen > TRACK_VISIBLE_MS) continue;
      const info = this._infoOfTrack.get(snap.globalId);
      if (!info) continue;

      const prev = this._smoothed.get(snap.globalId);
      const smoothed = prev
        ? { height: prev.height + (info.height - prev.height) * SMOOTH_LERP, width: prev.width + (info.width - prev.width) * SMOOTH_LERP }
        : { height: info.height, width: info.width };
      this._smoothed.set(snap.globalId, smoothed);

      this._tracks.push({
        id: snap.globalId,
        cls: 'target',
        x: snap.x,
        y: snap.y,
        z: snap.z,
        height: smoothed.height,
        width: smoothed.width,
        hits: snap.hits,
        exactTrack: false,
        claimsPixels: info.claimsPixels
      });
    }
  }

  /**
   * @param {THREE.WebGLRenderer} renderer
   * @param {number} nowMs
   * @param {() => Array} getFootObservations 单目落脚点观测（仅在回读完成实际消费通道数据时调用）
   * @returns {Array} 三维目标轨迹 [{id, cls, x, y, z, height, width, hits, exactTrack, claimsPixels}]
   */
  update(renderer, nowMs, getFootObservations) {
    const g = this._grid;
    const anyLive = this._liveOn.value.some((v) => v > 0.5);
    const gridReady = g.ensure(renderer) && anyLive;

    // 1. 先非阻塞回收上一轮异步 PBO 已完成的像素数据（0ms GPU Stall）
    if (gridReady && this._pixels) {
      const polled = this._asyncReader.poll(renderer, this._pixels);
      if (polled.ready) {
        this._consumePixels(polled.timestampMs || nowMs, true, this._collectMatureBlockers(), getFootObservations);
      }
    }

    // 2. 满足节流周期且无在途异步任务时，发起新一轮 GPU 占据度渲染
    if (nowMs - this._lastPassMs >= PASS_INTERVAL_MS && !this._asyncReader.hasPending) {
      this._lastPassMs = nowMs;
      if (!gridReady) {
        this._consumePixels(nowMs, false, [], getFootObservations);
      } else {
        const matureBlockers = this._collectMatureBlockers();
        const mode = this._kickPass(renderer, nowMs, matureBlockers);
        if (mode === 'sync') {
          this._consumePixels(nowMs, true, matureBlockers, getFootObservations);
        }
      }
    }
    return this._tracks;
  }

  dispose() {
    this._asyncReader.dispose();
    this._target?.dispose();
    this._material.dispose();
    this._quad.geometry.dispose();
  }
}
