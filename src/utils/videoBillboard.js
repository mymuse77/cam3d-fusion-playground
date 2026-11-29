import * as THREE from 'three';
import { projectCameraPointToPixel } from './bboxProjector.js';
import { computeClockSyncAction } from './videoStreamManager.js';

const CROP_BORDER_EPS = 0.004;
const MIN_VISIBLE_FRAC = 0.35;
// 可见比例不低于此值视为拍到了完整目标：只要存在这样的相机，就不采用被画面边界截断的视角
const COMPLETE_VISIBLE_FRAC = 0.85;

/**
 * 纯算法：被源相机画面边界截断的裁切框，按目标在该相机中的预期包围盒向外延伸
 * 裁切框格式 [uMin, vMinGL, uMax, vMaxGL]（归一化，v 向上）；贴近画面边界（<= 0.004）的边视为被截断，
 * 若预期包围盒在该边上更靠外则延伸到预期边缘（可超出 [0,1]）。visibleFrac = 原裁切面积 / 延伸后面积
 * @param {number[]} crop
 * @param {number[]} expected 目标直立包围盒在该相机中的预期裁切框（同格式，可超出 [0,1]）
 * @returns {{crop: number[], visibleFrac: number}}
 */
export function extendClippedCrop(crop, expected) {
  const ext = [...crop];
  if (crop[0] <= CROP_BORDER_EPS && expected[0] < crop[0]) ext[0] = expected[0];
  if (crop[1] <= CROP_BORDER_EPS && expected[1] < crop[1]) ext[1] = expected[1];
  if (crop[2] >= 1 - CROP_BORDER_EPS && expected[2] > crop[2]) ext[2] = expected[2];
  if (crop[3] >= 1 - CROP_BORDER_EPS && expected[3] > crop[3]) ext[3] = expected[3];
  const area = (c) => Math.max(1e-6, c[2] - c[0]) * Math.max(1e-6, c[3] - c[1]);
  return { crop: ext, visibleFrac: Math.min(1, area(crop) / area(ext)) };
}

const DET_W = 240;
const DET_H = 135;

/**
 * 纯算法：自适应死区平滑滤波（Adaptive Deadband Smoothing）
 * 微小量化抖动（<= deadband）施加强平滑压制闪烁；真实快速移动自动提升响应避免拖尾。
 */
export function smoothValueAdaptive(prev, target, deadband, slowAlpha = 0.14, fastAlpha = 0.5) {
  const delta = Math.abs(target - prev);
  if (delta <= 1e-6) return prev;
  const t = THREE.MathUtils.clamp((delta - deadband * 0.5) / Math.max(deadband * 2.0, 1e-5), 0, 1);
  const alpha = slowAlpha + (fastAlpha - slowAlpha) * t * t * (3 - 2 * t);
  return prev + (target - prev) * alpha;
}

/**
 * 估算当前帧相对静态背景的全局曝光增益比（抵消室外云层/自动曝光漂移引起的背景误检与边框残留）
 */
export function estimateExposureGain(vidData, bgData) {
  let sumVid = 0;
  let sumBg = 0;
  // 抽样步长 4 像素，快速估算全局曝光比例
  for (let p = 0; p < vidData.length; p += 16) {
    const lumV = 0.299 * vidData[p] + 0.587 * vidData[p + 1] + 0.114 * vidData[p + 2];
    const lumB = 0.299 * bgData[p] + 0.587 * bgData[p + 1] + 0.114 * bgData[p + 2];
    if (lumB > 20 && lumB < 240 && Math.abs(lumV - lumB) < 42) {
      sumVid += lumV;
      sumBg += lumB;
    }
  }
  if (sumBg < 100) return 1.0;
  return Math.min(Math.max(sumVid / sumBg, 0.78), 1.25);
}

/**
 * 纯算法：计算离线 AI 分割掩膜图集的每路相机瓦片区域 (OpenGL V 轴自底向上: [ox, oy, sx, sy])
 * 支持 2x1 / 2x2 / 2x3 等任意行列拼合网格
 * @param {string[]} camOrder
 * @param {[number, number]} [grid]
 * @returns {Map<string, [number, number, number, number]>}
 */
export function computeMaskAtlasTiles(camOrder, grid) {
  const tiles = new Map();
  if (!Array.isArray(camOrder) || !camOrder.length) return tiles;
  const cols = grid?.[0] || 2;
  const rows = grid?.[1] || Math.max(1, Math.ceil(camOrder.length / cols));
  camOrder.forEach((cid, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const ox = col / cols;
    const oy = (rows - 1 - row) / rows;
    tiles.set(cid, [ox, oy, 1 / cols, 1 / rows]);
  });
  return tiles;
}

/**
 * 纯算法函数：从缩小后的实时视频帧与静态背景帧 RGBA 像素数组中提取前景目标 2D 检测框
 * 支持可选 AI 语义掩膜融合（消除穿灰衣/黑鞋与地面同色时的断腿或漏检），
 * 并包含曝光漂移自适应补偿、Cucchiara 亮度-色度阴影抑制与上下邻近部位合并
 * @returns {Array<[number, number, number, number]>} 原分辨率下的 [u1, v1, u2, v2] 数组
 */
export function extractForegroundBlobsFromRgba(vidData, bgData, w, h, fullW, fullH, diffThresh = 30, maskData = null) {
  const mask = new Uint8Array(w * h);
  const gain = estimateExposureGain(vidData, bgData);

  for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
    if (maskData) {
      const aiVal = maskData[p + 1];
      if (aiVal >= 110) {
        mask[i] = 1;
        continue;
      }
      if (aiVal < 40) continue;
    }

    const r = vidData[p];
    const g = vidData[p + 1];
    const b = vidData[p + 2];
    const br = Math.min(255, bgData[p] * gain);
    const bg = Math.min(255, bgData[p + 1] * gain);
    const bb = Math.min(255, bgData[p + 2] * gain);

    const maxDiff = Math.max(Math.abs(r - br), Math.abs(g - bg), Math.abs(b - bb));
    if (maxDiff < diffThresh) continue;

    // Cucchiara 阴影抑制：仅过滤半透明地面投影暗影（亮度落在背景 48%~94% 且色度几乎不变）；
    // 深黑目标（< 48% 背景亮度，如黑色人形机器人/深色衣物）绝不误判为阴影
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    const bgLum = 0.299 * br + 0.587 * bg + 0.114 * bb;
    const dCr = Math.abs((r - lum) - (br - bgLum));
    const dCb = Math.abs((b - lum) - (bb - bgLum));
    const isCastShadow = lum < bgLum * 0.94 && lum > bgLum * 0.48 && dCr + dCb < 15;
    if (isCastShadow) continue;

    mask[i] = 1;
  }

  // 8 邻域连通域提取
  const visited = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  const rawBoxes = [];

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const start = y * w + x;
      if (!mask[start] || visited[start]) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = start;
      visited[start] = 1;

      let minX = x, maxX = x, minY = y, maxY = y, area = 0;
      while (head < tail) {
        const idx = queue[head++];
        const cx = idx % w;
        const cy = (idx - cx) / w;
        area++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        for (let oy = -1; oy <= 1; oy++) {
          const ny = cy + oy;
          if (ny < 0 || ny >= h) continue;
          for (let ox = -1; ox <= 1; ox++) {
            const nx = cx + ox;
            if (nx < 0 || nx >= w) continue;
            const nIdx = ny * w + nx;
            if (mask[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              queue[tail++] = nIdx;
            }
          }
        }
      }

      if (area >= 5) {
        rawBoxes.push({ minX, minY, maxX, maxY, area });
      }
    }
  }

  // 合并上下邻近同目标部件（例如巡检员身体与头顶安全帽）
  let merged = true;
  while (merged && rawBoxes.length > 1) {
    merged = false;
    for (let i = 0; i < rawBoxes.length; i++) {
      for (let j = i + 1; j < rawBoxes.length; j++) {
        const a = rawBoxes[i];
        const b = rawBoxes[j];
        const cxA = (a.minX + a.maxX) * 0.5;
        const cxB = (b.minX + b.maxX) * 0.5;
        const horizOverlap = a.minX <= b.maxX + 2 && b.minX <= a.maxX + 2;
        const horizClose = Math.abs(cxA - cxB) < 6 || horizOverlap;
        const vertGap = Math.max(0, Math.max(a.minY - b.maxY, b.minY - a.maxY));

        if (horizClose && vertGap <= 9) {
          a.minX = Math.min(a.minX, b.minX);
          a.minY = Math.min(a.minY, b.minY);
          a.maxX = Math.max(a.maxX, b.maxX);
          a.maxY = Math.max(a.maxY, b.maxY);
          a.area += b.area;
          rawBoxes.splice(j, 1);
          merged = true;
          break;
        }
      }
      if (merged) break;
    }
  }

  const sx = fullW / w;
  const sy = fullH / h;
  const pad = 0.45;

  return rawBoxes
    .filter((b) => b.area >= 8)
    .map((b) => [
      Math.max(0, (b.minX - pad) * sx),
      Math.max(0, (b.minY - pad) * sy),
      Math.min(fullW, (b.maxX + 1 + pad) * sx),
      Math.min(fullH, (b.maxY + 1 + pad) * sy)
    ]);
}

/**
 * 提取检测框内部躯干上、下半区的归一化颜色外观特征（6 维：上 RGB + 下 RGB），供跨镜 ReID 亲和度匹配
 */
export function sampleBoxAppearance(vidData, w, h, bbox, fullW, fullH) {
  const [u1, v1, u2, v2] = bbox;
  const x1 = Math.max(0, Math.floor((u1 / fullW) * w));
  const x2 = Math.min(w - 1, Math.ceil((u2 / fullW) * w));
  const y1 = Math.max(0, Math.floor((v1 / fullH) * h));
  const y2 = Math.min(h - 1, Math.ceil((v2 / fullH) * h));
  const bw = x2 - x1 + 1;
  const bh = y2 - y1 + 1;
  if (bw < 2 || bh < 2) return null;

  // 聚焦水平中心 50% 躯干带，避开背景边缘像素污染
  const ix1 = x1 + Math.floor(bw * 0.25);
  const ix2 = Math.max(ix1, x2 - Math.floor(bw * 0.25));
  const midY = y1 + Math.floor(bh * 0.52);

  let ur = 0, ug = 0, ub = 0, un = 0;
  let lr = 0, lg = 0, lb = 0, ln = 0;
  for (let y = y1; y <= y2; y++) {
    for (let x = ix1; x <= ix2; x++) {
      const p = (y * w + x) * 4;
      if (y <= midY) {
        ur += vidData[p];
        ug += vidData[p + 1];
        ub += vidData[p + 2];
        un++;
      } else {
        lr += vidData[p];
        lg += vidData[p + 1];
        lb += vidData[p + 2];
        ln++;
      }
    }
  }
  if (un === 0 && ln === 0) return null;
  if (un === 0) { ur = lr; ug = lg; ub = lb; un = ln; }
  if (ln === 0) { lr = ur; lg = ug; lb = ub; ln = un; }
  return [ur / un / 255, ug / un / 255, ub / un / 255, lr / ln / 255, lg / ln / 255, lb / ln / 255];
}

const BILLBOARD_VERT = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const BILLBOARD_FRAG = `
  uniform sampler2D uCamVideoTex;
  uniform sampler2D uCamBgTex;
  uniform sampler2D uMaskAtlasTex;
  uniform vec4 uCropRect;        // (uMin, vMinGL, uMax, vMaxGL)
  uniform vec4 uMaskTile;        // (offsetX, offsetY, scaleX, scaleY) in 2x3 AI mask atlas
  uniform vec4 uCamColorAdjust;  // (brightness, contrast, saturation, 0)
  uniform vec2 uVideoTexel;      // (1/videoW, 1/videoH) 像素步长，用于空间抗锯齿
  uniform float uExposureGain;
  uniform float uKeyThreshold;
  uniform float uHasExactTrack;
  uniform float uHasMaskAtlas;
  uniform float uFadeOpacity;    // 淡入/淡出透明度包络，消除瞬现/瞬隐闪动
  varying vec2 vUv;

  vec3 applyColorAdjustSrgb(vec3 srgbCol, vec4 adj) {
    srgbCol += adj.x;
    srgbCol = (srgbCol - 0.5) * adj.y + 0.5;
    float luma = dot(srgbCol, vec3(0.2126, 0.7152, 0.0722));
    srgbCol = mix(vec3(luma), srgbCol, adj.z);
    return clamp(srgbCol, 0.0, 1.0);
  }

  // 连续软化前景置信度：用 smoothstep 替代所有二值阴影分支，彻底消除压缩噪点引起的 30Hz 闪烁与狗啃锯齿
  float evalFgConfidence(vec2 uv, vec2 localUv) {
    vec3 fg = texture2D(uCamVideoTex, uv).rgb;
    vec3 rawBg = textureLod(uCamBgTex, uv, 0.0).rgb;
    vec3 bg = clamp(pow(max(rawBg, vec3(0.0)), vec3(1.0 / 2.2)) * uExposureGain, 0.0, 1.0);

    float maxDiff = max(abs(fg.r - bg.r), max(abs(fg.g - bg.g), abs(fg.b - bg.b)));
    float lumFg = dot(fg, vec3(0.299, 0.587, 0.114));
    float lumBg = dot(bg, vec3(0.299, 0.587, 0.114));
    float chromaDiff = abs((fg.r - lumFg) - (bg.r - lumBg)) + abs((fg.b - lumFg) - (bg.b - lumBg));

    // 连续软暗影概率（脚底附近 + 无色度变化 + 亮度位于背景 54%~94% 之间；深黑鞋裤不误杀）
    float lowY = 1.0 - smoothstep(0.20, 0.34, localUv.y);
    float lowChroma = 1.0 - smoothstep(0.032, 0.062, chromaDiff);
    float ratio = lumFg / max(lumBg, 0.02);
    float inShadowBand = smoothstep(0.54, 0.64, ratio) * (1.0 - smoothstep(0.89, 0.96, ratio));
    float shadowKeep = 1.0 - lowY * lowChroma * inShadowBand;

    // 当具备精确全身 3D 检测框时，对躯干中轴区降低抠像门槛，确保同色系灰衣/深色机械关节完整不破洞
    vec2 spineDist = (localUv - vec2(0.5, 0.52)) / vec2(0.26, 0.42);
    float inSpine = (uHasExactTrack > 0.5) ? (1.0 - smoothstep(0.65, 1.15, length(spineDist))) : 0.0;
    float effThresh = mix(uKeyThreshold * 0.85, uKeyThreshold * 0.48, inSpine);
    float conf = smoothstep(effThresh, effThresh + 0.065, maxDiff);
    return conf * shadowKeep;
  }

  // 合并差分与 AI 语义掩膜：AI 掩膜确认的人体区直接 100% 实心保底，外圈用背景差分柔边
  float evalCombinedAlpha(vec2 uv, vec2 localUv) {
    // 裁切框被延伸到画面之外时，画面外没有像素：不画（避免边界像素被拉伸涂抹）
    float result = 0.0;
    if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
      result = evalFgConfidence(uv, localUv);
      if (uHasMaskAtlas > 0.5) {
        vec2 atlasUV = uMaskTile.xy + uv * uMaskTile.zw;
        float aiMask = texture2D(uMaskAtlasTex, atlasUV).g;
        float aiSolid = smoothstep(0.28, 0.58, aiMask);
        float outerGate = smoothstep(0.12, 0.45, aiMask);
        result = max(aiSolid, outerGate * result * 0.85);
      }
    }
    return result;
  }

  void main() {
    vec2 camUV = mix(uCropRect.xy, uCropRect.zw, vUv);
    vec2 cropSpan = max(uCropRect.zw - uCropRect.xy, vec2(1e-4));

    vec3 fgSrgb = texture2D(uCamVideoTex, camUV).rgb;
    vec3 rawBg = textureLod(uCamBgTex, camUV, 0.0).rgb;
    vec3 bgSrgb = clamp(pow(max(rawBg, vec3(0.0)), vec3(1.0 / 2.2)) * uExposureGain, 0.0, 1.0);

    // 1. 1-texel 3x3 高斯抗锯齿采样（平滑视频像素阶梯锯齿并压制单像素噪点）
    vec2 tx = max(uVideoTexel, cropSpan * 0.008);
    vec2 txUv = tx / cropSpan;

    float aC  = evalCombinedAlpha(camUV, vUv);
    float aL  = evalCombinedAlpha(clamp(camUV - vec2(tx.x, 0.0), uCropRect.xy, uCropRect.zw), vUv - vec2(txUv.x, 0.0));
    float aR  = evalCombinedAlpha(clamp(camUV + vec2(tx.x, 0.0), uCropRect.xy, uCropRect.zw), vUv + vec2(txUv.x, 0.0));
    float aD  = evalCombinedAlpha(clamp(camUV - vec2(0.0, tx.y), uCropRect.xy, uCropRect.zw), vUv - vec2(0.0, txUv.y));
    float aU  = evalCombinedAlpha(clamp(camUV + vec2(0.0, tx.y), uCropRect.xy, uCropRect.zw), vUv + vec2(0.0, txUv.y));
    float aLD = evalCombinedAlpha(clamp(camUV + vec2(-tx.x, -tx.y), uCropRect.xy, uCropRect.zw), vUv + vec2(-txUv.x, -txUv.y));
    float aRD = evalCombinedAlpha(clamp(camUV + vec2( tx.x, -tx.y), uCropRect.xy, uCropRect.zw), vUv + vec2( txUv.x, -txUv.y));
    float aLU = evalCombinedAlpha(clamp(camUV + vec2(-tx.x,  tx.y), uCropRect.xy, uCropRect.zw), vUv + vec2(-txUv.x,  txUv.y));
    float aRU = evalCombinedAlpha(clamp(camUV + vec2( tx.x,  tx.y), uCropRect.xy, uCropRect.zw), vUv + vec2( txUv.x,  txUv.y));

    float smoothAlpha = (aC * 4.0 + (aL + aR + aD + aU) * 2.0 + (aLD + aRD + aLU + aRU)) / 16.0;

    // 2. 躯干内部桥接填洞（只补内部夹心小洞，绝不外扩破坏高斯抗锯齿轮廓）
    vec2 stepB = max(tx * 2.2, cropSpan * vec2(0.032, 0.026));
    vec2 stepBUv = stepB / cropSpan;
    float bL = evalCombinedAlpha(clamp(camUV - vec2(stepB.x, 0.0), uCropRect.xy, uCropRect.zw), vUv - vec2(stepBUv.x, 0.0));
    float bR = evalCombinedAlpha(clamp(camUV + vec2(stepB.x, 0.0), uCropRect.xy, uCropRect.zw), vUv + vec2(stepBUv.x, 0.0));
    float bD = evalCombinedAlpha(clamp(camUV - vec2(0.0, stepB.y), uCropRect.xy, uCropRect.zw), vUv - vec2(0.0, stepBUv.y));
    float bU = evalCombinedAlpha(clamp(camUV + vec2(0.0, stepB.y), uCropRect.xy, uCropRect.zw), vUv + vec2(0.0, stepBUv.y));

    float holeFill = smoothstep(0.45, 0.85, max(min(max(aL, bL), max(aR, bR)), min(max(aD, bD), max(aU, bU))));
    float alpha = max(smoothAlpha, holeFill);

    // 3. 柔和轮廓羽化 + 裁切边框淡出（确保 AI 掩膜核心区不发虚半透明）
    alpha = smoothstep(0.10, 0.62, alpha);
    vec2 edge = min(vUv, 1.0 - vUv);
    alpha *= smoothstep(0.0, 0.035, min(edge.x, edge.y));
    alpha *= uFadeOpacity;
    if (alpha < 0.02) discard;

    // 4. 轮廓边缘去背景溢色（Decontamination）：消除半透明边缘混入灰白地面/墙面造成的毛刺白边
    float fringe = smoothstep(0.05, 0.45, alpha) * (1.0 - smoothstep(0.55, 0.92, alpha));
    vec3 decontamSrgb = clamp((fgSrgb - bgSrgb * (1.0 - alpha)) / max(alpha, 0.35), 0.0, 1.0);
    vec3 cleanSrgb = mix(fgSrgb, decontamSrgb, fringe * 0.55);

    vec3 adjustedSrgb = applyColorAdjustSrgb(cleanSrgb, uCamColorAdjust);
    vec3 finalLinear = pow(adjustedSrgb, vec3(2.2));
    gl_FragColor = vec4(finalLinear, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/**
 * 3D 视频切片立牌管理器：
 * 从多路监控实时视频中检测运动前景，反投影到三维地形/高台并跨镜去重，
 * 在唯一真实落脚点竖起带背景差分抠像的 3D 视频立牌，消除地面 V 字躺平双影。
 */
export class VideoBillboardManager {
  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'VideoBillboards';
    this.visible = true;
    this.keyThreshold = 0.095;

    this._unitPlaneGeo = new THREE.PlaneGeometry(1, 1);
    this._unitPlaneGeo.translate(0, 0.5, 0); // 底部中心为原点（脚底落地）

    this._pool = [];
    this._tracks = [];
    this._externalTracks = null; // 轨迹时间线（RecordedTrackTimeline / LiveTrackTimeline）
    this._liveMaskAtlas = null;
    this.aiTimeOffsetSec = 0; // AI 结果相对视频帧时钟的补偿（秒）
    this._extCamChoice = new Map(); // objId -> { camId, lastSwitchMs }
    this._extSmooth = new Map(); // objId -> { rollZ, width, crop, camId, firstSeenMs }
    this._maskVideo = null;
    this._maskTexture = null;
    this._maskCamTiles = new Map(); // camId -> [ox, oy, sx, sy]
    this._lastMaskSyncMs = 0;
    this._emptyMaskTex = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1);
    this._emptyMaskTex.needsUpdate = true;
    this._bgCache = new Map(); // camId -> { sourceEl, rgba }
    this._lastDetectMs = 0;
    this._exposureGains = new Map(); // camId -> 实时帧相对静态背景的全局曝光增益

    this._ray = new THREE.Ray();
    this._dir = new THREE.Vector3();
    this._vPlane = new THREE.Plane();
    this._planeNormal = new THREE.Vector3();
    this._tmpHitA = new THREE.Vector3();
    this._tmpHitB = new THREE.Vector3();

    if (typeof document !== 'undefined') {
      this._detCanvas = document.createElement('canvas');
      this._detCanvas.width = DET_W;
      this._detCanvas.height = DET_H;
      this._detCtx = this._detCanvas.getContext('2d', { willReadFrequently: true });
      this._maskDetCanvas = document.createElement('canvas');
      this._maskDetCanvas.width = DET_W;
      this._maskDetCanvas.height = DET_H;
      this._maskDetCtx = this._maskDetCanvas.getContext('2d', { willReadFrequently: true });
    }
  }

  setVisible(visible) {
    this.visible = visible;
    this.group.visible = visible;
    if (!visible) {
      this._pool.forEach((m) => (m.visible = false));
    }
  }

  /**
   * @param {{clock:string, clockToSec:Function, bracket:Function}|null} timeline
   */
  setExternalTracks(timeline) {
    this._externalTracks = timeline;
    this._extCamChoice.clear();
    this._extSmooth.clear();
    this._tracks = [];
  }

  /**
   * 绑定拼合的离线 AI 实例分割掩膜视频 (如 2x3 / 2x2 / 2x1 掩膜流)
   */
  setMaskAtlas(url, camOrder = ['camera', 'camera_01', 'camera_02', 'camera_03', 'camera_05', 'camera_06'], grid = null) {
    this._disposeMaskAtlas();
    if (!url || typeof document === 'undefined') return;

    const vid = document.createElement('video');
    vid.crossOrigin = 'anonymous';
    vid.loop = true;
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = 'auto';
    vid.src = url;
    vid.play().catch(() => {});

    const tex = new THREE.VideoTexture(vid);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;

    this._maskVideo = vid;
    this._maskTexture = tex;
    this._maskCamTiles = computeMaskAtlasTiles(camOrder, grid);
  }

  /**
   * 实时 AI 掩膜图集；设置后 getMaskTile 取实时瓦片，syncMaskClock 驱动图集按时钟取帧
   */
  setLiveMaskAtlas(atlas) {
    this._liveMaskAtlas = atlas;
  }

  _disposeMaskAtlas() {
    if (this._maskVideo) {
      this._maskVideo.pause();
      this._maskVideo.removeAttribute('src');
      this._maskVideo.load?.();
      this._maskVideo = null;
    }
    if (this._maskTexture) {
      this._maskTexture.dispose();
      this._maskTexture = null;
    }
    this._maskCamTiles.clear();
  }

  clear() {
    this._tracks = [];
    this._externalTracks = null;
    this._liveMaskAtlas = null;
    this._extCamChoice.clear();
    this._extSmooth.clear();
    this._disposeMaskAtlas();
    this._bgCache.clear();
    this._exposureGains.clear();
    this._pool.forEach((m) => (m.visible = false));
  }

  _getBgRgba(camId, bgSourceEl) {
    const rev = bgSourceEl?._bgRevision ?? 0;
    const cached = this._bgCache.get(camId);
    if (cached && cached.sourceEl === bgSourceEl && cached.revision === rev) return cached.rgba;
    this._detCtx.drawImage(bgSourceEl, 0, 0, DET_W, DET_H);
    const rgba = new Uint8ClampedArray(this._detCtx.getImageData(0, 0, DET_W, DET_H).data);
    this._bgCache.set(camId, { sourceEl: bgSourceEl, revision: rev, rgba });
    return rgba;
  }

  _intersectVerticalPlane(proj, u, v, verticalPlane, outVec) {
    const { xn, yn } = proj._undistortPixel(u, v);
    this._dir.set(xn, -yn, -1).normalize().applyQuaternion(proj.camera.quaternion).normalize();
    this._ray.origin.copy(proj.camera.position);
    this._ray.direction.copy(this._dir);
    return this._ray.intersectPlane(verticalPlane, outVec);
  }

  _acquireMesh(index) {
    while (this._pool.length <= index) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: BILLBOARD_VERT,
        fragmentShader: BILLBOARD_FRAG,
        uniforms: {
          uCamVideoTex: { value: null },
          uCamBgTex: { value: null },
          uMaskAtlasTex: { value: this._emptyMaskTex },
          uCropRect: { value: new THREE.Vector4(0, 0, 1, 1) },
          uMaskTile: { value: new THREE.Vector4(0, 0, 1, 1) },
          uCamColorAdjust: { value: new THREE.Vector4(0, 1, 1, 0) },
          uVideoTexel: { value: new THREE.Vector2(1 / 1280, 1 / 720) },
          uExposureGain: { value: 1.0 },
          uKeyThreshold: { value: this.keyThreshold },
          uHasExactTrack: { value: 0.0 },
          uHasMaskAtlas: { value: 0.0 },
          uFadeOpacity: { value: 1.0 }
        },
        side: THREE.DoubleSide,
        transparent: true,
        depthWrite: false,
        depthTest: true
      });
      const mesh = new THREE.Mesh(this._unitPlaneGeo, mat);
      mesh.rotation.order = 'YXZ';
      mesh.frustumCulled = false;
      mesh.visible = false;
      this.group.add(mesh);
      this._pool.push(mesh);
    }
    return this._pool[index];
  }

  /**
   * 目标直立包围盒（8 个角点）在该相机中的预期裁切框 [uMin, vMinGL, uMax, vMaxGL]；不裁剪到画面内，角点落到相机背后则返回 null
   */
  _expectedCropBox(camItem, x, y, z, r, worldH) {
    let u0 = Infinity;
    let u1 = -Infinity;
    let v0 = Infinity;
    let v1 = -Infinity;
    const intr = camItem.intrinsics;
    for (const dx of [-r, r]) {
      for (const dy of [0, worldH]) {
        for (const dz of [-r, r]) {
          this._tmpHitA.set(x + dx, y + dy, z + dz).applyMatrix4(camItem.camera.matrixWorldInverse);
          const px = projectCameraPointToPixel(this._tmpHitA, intr, camItem.distortion, false);
          if (!px) return null;
          u0 = Math.min(u0, px.u);
          u1 = Math.max(u1, px.u);
          v0 = Math.min(v0, px.v);
          v1 = Math.max(v1, px.v);
        }
      }
    }
    const w = intr.width || 1280;
    const h = intr.height || 720;
    return [u0 / w, 1 - v1 / h, u1 / w, 1 - v0 / h];
  }

  /**
   * 外部高精度 3D 轨迹模式（如 AI 3D 检测器 / NVIDIA ground_truth）：
   * 毫米级 3D 精确落位 + 完整全身 2D 裁切 + 区分普通工人 / 人形机器人 / AGV
   */
  _updateFromExternalTracks(nowMs, logicalCameras, streamMgr) {
    const timeline = this._externalTracks;
    if (!timeline) return;

    const clockT = streamMgr.getMasterFrameClock?.(timeline.clock, performance.now());
    if (clockT === null || clockT === undefined) return;

    const bracket = timeline.bracket(timeline.clockToSec(clockT) + this.aiTimeOffsetSec);
    if (!bracket) {
      this._tracks = [];
      return;
    }
    const { list0, list1, frac } = bracket;
    const map1 = new Map(list1.map((o) => [o.id, o]));

    const camMap = new Map(logicalCameras.map((c) => [c.id, c]));
    const nextTracks = [];

    for (const o0 of list0) {
      const o1 = map1.get(o0.id);
      const x = o1 ? o0.p[0] + (o1.p[0] - o0.p[0]) * frac : o0.p[0];
      const y = o1 ? o0.p[1] + (o1.p[1] - o0.p[1]) * frac : o0.p[1];
      const z = o1 ? o0.p[2] + (o1.p[2] - o0.p[2]) * frac : o0.p[2];
      const worldH = Math.max(0.35, o0.s[1]);

      // 在当前活跃且正在播放的相机中，优选低俯角、全身完整可见的裁切视角
      let candidates = [];
      for (const [camId, crop0] of Object.entries(o0.b || {})) {
        const camItem = camMap.get(camId);
        if (!camItem) continue;
        const pair = streamMgr.getLiveForegroundPair(camId);
        if (!pair || !pair.bgTexture || pair.videoEl.readyState < 2) continue;

        const crop1 = o1?.b?.[camId];
        const crop = crop1
          ? [
              crop0[0] + (crop1[0] - crop0[0]) * frac,
              crop0[1] + (crop1[1] - crop0[1]) * frac,
              crop0[2] + (crop1[2] - crop0[2]) * frac,
              crop0[3] + (crop1[3] - crop0[3]) * frac
            ]
          : crop0;

        const expectedBox = this._expectedCropBox(camItem, x, y, z, (o0.s[0] || 0.6) * 0.5, worldH);
        if (!expectedBox) continue;
        const { crop: extCrop, visibleFrac } = extendClippedCrop(crop, expectedBox);
        if (visibleFrac < MIN_VISIBLE_FRAC) continue;

        const cropW = Math.max(0.005, extCrop[2] - extCrop[0]);
        const cropH = Math.max(0.005, extCrop[3] - extCrop[1]);
        const fullW = camItem.intrinsics.width || 1280;
        const fullH = camItem.intrinsics.height || 720;
        const cropAspect = (cropW * fullW) / Math.max(1, cropH * fullH);

        const distToCam = Math.hypot(
          camItem.camera.position.x - x,
          camItem.camera.position.y - y,
          camItem.camera.position.z - z
        );
        const camHoriz = Math.hypot(camItem.camera.position.x - x, camItem.camera.position.z - z);
        const camDrop = Math.max(0.1, camItem.camera.position.y - y);
        const pitchDeg = THREE.MathUtils.radToDeg(Math.atan2(camDrop, Math.max(0.1, camHoriz)));
        const pitchPenalty = 1.0 + Math.pow(Math.max(0, pitchDeg - 30) / 16, 2.0);

        // 计算世界竖直铅锤线 (+Y) 在该相机图像平面上的倾斜角：既用于惩罚大倾斜角相机，也用于把歪斜人形扶正
        this._tmpHitA.set(x, y, z).applyMatrix4(camItem.camera.matrixWorldInverse);
        this._tmpHitB.set(x, y + worldH, z).applyMatrix4(camItem.camera.matrixWorldInverse);
        let leanRad = 0.0;
        if (this._tmpHitA.z < -0.2 && this._tmpHitB.z < -0.2) {
          const fx = camItem.intrinsics.fx || 900;
          const fy = camItem.intrinsics.fy || 900;
          const uFoot = (this._tmpHitA.x / -this._tmpHitA.z) * fx;
          const vFoot = (this._tmpHitA.y / this._tmpHitA.z) * fy;
          const uHead = (this._tmpHitB.x / -this._tmpHitB.z) * fx;
          const vHead = (this._tmpHitB.y / this._tmpHitB.z) * fy;
          const du = uHead - uFoot;
          const dvUp = vFoot - vHead;
          if (Math.hypot(du, dvUp) > 2.0) {
            leanRad = Math.atan2(du, Math.max(1.0, dvUp));
          }
        }
        const leanDeg = Math.abs(THREE.MathUtils.radToDeg(leanRad));
        const leanPenalty = 1.0 + Math.pow(leanDeg / 18.0, 2.0);

        // 偏向全身裁切更高的视角（避开被托盘遮掉一半腿的视角）
        const sizeBonus = 1.0 / Math.max(0.12, Math.sqrt(cropH));
        const viewCost = distToCam * pitchPenalty * leanPenalty * sizeBonus * (1 + 3 * (1 - visibleFrac));

        candidates.push({
          camId,
          crop: extCrop,
          cropAspect,
          leanRad,
          viewCost,
          visibleFrac,
          pair,
          colorAdjust: camItem.colorAdjust
        });
      }

      if (!candidates.length) continue;
      if (candidates.some((c) => c.visibleFrac >= COMPLETE_VISIBLE_FRAC)) {
        candidates = candidates.filter((c) => c.visibleFrac >= COMPLETE_VISIBLE_FRAC);
      }
      candidates.sort((a, b) => a.viewCost - b.viewCost);

      // 900ms 相机源滞回锁定，防止在多镜重叠区来回切视角闪烁
      let chosen = candidates[0];
      const prevChoice = this._extCamChoice.get(o0.id);
      if (prevChoice) {
        const sameCand = candidates.find((c) => c.camId === prevChoice.camId);
        if (sameCand) {
          const shouldSwitch =
            chosen.camId !== sameCand.camId &&
            chosen.viewCost < sameCand.viewCost * 0.72 &&
            nowMs - prevChoice.lastSwitchMs > 900;
          if (!shouldSwitch) {
            chosen = sameCand;
          } else {
            this._extCamChoice.set(o0.id, { camId: chosen.camId, lastSwitchMs: nowMs });
          }
        } else {
          this._extCamChoice.set(o0.id, { camId: chosen.camId, lastSwitchMs: nowMs });
        }
      } else {
        this._extCamChoice.set(o0.id, { camId: chosen.camId, lastSwitchMs: nowMs });
      }

      const rawWorldW = THREE.MathUtils.clamp(worldH * chosen.cropAspect, 0.35, 2.4);
      const rawRollZ = THREE.MathUtils.clamp(chosen.leanRad || 0, -0.52, 0.52);

      // 外部轨迹平滑包络：平滑滚转角、宽度与裁切框，消除相机切换瞬跳与微幅抖动
      const prevExt = this._extSmooth.get(o0.id);
      const sameCam = prevExt && prevExt.camId === chosen.camId;
      const worldW = prevExt ? smoothValueAdaptive(prevExt.width, rawWorldW, 0.05, 0.15, 0.45) : rawWorldW;
      const rollZ = prevExt ? smoothValueAdaptive(prevExt.rollZ, rawRollZ, 0.02, 0.14, 0.4) : rawRollZ;
      const crop = sameCam
        ? [
            smoothValueAdaptive(prevExt.crop[0], chosen.crop[0], 0.004, 0.2, 0.55),
            smoothValueAdaptive(prevExt.crop[1], chosen.crop[1], 0.004, 0.2, 0.55),
            smoothValueAdaptive(prevExt.crop[2], chosen.crop[2], 0.004, 0.2, 0.55),
            smoothValueAdaptive(prevExt.crop[3], chosen.crop[3], 0.004, 0.2, 0.55)
          ]
        : chosen.crop;
      const firstSeenMs = prevExt ? prevExt.firstSeenMs : nowMs;
      this._extSmooth.set(o0.id, { camId: chosen.camId, width: worldW, rollZ, crop, firstSeenMs });

      const camItem = camMap.get(chosen.camId);
      const texW = chosen.pair.videoEl.videoWidth || camItem?.intrinsics?.width || 1280;
      const texH = chosen.pair.videoEl.videoHeight || camItem?.intrinsics?.height || 720;

      nextTracks.push({
        id: o0.id,
        cls: o0.cls,
        yaw: (o0.yaw ?? 0) + Math.PI * 0.5,
        exactTrack: true,
        rollZ,
        camId: chosen.camId,
        x,
        y,
        z,
        width: worldW,
        height: worldH,
        footprint: o0.s[0],
        crop,
        texW,
        texH,
        videoTexture: chosen.pair.videoTexture,
        bgTexture: chosen.pair.bgTexture,
        colorAdjust: chosen.colorAdjust,
        exposureGain: this._exposureGains.get(chosen.camId) ?? 1.0,
        hits: 10,
        firstSeenMs,
        lastSeen: nowMs
      });
    }

    const activeIds = new Set(nextTracks.map((t) => t.id));
    for (const id of this._extSmooth.keys()) {
      if (!activeIds.has(id)) this._extSmooth.delete(id);
    }
    this._tracks = nextTracks;
  }

  /**
   * 使用 PLL 平滑倍速锁相环将离线 AI 掩膜视频时钟锁定在主视频时钟 ±20ms 内（兼容所有带掩膜数据集）
   */
  syncMaskClock(nowMs, streamMgr) {
    if (this._liveMaskAtlas) {
      const timeline = this._externalTracks;
      const clockT = timeline ? streamMgr.getMasterFrameClock?.(timeline.clock, nowMs) : null;
      if (clockT !== null && clockT !== undefined) {
        this._liveMaskAtlas.update(timeline.clockToSec(clockT) + this.aiTimeOffsetSec);
      }
      return;
    }
    if (
      !this._maskVideo ||
      this._maskVideo.readyState < 2 ||
      !Number.isFinite(this._maskVideo.duration) ||
      nowMs - this._lastMaskSyncMs < 200
    ) {
      return;
    }
    this._lastMaskSyncMs = nowMs;
    const mt = streamMgr.getMasterMp4Time?.(nowMs);
    if (mt === null || mt === undefined) return;

    const action = computeClockSyncAction(this._maskVideo.currentTime, mt, this._maskVideo.duration);
    if (action.mode === 'seek') {
      this._maskVideo.currentTime = action.targetTime;
      if (this._maskVideo.playbackRate !== 1.0) this._maskVideo.playbackRate = 1.0;
    } else if (Math.abs((this._maskVideo.playbackRate || 1.0) - action.playbackRate) > 0.004) {
      this._maskVideo.playbackRate = action.playbackRate;
    }
    if (this._maskVideo.paused) this._maskVideo.play().catch(() => {});
  }

  /**
   * 仅刷新三维目标轨迹（不更新立牌网格），供立牌与自由视点融合等前景呈现方式共用
   */
  updateTracks(nowMs, logicalCameras, bboxProjectors, streamMgr) {
    if (!this._detCtx) return this._tracks;
    this.syncMaskClock(nowMs, streamMgr);

    if (this._externalTracks) {
      this._updateFromExternalTracks(nowMs, logicalCameras, streamMgr);
    } else if (nowMs - this._lastDetectMs >= 33) {
      this._lastDetectMs = nowMs;
      this._detectAndCluster(nowMs, logicalCameras, bboxProjectors, streamMgr);
    }
    return this._tracks;
  }

  /**
   * 指定相机在离线 AI 分割掩膜图集中的纹理与瓦片区域；无图集或尚未就绪时返回 null
   */
  getMaskTile(camId) {
    if (this._liveMaskAtlas) return this._liveMaskAtlas.getTile(camId);
    const tile = this._maskCamTiles.get(camId);
    if (!tile || !this._maskTexture || !this._maskVideo || this._maskVideo.readyState < 2) return null;
    return { texture: this._maskTexture, tile };
  }

  getExposureGain(camId) {
    return this._exposureGains.get(camId) ?? 1.0;
  }

  get tracks() {
    return this._tracks;
  }

  get hasExternalTracks() {
    return !!this._externalTracks;
  }

  /**
   * 主渲染循环调用：若加载了外部高精度 3D 轨迹则按 60Hz 同步插值，否则以 ~30Hz 视觉检测前景
   */
  update(nowMs, logicalCameras, bboxProjectors, streamMgr, mainCamera) {
    if (!this.visible || !this._detCtx) return;
    this.updateTracks(nowMs, logicalCameras, bboxProjectors, streamMgr);

    // 每帧更新立牌朝向，保持底部着地并平滑面向主相机，按由远及近排序渲染消除交叠闪动
    const activeMeshes = [];
    let poolIdx = 0;
    for (let i = 0; i < this._tracks.length; i++) {
      const tr = this._tracks[i];
      // 连续命中 2 帧以上才显示，彻底消除单帧噪点闪烁
      if (tr.hits < 2) continue;
      const mesh = this._acquireMesh(poolIdx++);
      mesh.visible = true;
      mesh.position.set(tr.x, tr.y, tr.z);
      mesh.scale.set(tr.width, tr.height, 1);

      const dx = mainCamera.position.x - tr.x;
      const dz = mainCamera.position.z - tr.z;
      const dy = mainCamera.position.y - (tr.y + tr.height * 0.5);
      const yaw = Math.atan2(dx, dz);
      const horizDist = Math.hypot(dx, dz);
      const pitchToCam = Math.atan2(dy, Math.max(horizDist, 0.01));
      // 保持人物自然直立于地面，并自动回正高空斜角相机的铅锤倾斜角 rollZ
      const tiltX = -Math.min(Math.max(pitchToCam, 0) * 0.20, 0.22);
      const rollZ = tr.rollZ || 0;
      mesh.rotation.set(tiltX, yaw, rollZ);
      // 绕底部中心旋转 rollZ 时，微调水平基座使人物重心与脚底严格落回光环正中
      const rightX = Math.cos(yaw);
      const rightZ = -Math.sin(yaw);
      const shift = Math.sin(rollZ) * tr.height * 0.42;
      mesh.position.set(tr.x + rightX * shift, tr.y, tr.z + rightZ * shift);

      // 淡入/淡出透明度包络：新出现 180ms 淡入，短暂丢失超过 220ms 后平滑淡出，杜绝骤闪骤灭
      const fadeIn = tr.firstSeenMs !== undefined ? THREE.MathUtils.clamp((nowMs - tr.firstSeenMs) / 180, 0.05, 1.0) : 1.0;
      const unseenMs = Math.max(0, nowMs - (tr.lastSeen ?? nowMs));
      const fadeOut = unseenMs > 220 ? THREE.MathUtils.clamp(1.0 - (unseenMs - 220) / 300, 0.0, 1.0) : 1.0;

      const u = mesh.material.uniforms;
      u.uCamVideoTex.value = tr.videoTexture;
      u.uCamBgTex.value = tr.bgTexture;
      u.uCropRect.value.set(tr.crop[0], tr.crop[1], tr.crop[2], tr.crop[3]);
      u.uVideoTexel.value.set(1 / Math.max(tr.texW || 1280, 1), 1 / Math.max(tr.texH || 720, 1));
      u.uCamColorAdjust.value.set(
        tr.colorAdjust.brightness ?? 0,
        tr.colorAdjust.contrast ?? 1,
        tr.colorAdjust.saturation ?? 1,
        0
      );
      u.uExposureGain.value = tr.exposureGain ?? 1.0;
      u.uKeyThreshold.value = this.keyThreshold;
      u.uHasExactTrack.value = tr.exactTrack ? 1.0 : 0.0;
      u.uFadeOpacity.value = fadeIn * fadeOut;

      const maskTile = tr.camId ? this.getMaskTile(tr.camId) : null;
      if (maskTile) {
        u.uMaskAtlasTex.value = maskTile.texture;
        u.uMaskTile.value.set(maskTile.tile[0], maskTile.tile[1], maskTile.tile[2], maskTile.tile[3]);
        u.uHasMaskAtlas.value = 1.0;
      } else {
        u.uMaskAtlasTex.value = this._emptyMaskTex;
        u.uHasMaskAtlas.value = 0.0;
      }

      activeMeshes.push({ mesh, distSq: dx * dx + dy * dy + dz * dz });
    }

    activeMeshes.sort((a, b) => b.distSq - a.distSq);
    for (let i = 0; i < activeMeshes.length; i++) {
      activeMeshes[i].mesh.renderOrder = 2 + i;
    }

    for (let i = poolIdx; i < this._pool.length; i++) {
      this._pool[i].visible = false;
    }
  }

  /**
   * 逐路相机的单目前景检测：背景差分斑块 -> 底边落地反投影 -> 三维宽高解算（同时刷新各路曝光增益）
   * @returns {Array} 观测 [{camId, x, y, z, width, height, distToCam, viewCost, crop, ...}]
   */
  detectFootObservations(logicalCameras, bboxProjectors, streamMgr) {
    const observations = [];

    for (const item of logicalCameras) {
      const pair = streamMgr.getLiveForegroundPair(item.id);
      if (!pair || !pair.bgSourceEl || !pair.bgTexture || pair.videoEl.readyState < 2) continue;

      const proj = bboxProjectors.get(item.id);
      if (!proj) continue;

      const bgRgba = this._getBgRgba(item.id, pair.bgSourceEl);
      this._detCtx.drawImage(pair.videoEl, 0, 0, DET_W, DET_H);
      const vidRgba = this._detCtx.getImageData(0, 0, DET_W, DET_H).data;

      const fullW = item.intrinsics.width;
      const fullH = item.intrinsics.height;
      const rawGain = estimateExposureGain(vidRgba, bgRgba);
      const prevGain = this._exposureGains.get(item.id);
      const exposureGain = prevGain !== undefined ? prevGain * 0.85 + rawGain * 0.15 : rawGain;
      this._exposureGains.set(item.id, exposureGain);

      let maskRgba = null;
      const maskTile = this._maskCamTiles.get(item.id);
      if (
        maskTile &&
        this._maskDetCtx &&
        typeof this._maskDetCtx.drawImage === 'function' &&
        this._maskVideo &&
        this._maskVideo.readyState >= 2 &&
        this._maskVideo.videoWidth > 0 &&
        this._maskVideo.videoHeight > 0
      ) {
        const mw = this._maskVideo.videoWidth;
        const mh = this._maskVideo.videoHeight;
        // OpenGL V 轴自底向上 -> Canvas 2D Y 轴自顶向下翻转
        const sx = maskTile[0] * mw;
        const sy = (1 - maskTile[1] - maskTile[3]) * mh;
        const sw = maskTile[2] * mw;
        const sh = maskTile[3] * mh;
        this._maskDetCtx.drawImage(this._maskVideo, sx, sy, sw, sh, 0, 0, DET_W, DET_H);
        maskRgba = this._maskDetCtx.getImageData(0, 0, DET_W, DET_H).data;
      }

      const detDiffThresh = Math.max(24, Math.round(this.keyThreshold * 240));
      const bboxes = extractForegroundBlobsFromRgba(vidRgba, bgRgba, DET_W, DET_H, fullW, fullH, detDiffThresh, maskRgba);

      for (const bbox of bboxes) {
        const hit = proj.projectToScene(bbox, 0);
        if (!hit) continue;

        const distToCam = hit.distanceTo(item.camera.position);
        if (distToCam < 1.0 || distToCam > (item.camera.far || 60) * 1.1) continue;

        // 构造过脚底 hit 且水平朝向相机的竖直平面，精确解算真实三维宽高（消除俯仰/滚转/畸变误差）
        this._planeNormal.set(item.camera.position.x - hit.x, 0, item.camera.position.z - hit.z);
        if (this._planeNormal.lengthSq() < 1e-6) this._planeNormal.set(0, 0, 1);
        this._planeNormal.normalize();
        this._vPlane.setFromNormalAndCoplanarPoint(this._planeNormal, hit);

        const [u1, v1, u2, v2] = bbox;
        const uMid = (u1 + u2) * 0.5;
        const cropPxW = Math.max(1, u2 - u1);
        const cropPxH = Math.max(1, v2 - v1);
        const cropAspect = cropPxW / cropPxH;

        // 计算相机对该目标的俯拍角：优先选用俯角平缓的侧拍视角，避开正上方大俯角透视变形
        const camHoriz = Math.hypot(item.camera.position.x - hit.x, item.camera.position.z - hit.z);
        const camDrop = Math.max(0.1, item.camera.position.y - hit.y);
        const pitchDeg = THREE.MathUtils.radToDeg(Math.atan2(camDrop, Math.max(0.1, camHoriz)));
        const pitchPenalty = 1.0 + Math.pow(Math.max(0, pitchDeg - 30) / 16, 2.0);
        const viewCost = distToCam * pitchPenalty;

        let worldH = 1.65;
        if (this._intersectVerticalPlane(proj, uMid, v1, this._vPlane, this._tmpHitA)) {
          worldH = THREE.MathUtils.clamp(this._tmpHitA.y - hit.y, 0.55, 2.25);
        }
        // 严格按原视频裁切区 1:1 像素宽高比计算物理宽度，确保人物绝不拉伸或压扁
        const worldW = THREE.MathUtils.clamp(worldH * cropAspect, 0.35, 2.6);

        const appearance = sampleBoxAppearance(vidRgba, DET_W, DET_H, bbox, fullW, fullH);

        observations.push({
          camId: item.id,
          x: hit.x,
          y: hit.y,
          z: hit.z,
          width: worldW,
          height: worldH,
          texW: pair.videoEl.videoWidth || fullW,
          texH: pair.videoEl.videoHeight || fullH,
          distToCam,
          viewCost,
          appearance,
          crop: [u1 / fullW, 1.0 - v2 / fullH, u2 / fullW, 1.0 - v1 / fullH],
          videoTexture: pair.videoTexture,
          bgTexture: pair.bgTexture,
          colorAdjust: item.colorAdjust,
          exposureGain
        });
      }
    }

    return observations;
  }

  _detectAndCluster(nowMs, logicalCameras, bboxProjectors, streamMgr) {
    const observations = this.detectFootObservations(logicalCameras, bboxProjectors, streamMgr);

    // 跨镜水平距离聚类去重（重叠区多路相机合并为 1 个唯一 3D 实体，优先选用低俯角清晰侧拍视角）
    const clusters = [];
    for (const obs of observations) {
      const w = 1.0 / Math.max(obs.viewCost, 1.0);
      const target = clusters.find(
        (c) => !c.obsByCam.has(obs.camId) && Math.hypot(c.x - obs.x, c.z - obs.z) <= 2.1
      );
      if (!target) {
        const obsByCam = new Map([[obs.camId, obs]]);
        clusters.push({
          x: obs.x,
          y: obs.y,
          z: obs.z,
          width: obs.width,
          height: obs.height,
          totalWeight: w,
          obsByCam,
          bestObs: obs
        });
      } else {
        const nw = target.totalWeight + w;
        target.x = (target.x * target.totalWeight + obs.x * w) / nw;
        target.y = (target.y * target.totalWeight + obs.y * w) / nw;
        target.z = (target.z * target.totalWeight + obs.z * w) / nw;
        target.totalWeight = nw;
        target.obsByCam.set(obs.camId, obs);
        if (obs.viewCost < target.bestObs.viewCost) {
          target.bestObs = obs;
          target.width = obs.width;
          target.height = obs.height;
        }
      }
    }

    // 与上一帧立牌轨迹匹配：加入相机源滞回锁定 + UV 裁剪框平滑 + 420ms 遮挡保持，根治多镜切换闪烁
    const nextTracks = [];
    const usedPrev = new Set();
    for (const c of clusters) {
      let bestPrevIdx = -1;
      let bestDist = 2.4;
      for (let i = 0; i < this._tracks.length; i++) {
        if (usedPrev.has(i)) continue;
        const d = Math.hypot(this._tracks[i].x - c.x, this._tracks[i].z - c.z);
        if (d < bestDist) {
          bestDist = d;
          bestPrevIdx = i;
        }
      }

      if (bestPrevIdx >= 0) {
        usedPrev.add(bestPrevIdx);
        const prev = this._tracks[bestPrevIdx];
        const prevCamObs = c.obsByCam.get(prev.camId);
        let chosenObs = c.bestObs;
        let lastCamSwitchMs = prev.lastCamSwitchMs ?? 0;

        // 滞回锁定：若原相机仍能看到目标，除非新相机综合视角代价低 25% 以上且距上次切换已过 900ms，否则不切视角
        if (prevCamObs) {
          const canSwitch =
            c.bestObs.camId !== prev.camId &&
            c.bestObs.viewCost < prevCamObs.viewCost * 0.75 &&
            nowMs - lastCamSwitchMs > 900;
          if (canSwitch) {
            chosenObs = c.bestObs;
            lastCamSwitchMs = nowMs;
          } else {
            chosenObs = prevCamObs;
          }
        } else {
          lastCamSwitchMs = nowMs;
        }

        const sameCam = chosenObs.camId === prev.camId;
        const crop = sameCam
          ? [
              smoothValueAdaptive(prev.crop[0], chosenObs.crop[0], 0.008, 0.16, 0.5),
              smoothValueAdaptive(prev.crop[1], chosenObs.crop[1], 0.008, 0.16, 0.5),
              smoothValueAdaptive(prev.crop[2], chosenObs.crop[2], 0.008, 0.16, 0.5),
              smoothValueAdaptive(prev.crop[3], chosenObs.crop[3], 0.008, 0.16, 0.5)
            ]
          : chosenObs.crop;

        nextTracks.push({
          camId: chosenObs.camId,
          x: smoothValueAdaptive(prev.x, c.x, 0.06, 0.18, 0.48),
          y: smoothValueAdaptive(prev.y, c.y, 0.04, 0.18, 0.48),
          z: smoothValueAdaptive(prev.z, c.z, 0.06, 0.18, 0.48),
          width: smoothValueAdaptive(prev.width, chosenObs.width, 0.06, 0.12, 0.35),
          height: smoothValueAdaptive(prev.height, chosenObs.height, 0.06, 0.12, 0.35),
          texW: chosenObs.texW,
          texH: chosenObs.texH,
          crop,
          videoTexture: chosenObs.videoTexture,
          bgTexture: chosenObs.bgTexture,
          colorAdjust: chosenObs.colorAdjust,
          exposureGain: chosenObs.exposureGain,
          hits: Math.min(prev.hits + 1, 100),
          firstSeenMs: prev.firstSeenMs ?? nowMs,
          lastCamSwitchMs,
          lastSeen: nowMs
        });
      } else {
        nextTracks.push({
          camId: c.bestObs.camId,
          x: c.x,
          y: c.y,
          z: c.z,
          width: c.bestObs.width,
          height: c.bestObs.height,
          texW: c.bestObs.texW,
          texH: c.bestObs.texH,
          crop: c.bestObs.crop,
          videoTexture: c.bestObs.videoTexture,
          bgTexture: c.bestObs.bgTexture,
          colorAdjust: c.bestObs.colorAdjust,
          exposureGain: c.bestObs.exposureGain,
          hits: 1,
          firstSeenMs: nowMs,
          lastCamSwitchMs: nowMs,
          lastSeen: nowMs
        });
      }
    }

    // 短暂遮挡保持 520ms（配合后 300ms 平滑淡出），防止经过货架/托盘边缘时瞬断闪烁
    for (let i = 0; i < this._tracks.length; i++) {
      if (!usedPrev.has(i) && nowMs - this._tracks[i].lastSeen < 520) {
        nextTracks.push(this._tracks[i]);
      }
    }

    this._tracks = nextTracks;
  }

  dispose() {
    this._unitPlaneGeo.dispose();
    for (const mesh of this._pool) {
      mesh.material.dispose();
    }
    this._pool = [];
    this._tracks = [];
    this._bgCache.clear();
  }
}
