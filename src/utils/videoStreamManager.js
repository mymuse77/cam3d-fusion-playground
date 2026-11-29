import * as THREE from 'three';

const AUTO_BG_W = 640;
const AUTO_BG_H = 360;
const AUTO_BG_SAMPLES = 9;
const AUTO_BG_INTERVAL_MS = 400;
const ADAPTIVE_BG_INTERVAL_MS = 1800;
const ADAPTIVE_BG_MAX_W = 1280;
const ADAPTIVE_BG_MAX_H = 720;
const CLOCK_PLL_INTERVAL_MS = 250;

/**
 * 纯算法：双级锁相环（PLL）多路视频时钟对齐控制器
 * - 相位误差 > 0.35s（如刚恢复播放或严重失步）：执行一次性硬 seek 跳转追齐
 * - 相位误差在 0.020s ~ 0.35s（1~10 帧微漂移）：微调 playbackRate (0.92~1.08) 无感平滑追齐，避免 GOP 硬跳卡顿
 * - 相位误差 <= 0.020s（亚帧级锁定）：恢复标准 1.0 倍速
 */
export function computeClockSyncAction(currentTime, masterTime, duration) {
  if (!(duration > 1) || !Number.isFinite(currentTime) || !Number.isFinite(masterTime)) {
    return { mode: 'locked', targetTime: null, playbackRate: 1.0, errorSec: 0 };
  }
  const target = ((masterTime % duration) + duration) % duration;
  let err = target - currentTime;
  if (err > duration * 0.5) err -= duration;
  if (err < -duration * 0.5) err += duration;

  if (Math.abs(err) > 0.35) {
    return { mode: 'seek', targetTime: target, playbackRate: 1.0, errorSec: err };
  }
  if (Math.abs(err) > 0.02) {
    const rate = Math.min(1.08, Math.max(0.92, 1.0 + err * 0.4));
    return { mode: 'rate', targetTime: null, playbackRate: rate, errorSec: err };
  }
  return { mode: 'locked', targetTime: null, playbackRate: 1.0, errorSec: err };
}

/**
 * 纯算法：在线双速率静止掩膜门控背景更新（Selective Dual-Rate Running Average）
 * - 运动前景掠过时（相邻采样帧差 > motionThresh）立即清零静止计数，保护底图不被行人污染
 * - 局部光影渐变（云影/自动曝光微漂移，bgDiff <= driftThresh 且连续静止 >= 2 次）以慢速 alpha 融合
 * - 新放置并长期静止的物体（如叉车放下的托盘，连续静止 >= settleTicks）以中速 alpha 沉降入背景层
 * @returns {number} 本次更新的像素数
 */
export function updateAdaptiveBackgroundRgba(bgRgba, currRgba, prevRgba, stationaryCounts, opts = {}) {
  const {
    motionThresh = 8,
    driftThresh = 26,
    driftTicks = 2,
    settleTicks = 8,
    driftAlpha = 0.08,
    settleAlpha = 0.2
  } = opts;

  let updated = 0;
  const nPixels = stationaryCounts.length;
  for (let i = 0, p = 0; i < nPixels; i++, p += 4) {
    const cr = currRgba[p];
    const cg = currRgba[p + 1];
    const cb = currRgba[p + 2];
    const frameDiff = Math.max(
      Math.abs(cr - prevRgba[p]),
      Math.abs(cg - prevRgba[p + 1]),
      Math.abs(cb - prevRgba[p + 2])
    );
    prevRgba[p] = cr;
    prevRgba[p + 1] = cg;
    prevRgba[p + 2] = cb;
    prevRgba[p + 3] = 255;

    if (frameDiff > motionThresh) {
      stationaryCounts[i] = 0;
      continue;
    }

    const count = Math.min(255, stationaryCounts[i] + 1);
    stationaryCounts[i] = count;

    const br = bgRgba[p];
    const bg = bgRgba[p + 1];
    const bb = bgRgba[p + 2];
    const bgDiff = Math.max(Math.abs(cr - br), Math.abs(cg - bg), Math.abs(cb - bb));
    if (bgDiff < 2) continue;

    let alpha = 0;
    if (bgDiff <= driftThresh && count >= driftTicks) alpha = driftAlpha;
    else if (count >= settleTicks) alpha = settleAlpha;

    if (alpha > 0) {
      bgRgba[p] = Math.round(br + (cr - br) * alpha);
      bgRgba[p + 1] = Math.round(bg + (cg - bg) * alpha);
      bgRgba[p + 2] = Math.round(bb + (cb - bb) * alpha);
      updated++;
    }
  }
  return updated;
}

/**
 * 多路视频流生命周期管理器：
 * 1. 支持任意相机独立绑定本地视频（MP4/WebM）、远程流（MP4/HLS/WebRTC WHEP）或测试画布
 * 2. 与 CameraScheduler 激活槽位联动：滑出物理槽位超过宽限期自动暂停解码，切回自动恢复
 * 3. 监听页面可见性（visibilitychange）全局节能，支持 WHEP 断线指数退避重连与完整资源释放
 * 4. 动静双轨纹理：每路同时持有实时视频纹理与静态背景纹理（显式 bgUrl 或自动时域中值建模），
 *    通过 setForegroundMode() 在「原始直投 / 动静分离 + 3D 立牌 / 纯静态背景」间无感切换场景投影源
 */
export class VideoStreamManager {
  constructor({ onTextureChange, onStatus } = {}) {
    this.onTextureChange = onTextureChange;
    this.onStatus = onStatus;
    this.entries = new Map();
    this.foregroundMode = 'billboard'; // 'billboard' | 'freeview' | 'hybrid' | 'avatar3d' | 'raw' | 'clean_bg'
    this.adaptiveBackgroundEnabled = true;
    this._visibilitySuspended = false;
    this._maxAnisotropy = 1;
    this.liveLatencyMs = 300; // 实时流缺少采集时间戳时，帧采集到呈现的假定延迟

    this._onVisibilityChange = () => {
      if (typeof document === 'undefined') return;
      if (document.hidden) {
        this._visibilitySuspended = true;
        for (const entry of this.entries.values()) {
          if (entry.video && !entry.video.paused) entry.video.pause();
        }
      } else {
        this._visibilitySuspended = false;
        for (const entry of this.entries.values()) {
          if (entry.video && !entry.suspended) entry.video.play().catch(() => {});
        }
      }
    };

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this._onVisibilityChange);
    }
  }

  // ==========================================
  // 动静双轨：场景投影纹理选择与模式切换
  // ==========================================
  _getSceneProjectionTexture(entry) {
    if (this.foregroundMode === 'raw' || !entry.bgTexture) {
      return entry.videoTexture;
    }
    return entry.bgTexture;
  }

  _emitTexture(entry) {
    entry.texture = this._getSceneProjectionTexture(entry);
    this.onTextureChange?.(entry.camId, entry.texture, entry);
  }

  setForegroundMode(mode) {
    if (!['billboard', 'freeview', 'hybrid', 'avatar3d', 'raw', 'clean_bg'].includes(mode)) return;
    this.foregroundMode = mode;
    for (const entry of this.entries.values()) {
      this._emitTexture(entry);
    }
  }

  /**
   * 供 3D 视频立牌模块读取：实时视频元素/纹理 + 静态背景元素/纹理
   * 仅返回正在播放且未休眠的活跃流，避免休眠相机的冻结画面注入静止重影
   */
  getLiveForegroundPair(camId) {
    const entry = this.entries.get(camId);
    if (!entry || !entry.video || entry.suspended || entry.video.paused) return null;
    return {
      videoEl: entry.video,
      bgSourceEl: entry.bgSourceEl || null,
      videoTexture: entry.videoTexture,
      bgTexture: entry.bgTexture || null
    };
  }

  /**
   * 背景底图各向异性过滤级别（渲染器上限）；无渲染器的环境保持默认 1
   */
  setMaxAnisotropy(n) {
    this._maxAnisotropy = n;
  }

  getBackgroundTexture(camId) {
    return this.entries.get(camId)?.bgTexture || null;
  }

  _setBackgroundSource(entry, sourceEl) {
    if (entry.bgTexture) entry.bgTexture.dispose();
    const tex = sourceEl instanceof HTMLCanvasElement ? new THREE.CanvasTexture(sourceEl) : new THREE.Texture(sourceEl);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.anisotropy = this._maxAnisotropy;
    tex.needsUpdate = true;
    entry.bgSourceEl = sourceEl;
    entry.bgTexture = tex;
    entry.adaptiveBg = null;
    this._emitTexture(entry);
  }

  _ensureAdaptiveBgState(entry) {
    if (entry.adaptiveBg) return entry.adaptiveBg;
    if (!entry.bgSourceEl || typeof document === 'undefined') return null;

    const srcW = entry.bgSourceEl.naturalWidth || entry.bgSourceEl.width || AUTO_BG_W;
    const srcH = entry.bgSourceEl.naturalHeight || entry.bgSourceEl.height || AUTO_BG_H;
    const scale = Math.min(1, ADAPTIVE_BG_MAX_W / Math.max(srcW, 1), ADAPTIVE_BG_MAX_H / Math.max(srcH, 1));
    const w = Math.max(64, Math.round(srcW * scale));
    const h = Math.max(36, Math.round(srcH * scale));

    let bgCanvas;
    let bgCtx;
    if (entry.bgSourceEl instanceof HTMLCanvasElement && entry.bgSourceEl.width === w && entry.bgSourceEl.height === h) {
      bgCanvas = entry.bgSourceEl;
      bgCtx = bgCanvas.getContext('2d', { willReadFrequently: true });
    } else {
      bgCanvas = document.createElement('canvas');
      bgCanvas.width = w;
      bgCanvas.height = h;
      bgCtx = bgCanvas.getContext('2d', { willReadFrequently: true });
      if (!bgCtx || typeof bgCtx.drawImage !== 'function' || typeof bgCtx.getImageData !== 'function') return null;
      bgCtx.drawImage(entry.bgSourceEl, 0, 0, w, h);
      bgCanvas._bgRevision = 1;
      this._setBackgroundSource(entry, bgCanvas);
    }

    if (!bgCtx || typeof bgCtx.getImageData !== 'function') return null;
    const bgImageData = bgCtx.getImageData(0, 0, w, h);
    const sampleCanvas = document.createElement('canvas');
    sampleCanvas.width = w;
    sampleCanvas.height = h;
    const sampleCtx = sampleCanvas.getContext('2d', { willReadFrequently: true });
    if (!sampleCtx || typeof sampleCtx.drawImage !== 'function') return null;

    entry.adaptiveBg = {
      w,
      h,
      bgCanvas,
      bgCtx,
      bgImageData,
      sampleCtx,
      prevRgba: new Uint8ClampedArray(bgImageData.data),
      stationaryCounts: new Uint8Array(w * h),
      lastAdaptMs: -Infinity
    };
    return entry.adaptiveBg;
  }

  _tickAdaptiveBackground(entry, nowMs) {
    if (
      !this.adaptiveBackgroundEnabled ||
      entry.hasExplicitBg ||
      this.foregroundMode === 'raw' ||
      this.foregroundMode === 'clean_bg' ||
      !entry.bgTexture ||
      !entry.video ||
      entry.suspended ||
      entry.video.paused ||
      entry.video.readyState < 2
    ) {
      return;
    }

    const state = this._ensureAdaptiveBgState(entry);
    if (!state) return;
    if (nowMs - state.lastAdaptMs < ADAPTIVE_BG_INTERVAL_MS) return;
    state.lastAdaptMs = nowMs;

    state.sampleCtx.drawImage(entry.video, 0, 0, state.w, state.h);
    const currRgba = state.sampleCtx.getImageData(0, 0, state.w, state.h).data;
    const changed = updateAdaptiveBackgroundRgba(
      state.bgImageData.data,
      currRgba,
      state.prevRgba,
      state.stationaryCounts
    );

    if (changed > state.w * state.h * 0.002) {
      state.bgCtx.putImageData(state.bgImageData, 0, 0);
      state.bgCanvas._bgRevision = (state.bgCanvas._bgRevision || 0) + 1;
      entry.bgTexture.needsUpdate = true;
    }
  }

  _loadBackgroundUrl(entry, bgUrl) {
    if (!bgUrl || typeof Image === 'undefined') return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (entry.disposed || this.entries.get(entry.camId) !== entry) return;
      this._setBackgroundSource(entry, img);
      this.onStatus?.(`[${entry.camId}] 已加载静态背景底图`);
    };
    img.onerror = () => {
      // 背景图加载失败时退回自动时域中值建模
      entry.autoBg = this._createAutoBgState();
    };
    img.src = bgUrl;
  }

  _createAutoBgState() {
    return { samples: [], lastSampleMs: -Infinity, done: false };
  }

  /**
   * 对未提供 bgUrl 的视频流，播放期间每 400ms 采样一帧，凑满 9 帧后计算逐像素时域中值作为背景
   */
  _tickAutoBackground(entry, nowMs) {
    const state = entry.autoBg;
    if (!state || state.done || !entry.video || entry.video.readyState < 2 || entry.video.paused) return;
    if (nowMs - state.lastSampleMs < AUTO_BG_INTERVAL_MS) return;
    state.lastSampleMs = nowMs;

    if (!this._autoCanvas) {
      this._autoCanvas = document.createElement('canvas');
      this._autoCanvas.width = AUTO_BG_W;
      this._autoCanvas.height = AUTO_BG_H;
      this._autoCtx = this._autoCanvas.getContext('2d', { willReadFrequently: true });
    }
    this._autoCtx.drawImage(entry.video, 0, 0, AUTO_BG_W, AUTO_BG_H);
    state.samples.push(this._autoCtx.getImageData(0, 0, AUTO_BG_W, AUTO_BG_H).data);
    if (state.samples.length < AUTO_BG_SAMPLES) return;

    const n = state.samples.length;
    const out = new Uint8ClampedArray(AUTO_BG_W * AUTO_BG_H * 4);
    const buf = new Uint8Array(n);
    for (let i = 0; i < out.length; i++) {
      if ((i & 3) === 3) {
        out[i] = 255;
        continue;
      }
      for (let k = 0; k < n; k++) buf[k] = state.samples[k][i];
      buf.sort();
      out[i] = buf[n >> 1];
    }
    const bgCanvas = document.createElement('canvas');
    bgCanvas.width = AUTO_BG_W;
    bgCanvas.height = AUTO_BG_H;
    bgCanvas.getContext('2d').putImageData(new ImageData(out, AUTO_BG_W, AUTO_BG_H), 0, 0);
    state.done = true;
    state.samples = [];
    this._setBackgroundSource(entry, bgCanvas);
    this.onStatus?.(`[${entry.camId}] 已自动完成时域中值背景建模`);
  }

  // ==========================================
  // 视频源绑定
  // ==========================================
  bindCanvas(camId, canvasAsset) {
    this.releaseCamera(camId);
    const entry = {
      camId,
      type: 'canvas',
      url: '',
      autoSuspend: false,
      video: null,
      canvasEl: canvasAsset.texture.image,
      videoTexture: canvasAsset.texture,
      texture: canvasAsset.texture,
      canvasAsset,
      suspended: false,
      lastActiveMs: typeof performance !== 'undefined' ? performance.now() : 0
    };
    this.entries.set(camId, entry);
    this._emitTexture(entry);
    return entry;
  }

  bindLocalFile(camId, file) {
    this.releaseCamera(camId);
    const objectUrl = URL.createObjectURL(file);
    const video = this._createVideoElement(true);
    video.src = objectUrl;
    video.play().catch(() => {});

    const videoTexture = this._createVideoTexture(video);
    const entry = {
      camId,
      type: 'mp4',
      url: file.name,
      autoSuspend: true,
      video,
      objectUrl,
      videoTexture,
      texture: videoTexture,
      autoBg: this._createAutoBgState(),
      suspended: false,
      lastActiveMs: typeof performance !== 'undefined' ? performance.now() : 0
    };
    this.entries.set(camId, entry);
    this._emitTexture(entry);
    this.onStatus?.(`[${camId}] 已绑定本地视频: ${file.name}`);
    return entry;
  }

  bindStreamUrl(camId, url, streamType = 'auto', autoSuspend = true, bgUrl = '') {
    this.releaseCamera(camId);
    const resolvedType = this._detectStreamType(url, streamType);
    const video = this._createVideoElement(resolvedType !== 'whep');
    const videoTexture = this._createVideoTexture(video);

    const entry = {
      camId,
      type: resolvedType,
      url,
      autoSuspend,
      video,
      videoTexture,
      texture: videoTexture,
      pc: null,
      reconnectTimer: null,
      retryCount: 0,
      disposed: false,
      hasExplicitBg: !!bgUrl,
      autoBg: bgUrl ? null : this._createAutoBgState(),
      suspended: false,
      lastActiveMs: typeof performance !== 'undefined' ? performance.now() : 0
    };
    this.entries.set(camId, entry);

    if (resolvedType === 'whep') {
      this._connectWhep(entry);
    } else {
      if (resolvedType === 'hls' && video.canPlayType('application/vnd.apple.mpegurl') === '') {
        this.onStatus?.(`[${camId}] 当前浏览器不原生支持 HLS (.m3u8)，建议转用 WHEP WebRTC 或 MP4 流`);
      }
      video.src = url;
      video.play().catch(() => {});
      this.onStatus?.(`[${camId}] 已接入 ${resolvedType.toUpperCase()} 流: ${url}`);
    }

    this._emitTexture(entry);
    if (bgUrl) this._loadBackgroundUrl(entry, bgUrl);
    return entry;
  }

  _detectStreamType(url, hint) {
    if (hint && hint !== 'auto') return hint;
    const lower = (url || '').toLowerCase();
    if (lower.includes('/whep') || lower.startsWith('whep://') || lower.startsWith('webrtc://')) return 'whep';
    if (lower.includes('.m3u8')) return 'hls';
    return 'mp4';
  }

  _createVideoElement(loop) {
    const video = document.createElement('video');
    video.muted = true;
    video.loop = loop;
    video.playsInline = true;
    video.autoplay = true;
    video.crossOrigin = 'anonymous';
    video._mediaTime = null;
    video._mediaPerfMs = 0;
    video._captureTime = undefined;
    if (typeof video.requestVideoFrameCallback === 'function') {
      const onFrame = (now, metadata) => {
        if (video._disposed) return;
        video._mediaTime = metadata.mediaTime;
        video._mediaPerfMs = now;
        video._captureTime = metadata.captureTime;
        video.requestVideoFrameCallback(onFrame);
      };
      video.requestVideoFrameCallback(onFrame);
    }
    return video;
  }

  _createVideoTexture(video) {
    const texture = new THREE.VideoTexture(video);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    return texture;
  }

  async _connectWhep(entry) {
    if (entry.disposed || typeof RTCPeerConnection === 'undefined') {
      this.onStatus?.(`[${entry.camId}] 当前环境不支持 WebRTC RTCPeerConnection`);
      return;
    }

    const endpoint = entry.url.replace(/^whep:\/\//i, 'https://').replace(/^webrtc:\/\//i, 'https://');
    const pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] });
    entry.pc = pc;
    pc.addTransceiver('video', { direction: 'recvonly' });

    pc.ontrack = (ev) => {
      if (entry.disposed) return;
      entry.retryCount = 0;
      entry.video.srcObject = ev.streams?.[0] || new MediaStream([ev.track]);
      entry.video.play().catch(() => {});
      this.onStatus?.(`[${entry.camId}] WHEP WebRTC 视频轨已连接`);
    };

    pc.onconnectionstatechange = () => {
      if (entry.disposed) return;
      if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
        this._scheduleWhepReconnect(entry);
      }
    };

    try {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      await this._waitForIceComplete(pc, 1200);

      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/sdp' },
        body: pc.localDescription.sdp
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const answerSdp = await res.text();
      if (!entry.disposed) {
        await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });
      }
    } catch (err) {
      if (!entry.disposed) {
        this.onStatus?.(`[${entry.camId}] WHEP 信令连接失败: ${err.message}`);
        this._scheduleWhepReconnect(entry);
      }
    }
  }

  _waitForIceComplete(pc, timeoutMs) {
    if (pc.iceGatheringState === 'complete') return Promise.resolve();
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, timeoutMs);
      const onState = () => {
        if (pc.iceGatheringState === 'complete') {
          clearTimeout(timer);
          pc.removeEventListener('icegatheringstatechange', onState);
          resolve();
        }
      };
      pc.addEventListener('icegatheringstatechange', onState);
    });
  }

  _scheduleWhepReconnect(entry) {
    if (entry.disposed || entry.reconnectTimer || entry.retryCount >= 5) return;
    const delayMs = Math.min(2000 * Math.pow(2, entry.retryCount), 16000);
    entry.retryCount += 1;
    this.onStatus?.(`[${entry.camId}] WHEP 将在 ${(delayMs / 1000).toFixed(0)}s 后第 ${entry.retryCount} 次重连...`);

    entry.reconnectTimer = setTimeout(() => {
      entry.reconnectTimer = null;
      if (entry.disposed) return;
      if (entry.pc) {
        entry.pc.close();
        entry.pc = null;
      }
      this._connectWhep(entry);
    }, delayMs);
  }

  _readVideoClock(video, nowMs = typeof performance !== 'undefined' ? performance.now() : 0) {
    if (video._mediaTime !== null && video._mediaTime !== undefined && nowMs - video._mediaPerfMs < 120) {
      const rate = video.playbackRate || 1;
      const extrapolated = video._mediaTime + Math.max(0, (nowMs - video._mediaPerfMs) / 1000) * rate;
      if (Number.isFinite(video.duration) && video.duration > 0) {
        return extrapolated % video.duration;
      }
      return extrapolated;
    }
    return video.currentTime;
  }

  /**
   * 获取当前首个正在播放的 MP4 主时钟，用于多路同步回放对齐与外部 3D 轨迹同步
   */
  getMasterMp4Time(nowMs = typeof performance !== 'undefined' ? performance.now() : 0) {
    for (const entry of this.entries.values()) {
      if (
        entry.type === 'mp4' &&
        entry.video &&
        !entry.suspended &&
        !entry.video.paused &&
        entry.video.readyState >= 2 &&
        Number.isFinite(entry.video.duration) &&
        entry.video.duration > 1
      ) {
        return this._readVideoClock(entry.video, nowMs);
      }
    }
    return null;
  }

  /**
   * 主帧时钟：media = 主 MP4 媒体时间（秒）；epoch = 当前呈现帧的采集时刻（Unix 毫秒），
   * 取首个正在播放的实时流，优先用 requestVideoFrameCallback 的 captureTime，缺失时用"当前时间 - liveLatencyMs"
   * @returns {number|null}
   */
  getMasterFrameClock(clock, nowMs = typeof performance !== 'undefined' ? performance.now() : 0) {
    if (clock !== 'epoch') return this.getMasterMp4Time(nowMs);
    for (const entry of this.entries.values()) {
      if (entry.type === 'mp4' || entry.type === 'canvas' || !entry.video || entry.suspended || entry.video.paused || entry.video.readyState < 2) continue;
      const v = entry.video;
      if (v._captureTime !== undefined && v._captureTime !== null) {
        return performance.timeOrigin + v._captureTime + (nowMs - v._mediaPerfMs);
      }
      return Date.now() - this.liveLatencyMs;
    }
    return null;
  }

  _getMasterMp4Time(nowMs) {
    return this.getMasterMp4Time(nowMs);
  }

  /**
   * 与 CameraScheduler 槽位联动：非激活流超过宽限期自动暂停解码，切回自动恢复并追齐主时钟
   */
  syncActiveCameras(activeIdSet, nowMs = performance.now(), graceMs = 3000) {
    const masterTime = this._getMasterMp4Time();
    for (const [camId, entry] of this.entries.entries()) {
      if (!entry.video || entry.autoSuspend === false) continue;

      if (activeIdSet.has(camId)) {
        entry.lastActiveMs = nowMs;
        if (entry.suspended) {
          entry.suspended = false;
          if (
            entry.type === 'mp4' &&
            masterTime !== null &&
            Number.isFinite(entry.video.duration) &&
            entry.video.duration > 1
          ) {
            entry.video.currentTime = masterTime % entry.video.duration;
          }
          if (!this._visibilitySuspended) entry.video.play().catch(() => {});
        }
      } else if (!entry.suspended && nowMs - entry.lastActiveMs > graceMs) {
        entry.suspended = true;
        entry.video.pause();
      }
    }
  }

  /**
   * 每帧驱动：刷新测试画布动画 + 自动背景建模与在线自适应更新 + 多路 MP4 锁相环（PLL）平滑时钟同步
   */
  update(elapsed, nowMs = performance.now()) {
    if (nowMs - (this._lastClockSyncMs || 0) >= CLOCK_PLL_INTERVAL_MS) {
      this._lastClockSyncMs = nowMs;
      let masterEntry = null;
      let masterTime = null;
      for (const entry of this.entries.values()) {
        if (
          entry.type === 'mp4' &&
          entry.video &&
          !entry.suspended &&
          !entry.video.paused &&
          entry.video.readyState >= 2 &&
          Number.isFinite(entry.video.duration) &&
          entry.video.duration > 1
        ) {
          masterEntry = entry;
          masterTime = this._readVideoClock(entry.video, nowMs);
          if (entry.video.playbackRate !== 1.0) entry.video.playbackRate = 1.0;
          break;
        }
      }

      if (masterTime !== null) {
        for (const entry of this.entries.values()) {
          if (
            entry === masterEntry ||
            entry.type !== 'mp4' ||
            !entry.video ||
            entry.suspended ||
            entry.video.paused ||
            entry.video.readyState < 2 ||
            !Number.isFinite(entry.video.duration) ||
            entry.video.duration <= 1
          ) {
            continue;
          }
          const slaveTime = this._readVideoClock(entry.video, nowMs);
          const action = computeClockSyncAction(slaveTime, masterTime, entry.video.duration);
          if (action.mode === 'seek') {
            entry.video.currentTime = action.targetTime;
            entry.video._mediaTime = action.targetTime;
            entry.video._mediaPerfMs = nowMs;
            if (entry.video.playbackRate !== 1.0) entry.video.playbackRate = 1.0;
          } else if (Math.abs((entry.video.playbackRate || 1.0) - action.playbackRate) > 0.004) {
            entry.video.playbackRate = action.playbackRate;
          }
        }
      }
    }

    for (const entry of this.entries.values()) {
      if (entry.canvasAsset) {
        if (this.foregroundMode !== 'clean_bg') entry.canvasAsset.update(elapsed);
      } else if (entry.autoBg && !entry.autoBg.done) {
        this._tickAutoBackground(entry, nowMs);
      } else {
        this._tickAdaptiveBackground(entry, nowMs);
      }
    }
  }

  updateCanvases(elapsed) {
    this.update(elapsed);
  }

  getCaptureSource(camId) {
    const entry = this.entries.get(camId);
    if (!entry) return null;
    return entry.video || entry.canvasEl || null;
  }

  getVideoElement(camId) {
    return this.entries.get(camId)?.video || null;
  }

  /**
   * 为指定相机手动绑定本地静态背景底图文件（PNG/JPG），覆盖自动时域建模
   */
  bindLocalBackgroundFile(camId, file) {
    const entry = this.entries.get(camId);
    if (!entry || !file || typeof Image === 'undefined') return null;
    if (entry.bgObjectUrl) {
      URL.revokeObjectURL(entry.bgObjectUrl);
      entry.bgObjectUrl = null;
    }
    const objectUrl = URL.createObjectURL(file);
    entry.bgObjectUrl = objectUrl;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (entry.disposed || this.entries.get(camId) !== entry) return;
      entry.hasExplicitBg = true;
      entry.autoBg = null;
      this._setBackgroundSource(entry, img);
      this.onStatus?.(`[${camId}] 已手动更换静态背景底图: ${file.name}`);
    };
    img.src = objectUrl;
    return entry;
  }

  /**
   * 清除显式底图锁定并立刻重新采集 9 帧时域中值建模（应对无人基准时段错位）
   */
  resetAutoBackground(camId) {
    const entry = this.entries.get(camId);
    if (!entry) return false;
    entry.hasExplicitBg = false;
    entry.adaptiveBg = null;
    entry.autoBg = this._createAutoBgState();
    this.onStatus?.(`[${camId}] 正在重新采样 9 帧时域中值干净底图...`);
    return true;
  }

  releaseCamera(camId) {
    const entry = this.entries.get(camId);
    if (!entry) return;
    entry.disposed = true;
    if (entry.reconnectTimer) {
      clearTimeout(entry.reconnectTimer);
      entry.reconnectTimer = null;
    }
    if (entry.pc) {
      entry.pc.close();
      entry.pc = null;
    }
    if (entry.video) {
      entry.video._disposed = true;
      entry.video.pause();
      entry.video.srcObject = null;
      entry.video.removeAttribute('src');
      entry.video.load();
    }
    if (entry.objectUrl) URL.revokeObjectURL(entry.objectUrl);
    if (entry.bgObjectUrl) URL.revokeObjectURL(entry.bgObjectUrl);
    if (entry.videoTexture) entry.videoTexture.dispose();
    if (entry.bgTexture) entry.bgTexture.dispose();
    this.entries.delete(camId);
  }

  disposeAll() {
    for (const camId of Array.from(this.entries.keys())) {
      this.releaseCamera(camId);
    }
  }
}
