import { LiveTrackTimeline } from './trackTimeline.js';
import { LiveMaskAtlas } from './liveMaskAtlas.js';

const RECONNECT_MIN_MS = 2000;
const RECONNECT_MAX_MS = 16000;
const CLOCK_REPORT_MS = 500;
const RATE_WINDOW_MS = 1000;

/**
 * 纯算法：协议对象 -> 应用内部轨迹对象
 * 协议：yaw 以 +Z 为 0 绕 +Y；框 [u0, v0, u1, v1] 原点在左上、v 向下。
 * 内部（沿用数据集约定）：yaw 比协议少 PI/2（下游再加回去）；框 v 翻转为 [u0, 1 - v1, u1, 1 - v0]
 */
export function trackObjectFromProtocol(o) {
  const b = {};
  for (const [camId, box] of Object.entries(o.b || {})) {
    b[camId] = [box[0], 1 - box[3], box[2], 1 - box[1]];
  }
  return { id: o.id, cls: o.cls, p: o.p, s: o.s, yaw: (o.yaw ?? 0) - Math.PI * 0.5, b };
}

/**
 * 实时 AI 流客户端（协议 v1，见 docs/AI_STREAM_PROTOCOL.md）：
 * WebSocket 生命周期（指数退避重连）、3D 轨迹与掩膜入缓冲、回放服务器的时钟回报与统计
 */
export class AiStreamClient {
  constructor({ url, onStatus = null, onHello = null }) {
    this.url = url;
    this.onStatus = onStatus;
    this.onHello = onHello;
    this.timeline = new LiveTrackTimeline();
    this.maskAtlas = null;
    this.replay = false;
    this.stats = { connected: false, tracksPerSec: 0, masksPerSec: 0, lagMs: Infinity, reconnects: 0, malformed: 0, detections: 0 };

    this._ws = null;
    this._disposed = false;
    this._retry = 0;
    this._reconnectTimer = null;
    this._lastClockSendMs = -Infinity;
    this._lastClockValue = null;
    this._trackStamps = [];
    this._maskStamps = [];
    this._detectionNoticeSent = false;
    this._connect();
  }

  _status(msg) {
    this.onStatus?.(msg);
  }

  _connect() {
    if (this._disposed) return;
    let ws;
    try {
      ws = new WebSocket(this.url);
    } catch (err) {
      this._status(`[AI 流] 地址无效: ${err.message}`);
      return;
    }
    this._ws = ws;
    ws.onopen = () => {
      this._retry = 0;
      this.stats.connected = true;
      this._status('[AI 流] 已连接');
    };
    ws.onmessage = (ev) => {
      try {
        this._handle(JSON.parse(ev.data));
      } catch {
        this.stats.malformed++;
      }
    };
    ws.onclose = () => {
      if (this._ws === ws) this._ws = null;
      this.stats.connected = false;
      if (this._disposed) return;
      this._status('[AI 流] 连接断开，重连中...');
      this._scheduleReconnect();
    };
    ws.onerror = () => {};
  }

  _scheduleReconnect() {
    if (this._disposed || this._reconnectTimer) return;
    const delay = Math.min(RECONNECT_MIN_MS * Math.pow(2, this._retry), RECONNECT_MAX_MS);
    this._retry++;
    this._reconnectTimer = setTimeout(() => {
      this._reconnectTimer = null;
      this.stats.reconnects++;
      this._connect();
    }, delay);
  }

  _handle(msg) {
    if (!msg || typeof msg.type !== 'string') {
      this.stats.malformed++;
      return;
    }
    if (msg.type === 'hello') {
      if (msg.protocol !== 1) {
        this.stats.malformed++;
        return;
      }
      this.timeline.clock = msg.clock === 'epoch' ? 'epoch' : 'media';
      this.timeline.clear();
      this.replay = !!msg.replay;
      const cams = Array.isArray(msg.cameras) ? msg.cameras : [];
      if (cams.length && Array.isArray(msg.maskSize)) {
        const same = this.maskAtlas && this.maskAtlas.camIds.join() === cams.join() && this.maskAtlas.tileW === msg.maskSize[0] && this.maskAtlas.tileH === msg.maskSize[1];
        if (!same) {
          this.maskAtlas?.dispose();
          this.maskAtlas = new LiveMaskAtlas(cams, msg.maskSize);
        }
      }
      this._lastClockSendMs = -Infinity;
      this.onHello?.(msg, this);
      return;
    }
    if (msg.type === 'tracks') {
      if (!Array.isArray(msg.objects) || !Number.isFinite(msg.t)) throw new Error('bad tracks');
      this.timeline.push(this.timeline.clockToSec(msg.t), msg.objects.map(trackObjectFromProtocol));
      this._trackStamps.push(performance.now());
      return;
    }
    if (msg.type === 'masks') {
      if (!this.maskAtlas || !Array.isArray(msg.rle) || !Array.isArray(msg.size) || !Number.isFinite(msg.t)) throw new Error('bad masks');
      this.maskAtlas.push(msg.camId, this.timeline.clockToSec(msg.t), msg.size, msg.rle);
      this._maskStamps.push(performance.now());
      return;
    }
    if (msg.type === 'detections') {
      this.stats.detections++;
      if (!this._detectionNoticeSent) {
        this._detectionNoticeSent = true;
        this._status('[AI 流] 收到 2D 检测流，当前版本仅消费 3D 轨迹');
      }
      return;
    }
    this.stats.malformed++;
  }

  /**
   * 每帧调用：刷新统计；回放服务器按 500 ms 回报浏览器的媒体播放位置
   * @param {number} nowMs
   * @param {number|null} clockValue 当前主时钟（media 为秒，epoch 为毫秒），无则 null
   */
  tick(nowMs, clockValue) {
    const trim = (arr) => {
      while (arr.length && nowMs - arr[0] > RATE_WINDOW_MS) arr.shift();
      return arr.length;
    };
    this.stats.tracksPerSec = trim(this._trackStamps);
    this.stats.masksPerSec = trim(this._maskStamps);
    this.stats.lagMs =
      clockValue === null || clockValue === undefined
        ? Infinity
        : this.timeline.lagSec(this.timeline.clockToSec(clockValue)) * 1000;

    if (this.replay && this.timeline.clock === 'media' && clockValue !== null && clockValue !== undefined && this._ws?.readyState === 1 && (nowMs - this._lastClockSendMs >= CLOCK_REPORT_MS || (this._lastClockValue !== null && this._lastClockValue - clockValue > 1))) {
      // 播放位置大幅回退（视频循环 / seek）时立即上报，不等下一个 500 ms 周期
      this._lastClockSendMs = nowMs;
      this._ws.send(JSON.stringify({ type: 'clock', mediaTime: clockValue }));
    }
    this._lastClockValue = clockValue ?? null;
  }

  dispose() {
    this._disposed = true;
    clearTimeout(this._reconnectTimer);
    this._reconnectTimer = null;
    if (this._ws) {
      this._ws.onclose = null;
      this._ws.close();
      this._ws = null;
    }
    this.stats.connected = false;
    this.maskAtlas?.dispose();
    this.maskAtlas = null;
  }
}
