/**
 * 3D 轨迹时间线：把"按时间取一对相邻帧 + 插值系数"的取样抽象出来，
 * 离线录制的轨迹 JSON 与实时 AI 流共用同一套下游逻辑（p0 + (p1 - p0) * frac）。
 * bracket(tSec) 的时间单位恒为秒；epoch 时钟的毫秒值先经 clockToSec 归一。
 */

/**
 * 离线录制轨迹（如 tracks_w16.json）：按主 MP4 媒体时间循环取样
 */
export class RecordedTrackTimeline {
  constructor(data) {
    this.fps = data.fps || 15;
    this.duration = data.duration || 20;
    this.frames = data.frames || [];
    this.clock = 'media';
  }

  clockToSec(t) {
    return t;
  }

  /**
   * @returns {{list0: Array, list1: Array, frac: number}|null}
   */
  bracket(tSec) {
    if (!this.frames.length) return null;
    const fFloat = (tSec % this.duration) * this.fps;
    const idx0 = Math.floor(fFloat) % this.frames.length;
    const idx1 = (idx0 + 1) % this.frames.length;
    return {
      list0: this.frames[idx0] || [],
      list1: this.frames[idx1] || [],
      frac: fFloat - Math.floor(fFloat)
    };
  }
}

/**
 * 实时 AI 流的轨迹缓冲：乱序 / 重复帧容忍，窗口内插值，窗口外短时外推、再短时保持、最后失效
 */
export class LiveTrackTimeline {
  constructor({ horizonSec = 10, maxExtrapolateSec = 0.3, staleSec = 1.0 } = {}) {
    this.horizonSec = horizonSec;
    this.maxExtrapolateSec = maxExtrapolateSec;
    this.staleSec = staleSec;
    this.clock = 'media';
    this.frames = []; // [{ t(秒), objects }]，按 t 升序
  }

  clockToSec(t) {
    return this.clock === 'epoch' ? t / 1000 : t;
  }

  clear() {
    this.frames = [];
  }

  get newestSec() {
    return this.frames.length ? this.frames[this.frames.length - 1].t : null;
  }

  /**
   * @param {number} tSec 帧时间（秒，已按时钟归一）
   * @param {Array} objects 内部轨迹对象
   */
  push(tSec, objects) {
    const newest = this.newestSec;
    // 回放循环重启：新帧时间远小于缓冲区最新帧，旧缓冲作废
    if (newest !== null && tSec < newest - 2) this.frames = [];

    let i = this.frames.length;
    while (i > 0 && this.frames[i - 1].t > tSec) i--;
    if (i > 0 && this.frames[i - 1].t === tSec) this.frames[i - 1] = { t: tSec, objects };
    else this.frames.splice(i, 0, { t: tSec, objects });

    const cutoff = this.frames[this.frames.length - 1].t - this.horizonSec;
    let drop = 0;
    while (drop < this.frames.length && this.frames[drop].t < cutoff) drop++;
    if (drop) this.frames.splice(0, drop);
  }

  /**
   * 时刻 tSec 处最新帧落后多少秒（无数据返回 Infinity）
   */
  lagSec(tSec) {
    const newest = this.newestSec;
    return newest === null ? Infinity : tSec - newest;
  }

  /**
   * @returns {{list0: Array, list1: Array, frac: number}|null}
   */
  bracket(tSec) {
    const n = this.frames.length;
    if (!n) return null;
    const first = this.frames[0];
    const last = this.frames[n - 1];
    if (tSec < first.t) return null;

    if (tSec <= last.t) {
      if (n === 1) return { list0: last.objects, list1: last.objects, frac: 0 };
      let i = n - 2;
      while (i > 0 && this.frames[i].t > tSec) i--;
      const a = this.frames[i];
      const b = this.frames[i + 1];
      return { list0: a.objects, list1: b.objects, frac: (tSec - a.t) / (b.t - a.t) };
    }

    const ahead = tSec - last.t;
    if (ahead <= this.maxExtrapolateSec && n >= 2) {
      const prev = this.frames[n - 2];
      return { list0: prev.objects, list1: last.objects, frac: (tSec - prev.t) / (last.t - prev.t) };
    }
    if (ahead <= this.staleSec) return { list0: last.objects, list1: last.objects, frac: 0 };
    return null;
  }
}
