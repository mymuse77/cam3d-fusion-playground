import * as THREE from 'three';
import { computeMaskAtlasTiles } from './videoBillboard.js';

const MASK_TOLERANCE_SEC = 0.15;
const MASK_RING_SEC = 1.0;

/**
 * 纯算法：解码行程编码的二值前景掩膜（自左上角起行优先，游程长度交替，首段为 0，可为 0 长）
 * @returns {Uint8Array} 长度 w * h，取值 0 / 255
 */
export function decodeMaskRle(rle, w, h) {
  const out = new Uint8Array(w * h);
  let pos = 0;
  let value = 0;
  for (const run of rle) {
    const end = Math.min(w * h, pos + run);
    if (value) out.fill(255, pos, end);
    pos = end;
    value ^= 255;
  }
  return out;
}

/**
 * 实时 AI 掩膜图集：每路相机一块瓦片（2 列、ceil(n/2) 行，与离线掩膜视频同布局同寻址），
 * 按时钟从近 1 秒的掩膜环中取最接近的一帧写入同一张 RGBA DataTexture
 */
export class LiveMaskAtlas {
  constructor(camIds, maskSize) {
    this.camIds = camIds;
    this.tileW = maskSize[0];
    this.tileH = maskSize[1];
    this.cols = 2;
    this.rows = Math.max(1, Math.ceil(camIds.length / this.cols));
    this.tiles = computeMaskAtlasTiles(camIds, [this.cols, this.rows]);
    this._atlasW = this.cols * this.tileW;
    this._atlasH = this.rows * this.tileH;

    this._data = new Uint8Array(this._atlasW * this._atlasH * 4);
    for (let i = 3; i < this._data.length; i += 4) this._data[i] = 255;
    this.texture = new THREE.DataTexture(this._data, this._atlasW, this._atlasH, THREE.RGBAFormat);
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
    this.texture.needsUpdate = true;

    this._rings = new Map(camIds.map((id) => [id, []])); // camId -> [{ t, mask }]
    this._shown = new Map(); // camId -> 当前写入瓦片的 ring 条目
  }

  push(camId, tSec, size, rle) {
    const ring = this._rings.get(camId);
    if (!ring) return;
    let mask = decodeMaskRle(rle, size[0], size[1]);
    if (size[0] !== this.tileW || size[1] !== this.tileH) mask = this._resample(mask, size[0], size[1]);

    // 回放循环重启：新掩膜时间远早于环内最新帧，旧环作废（否则新帧会被窗口裁剪立刻丢掉）
    if (ring.length && tSec < ring[ring.length - 1].t - 2) ring.length = 0;
    let i = ring.length;
    while (i > 0 && ring[i - 1].t > tSec) i--;
    if (i > 0 && ring[i - 1].t === tSec) ring[i - 1] = { t: tSec, mask };
    else ring.splice(i, 0, { t: tSec, mask });

    const cutoff = ring[ring.length - 1].t - MASK_RING_SEC;
    while (ring.length && ring[0].t < cutoff) ring.shift();
  }

  _resample(mask, w, h) {
    const out = new Uint8Array(this.tileW * this.tileH);
    for (let y = 0; y < this.tileH; y++) {
      const sy = Math.min(h - 1, Math.floor(((y + 0.5) * h) / this.tileH));
      for (let x = 0; x < this.tileW; x++) {
        out[y * this.tileW + x] = mask[sy * w + Math.min(w - 1, Math.floor(((x + 0.5) * w) / this.tileW))];
      }
    }
    return out;
  }

  /**
   * @param {number} clockTSec 当前时钟（秒）
   */
  update(clockTSec) {
    let changed = false;
    for (const [camId, ring] of this._rings) {
      let best = null;
      for (const e of ring) {
        if (Math.abs(e.t - clockTSec) <= MASK_TOLERANCE_SEC && (!best || Math.abs(e.t - clockTSec) < Math.abs(best.t - clockTSec))) {
          best = e;
        }
      }
      if (best === (this._shown.get(camId) ?? null)) continue;
      if (best) this._blit(camId, best.mask);
      if (best) this._shown.set(camId, best);
      else this._shown.delete(camId);
      changed = changed || !!best;
    }
    if (changed) this.texture.needsUpdate = true;
  }

  _blit(camId, mask) {
    const idx = this.camIds.indexOf(camId);
    const col = idx % this.cols;
    const row = Math.floor(idx / this.cols);
    const px0 = col * this.tileW;
    const py0 = (this.rows - 1 - row) * this.tileH; // 数据行自下而上，顶部瓦片位于最高的数据行
    for (let y = 0; y < this.tileH; y++) {
      let dst = ((py0 + (this.tileH - 1 - y)) * this._atlasW + px0) * 4;
      const src = y * this.tileW;
      for (let x = 0; x < this.tileW; x++, dst += 4) {
        const v = mask[src + x];
        this._data[dst] = v;
        this._data[dst + 1] = v;
        this._data[dst + 2] = v;
      }
    }
  }

  /**
   * @returns {{texture: THREE.Texture, tile: number[]}|null} 该路相机当前时钟附近无掩膜时返回 null
   */
  getTile(camId) {
    const tile = this.tiles.get(camId);
    if (!tile || !this._shown.has(camId)) return null;
    return { texture: this.texture, tile };
  }

  dispose() {
    this.texture.dispose();
    this._rings.clear();
    this._shown.clear();
  }
}
