/**
 * WebGL2 PBO（PIXEL_PACK_BUFFER + fenceSync）双缓冲异步像素读取器：
 * 消除同步 gl.readPixels 引起的 CPU-GPU 管线排空阻塞（Pipeline Stall）。
 * 在不支持 WebGL2 的环境或首帧冷启动时自动无缝回退同步读取。
 */
export class AsyncPixelReader {
  constructor() {
    this._width = 0;
    this._height = 0;
    this._byteLength = 0;
    this._slots = [];
    this._readIdx = 0;
    this._gl = null;
    this._hasCompletedOnce = false;
  }

  _ensureSlots(gl, width, height) {
    const byteLength = width * height * 4;
    if (this._gl === gl && this._width === width && this._height === height && this._slots.length === 2) {
      return;
    }
    this.dispose();
    this._gl = gl;
    this._width = width;
    this._height = height;
    this._byteLength = byteLength;
    this._readIdx = 0;
    this._hasCompletedOnce = false;

    for (let i = 0; i < 2; i++) {
      const pbo = gl.createBuffer();
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, byteLength, gl.STREAM_READ);
      this._slots.push({ pbo, sync: null, pending: false, timestampMs: 0 });
    }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  }

  /**
   * 非阻塞轮询已完成的上一帧 PBO 数据并写入 outPixels
   * @returns {{ready: boolean, timestampMs: number}}
   */
  poll(renderer, outPixels) {
    if (!renderer.capabilities?.isWebGL2 || this._slots.length < 2) {
      return { ready: false, timestampMs: 0 };
    }
    const gl = renderer.getContext();
    if (gl !== this._gl) return { ready: false, timestampMs: 0 };

    // 优先检查最早发起的槽位
    for (let k = 0; k < 2; k++) {
      const idx = (this._readIdx + k) % 2;
      const slot = this._slots[idx];
      if (!slot.pending || !slot.sync) continue;

      const status = gl.clientWaitSync(slot.sync, 0, 0);
      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, outPixels, 0, this._byteLength);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        gl.deleteSync(slot.sync);
        slot.sync = null;
        slot.pending = false;
        this._readIdx = (idx + 1) % 2;
        this._hasCompletedOnce = true;
        return { ready: true, timestampMs: slot.timestampMs };
      }
      if (status === gl.WAIT_FAILED) {
        gl.deleteSync(slot.sync);
        slot.sync = null;
        slot.pending = false;
      }
    }
    return { ready: false, timestampMs: 0 };
  }

  /**
   * 当前是否存在尚未收回的异步读取请求
   */
  get hasPending() {
    return this._slots.some((s) => s.pending);
  }

  /**
   * 在当前已绑定并渲染完毕的 RenderTarget 上发起读取：
   * - 首帧冷启动（尚未有任何异步结果返回过）或非 WebGL2：执行一次同步读取保证立即可用，同时预热异步管线
   * - 后续帧：绑定空闲 PBO 执行零阻塞异步 DMA 传输并插入 fenceSync
   * @returns {'sync' | 'async' | 'busy'}
   */
  beginRead(renderer, target, width, height, outPixels, timestampMs = 0) {
    const isWebGL2 = !!renderer.capabilities?.isWebGL2;
    if (!isWebGL2) {
      renderer.readRenderTargetPixels(target, 0, 0, width, height, outPixels);
      return 'sync';
    }

    const gl = renderer.getContext();
    this._ensureSlots(gl, width, height);

    if (!this._hasCompletedOnce) {
      renderer.readRenderTargetPixels(target, 0, 0, width, height, outPixels);
      this._hasCompletedOnce = true;
      return 'sync';
    }

    const freeSlot = this._slots.find((s) => !s.pending);
    if (!freeSlot) return 'busy';

    // 当前 RenderTarget 刚执行完 renderer.render()，其 FBO 正绑定在当前上下文上
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, freeSlot.pbo);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);

    freeSlot.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    freeSlot.pending = true;
    freeSlot.timestampMs = timestampMs;
    gl.flush();
    return 'async';
  }

  dispose() {
    if (this._gl && this._slots.length) {
      const gl = this._gl;
      for (const slot of this._slots) {
        if (slot.sync) gl.deleteSync(slot.sync);
        if (slot.pbo) gl.deleteBuffer(slot.pbo);
      }
    }
    this._slots = [];
    this._gl = null;
    this._hasCompletedOnce = false;
  }
}
