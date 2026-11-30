/**
 * 留出相机量化评估 · 采集端
 * 依次把每一路监控相机从融合中剔除（留出），再把主观察相机锁定到它的位姿，
 * 抓取"其余相机融合出的画面"，供 score.py 与该相机真实拍到的画面逐像素比较。
 *
 * 用法：先 `npm run dev`，再 `node tools/eval/capture.mjs [--url http://localhost:5173] [--out .tmp_eval/latest]
 *        [--preset btn-load-nvidia] [--modes freeview,billboard] [--cams camera,camera_01]`
 * 依赖本机已安装的 Chrome（channel: 'chrome'），以及 src/main.js 在开发态注册的 window.__fusion 接口
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, cur, i, arr) => (cur.startsWith('--') ? [...acc, [cur.slice(2), arr[i + 1]]] : acc), [])
);
const BASE_URL = args.url || 'http://localhost:5173';
const OUT_DIR = path.resolve(args.out || '.tmp_eval/latest');
const PRESET = args.preset || 'btn-load-nvidia';
// 可做留出评估的预设：各路视频帧级同步、带逐帧 AI 掩膜，且相机无畸变（主画布可与原始画面逐像素对齐）
const PRESET_CONFIGS = {
  'btn-load-nvidia': '/demo-nvidia-w16/park_cameras_w16.json',
  'btn-load-nvidia-lab': '/demo-nvidia-lab000/park_cameras_lab000.json'
};
if (!PRESET_CONFIGS[PRESET]) throw new Error(`预设 ${PRESET} 尚不支持留出评估`);
const MODES = (args.modes || 'freeview,billboard').split(',').filter(Boolean);
// 动态前景的固定取样时刻（秒，视频媒体时间）：各模式、各次运行都取同一批帧，结果才可比
const SAMPLE_TIMES = [2.0, 4.5, 7.0, 9.5, 12.0, 14.5, 17.0, 19.5];
const WIDTH = 1280;
const HEIGHT = 720;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--autoplay-policy=no-user-gesture-required', '--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist']
});
const page = await browser.newPage({ viewport: { width: WIDTH, height: HEIGHT }, deviceScaleFactor: 1 });
const consoleErrors = [];
page.on('console', (m) => m.type() === 'error' && consoleErrors.push(m.text().slice(0, 500)));
page.on('pageerror', (e) => consoleErrors.push(`pageerror: ${e.message}`));
page.on('dialog', (d) => {
  consoleErrors.push(`dialog: ${d.message()}`);
  d.dismiss();
});

await page.goto(BASE_URL, { waitUntil: 'load' });
await page.waitForFunction(() => !!window.__fusion, null, { timeout: 15000 });
await page.click(`#${PRESET}`);

/** 等待：除留出相机外全部处于可用状态，留出相机已停止解码（不再被任何前景模块取用） */
async function waitSettled(heldOut, timeoutMs = 60000) {
  const t0 = Date.now();
  for (;;) {
    const st = await page.evaluate(() => window.__fusion.status());
    const others = Object.entries(st.live).filter(([id]) => id !== heldOut);
    const ok =
      others.length > 0 &&
      others.every(([, live]) => live) &&
      (heldOut === null || (!st.live[heldOut] && !st.slots.includes(heldOut)));
    if (ok) return st;
    if (Date.now() - t0 > timeoutMs) throw new Error(`等待相机就绪超时: ${JSON.stringify(st)}`);
    await sleep(250);
  }
}

async function grab(file, opts) {
  const shot = await page.evaluate((o) => window.__fusion.capture(o), opts);
  if (shot.width !== WIDTH || shot.height !== HEIGHT) {
    throw new Error(`画布尺寸 ${shot.width}x${shot.height} 与评估分辨率 ${WIDTH}x${HEIGHT} 不一致`);
  }
  fs.writeFileSync(path.join(OUT_DIR, file), Buffer.from(shot.png.split(',')[1], 'base64'));
  return shot.camTimes;
}

await waitSettled(null);
const cameras = await page.evaluate(() => window.__fusion.cameras());
const initial = await page.evaluate(() => window.__fusion.status());
const config = await page.evaluate((url) => fetch(url).then((r) => r.json()), PRESET_CONFIGS[PRESET]);
const wanted = args.cams ? args.cams.split(',') : cameras.map((c) => c.id);

const meta = {
  preset: PRESET,
  width: WIDTH,
  height: HEIGHT,
  modes: MODES,
  sampleTimes: SAMPLE_TIMES,
  externalTracks: initial.externalTracks,
  cameras,
  scene: config.scene,
  streams: Object.fromEntries(config.cameras.map((c) => [c.id, c.stream])),
  heldOut: []
};

await page.evaluate(() => window.__fusion.setOverlaysVisible(false));

for (const camId of wanted) {
  const cam = cameras.find((c) => c.id === camId);
  if (!cam) throw new Error(`相机 ${camId} 不在相机池中`);
  const t0 = Date.now();

  await page.evaluate(
    ({ ids, held }) => {
      ids.forEach((id) => window.__fusion.setCameraEnabled(id, id !== held));
      window.__fusion.lockPoseToCamera(held);
      window.__fusion.setForegroundMode('clean_bg');
    },
    { ids: cameras.map((c) => c.id), held: camId }
  );
  await waitSettled(camId);
  // 等自动色彩匹配、深度图与底图纹理稳定
  await sleep(4000);

  const entry = { id: camId, static: `${camId}_static.png`, coverage: `${camId}_coverage.png`, samples: [] };
  await grab(entry.static, {});
  await grab(entry.coverage, { probe: true });

  for (const mode of MODES) {
    await page.evaluate((m) => window.__fusion.setForegroundMode(m), mode);
    // 模式切换后的着色器编译、轨迹命中计数与淡入需要时间；取样时刻最早为 2 s，循环回绕后同样留有余量
    await sleep(2500);
    for (const t of SAMPLE_TIMES) {
      const file = `${camId}_${mode}_${t.toFixed(1)}.png`;
      const camTimes = await grab(file, { atMediaTime: t });
      entry.samples.push({ mode, targetTime: t, file, camTimes });
    }
  }
  meta.heldOut.push(entry);
  console.log(`[capture] 留出 ${camId} 完成，用时 ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}

meta.consoleErrors = consoleErrors;
fs.writeFileSync(path.join(OUT_DIR, 'meta.json'), JSON.stringify(meta, null, 2));
console.log(`[capture] 已写入 ${OUT_DIR}（控制台错误 ${consoleErrors.length} 条）`);
await browser.close();
