#!/usr/bin/env python3
"""
NVIDIA PhysicalAI-SmartSpaces（MTMC_Tracking_2025）任意场景一键准备脚本：从零下载到前端可加载的融合预设。

  python scripts/prepare_nvidia_scene.py --scene val/Lab_000 --slug lab000 \
      --cams Camera_0000,Camera_0001,Camera_0003,Camera_0006,Camera_0008,Camera_0009

步骤（结果缓存在 .tmp_nvidia_<slug>/，可用 --steps 只跑其中几步）：
  meta    下载 calibration.json / map.png / ground_truth.json
  video   FFmpeg 远程截取每路片段并转 1280x720 H.264（不下载整段原片）
  align   用标注 2D 框与视频前景的重合度自动测出"标注帧 = 片段帧 + 偏移"
  bg      按标注框剔除人物后做时域中值，得到干净静态底图
  depth   HTTP Range 按需读取每路少量深度帧（整份深度图数十 GB，只取约几十 MB），按标注框去人
  model   多路深度融合为 2.5D 高度场 + 多路底图带遮挡校验烘焙贴图，纯 Python 写出 GLB（不依赖 Blender）
  config  NVIDIA Z-Up OpenCV 内外参 -> Three.js Y-Up，写出 park_cameras_<slug>.json
  tracks  导出前端 3D 轨迹 tracks_<slug>.json（15 Hz）
  masks   YOLO11n-seg 实例分割 + 标注框内轮廓闭合，生成逐帧掩膜图集 masks_<slug>.mp4

依赖：ffmpeg、opencv-python、numpy、scipy、h5py、ultralytics（masks 步骤，首次运行自动下载 yolo11n-seg.pt）。
"""
import argparse
import json
import math
import struct
import subprocess
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruct_nvidia_mesh import HTTPRangeFile  # noqa: E402
from generate_all_ai_masks import (  # noqa: E402
    compute_shadow_free_diff,
    fill_external_contours,
    start_ffmpeg_writer,
    temporal_stabilize,
    try_grabcut_fill,
)

HF_ROOT = "https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/main/MTMC_Tracking_2025"
SRC_FPS = 30
OUT_W, OUT_H = 1280, 720
TRACK_STEP = 2            # 轨迹导出间隔（30 fps -> 15 Hz，前端线性插值）
MASK_TILE = (640, 360)    # 掩膜图集单路瓦片
DEPTH_SAMPLE_FRAMES = [0, 90, 180, 270]
GRID_RES = 0.04           # 高度场分辨率（米）
SEE_THROUGH_FLOOR_FRAC = 0.25  # 一格内超过此比例的点落在地面上，视为铁丝网 / 栏杆等透空结构，不建成实体
TEX_SIZE = 2048

# NVIDIA Z-Up 世界 -> Three.js Y-Up：(X, Y, Z) -> (X, Z, -Y)
T_Z2Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


class Scene:
    def __init__(self, args):
        self.args = args
        self.scene = args.scene
        self.slug = args.slug
        self.cams = args.cams.split(",")
        self.tmp = ROOT / f".tmp_nvidia_{self.slug}"
        self.out = ROOT / "public" / f"demo-nvidia-{self.slug}"
        self.url_prefix = f"/demo-nvidia-{self.slug}"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.base = f"{HF_ROOT}/{self.scene}"
        self.start_frame = int(round(args.start_sec * SRC_FPS))
        self.n_frames = int(round(args.duration * SRC_FPS))
        self._cal = self._gt = None

    # ---------- 公共数据 ----------
    @property
    def cal(self):
        if self._cal is None:
            self._cal = json.loads((self.tmp / "calibration.json").read_text(encoding="utf-8"))
        return self._cal

    @property
    def gt(self):
        if self._gt is None:
            print("[GT] 读取 ground_truth.json ...", flush=True)
            self._gt = json.loads((self.tmp / "ground_truth.json").read_text(encoding="utf-8"))
        return self._gt

    def sensor(self, cid):
        return next(s for s in self.cal["sensors"] if s["id"] == cid)

    def state(self):
        p = self.tmp / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def save_state(self, **kv):
        st = self.state()
        st.update(kv)
        (self.tmp / "state.json").write_text(json.dumps(st, indent=2), encoding="utf-8")

    @property
    def gt_offset(self):
        """标注帧号 = 片段帧号 + gt_offset"""
        return self.start_frame + self.state().get("alignShift", 0)

    @property
    def center(self):
        """场景中心（NVIDIA 世界坐标 X/Y，米）：取所选相机位置包围盒中心，Three.js 原点放在这里"""
        st = self.state()
        if "center" in st:
            return np.array(st["center"])
        pos = np.array([cam_pose(self.sensor(c))[1][:2] for c in self.cams])
        c = (pos.min(0) + pos.max(0)) / 2
        self.save_state(center=[float(c[0]), float(c[1])])
        return c

    def to_three(self, p_w):
        """(3, N) NVIDIA 世界点 -> (3, N) Three.js 点"""
        off = np.array([self.center[0], self.center[1], 0.0])[:, None]
        return T_Z2Y @ (p_w - off)


def cam_pose(sensor):
    M = np.array(sensor["extrinsicMatrix"], dtype=np.float64)
    R, t = M[:, :3], M[:, 3]
    return R, -R.T @ t


def download(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        return
    print(f"[META] 下载 {dst.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(dst)


def gt_box_mask(objs, cid, w, h, pad):
    mask = np.zeros((h, w), dtype=bool)
    sx, sy = w / 1920.0, h / 1080.0
    for o in objs:
        b = o.get("2d bounding box visible", {}).get(cid)
        if not b:
            continue
        x1, y1 = max(0, int(b[0] * sx) - pad), max(0, int(b[1] * sy) - pad)
        x2, y2 = min(w, int(b[2] * sx) + pad), min(h, int(b[3] * sy) + pad + int(10 * sy))
        mask[y1:y2, x1:x2] = True
    return mask


def read_all_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


# ---------- 步骤 ----------
def step_meta(s: Scene):
    for f in ("calibration.json", "map.png", "ground_truth.json"):
        download(f"{s.base}/{f}", s.tmp / f)
    ids = [x["id"] for x in s.cal["sensors"]]
    missing = [c for c in s.cams if c not in ids]
    if missing:
        raise SystemExit(f"场景里没有相机 {missing}，可选：{ids}")


def step_video(s: Scene):
    def pull(cid):
        dst = s.out / f"{cid.lower()}.mp4"
        if dst.exists() and dst.stat().st_size > 100_000:
            return
        print(f"[VIDEO] 截取 {cid} {s.args.start_sec}s + {s.args.duration}s ...", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{s.args.start_sec}", "-t", f"{s.args.duration}", "-i", f"{s.base}/videos/{cid}.mp4",
            "-vf", f"scale={OUT_W}:{OUT_H}", "-r", str(SRC_FPS), "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst),
        ], check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(pull, s.cams))
    for cid in s.cams:
        n = int(cv2.VideoCapture(str(s.out / f"{cid.lower()}.mp4")).get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[VIDEO] {cid}: {n} 帧", flush=True)


def step_align(s: Scene):
    """对每个候选偏移，统计标注框内"相对时域中值背景发生变化"的像素占比，取最大者"""
    shifts = range(-6, 7)
    score = np.zeros(len(shifts))
    for cid in s.cams:
        frames = read_all_frames(s.out / f"{cid.lower()}.mp4")
        small = [cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA) for f in frames]
        bg = np.median(np.stack(small[:: max(1, len(small) // 40)]), axis=0).astype(np.int16)
        for k in range(30, len(small) - 30, 10):
            fg = np.abs(small[k].astype(np.int16) - bg).max(axis=2) > 30
            for j, sh in enumerate(shifts):
                box = gt_box_mask(s.gt.get(str(s.start_frame + k + sh), []), cid, 480, 270, pad=0)
                if box.any():
                    score[j] += (fg & box).sum() / box.sum()
    best = list(shifts)[int(np.argmax(score))]
    print("[ALIGN] 偏移 -> 得分: " + ", ".join(f"{sh:+d}:{v:.1f}" for sh, v in zip(shifts, score)), flush=True)
    print(f"[ALIGN] 标注帧 = 片段帧 + {s.start_frame} {best:+d}", flush=True)
    s.save_state(alignShift=best)


def step_bg(s: Scene):
    for cid in s.cams:
        frames = read_all_frames(s.out / f"{cid.lower()}.mp4")
        idx = np.linspace(0, len(frames) - 1, 45, dtype=int)
        stack = []
        for i in idx:
            f = frames[i].astype(np.float32)
            f[gt_box_mask(s.gt.get(str(s.gt_offset + int(i)), []), cid, OUT_W, OUT_H, pad=14)] = np.nan
            stack.append(f)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 全程被人占据的像素为全 NaN，下面统一修补
            clean = np.nanmedian(np.stack(stack), axis=0)
        holes = np.isnan(clean[..., 0])
        out = np.nan_to_num(clean, nan=120.0).astype(np.uint8)
        if holes.any():
            out = cv2.inpaint(out, cv2.dilate(holes.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)), 9, cv2.INPAINT_TELEA)
        cv2.imwrite(str(s.out / f"{cid.lower()}_bg.png"), out)
        print(f"[BG] {cid}: 全程被人占据需修补的像素 {holes.mean() * 100:.2f}%", flush=True)


def step_depth(s: Scene):
    def fetch(cid):
        dst = s.tmp / f"{cid}_static_depth.npy"
        if dst.exists():
            return
        rf = HTTPRangeFile(f"{s.base}/depth_maps/{cid}.h5")
        frames = []
        with h5py.File(rf, "r") as f:
            for fid in DEPTH_SAMPLE_FRAMES:
                key = f"distance_to_image_plane_{fid:05d}.png"
                if key not in f:
                    continue
                d = f[key][()].astype(np.float32) / 1000.0
                d[gt_box_mask(s.gt.get(str(fid), []), cid, d.shape[1], d.shape[0], pad=12)] = np.nan
                d[(d <= 0.2) | (d > 60.0)] = np.nan
                frames.append(d)
        if not frames:
            raise RuntimeError(f"{cid}.h5 中没有所需深度帧")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            static = np.nan_to_num(np.nanmax(np.stack(frames), axis=0), nan=0.0).astype(np.float32)
        np.save(dst, static)
        print(f"[DEPTH] {cid}: {len(frames)} 帧，下载 {rf.bytes_fetched / 1e6:.1f} MB / {rf.size / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, s.cams))


def backproject(s: Scene, cid, stride=2):
    depth = np.load(s.tmp / f"{cid}_static_depth.npy")
    sensor = s.sensor(cid)
    K = np.array(sensor["intrinsicMatrix"])
    R, cam_pos = cam_pose(sensor)
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:stride, 0:W:stride].astype(np.float64)
    z = depth[::stride, ::stride].astype(np.float64)
    ok = z > 0.3
    u, v, z = uu[ok], vv[ok], z[ok]
    p_cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
    return s.to_three(R.T @ p_cam + cam_pos[:, None])


def step_model(s: Scene):
    # 1. 自动确定地面与墙高：地面 = 高度分布最低的密集层；墙顶上限取"相机最低安装高度 - 0.3 m"，滤掉天花板与灯具
    pts = np.concatenate([backproject(s, c) for c in s.cams], axis=1)
    cam_h = min(cam_pose(s.sensor(c))[1][2] for c in s.cams)
    y = pts[1]
    hist, edges = np.histogram(y[(y > -1) & (y < 1)], bins=200)
    floor_y = float(edges[np.argmax(hist)] + (edges[1] - edges[0]) / 2)
    cap = float(cam_h - 0.3)
    pts = pts[:, (y > floor_y - 0.1) & (y < cap)]
    xz = pts[[0, 2]]
    lo, hi = np.percentile(xz, 0.5, axis=1), np.percentile(xz, 99.5, axis=1)
    half = float(np.ceil(max(np.abs(lo).max(), np.abs(hi).max()) * 10) / 10 + 0.2)
    print(f"[MODEL] 地面高度 {floor_y:+.3f} m（理论 0），墙顶上限 {cap:.2f} m，场景半宽 {half:.1f} m", flush=True)

    # 2. 高度场：每格取最高点，3x3 中值去飞点
    n = int(round(2 * half / GRID_RES))
    ix = np.clip(((pts[0] + half) / GRID_RES).astype(int), 0, n - 1)
    iz = np.clip(((pts[2] + half) / GRID_RES).astype(int), 0, n - 1)
    hmax = np.zeros((n, n), dtype=np.float32)
    count = np.zeros((n, n), dtype=np.int32)
    floor_count = np.zeros((n, n), dtype=np.int32)
    rel = (pts[1] - floor_y).astype(np.float32)
    np.maximum.at(hmax, (iz, ix), rel)
    np.add.at(count, (iz, ix), 1)
    np.add.at(floor_count, (iz, ix), (rel < 0.05).astype(np.int32))
    seen = count > 0
    # 高度场每格取最高点，会把透空的铁丝网隔断、栏杆变成实心墙并挡住后面的人：能透过去看到地面的格子按地面处理
    see_through = seen & (floor_count > SEE_THROUGH_FLOOR_FRAC * count)
    hf = np.where(see_through, 0.0, hmax).astype(np.float32)
    med = median_filter(hf, size=3)
    hf = median_filter(np.where(np.abs(hf - med) > 0.25, med, hf), size=3)
    hf[hf < 0.04] = 0.0
    print(f"[MODEL] 透空格（判为地面）{(see_through & (hmax > 0.3)).sum()} 个")
    print(f"[MODEL] 高度场 {n}x{n}，观测覆盖 {seen.mean() * 100:.1f}%，凸起格 {(hf > 0.04).mean() * 100:.1f}%，最高 {hf.max():.2f} m", flush=True)

    # 3. 烘焙贴图：每个纹素对应高度场表面点，投到各路相机，深度图校验可见后按距离 / 离画面边缘加权取底图颜色
    g = (np.arange(TEX_SIZE) + 0.5) / TEX_SIZE * 2 * half - half
    gx, gz = np.meshgrid(g, g)
    gy = cv2.resize(hf, (TEX_SIZE, TEX_SIZE), interpolation=cv2.INTER_NEAREST) + floor_y
    p_t = np.stack([gx.ravel(), gy.ravel(), gz.ravel()])
    p_w = T_Z2Y.T @ p_t + np.array([s.center[0], s.center[1], 0.0])[:, None]
    acc = np.zeros((p_w.shape[1], 3), np.float32)
    wsum = np.zeros(p_w.shape[1], np.float32)
    for cid in s.cams:
        sensor = s.sensor(cid)
        K = np.array(sensor["intrinsicMatrix"])
        M = np.array(sensor["extrinsicMatrix"])
        pc = M[:, :3] @ p_w + M[:, 3:4]
        zc = pc[2]
        idx = np.where(zc > 0.3)[0]
        u = K[0, 0] * pc[0, idx] / zc[idx] + K[0, 2]
        v = K[1, 1] * pc[1, idx] / zc[idx] + K[1, 2]
        inside = (u >= 4) & (u < 1916) & (v >= 4) & (v < 1076)
        idx, u, v = idx[inside], u[inside], v[inside]
        depth = np.load(s.tmp / f"{cid}_static_depth.npy")
        d = depth[v.astype(int), u.astype(int)]
        vis = (d > 0) & (zc[idx] <= d + 0.15)
        idx, u, v = idx[vis], u[vis], v[vis]
        bg = cv2.cvtColor(cv2.imread(str(s.out / f"{cid.lower()}_bg.png")), cv2.COLOR_BGR2RGB).astype(np.float32)
        cols = bg[(v * OUT_H / 1080).astype(int).clip(0, OUT_H - 1), (u * OUT_W / 1920).astype(int).clip(0, OUT_W - 1)]
        edge = np.clip(np.minimum(np.minimum(u, 1920 - u) / 192, np.minimum(v, 1080 - v) / 108), 0.05, 1)
        w = edge / np.maximum(zc[idx], 1.0) ** 2
        acc[idx] += cols * w[:, None]
        wsum[idx] += w
    # 相机没拍到的纹素用数据集俯视图 map.png 兜底（像素 = (世界坐标 + translation) * scaleFactor，v 轴向下）
    s0 = s.cal["sensors"][0]
    sf, tr = s0["scaleFactor"], s0["translationToGlobalCoordinates"]
    top = cv2.cvtColor(cv2.imread(str(s.tmp / "map.png")), cv2.COLOR_BGR2RGB)
    mh, mw = top.shape[:2]
    mx = np.round((p_w[0] + tr["x"]) * sf).astype(int).clip(0, mw - 1)
    my = np.round(mh - (p_w[1] + tr["y"]) * sf).astype(int).clip(0, mh - 1)
    fallback = top[my, mx].astype(np.float32)
    tex = np.where(wsum[:, None] > 0, acc / np.maximum(wsum, 1e-6)[:, None], fallback).clip(0, 255).astype(np.uint8)
    tex = tex.reshape(TEX_SIZE, TEX_SIZE, 3)
    print(f"[MODEL] 贴图烘焙：{(wsum > 0).mean() * 100:.1f}% 纹素被相机拍到，其余用 map.png 俯视图兜底", flush=True)
    cv2.imwrite(str(s.tmp / "baked_atlas.jpg"), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(tex, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 4. 网格：平地用一块地面，凸起格（及其一圈邻格）建高度场网格；两者共用烘焙贴图
    elev = hf > 0.04
    keep = np.zeros_like(elev)
    for dz in (-1, 0, 1):
        for dx in (-1, 0, 1):
            keep |= np.roll(np.roll(elev, dz, 0), dx, 1)
    cells = (np.arange(n) + 0.5) * GRID_RES - half
    vid = np.full((n, n), -1, np.int64)
    kz, kx = np.nonzero(keep)
    vid[kz, kx] = np.arange(len(kz))
    pos = np.stack([cells[kx], hf[kz, kx] + 0.002, cells[kz]], 1).astype(np.float32)
    q = (vid[:-1, :-1] >= 0) & (vid[:-1, 1:] >= 0) & (vid[1:, :-1] >= 0) & (vid[1:, 1:] >= 0)
    q &= elev[:-1, :-1] | elev[:-1, 1:] | elev[1:, :-1] | elev[1:, 1:]
    a, b, c, d = vid[:-1, :-1][q], vid[:-1, 1:][q], vid[1:, :-1][q], vid[1:, 1:][q]
    idx = np.stack([a, c, b, b, c, d], 1).reshape(-1).astype(np.uint32)
    floor_pos = np.array([[-half, 0, -half], [half, 0, -half], [-half, 0, half], [half, 0, half]], np.float32)
    floor_idx = np.array([0, 2, 1, 1, 2, 3], np.uint32)
    glb = s.out / f"nvidia_{s.slug}.glb"
    write_glb(glb, [("Floor", floor_pos, floor_idx, True), ("DepthMesh", pos, idx, False)], half, jpg.tobytes())
    print(f"[MODEL] 写出 {glb.name}：{len(pos)} 顶点 / {len(idx) // 3} 三角形，{glb.stat().st_size / 1e6:.1f} MB", flush=True)
    s.save_state(floorY=floor_y, halfSpan=half)


def vertex_normals(pos, idx):
    tri = idx.reshape(-1, 3)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    nrm = np.zeros_like(pos)
    for k in range(3):
        np.add.at(nrm, tri[:, k], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    return nrm.astype(np.float32)


def write_glb(path: Path, meshes, half, jpg: bytes):
    """最小 glTF 2.0 二进制写出：每个网格一个节点，共用一张嵌入的烘焙贴图（UV = 俯视平面投影）"""
    blob = bytearray()
    views, accessors, gl_meshes, nodes = [], [], [], []

    def add(data: bytes, target=None):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **({"target": target} if target else {})})
        blob.extend(data)
        return len(views) - 1

    def acc(arr, kind, ctype, target, minmax=False):
        a = {"bufferView": add(arr.tobytes(), target), "componentType": ctype, "count": len(arr), "type": kind}
        if minmax:
            a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(a)
        return len(accessors) - 1

    for name, pos, idx, walkable in meshes:
        uv = np.stack([(pos[:, 0] + half) / (2 * half), (pos[:, 2] + half) / (2 * half)], 1).astype(np.float32)
        attrs = {
            "POSITION": acc(pos, "VEC3", 5126, 34962, minmax=True),
            "NORMAL": acc(vertex_normals(pos, idx), "VEC3", 5126, 34962),
            "TEXCOORD_0": acc(uv, "VEC2", 5126, 34962),
        }
        gl_meshes.append({"name": name, "primitives": [{"attributes": attrs, "indices": acc(idx, "SCALAR", 5125, 34963), "material": 0}]})
        nodes.append({"name": name, "mesh": len(gl_meshes) - 1, **({"extras": {"isWalkable": True}} if walkable else {})})
    img_view = add(jpg)
    while len(blob) % 4:
        blob.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "cam3d-fusion-playground prepare_nvidia_scene.py"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "materials": [{"name": "Baked", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.9}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987}],
        "images": [{"bufferView": img_view, "mimeType": "image/jpeg"}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


def step_config(s: Scene):
    st = s.state()
    floor_y = st.get("floorY", 0.0)
    cams = []
    for cid in s.cams:
        sensor = s.sensor(cid)
        K = np.array(sensor["intrinsicMatrix"])
        R, cam_pos = cam_pose(sensor)
        attrs = {a["name"]: a["value"] for a in sensor.get("attributes", [])}
        sx, sy = OUT_W / float(attrs.get("frameWidth", 1920)), OUT_H / float(attrs.get("frameHeight", 1080))
        fy = K[1, 1] * sy
        # OpenCV 相机系 (+x 右, +y 下, +z 前) -> Three.js 相机系 (+x 右, +y 上, -z 前)
        M = np.eye(4)
        M[:3, :3] = T_Z2Y @ R.T @ np.diag([1.0, -1.0, -1.0])
        M[:3, 3] = s.to_three(cam_pos[:, None])[:, 0] - np.array([0, floor_y, 0])
        cams.append({
            "id": cid.lower(),
            "name": f"{s.args.label} {cid}",
            "type": "fixed",
            "enabled": True,
            "intrinsics": {
                "width": OUT_W, "height": OUT_H,
                "fx": round(K[0, 0] * sx, 4), "fy": round(fy, 4), "cx": round(K[0, 2] * sx, 4), "cy": round(K[1, 2] * sy, 4),
                "fovY": round(math.degrees(2 * math.atan(OUT_H / (2 * fy))), 4),
                "depthFovScale": 1.12, "near": 0.5, "far": round(2.2 * st.get("halfSpan", 15.0) + 6, 1),
            },
            "distortion": {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0},
            "extrinsics": {"matrixWorldRowMajor": [round(float(v), 6) for v in M.ravel()]},
            "stream": {
                "url": f"{s.url_prefix}/{cid.lower()}.mp4",
                "bgUrl": f"{s.url_prefix}/{cid.lower()}_bg.png",
                "type": "mp4",
                "autoSuspend": True,
            },
        })
    cfg_path = s.out / f"park_cameras_{s.slug}.json"
    old = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    scene = {**old.get("scene", {}), "glbUrl": f"{s.url_prefix}/nvidia_{s.slug}.glb", "description": f"NVIDIA {s.scene}（{len(cams)} 路）"}
    cfg = {"version": f"3.0-nvidia-{s.slug}", "dataset": f"NVIDIA PhysicalAI-SmartSpaces / MTMC_Tracking_2025 / {s.scene}", "scene": scene, "cameras": cams}
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CONFIG] 写出 {cfg_path.name}", flush=True)


def update_scene_fields(s: Scene, **fields):
    cfg_path = s.out / f"park_cameras_{s.slug}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["scene"].update(fields)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def classify(raw):
    t = (raw or "").lower()
    if "person" in t:
        return "person"
    if any(k in t for k in ("fourier", "digit", "humanoid", "robot")):
        return "robot"
    return "agv"


def step_tracks(s: Scene):
    floor_y = s.state().get("floorY", 0.0)
    frames, ids = [], {}
    for k in range(0, s.n_frames, TRACK_STEP):
        items = []
        for o in s.gt.get(str(s.gt_offset + k), []):
            loc, scale = o.get("3d location"), o.get("3d bounding box scale")
            if not loc or not scale:
                continue
            foot = s.to_three(np.array([[loc[0]], [loc[1]], [loc[2] - scale[2] / 2]]))[:, 0]
            boxes = {}
            for cid in s.cams:
                b = o.get("2d bounding box visible", {}).get(cid)
                if not b:
                    continue
                u1, u2 = max(0, (b[0] - 4) / 1920), min(1, (b[2] + 4) / 1920)
                v1, v2 = max(0, (b[1] - 4) / 1080), min(1, (b[3] + 4) / 1080)
                if u2 - u1 >= 0.008 and v2 - v1 >= 0.015:
                    boxes[cid.lower()] = [round(u1, 4), round(1 - v2, 4), round(u2, 4), round(1 - v1, 4)]
            if not boxes:
                continue
            cls = classify(o.get("object type"))
            ids.setdefault(cls, set()).add(o["object id"])
            items.append({
                "id": int(o["object id"]), "cls": cls, "rawType": o.get("object type"),
                "p": [round(float(foot[0]), 3), round(max(0.0, float(foot[1]) - floor_y), 3), round(float(foot[2]), 3)],
                "s": [round(max(scale[0], scale[1]), 2), round(scale[2], 2)],
                "yaw": round(float(o.get("3d bounding box rotation", [0, 0, 0])[2]), 3),
                "b": boxes,
            })
        frames.append(items)
    out = s.out / f"tracks_{s.slug}.json"
    out.write_text(json.dumps({"fps": SRC_FPS / TRACK_STEP, "duration": s.args.duration, "startFrame": s.gt_offset, "frames": frames}, separators=(",", ":")), encoding="utf-8")
    update_scene_fields(s, tracksUrl=f"{s.url_prefix}/{out.name}")
    print(f"[TRACKS] {out.name}: {len(frames)} 帧，目标 " + ", ".join(f"{k}={len(v)}" for k, v in ids.items()), flush=True)


def step_masks(s: Scene):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(8)
    model = YOLO(str(s.tmp / "yolo11n-seg.pt"))  # 不存在时 ultralytics 自动下载到该路径
    tw, th = MASK_TILE
    cols = 2
    rows = math.ceil(len(s.cams) / cols)
    sx, sy = tw / 1920.0, th / 1080.0
    caps = [cv2.VideoCapture(str(s.out / f"{c.lower()}.mp4")) for c in s.cams]
    bgs = [cv2.resize(cv2.imread(str(s.out / f"{c.lower()}_bg.png")), (tw, th), interpolation=cv2.INTER_AREA).astype(np.int16) for c in s.cams]
    out = s.out / f"masks_{s.slug}.mp4"
    proc = start_ffmpeg_writer(out, tw * cols, th * rows, SRC_FPS)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    prev = [None] * len(s.cams)
    t0 = time.time()
    for k in range(s.n_frames):
        imgs = []
        for cap in caps:
            ok, f = cap.read()
            if not ok:
                break
            imgs.append(cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA))
        if len(imgs) < len(caps):
            break
        results = model.predict(imgs, imgsz=512, classes=[0], conf=0.10, retina_masks=True, verbose=False)
        objs = s.gt.get(str(s.gt_offset + k), [])
        atlas = np.zeros((th * rows, tw * cols), np.uint8)
        for i, cid in enumerate(s.cams):
            ai = np.zeros((th, tw), np.uint8)
            if results[i].masks is not None and len(results[i].masks.data):
                m = (results[i].masks.data.cpu().numpy().max(0) > 0.35).astype(np.uint8) * 255
                ai = fill_external_contours(cv2.resize(m, (tw, th)) if m.shape != (th, tw) else m, 16.0)
            diff = compute_shadow_free_diff(imgs[i], bgs[i], 18)
            roi = np.zeros((th, tw), np.uint8)
            filled_all = np.zeros((th, tw), np.uint8)
            for o in objs:
                b = o.get("2d bounding box visible", {}).get(cid)
                if not b:
                    continue
                x1, y1 = max(0, int(b[0] * sx) - 6), max(0, int(b[1] * sy) - 6)
                x2, y2 = min(tw, int(b[2] * sx) + 6), min(th, int(b[3] * sy) + 6)
                if x2 - x1 < 4 or y2 - y1 < 6:
                    continue
                roi[y1:y2, x1:x2] = 255
                filled = fill_external_contours(cv2.morphologyEx(diff[y1:y2, x1:x2], cv2.MORPH_CLOSE, kernel), 12.0)
                cov = np.count_nonzero(np.maximum(ai[y1:y2, x1:x2], filled) > 127) / max((x2 - x1) * (y2 - y1), 1)
                if cov < 0.35 and (x2 - x1) * (y2 - y1) >= 180:
                    gc = try_grabcut_fill(imgs[i][y1:y2, x1:x2], diff[y1:y2, x1:x2])
                    if gc is not None:
                        filled = np.maximum(filled, gc)
                filled_all[y1:y2, x1:x2] = np.maximum(filled_all[y1:y2, x1:x2], filled)
            comb = np.maximum(ai, filled_all)
            if objs:
                comb = np.bitwise_and(comb, roi)
            comb = temporal_stabilize(prev[i], comb)
            prev[i] = comb
            r, c = divmod(i, cols)
            atlas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.GaussianBlur(comb, (3, 3), 0)
        proc.stdin.write(atlas.tobytes())
        if (k + 1) % 100 == 0:
            print(f"[MASKS] {k + 1}/{s.n_frames} 帧 ({time.time() - t0:.0f}s)", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode:
        raise RuntimeError("掩膜视频编码失败")
    update_scene_fields(s, maskAtlasUrl=f"{s.url_prefix}/{out.name}", maskCamOrder=[c.lower() for c in s.cams], maskAtlasGrid=[cols, rows])
    print(f"[MASKS] 写出 {out.name}（{out.stat().st_size / 1e6:.1f} MB）", flush=True)


STEPS = {
    "meta": step_meta, "video": step_video, "align": step_align, "bg": step_bg, "depth": step_depth,
    "model": step_model, "config": step_config, "tracks": step_tracks, "masks": step_masks,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="如 val/Lab_000、train/Warehouse_003")
    ap.add_argument("--slug", required=True, help="输出目录名 public/demo-nvidia-<slug>/")
    ap.add_argument("--cams", required=True, help="逗号分隔的相机 ID（前端同屏最多 6 路）")
    ap.add_argument("--label", default="NVIDIA", help="相机名称前缀")
    ap.add_argument("--start-sec", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--steps", default=",".join(STEPS), help="逗号分隔，默认全部：" + ",".join(STEPS))
    args = ap.parse_args()
    if len(args.cams.split(",")) > 6:
        raise SystemExit("前端同屏最多 6 路相机（MAX_CAMS = 6）")
    s = Scene(args)
    for name in args.steps.split(","):
        t0 = time.time()
        STEPS[name](s)
        print(f"== {name} 完成（{time.time() - t0:.0f}s）", flush=True)


if __name__ == "__main__":
    main()
