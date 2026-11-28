#!/usr/bin/env python3
"""
方案一全套离线逐帧高清 AI 实心掩膜流生成脚本：
1. NVIDIA Warehouse_016 (2x3, 1280x1080, 30fps, 全 600 帧逐帧 YOLO11n-seg retina_masks + GT 框闭合 + GrabCut 补实)
2. EPFL Terrace (2x2, 720x576, 25fps, 全 625 帧逐帧 YOLO11n-seg retina_masks + 外轮廓实心填充 + 时域稳像)
3. Blender Park & Blender Dirty (2x1, 1280x360, 24fps, 48 帧 YOLO11n-seg + 干净底图差分实心闭合，覆盖人物与巡检车)
同步更新 4 份 park_cameras_*.json 的 maskAtlasUrl / maskCamOrder / maskAtlasGrid 字段。
"""

import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHT_PATH = ROOT / ".tmp_nvidia_w16" / "yolo11n-seg.pt"


def start_ffmpeg_writer(out_path: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def fill_external_contours(mask_u8: np.ndarray, min_area: float = 12.0) -> np.ndarray:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask_u8)
    for cnt in cnts:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(out, [cnt], -1, 255, thickness=cv2.FILLED)
    return out


def compute_shadow_free_diff(img_bgr: np.ndarray, bg_i16: np.ndarray, diff_thresh: int = 18) -> np.ndarray:
    img_s = img_bgr.astype(np.int16)
    diff_max = np.max(np.abs(img_s - bg_i16), axis=2)
    lum_f = (29 * img_s[:, :, 2] + 59 * img_s[:, :, 1] + 12 * img_s[:, :, 0]) // 100
    lum_b = (29 * bg_i16[:, :, 2] + 59 * bg_i16[:, :, 1] + 12 * bg_i16[:, :, 0]) // 100
    chroma_d = np.abs((img_s[:, :, 2] - lum_f) - (bg_i16[:, :, 2] - lum_b)) + np.abs(
        (img_s[:, :, 0] - lum_f) - (bg_i16[:, :, 0] - lum_b)
    )
    cast_sh = (lum_f < (lum_b * 93) // 100) & (lum_f > (lum_b * 54) // 100) & (chroma_d < 12)
    return ((diff_max > diff_thresh) & (~cast_sh)).astype(np.uint8) * 255


def temporal_stabilize(prev_mask: np.ndarray | None, curr_mask: np.ndarray) -> np.ndarray:
    if prev_mask is None:
        return curr_mask
    curr_area = float(np.count_nonzero(curr_mask > 127))
    prev_area = float(np.count_nonzero(prev_mask > 127))
    if curr_area == 0 or prev_area == 0:
        return curr_mask
    if abs(curr_area - prev_area) / max(curr_area, prev_area, 1.0) > 0.45:
        return curr_mask
    blended = np.clip(prev_mask.astype(np.float32) * 0.2 + curr_mask.astype(np.float32) * 0.8, 0, 255)
    return blended.astype(np.uint8)


def try_grabcut_fill(img_bgr: np.ndarray, diff_roi: np.ndarray) -> np.ndarray | None:
    h, w = diff_roi.shape
    if h < 16 or w < 16:
        return None
    fg_pixels = np.count_nonzero(diff_roi > 127)
    bg_pixels = diff_roi.size - fg_pixels
    if fg_pixels < 12 or bg_pixels < 12:
        return None
    try:
        gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[0, :] = cv2.GC_BGD
        gc_mask[-1, :] = cv2.GC_BGD
        gc_mask[:, 0] = cv2.GC_BGD
        gc_mask[:, -1] = cv2.GC_BGD
        gc_mask[diff_roi > 127] = cv2.GC_PR_FGD

        cy1, cy2 = h // 4, (3 * h) // 4
        cx1, cx2 = w // 4, (3 * w) // 4
        center_fg = diff_roi[cy1:cy2, cx1:cx2] > 127
        if np.count_nonzero(center_fg) >= 4:
            sub_gc = gc_mask[cy1:cy2, cx1:cx2]
            sub_gc[center_fg] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(img_bgr, gc_mask, None, bgd_model, fgd_model, 1, cv2.GC_INIT_WITH_MASK)
        out = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        return fill_external_contours(out, min_area=12.0)
    except Exception:
        return None


def update_scene_json(json_path: Path, mask_url: str, cam_order: list[str], grid: list[int]):
    cfg = json.loads(json_path.read_text(encoding="utf-8"))
    sc = cfg.setdefault("scene", {})
    sc["maskAtlasUrl"] = mask_url
    sc["maskCamOrder"] = cam_order
    sc["maskAtlasGrid"] = grid
    json_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_nvidia_masks(model: YOLO):
    out_dir = ROOT / "public" / "demo-nvidia-w16"
    gt_path = ROOT / ".tmp_nvidia_w16" / "ground_truth.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    live_cams = ["Camera", "Camera_01", "Camera_02", "Camera_03", "Camera_05", "Camera_06"]
    start_frame = 148
    tile_w, tile_h = 640, 360
    atlas_w, atlas_h = tile_w * 2, tile_h * 3
    sx_src, sy_src = tile_w / 1920.0, tile_h / 1080.0

    caps = [cv2.VideoCapture(str(out_dir / f"{cid.lower()}.mp4")) for cid in live_cams]
    bgs = [
        cv2.resize(cv2.imread(str(out_dir / f"{cid.lower()}_bg.png")), (tile_w, tile_h), interpolation=cv2.INTER_AREA).astype(np.int16)
        for cid in live_cams
    ]
    out_mp4 = out_dir / "masks_w16.mp4"
    proc = start_ffmpeg_writer(out_mp4, atlas_w, atlas_h, 30.0)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    prev_masks = [None] * len(live_cams)
    total_frames = 600
    t0 = time.time()

    print(f"[NVIDIA] 开始全 600 帧逐帧高清掩膜生成 -> {out_mp4.name} ...", flush=True)
    for f_idx in range(total_frames):
        imgs = []
        for cap in caps:
            ret, frm = cap.read()
            if not ret:
                imgs = []
                break
            imgs.append(cv2.resize(frm, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
        if not imgs:
            break

        results = model.predict(
            imgs,
            imgsz=512,
            classes=[0],
            conf=0.10,
            retina_masks=True,
            verbose=False,
        )

        gt_objs = gt.get(str(start_frame + f_idx), [])
        atlas_frame = np.zeros((atlas_h, atlas_w), dtype=np.uint8)

        for c_i, cid in enumerate(live_cams):
            ai_mask = np.zeros((tile_h, tile_w), dtype=np.uint8)
            res = results[c_i]
            if res.masks is not None and len(res.masks.data) > 0:
                m_np = (res.masks.data.cpu().numpy().max(axis=0) > 0.35).astype(np.uint8) * 255
                if m_np.shape != (tile_h, tile_w):
                    m_np = cv2.resize(m_np, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
                ai_mask = fill_external_contours(m_np, min_area=16.0)

            fg_raw = compute_shadow_free_diff(imgs[c_i], bgs[c_i], diff_thresh=18)
            gt_union_roi = np.zeros((tile_h, tile_w), dtype=np.uint8)
            contour_fill_mask = np.zeros((tile_h, tile_w), dtype=np.uint8)

            for o in gt_objs:
                b = o.get("2d bounding box visible", {}).get(cid)
                if not b or len(b) != 4:
                    continue
                x1 = max(0, int(b[0] * sx_src) - 6)
                y1 = max(0, int(b[1] * sy_src) - 6)
                x2 = min(tile_w, int(b[2] * sx_src) + 6)
                y2 = min(tile_h, int(b[3] * sy_src) + 6)
                bw, bh = x2 - x1, y2 - y1
                if bw < 4 or bh < 6:
                    continue
                gt_union_roi[y1:y2, x1:x2] = 255

                sub = fg_raw[y1:y2, x1:x2]
                closed = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, kernel_close)
                filled = fill_external_contours(closed, min_area=12.0)

                ai_sub = ai_mask[y1:y2, x1:x2]
                union_sub = np.maximum(ai_sub, filled)
                cov = float(np.count_nonzero(union_sub > 127)) / max(bw * bh, 1)
                if cov < 0.35 and bw * bh >= 180:
                    gc_filled = try_grabcut_fill(imgs[c_i][y1:y2, x1:x2], sub)
                    if gc_filled is not None:
                        filled = np.maximum(filled, gc_filled)

                contour_fill_mask[y1:y2, x1:x2] = np.maximum(contour_fill_mask[y1:y2, x1:x2], filled)

            if gt_objs:
                combined = np.bitwise_and(np.maximum(ai_mask, contour_fill_mask), gt_union_roi)
            else:
                combined = np.maximum(ai_mask, contour_fill_mask)

            combined = temporal_stabilize(prev_masks[c_i], combined)
            prev_masks[c_i] = combined
            combined = cv2.GaussianBlur(combined, (3, 3), 0)

            col, row = c_i % 2, c_i // 2
            atlas_frame[row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w] = combined

        proc.stdin.write(atlas_frame.tobytes())
        if (f_idx + 1) % 100 == 0:
            print(f"  [NVIDIA] {f_idx + 1}/{total_frames} 帧 ({time.time() - t0:.1f}s)", flush=True)

    proc.stdin.close()
    proc.wait()
    for cap in caps:
        cap.release()
    if proc.returncode != 0:
        raise RuntimeError("NVIDIA masks_w16.mp4 编码失败")

    update_scene_json(
        out_dir / "park_cameras_w16.json",
        "/demo-nvidia-w16/masks_w16.mp4",
        [c.lower() for c in live_cams],
        [2, 3],
    )
    print(f"[NVIDIA] 完成 {out_mp4.name} ({out_mp4.stat().st_size / 1048576:.2f} MB, {time.time() - t0:.1f}s)", flush=True)


def generate_epfl_masks(model: YOLO):
    out_dir = ROOT / "public" / "demo-epfl-terrace"
    cams = ["terrace_c0", "terrace_c1", "terrace_c2", "terrace_c3"]
    tile_w, tile_h = 360, 288
    atlas_w, atlas_h = tile_w * 2, tile_h * 2
    caps = [cv2.VideoCapture(str(out_dir / f"{cid}.mp4")) for cid in cams]
    bgs = [cv2.imread(str(out_dir / f"{cid}_bg.png")).astype(np.int16) for cid in cams]
    out_mp4 = out_dir / "masks_terrace.mp4"
    proc = start_ffmpeg_writer(out_mp4, atlas_w, atlas_h, 25.0)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    prev_masks = [None] * len(cams)
    total_frames = int(caps[0].get(cv2.CAP_PROP_FRAME_COUNT)) or 625
    t0 = time.time()

    print(f"[EPFL] 开始全 {total_frames} 帧逐帧高清掩膜生成 -> {out_mp4.name} ...", flush=True)
    for f_idx in range(total_frames):
        imgs = []
        for cap in caps:
            ret, frm = cap.read()
            if not ret:
                imgs = []
                break
            imgs.append(frm)
        if not imgs:
            break

        results = model.predict(
            imgs,
            imgsz=448,
            classes=[0],
            conf=0.14,
            retina_masks=True,
            verbose=False,
        )

        atlas_frame = np.zeros((atlas_h, atlas_w), dtype=np.uint8)
        for c_i in range(len(cams)):
            res = results[c_i]
            ai_mask = np.zeros((tile_h, tile_w), dtype=np.uint8)
            if res.masks is not None and len(res.masks.data) > 0:
                m_np = (res.masks.data.cpu().numpy().max(axis=0) > 0.35).astype(np.uint8) * 255
                if m_np.shape != (tile_h, tile_w):
                    m_np = cv2.resize(m_np, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
                ai_mask = fill_external_contours(m_np, min_area=20.0)
                ai_mask = cv2.dilate(ai_mask, kernel_dilate, iterations=1)

            # 补充干净前景差分（仅对有显著差异的非阴影区域闭合补洞）
            fg_raw = compute_shadow_free_diff(imgs[c_i], bgs[c_i], diff_thresh=24)
            closed_fg = fill_external_contours(cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, kernel_close), min_area=40.0)
            combined = np.maximum(ai_mask, np.bitwise_and(closed_fg, cv2.dilate(ai_mask, kernel_close)) if np.any(ai_mask) else closed_fg)

            combined = temporal_stabilize(prev_masks[c_i], combined)
            prev_masks[c_i] = combined
            combined = cv2.GaussianBlur(combined, (3, 3), 0)

            col, row = c_i % 2, c_i // 2
            atlas_frame[row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w] = combined

        proc.stdin.write(atlas_frame.tobytes())
        if (f_idx + 1) % 125 == 0:
            print(f"  [EPFL] {f_idx + 1}/{total_frames} 帧 ({time.time() - t0:.1f}s)", flush=True)

    proc.stdin.close()
    proc.wait()
    for cap in caps:
        cap.release()
    if proc.returncode != 0:
        raise RuntimeError("EPFL masks_terrace.mp4 编码失败")

    update_scene_json(
        out_dir / "park_cameras_terrace.json",
        "/demo-epfl-terrace/masks_terrace.mp4",
        cams,
        [2, 2],
    )
    print(f"[EPFL] 完成 {out_mp4.name} ({out_mp4.stat().st_size / 1048576:.2f} MB, {time.time() - t0:.1f}s)", flush=True)


def generate_blender_masks(
    model: YOLO,
    out_dir: Path,
    cam_ids: list[str],
    mp4_names: list[str],
    bg_names: list[str],
    out_name: str,
    json_name: str,
):
    tile_w, tile_h = 640, 360
    atlas_w, atlas_h = tile_w * 2, tile_h
    caps = [cv2.VideoCapture(str(out_dir / m)) for m in mp4_names]
    bgs = [
        cv2.resize(cv2.imread(str(out_dir / bg)), (tile_w, tile_h), interpolation=cv2.INTER_AREA).astype(np.int16)
        for bg in bg_names
    ]
    out_mp4 = out_dir / out_name
    proc = start_ffmpeg_writer(out_mp4, atlas_w, atlas_h, 24.0)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    total_frames = int(caps[0].get(cv2.CAP_PROP_FRAME_COUNT)) or 48
    t0 = time.time()

    print(f"[BLENDER] 开始 {total_frames} 帧高清掩膜生成 -> {out_dir.name}/{out_name} ...", flush=True)
    for _ in range(total_frames):
        imgs = []
        for cap in caps:
            ret, frm = cap.read()
            if not ret:
                imgs = []
                break
            imgs.append(cv2.resize(frm, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
        if not imgs:
            break

        results = model.predict(
            imgs,
            imgsz=640,
            classes=[0],
            conf=0.12,
            retina_masks=True,
            verbose=False,
        )

        atlas_frame = np.zeros((atlas_h, atlas_w), dtype=np.uint8)
        for c_i in range(len(cam_ids)):
            res = results[c_i]
            ai_mask = np.zeros((tile_h, tile_w), dtype=np.uint8)
            if res.masks is not None and len(res.masks.data) > 0:
                m_np = (res.masks.data.cpu().numpy().max(axis=0) > 0.32).astype(np.uint8) * 255
                if m_np.shape != (tile_h, tile_w):
                    m_np = cv2.resize(m_np, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
                ai_mask = fill_external_contours(m_np, min_area=16.0)

            # Blender 干净底图差分 + 15x15 闭运算 + 实心填充（同时完整覆盖巡检员与巡检小车）
            fg_raw = compute_shadow_free_diff(imgs[c_i], bgs[c_i], diff_thresh=14)
            closed_fg = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, kernel_close)
            solid_fg = fill_external_contours(closed_fg, min_area=20.0)

            combined = np.maximum(ai_mask, solid_fg)
            combined = cv2.GaussianBlur(combined, (3, 3), 0)
            atlas_frame[:, c_i * tile_w : (c_i + 1) * tile_w] = combined

        proc.stdin.write(atlas_frame.tobytes())

    proc.stdin.close()
    proc.wait()
    for cap in caps:
        cap.release()
    if proc.returncode != 0:
        raise RuntimeError(f"{out_name} 编码失败")

    mask_url = f"/{out_dir.name}/{out_name}"
    update_scene_json(out_dir / json_name, mask_url, cam_ids, [2, 1])
    print(f"[BLENDER] 完成 {out_dir.name}/{out_name} ({out_mp4.stat().st_size / 1024:.1f} KB, {time.time() - t0:.1f}s)", flush=True)


def main():
    torch.set_num_threads(8)
    print(f"[INIT] 正在加载模型权重 {WEIGHT_PATH} ...", flush=True)
    model = YOLO(str(WEIGHT_PATH))

    generate_blender_masks(
        model,
        ROOT / "public" / "demo-blender",
        ["cam_fixed_01", "cam_fixed_02"],
        ["cam_fixed_01.mp4", "cam_fixed_02.mp4"],
        ["cam_fixed_01_bg.png", "cam_fixed_02_bg.png"],
        "masks_blender.mp4",
        "park_cameras_blender.json",
    )
    generate_blender_masks(
        model,
        ROOT / "public" / "demo-blender-dirty",
        ["cam_dirty_01", "cam_dirty_02"],
        ["cam_dirty_01.mp4", "cam_dirty_02.mp4"],
        ["cam_dirty_01_bg.png", "cam_dirty_02_bg.png"],
        "masks_dirty.mp4",
        "park_cameras_dirty.json",
    )
    generate_epfl_masks(model)
    generate_nvidia_masks(model)
    print("[ALL DONE] 4 套演示数据集 AI 实心掩膜视频与 JSON 配置全部生成完毕！", flush=True)


if __name__ == "__main__":
    main()
