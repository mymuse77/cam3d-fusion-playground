#!/usr/bin/env python3
"""
留出相机量化评估 · 打分端

读取 capture.mjs 的输出，把"剔除某路相机后、由其余相机融合出的该相机视角画面"与该相机真实拍到的画面比较：

静态场景（纯静态背景模式 vs 该相机的静态背景底图），只统计被视频投影完全覆盖的像素：
  PSNR / SSIM / 清晰度比（融合画面与真实画面的拉普拉斯能量之比，< 1 表示融合后变糊）

动态前景（各前景模式 vs 该相机同一时刻的真实视频帧），只统计前景区域
（真实画面的 AI 掩膜外扩一圈 ∪ 融合画面里相对纯背景发生变化的像素，后者用于惩罚画错位置的重影）：
  PSNR / SSIM / 轮廓 IoU，并给出"完全不画前景"（纯静态背景）在同一区域上的得分作为下限参照；
  漏画率 = 真实画面里的目标（掩膜连通域）中，被融合前景覆盖不足 20% 的比例；
  可见区漏画率 = 只统计脚下地面被其余相机投影覆盖的目标（其余相机看得到它所在的位置），
  排除"留出后根本没有相机能看到"的固有盲区；
  重影占比 = 融合前景像素中落在真实掩膜外扩范围之外的比例；
  IoU 上限 = 把真实帧本身当作融合结果、按同一口径（相对该相机底图的差分）算出的轮廓 IoU：
  与背景撞色的衣物、掩膜本身的粗糙度都会让"完美结果"也到不了 1，各模式的 IoU 应对照这个上限来读

用法：python tools/eval/score.py [--dir .tmp_eval/latest]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "public"

FG_DIFF_THRESH = 24      # 融合画面相对纯背景的最大通道差超过此值视为前景
REF_MASK_DILATE_PX = 15  # 真实掩膜外扩半径：把轮廓附近的错位与光晕纳入评分区域
COVERAGE_ERODE_PX = 2    # 覆盖区内缩，剔除抗锯齿边缘的半覆盖像素
SSIM_MARGIN_PX = 5       # SSIM 窗口半径：静态评分只取窗口完全落在覆盖区内的像素
MIN_TARGET_PX = 300      # 小于此面积的掩膜连通域视为噪点，不计入漏画率
MISS_OVERLAP = 0.2       # 目标被融合前景覆盖的比例低于此值记为漏画


def public_path(url: str) -> Path:
    return PUBLIC / url.lstrip("/")


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def decode_frames(path: Path, indices: set) -> dict:
    """顺序解码取帧（不依赖 seek 精度）"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    out = {}
    last = max(indices)
    idx = 0
    while idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in indices:
            out[idx] = frame
        idx += 1
    cap.release()
    missing = indices - out.keys()
    if missing:
        raise RuntimeError(f"{path.name} 缺少帧 {sorted(missing)}")
    return out


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    diff = a[mask].astype(np.float64) - b[mask].astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 / mse)


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """标准 SSIM（灰度，11x11 高斯窗 sigma=1.5）逐像素图"""
    x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda m: cv2.GaussianBlur(m, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def laplacian_energy(img: np.ndarray, mask: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_64F, ksize=3))[mask]))


def disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def mask_tile(frame: np.ndarray, cam_id: str, order: list, grid: list, size: tuple) -> np.ndarray:
    """从 AI 掩膜图集帧中裁出指定相机的瓦片（行优先，第 0 行在画面顶部），缩放到评估分辨率并二值化"""
    cols, rows = grid
    idx = order.index(cam_id)
    th, tw = frame.shape[0] // rows, frame.shape[1] // cols
    r, c = idx // cols, idx % cols
    tile = frame[r * th:(r + 1) * th, c * tw:(c + 1) * tw, 1]
    return cv2.resize(tile, size, interpolation=cv2.INTER_LINEAR) > 127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / ".tmp_eval" / "latest"))
    args = ap.parse_args()
    run = Path(args.dir)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    size = (meta["width"], meta["height"])
    scene = meta["scene"]
    mask_path = public_path(scene["maskAtlasUrl"])
    mask_order, mask_grid = scene["maskCamOrder"], scene["maskAtlasGrid"]
    diag_dir = run / "diag"
    diag_dir.mkdir(exist_ok=True)

    static_rows, dynamic_rows, skipped = [], [], 0
    for held in meta["heldOut"]:
        cam_id = held["id"]
        cam = next(c for c in meta["cameras"] if c["id"] == cam_id)
        intr, dist = cam["intrinsics"], cam["distortion"]
        # 主画布是理想针孔相机：只有无畸变、主点居中、分辨率一致的相机才能与原始画面逐像素对齐
        aligned = (
            all(abs(dist.get(k, 0) or 0) < 1e-9 for k in ("k1", "k2", "p1", "p2"))
            and abs(intr["cx"] - intr["width"] / 2) < 0.5
            and abs(intr["cy"] - intr["height"] / 2) < 0.5
            and (intr["width"], intr["height"]) == size
        )
        if not aligned:
            raise RuntimeError(f"{cam_id} 带畸变 / 偏心主点 / 分辨率不符，当前评估不支持")

        stream = meta["streams"][cam_id]
        render_static = read_image(run / held["static"])
        probe = read_image(run / held["coverage"])
        covered_raw = (probe[..., 2] >= 250) & (probe[..., 1] <= 5) & (probe[..., 0] >= 250)
        covered = cv2.erode(covered_raw.astype(np.uint8), disk(COVERAGE_ERODE_PX)) > 0
        covered_inner = cv2.erode(covered.astype(np.uint8), disk(SSIM_MARGIN_PX)) > 0

        ref_bg = read_image(public_path(stream["bgUrl"]))
        static_rows.append({
            "cam": cam_id,
            "coverage": float(covered.mean()),
            "psnr": psnr(render_static, ref_bg, covered),
            "ssim": float(ssim_map(render_static, ref_bg)[covered_inner].mean()),
            "sharpness": laplacian_energy(render_static, covered_inner) / laplacian_energy(ref_bg, covered_inner),
        })

        fps = video_fps(public_path(stream["url"]))
        for s in held["samples"]:
            times = sorted(t["mediaTime"] for t in s["camTimes"].values() if not t["paused"])
            s["mediaTime"] = times[len(times) // 2]
            s["syncSpread"] = times[-1] - times[0]
            s["frame"] = int(round(s["mediaTime"] * fps))
        wanted = {s["frame"] for s in held["samples"]}
        if not wanted:
            continue
        ref_frames = decode_frames(public_path(stream["url"]), wanted)
        mask_frames = decode_frames(mask_path, wanted)

        for s in held["samples"]:
            render = read_image(run / s["file"])
            ref = ref_frames[s["frame"]]
            ref_mask = mask_tile(mask_frames[s["frame"]], cam_id, mask_order, mask_grid, size)
            diff = np.abs(render.astype(np.int16) - render_static.astype(np.int16)).max(axis=2)
            render_fg = cv2.morphologyEx((diff > FG_DIFF_THRESH).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            ref_near = cv2.dilate(ref_mask.astype(np.uint8), disk(REF_MASK_DILATE_PX)) > 0
            region = ref_near | render_fg
            if int(ref_mask.sum()) < 200:
                skipped += 1
                continue
            union = int((render_fg | ref_mask).sum())
            oracle_diff = np.abs(ref.astype(np.int16) - ref_bg.astype(np.int16)).max(axis=2)
            oracle_fg = cv2.morphologyEx((oracle_diff > FG_DIFF_THRESH).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ref_mask.astype(np.uint8), connectivity=8)
            targets = [i for i in range(1, n_labels) if stats[i, cv2.CC_STAT_AREA] >= MIN_TARGET_PX]
            is_missed = {i: bool(render_fg[labels == i].mean() < MISS_OVERLAP) for i in targets}
            missed = int(sum(is_missed.values()))
            # 目标脚下（连通域外接框底部 20% 及其下方 10 px）过半被投影覆盖，才算"其余相机看得到这里"
            seen = []
            for i in targets:
                x, y, w, h = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
                foot = covered_raw[min(size[1] - 1, y + int(h * 0.8)):min(size[1], y + h + 10), max(0, x - 5):x + w + 5]
                if foot.size and foot.mean() >= 0.5:
                    seen.append(i)
            fg_px = int(render_fg.sum())
            dynamic_rows.append({
                "cam": cam_id,
                "mode": s["mode"],
                "t": s["targetTime"],
                "frame": s["frame"],
                "syncSpread": s["syncSpread"],
                "regionPx": int(region.sum()),
                "psnr": psnr(render, ref, region),
                "ssim": float(ssim_map(render, ref)[region].mean()),
                "iou": float((render_fg & ref_mask).sum()) / union,
                "oracleIou": float((oracle_fg & ref_mask).sum()) / max(1, int((oracle_fg | ref_mask).sum())),
                "targets": len(targets),
                "missed": missed,
                "targetsSeen": len(seen),
                "missedSeen": sum(1 for i in seen if is_missed[i]),
                "ghostFrac": float((render_fg & ~ref_near).sum()) / fg_px if fg_px else 0.0,
                "floorPsnr": psnr(render_static, ref, region),
                "floorSsim": float(ssim_map(render_static, ref)[region].mean()),
            })

            if s is held["samples"][len(held["samples"]) // 2] or s["targetTime"] == meta["sampleTimes"][2]:
                overlay = render.copy()
                overlay[ref_mask & ~render_fg] = (0, 0, 255)      # 红：真实有人、融合画面没画
                overlay[render_fg & ~ref_mask] = (255, 128, 0)    # 蓝：融合画面多画
                overlay[render_fg & ref_mask] = (0, 200, 0)       # 绿：重合
                row = np.hstack([ref, render, overlay])
                cv2.imwrite(str(diag_dir / f"{cam_id}_{s['mode']}_{s['targetTime']:.1f}.jpg"), cv2.resize(row, (1920, 360)))

        cv2.imwrite(str(diag_dir / f"{cam_id}_static.jpg"), cv2.resize(np.hstack([ref_bg, render_static]), (1280, 360)))

    def mean(rows, key):
        return float(np.mean([r[key] for r in rows])) if rows else float("nan")

    summary = {
        "static": {k: mean(static_rows, k) for k in ("coverage", "psnr", "ssim", "sharpness")},
        "dynamic": {},
        "maxSyncSpreadSec": max((r["syncSpread"] for r in dynamic_rows), default=0.0),
        "skippedSamples": skipped,
        "consoleErrors": meta.get("consoleErrors", []),
    }
    for mode in meta["modes"]:
        rows = [r for r in dynamic_rows if r["mode"] == mode]
        summary["dynamic"][mode] = {k: mean(rows, k) for k in ("psnr", "ssim", "iou", "oracleIou", "floorPsnr", "floorSsim")}
        summary["dynamic"][mode]["samples"] = len(rows)
        summary["dynamic"][mode]["ghostFrac"] = mean(rows, "ghostFrac")
        total_targets = sum(r["targets"] for r in rows)
        summary["dynamic"][mode]["targets"] = total_targets
        summary["dynamic"][mode]["missRate"] = sum(r["missed"] for r in rows) / total_targets if total_targets else float("nan")
        seen_targets = sum(r["targetsSeen"] for r in rows)
        summary["dynamic"][mode]["targetsSeen"] = seen_targets
        summary["dynamic"][mode]["missRateSeen"] = sum(r["missedSeen"] for r in rows) / seen_targets if seen_targets else float("nan")

    (run / "results.json").write_text(
        json.dumps({"summary": summary, "static": static_rows, "dynamic": dynamic_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("== 静态场景（留出相机视角 vs 其静态底图，仅统计投影完全覆盖的像素）==")
    print(f"{'相机':<12}{'覆盖率':>8}{'PSNR':>8}{'SSIM':>8}{'清晰度比':>9}")
    for r in static_rows:
        print(f"{r['cam']:<12}{r['coverage']:>8.1%}{r['psnr']:>8.2f}{r['ssim']:>8.3f}{r['sharpness']:>9.2f}")
    s = summary["static"]
    print(f"{'平均':<12}{s['coverage']:>8.1%}{s['psnr']:>8.2f}{s['ssim']:>8.3f}{s['sharpness']:>9.2f}")

    print("\n== 动态前景（留出相机视角 vs 其同一时刻真实帧，仅统计前景区域）==")
    print(f"{'模式':<12}{'样本':>6}{'目标数':>7}{'漏画率':>8}{'可见区漏画率':>12}{'重影占比':>9}{'IoU':>8}{'IoU上限':>8}{'PSNR':>8}{'SSIM':>8}{'不画前景PSNR':>14}{'不画前景SSIM':>14}")
    for mode, d in summary["dynamic"].items():
        print(f"{mode:<12}{d['samples']:>6}{d['targets']:>7}{d['missRate']:>8.1%}{d['missRateSeen']:>12.1%}{d['ghostFrac']:>9.1%}{d['iou']:>8.3f}{d['oracleIou']:>8.3f}"
              f"{d['psnr']:>8.2f}{d['ssim']:>8.3f}{d['floorPsnr']:>14.2f}{d['floorSsim']:>14.3f}")
    print(f"\n多路视频取样时刻最大偏差 {summary['maxSyncSpreadSec'] * 1000:.0f} ms；跳过无前景样本 {skipped} 个；结果写入 {run / 'results.json'}")


if __name__ == "__main__":
    main()

