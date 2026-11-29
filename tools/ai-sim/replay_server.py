#!/usr/bin/env python3
"""
AI 流回放服务器（协议 v1，见 docs/AI_STREAM_PROTOCOL.md）

把离线的 3D 轨迹 JSON 与掩膜图集视频当作"边缘 AI 服务"实时推送给浏览器：
  - hello（clock = media，replay = true）
  - tracks（15 Hz，按协议约定转换 yaw / 框）
  - masks（--mask-hz，逐相机缩小后的二值掩膜，行程编码）
并跟随浏览器上报的 clock 消息（视频循环播放位置），可模拟延迟 / 抖动 / 丢包。

用法：python tools/ai-sim/replay_server.py --config public/demo-nvidia-w16/park_cameras_w16.json
"""
import argparse
import asyncio
import bisect
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from websockets.asyncio.server import serve

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "public"


def public_path(url: str) -> Path:
    return PUBLIC / url.lstrip("/")


def encode_rle(mask: np.ndarray) -> list:
    """二值掩膜（0/1，行优先）-> 交替游程，首段为 0 的个数"""
    flat = mask.reshape(-1).astype(np.uint8)
    if flat.size == 0:
        return []
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat[0] == 1:
        runs = [0] + runs
    return runs


def track_object_to_protocol(o: dict) -> dict:
    """数据集约定 -> 协议约定：yaw + PI/2；框 [u0, 1 - v1, u1, 1 - v0]（v 翻转）还原为左上角原点"""
    boxes = {}
    for cam, b in (o.get("b") or {}).items():
        boxes[cam] = [b[0], round(1 - b[3], 5), b[2], round(1 - b[1], 5)]
    return {
        "id": o["id"],
        "cls": o["cls"],
        "p": o["p"],
        "s": o["s"],
        "yaw": round((o.get("yaw") or 0.0) + math.pi / 2, 5),
        "b": boxes,
    }


def load_tracks(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    fps, duration = data.get("fps", 15), data.get("duration", 20)
    events = []
    for i, frame in enumerate(data["frames"]):
        msg = {"type": "tracks", "t": round(i / fps, 5), "objects": [track_object_to_protocol(o) for o in frame]}
        events.append((i / fps, json.dumps(msg, separators=(",", ":"))))
    return events, duration


def load_masks(path: Path, cam_order, grid, mask_hz, mask_size):
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cols = grid[0] if grid else 2
    rows = grid[1] if grid else max(1, math.ceil(len(cam_order) / cols))
    tw, th = W // cols, H // rows
    step = max(1, round(vfps / mask_hz))
    events = []
    for idx in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step:
            continue
        gray = frame[..., 1]
        for ci, cam in enumerate(cam_order):
            c, r = ci % cols, ci // cols
            tile = gray[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            small = cv2.resize(tile, mask_size, interpolation=cv2.INTER_AREA) > 127
            msg = {"type": "masks", "t": round(idx / vfps, 5), "camId": cam, "size": list(mask_size), "rle": encode_rle(small)}
            events.append((idx / vfps, json.dumps(msg, separators=(",", ":"))))
    cap.release()
    return events, total / vfps


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--latency-ms", type=float, default=0.0)
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--mask-hz", type=float, default=15.0)
    ap.add_argument("--mask-size", default="320x180")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    mask_size = tuple(int(v) for v in args.mask_size.lower().split("x"))
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    scene = config["scene"]
    print("预加载轨迹与掩膜...", flush=True)
    track_events, duration = load_tracks(public_path(scene["tracksUrl"]))
    cam_order = scene["maskCamOrder"]
    mask_events, mask_duration = load_masks(public_path(scene["maskAtlasUrl"]), cam_order, scene.get("maskAtlasGrid"), args.mask_hz, mask_size)
    duration = min(duration, mask_duration) if mask_duration else duration
    events = sorted(track_events + mask_events, key=lambda e: e[0])
    times = [e[0] for e in events]
    hello = json.dumps({
        "type": "hello", "protocol": 1, "clock": "media", "replay": True,
        "mediaDuration": duration, "cameras": cam_order, "maskSize": list(mask_size),
    })
    print(f"就绪：{len(track_events)} 帧轨迹、{len(mask_events)} 帧掩膜，时长 {duration:.1f}s，监听 ws://0.0.0.0:{args.port}", flush=True)

    loop = asyncio.get_running_loop()

    async def safe_send(ws, text):
        try:
            await ws.send(text)
        except Exception:
            pass

    def emit(ws, text):
        if rng.random() < args.drop:
            return
        delay = max(0.0, args.latency_ms + rng.uniform(-args.jitter_ms, args.jitter_ms)) / 1000.0
        if delay <= 0:
            asyncio.ensure_future(safe_send(ws, text))
        else:
            loop.call_later(delay, lambda: asyncio.ensure_future(safe_send(ws, text)))

    async def handler(ws):
        print("客户端已连接", flush=True)
        await ws.send(hello)
        ref = {"media": None, "wall": 0.0, "last": None}

        async def pump():
            while True:
                await asyncio.sleep(0.008)
                if ref["media"] is None:
                    continue
                # 不自行回绕：浏览器循环播放时由它上报的新位置驱动，服务器先停在片尾
                media = min(ref["media"] + (time.monotonic() - ref["wall"]), duration)
                last = ref["last"]
                ref["last"] = media
                if last is None or media <= last:
                    ref["last"] = last if last is not None else media
                    continue
                for k in range(bisect.bisect_right(times, last), bisect.bisect_right(times, media)):
                    emit(ws, events[k][1])

        pump_task = asyncio.create_task(pump())
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if msg.get("type") == "clock" and isinstance(msg.get("mediaTime"), (int, float)):
                    predicted = None if ref["media"] is None else min(ref["media"] + (time.monotonic() - ref["wall"]), duration)
                    ref["media"], ref["wall"] = float(msg["mediaTime"]), time.monotonic()
                    # 位置跳变（浏览器循环 / seek）：丢弃旧的发送进度，避免重发或漏发
                    if predicted is None or abs(predicted - ref["media"]) > 0.25:
                        ref["last"] = ref["media"]
        finally:
            pump_task.cancel()
            print("客户端已断开", flush=True)

    async with serve(handler, "0.0.0.0", args.port, max_size=None):
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("已停止", flush=True)
