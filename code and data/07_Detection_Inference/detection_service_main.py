#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Intelligent recognition of multi-type deterioration on building interior surfaces - FastAPI inference service

Port: 9100
Model: best.pt (four classes: crack/spalling/seepage/mold)

Endpoints:
  GET  /api/health            - health check
  GET  /api/config            - read the detection configuration
  PUT  /api/config            - update the detection configuration (conf/iou/device)
  POST /api/detect/image      - single-image detection; returns the annotated image, the class list and the per-class counts
  GET  /api/uploads/{file}    - serve a generated result image
"""
import os
import time
import uuid
import json
from pathlib import Path
from typing import List, Dict, Any

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# ultralytics is verbose at import time; silence the redundant output
os.environ.setdefault("YOLO_VERBOSE", "False")
from ultralytics import YOLO

# ---------------- paths and global configuration ----------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH_DEFAULT = str(BASE_DIR.parent / "01_Model_and_Results" / "best.pt")
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# per-class colours (BGR) used to draw the boxes
CLASS_COLORS = {
    "crack":    (0, 0, 255),       # red
    "spalling": (0, 165, 255),    # orange
    "seepage":  (255, 0, 0),      # blue
    "mold":     (0, 255, 255),     # yellow
    "_default": (0, 255, 0),      # green
}


class AppConfig(BaseModel):
    """Detection configuration, updatable at runtime through PUT /api/config."""
    model_path: str = MODEL_PATH_DEFAULT
    device: str = "cuda:0"        # cuda:0 / cpu
    conf_threshold: float = 0.25
    iou_threshold: float = 0.7
    imgsz: int = 640


# ---------------- load the model ----------------
config = AppConfig()
if config.device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
    config.device = "cpu"

print(f"[init] loading model: {config.model_path}")
model = YOLO(config.model_path)
# clean the class names (the dataset names carry a trailing comma, e.g. 'crack,'); YOLO.names is read-only, so cache locally
CLASSES = {k: v.strip(",") for k, v in model.names.items()}
print(f"[init] model classes: {CLASSES}")


# ---------------- FastAPI application ----------------
app = FastAPI(title="deterioration detection inference service", version="1.0")

# allow cross-origin requests (the Vue front end defaults to port 80)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _draw_detection(image_bgr: np.ndarray, box: List[float], cls_name: str, conf: float) -> None:
    """Draw the boxes and labels on the image."""
    x1, y1, x2, y2 = map(int, box)
    color = CLASS_COLORS.get(cls_name, CLASS_COLORS["_default"])
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)
    label = f"{cls_name} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(image_bgr, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
    cv2.putText(image_bgr, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": config.model_path,
        "device": config.device,
        "classes": CLASSES,
        "class_count": len(CLASSES),
    }


@app.get("/api/config")
def get_config():
    return config.model_dump()


@app.put("/api/config")
def update_config(payload: dict):
    """Update conf/iou/device/imgsz at runtime without reloading the model."""
    for k in ("conf_threshold", "iou_threshold", "imgsz"):
        if k in payload and isinstance(payload[k], (int, float)):
            setattr(config, k, float(payload[k]))
    if "device" in payload and payload["device"] in ("cpu", "cuda:0"):
        config.device = payload["device"]
    return config.model_dump()


@app.post("/api/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """Single-image detection."""
    suffix = Path(file.filename or "img.jpg").suffix.lower() or ".jpg"
    if suffix not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        raise HTTPException(status_code=400, detail=f"unsupported image format: {suffix}")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="empty file")

    # decode the input image
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="image decoding failed")

    # save the input image
    task_id = uuid.uuid4().hex[:12]
    raw_name = f"{task_id}_raw{suffix}"
    raw_path = UPLOAD_DIR / raw_name
    cv2.imwrite(str(raw_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92] if suffix in (".jpg", ".jpeg") else [])

    # inference
    t0 = time.time()
    results = model.predict(
        source=str(raw_path),
        device=config.device,
        conf=config.conf_threshold,
        iou=config.iou_threshold,
        imgsz=config.imgsz,
        verbose=False,
        save=False,
    )
    infer_ms = (time.time() - t0) * 1000

    # parse the results
    detections: List[Dict[str, Any]] = []
    stats: Dict[str, int] = {}
    if results:
        r = results[0]
        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clses = r.boxes.cls.cpu().numpy().astype(int)
            for box, conf, c in zip(boxes, confs, clses):
                cls_name = CLASSES.get(c, f"cls_{c}")
                detections.append({
                    "class_id": int(c),
                    "class_name": cls_name,
                    "confidence": float(conf),
                    "bbox": [round(float(v), 2) for v in box],  # [x1,y1,x2,y2]
                })
                stats[cls_name] = stats.get(cls_name, 0) + 1
            # draw the boxes on the image
            for d, (box, conf, c) in zip(detections, zip(boxes, confs, clses)):
                _draw_detection(img_bgr, box, d["class_name"], d["confidence"])

    # save the result image
    res_name = f"{task_id}_result{suffix}"
    res_path = UPLOAD_DIR / res_name
    cv2.imwrite(str(res_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92] if suffix in (".jpg", ".jpeg") else [])

    return {
        "task_id": task_id,
        "image_width": int(img_bgr.shape[1]),
        "image_height": int(img_bgr.shape[0]),
        "infer_ms": round(infer_ms, 2),
        "detection_count": len(detections),
        "detections": detections,
        "stats": stats,
        "raw_image_url": f"/api/uploads/{raw_name}",
        "result_image_url": f"/api/uploads/{res_name}",
    }


@app.get("/api/uploads/{filename}")
def serve_upload(filename: str):
    """Serve an uploaded or generated image."""
    fp = UPLOAD_DIR / filename
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(str(fp))


# ---------------- video-stream detection ----------------
from fastapi.responses import StreamingResponse
import threading

VIDEO_DIR = BASE_DIR / "videos"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
# task_id -> video file path
VIDEO_TASKS: Dict[str, str] = {}


@app.post("/api/detect/video/upload")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video and return a task_id for streaming detection."""
    suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix not in (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"):
        raise HTTPException(status_code=400, detail=f"unsupported video format: {suffix}")
    task_id = uuid.uuid4().hex[:12]
    save_path = VIDEO_DIR / f"{task_id}{suffix}"
    with open(save_path, "wb") as f:
        f.write(await file.read())
    VIDEO_TASKS[task_id] = str(save_path)
    return {
        "task_id": task_id,
        "stream_url": f"/api/detect/video/stream/{task_id}",
        "filename": file.filename,
    }


def _generate_mjpeg_frames(task_id: str, target_fps: int = 10):
    """Generator: read the video frame by frame, run inference, encode to JPEG and yield MJPEG frames."""
    video_path = VIDEO_TASKS.get(task_id)
    if not video_path or not Path(video_path).exists():
        yield b""  # video not found
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        yield b""
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    # throttle to the target frame rate so the client does not fall behind
    skip = max(1, int(round(fps / max(1, target_fps))))
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % skip != 0:
                continue  # skip frames to hold target_fps
            try:
                # inference
                t0 = time.time()
                results = model.predict(
                    source=frame,
                    device=config.device,
                    conf=config.conf_threshold,
                    iou=config.iou_threshold,
                    imgsz=config.imgsz,
                    verbose=False,
                    save=False,
                )
                infer_ms = (time.time() - t0) * 1000
                # draw the boxes
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    clses = results[0].boxes.cls.cpu().numpy().astype(int)
                    for box, conf, c in zip(boxes, confs, clses):
                        cls_name = CLASSES.get(c, f"cls_{c}")
                        _draw_detection(frame, box, cls_name, float(conf))
                # overlay the inference time
                cv2.putText(frame, f"infer: {infer_ms:.0f}ms  fps_target: {target_fps}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                # encode as JPEG
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            except Exception as e:
                # skip a frame whose inference failed
                continue
    finally:
        cap.release()


@app.get("/api/detect/video/stream/{task_id}")
def video_stream(task_id: str, fps: int = 10):
    """MJPEG stream, consumed directly by the browser through <img src=...>."""
    if task_id not in VIDEO_TASKS:
        raise HTTPException(status_code=404, detail="task_id does not exist or has expired")
    return StreamingResponse(
        _generate_mjpeg_frames(task_id, max(1, min(fps, 25))),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.delete("/api/detect/video/{task_id}")
def delete_video(task_id: str):
    """Delete an uploaded video file."""
    p = VIDEO_TASKS.pop(task_id, None)
    if p and Path(p).exists():
        Path(p).unlink()
    return {"status": "ok", "task_id": task_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9100, workers=1)
