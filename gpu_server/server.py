"""GPU inference server for the Piper table organiser. Runs on the NVIDIA machine on the LAN.

Endpoints
- GET  /health                      -> which models are loaded
- POST /detect     image (jpeg/png), classes (JSON list of text prompts), conf
                   -> {"detections": [{"cls", "conf", "box": [x1,y1,x2,y2], "polygon": [[x,y],...]}], "ms"}
- POST /transcribe audio (wav), prompt (optional words to bias recognition)
                   -> {"text", "ms"}

Run:  python server.py            (listens on 0.0.0.0:8765)
Env:  DETECT_MODEL   yoloe-11l-seg.pt (default, open-vocabulary + masks) or yolov8x-worldv2.pt (boxes only)
                     On a CPU-only PC use the small one: yoloe-11s-seg.pt
      WHISPER_MODEL  small.en (default) | medium.en | large-v3 | base.en (CPU)
      DEVICE         auto (default: GPU if there is one) | cpu | cuda:0
      IMGSZ          detector input size, 640 (default); 960 sees small parts better but is slower
      PORT           8765

No GPU machine available? This same server runs on the lab PC with DEVICE=cpu and the small models
(about 1-2 s per detection instead of 0.05 s, which is still usable for the organiser).
"""
import io
import json
import os
import threading
import time

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

DETECT_MODEL = os.environ.get("DETECT_MODEL", "yoloe-11l-seg.pt")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small.en")
PORT = int(os.environ.get("PORT", "8765"))
IMGSZ = int(os.environ.get("IMGSZ", "640"))
DEVICE = os.environ.get("DEVICE", "auto").lower()


def _device():
    if DEVICE != "auto":
        return DEVICE
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


_DEVICE = _device()

app = FastAPI(title="Piper organiser GPU server")
_detect_lock = threading.Lock()
_whisper_lock = threading.Lock()
_detector = None
_detector_classes = None
_whisper = None


def _load_detector():
    global _detector
    if _detector is None:
        if "world" in DETECT_MODEL.lower():
            from ultralytics import YOLOWorld
            _detector = YOLOWorld(DETECT_MODEL)
        else:
            from ultralytics import YOLOE
            _detector = YOLOE(DETECT_MODEL)
    return _detector


def _set_classes(model, names):
    global _detector_classes
    if names == _detector_classes:
        return
    if hasattr(model, "get_text_pe"):
        try:
            model.set_classes(names, model.get_text_pe(names))
        except TypeError:
            model.set_classes(names)
    else:
        model.set_classes(names)
    _detector_classes = list(names)


def _load_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        if _DEVICE.startswith("cuda"):
            try:
                _whisper = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
            except Exception as exc:  # no CUDA build available
                print(f"Whisper on GPU failed ({exc}); falling back to CPU int8.")
        if _whisper is None:
            _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _whisper


@app.get("/health")
def health():
    return {
        "detect_model": DETECT_MODEL,
        "detector_loaded": _detector is not None,
        "whisper_model": WHISPER_MODEL,
        "whisper_loaded": _whisper is not None,
        "device": _DEVICE,
        "imgsz": IMGSZ,
    }


@app.post("/detect")
def detect(image: UploadFile = File(...), classes: str = Form(...), conf: float = Form(0.25)):
    names = json.loads(classes)
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise HTTPException(400, "classes must be a JSON list of strings")
    data = np.frombuffer(image.file.read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "could not decode image")

    start = time.perf_counter()
    with _detect_lock:
        model = _load_detector()
        _set_classes(model, names)
        result = model.predict(frame, conf=conf, verbose=False, imgsz=IMGSZ, device=_DEVICE,
                               half=_DEVICE.startswith("cuda"))[0]

    detections = []
    polygons = result.masks.xy if result.masks is not None else None
    for i, box in enumerate(result.boxes):
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        if polygons is not None and len(polygons[i]) >= 3:
            polygon = [[float(x), float(y)] for x, y in polygons[i]]
        else:
            polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        detections.append({
            "cls": names[int(box.cls[0])],
            "conf": float(box.conf[0]),
            "box": [x1, y1, x2, y2],
            "polygon": polygon,
        })
    return {"detections": detections, "ms": round((time.perf_counter() - start) * 1000, 1)}


@app.post("/transcribe")
def transcribe(audio: UploadFile = File(...), prompt: str = Form("")):
    raw = audio.file.read()
    start = time.perf_counter()
    with _whisper_lock:
        model = _load_whisper()
        segments, _info = model.transcribe(
            io.BytesIO(raw),
            language="en",
            initial_prompt=prompt or None,
            vad_filter=True,
            beam_size=5,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
    return {"text": text, "ms": round((time.perf_counter() - start) * 1000, 1)}


if __name__ == "__main__":
    print(f"Loading models on {_DEVICE}: {DETECT_MODEL} (imgsz {IMGSZ}), whisper {WHISPER_MODEL} ...")
    _load_detector()
    _load_whisper()
    print(f"Ready on port {PORT}.")
    uvicorn.run(app, host="0.0.0.0", port=PORT)
