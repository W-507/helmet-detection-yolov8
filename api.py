"""REST API: uvicorn api:app --reload"""
import threading

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from ultralytics import YOLO

from detect import HERE

app = FastAPI(title="Helmet & Ghutra Detector API")
model = YOLO(str(HERE / "best.pt"))  # loaded once, not on every request
lock = threading.Lock()  # one inference at a time


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...), conf: float = Query(0.35, ge=0.1, le=0.9)):
    data = np.frombuffer(file.file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise HTTPException(400, "Invalid image")
    with lock:
        result = model.predict(image, conf=conf, imgsz=960, verbose=False)[0]
    return {
        "detections": [
            {
                "class": result.names[int(box.cls)],
                "confidence": round(float(box.conf), 3),
                "box": [round(v, 1) for v in box.xyxy[0].tolist()],
            }
            for box in result.boxes
        ],
        "inference_ms": round(result.speed["inference"], 1),
    }
