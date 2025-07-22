"""Detection engine + command line: python detect.py <image | video | 0 | stream URL>"""
import argparse
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run(source, weights=HERE / "best.pt", conf=0.35, imgsz=960, progress=None, cancel=None):
    """Process the source, save the annotated copy and return its path.

    progress(done, total, frame) is called per video frame (total is 0 for live).
    cancel is a threading.Event. Returns None if cancelled; live recordings are kept.
    """
    if not Path(weights).exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    source = str(source)
    live = source.isdigit() or "://" in source
    path = Path(source)
    if not live and not path.is_file():
        raise FileNotFoundError(f"File not found: {source}")
    model = YOLO(str(weights))
    cancelled = lambda: cancel is not None and cancel.is_set()
    if cancelled():
        return None

    if not live and path.suffix.lower() in IMAGES:
        image = model.predict(source, conf=conf, imgsz=imgsz)[0].plot()
        if cancelled():
            return None
        output = path.with_name(f"{path.stem}_detected{path.suffix}")
        ok, data = cv2.imencode(path.suffix, image)  # supports non-English paths
        if not ok:
            raise RuntimeError("Could not encode the image")
        data.tofile(str(output))
        return output

    if live:
        output = HERE / f"live_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    else:
        output = path.with_name(f"{path.stem}_detected.mp4")

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = 0 if live else max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
    writer, done = None, 0
    try:
        while not cancelled():
            ok, frame = cap.read()
            if not ok:
                break
            frame = model.track(frame, persist=True, conf=conf, imgsz=imgsz,
                                tracker="bytetrack.yaml", verbose=False)[0].plot()
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot write: {output}")
            writer.write(frame)
            done += 1
            if progress:
                progress(done, total, frame)
    finally:
        cap.release()
        if writer:
            writer.release()
    if cancelled() and not live:
        output.unlink(missing_ok=True)  # remove the unfinished video
        return None
    if writer is None:
        raise RuntimeError("No frames were read from the source")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--weights", default=HERE / "best.pt")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=960)
    a = p.parse_args()
    print("Saved:", run(a.source, a.weights, a.conf, a.imgsz))
