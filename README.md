<img width="3136" height="1045" alt="helmet-detection-yolov8-banner-3x1" src="https://github.com/user-attachments/assets/54fbdf96-03f4-410f-8e18-4dd205eb46fe" />



https://github.com/user-attachments/assets/90fca6d7-f069-4011-bb82-350e7e2c99d5




# Helmet & Ghutra Detector (YOLOv8)

**For construction sites and roads.** Detects safety helmets on workers, riding helmets on motorcyclists and cyclists, bare heads, and the **Ghutra** (Saudi headdress) in images, video and live streams.

Classes: `With Helmet`, `Without Helmet`, `Ghutra`. Pretrained weights (`best.pt`) are included.

## Features

- Simple desktop interface: **image**, **video** or **live** (webcam / stream URL)
- Annotated copy saved next to the input file (live recordings go to the project folder)
- ByteTrack tracking on video, adjustable confidence

## Installation

Requires Python 3.9+.

```bash
git clone https://github.com/W-507/helmet-detection-yolov8.git
cd helmet-detection-yolov8
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Choose Image, Video or Live, select the input, press **Start detection**. A progress bar and preview show the status. **Cancel** stops a video; **Stop and save** ends a live recording.

Command line:

```bash
python detect.py photo.jpg     # -> photo_detected.jpg
python detect.py video.mp4     # -> video_detected.mp4
python detect.py 0             # webcam
```

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Desktop interface |
| `detect.py` | Detection engine and command line |
| `best.pt` | Trained weights |
| `train.ipynb` | Training notebook (Google Colab) |
| `requirements.txt` | Dependencies |

## Results (test set)

| mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|
| 87.5% | 53.7% | 85.5% | 88.3% |

Measured on rider and ghutra images. Construction-site use was tried informally and is not measured. Results are from an earlier training run; `train.ipynb` uses updated settings.

## Data and training

- Helmet images: [Helmet Detection](https://www.kaggle.com/datasets/andrewmvd/helmet-detection) (764 images, motorcycle/bike riders). Files with out-of-bounds boxes were excluded.
- Ghutra images: a small set of 92 images (not redistributed).
- Model: YOLOv8s, see `train.ipynb`.

## Limitations

- Trained on still images; video accuracy is lower (motion blur, distant heads).
- The ghutra class has very few examples, so its score is not reliable.
- Trained on rider helmets, not construction helmets; do not rely on it for safety enforcement.

Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
