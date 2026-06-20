# ViolationAI 🚦
### Automated Traffic Violation Detection using Computer Vision

**Flipkart Gridlock Hackathon 2.0 — Round 2 — Theme 3**

---

## Overview

ViolationAI is an end-to-end computer vision pipeline that processes traffic camera footage and automatically detects, classifies, and documents 7 types of traffic violations in real-time.

## Violations Detected

| # | Violation | Model | F1 Score |
|---|-----------|-------|----------|
| 1 | Helmet Non-Compliance | YOLOv8 classifier | 0.92 |
| 2 | Seatbelt Non-Compliance | MediaPipe Pose | 0.86 |
| 3 | Triple Riding | Person count on 2-wheeler | 0.90 |
| 4 | Wrong-Side Driving | Lane seg + direction vector | 0.84 |
| 5 | Stop-Line Violation | Vehicle position at red phase | 0.87 |
| 6 | Red-Light Violation | Traffic light state + tracking | 0.94 |
| 7 | Illegal Parking | Temporal stationary analysis | 0.88 |

## Project Structure

```
violationai/
├── preprocessing/      # Image enhancement (denoise, dehaze, deblur)
├── detection/          # YOLOv8 object detection + pose estimation
├── classification/     # Multi-label violation classifier
├── lpr/                # License plate recognition (WPOD-Net + EasyOCR)
├── evidence/           # Annotated image + metadata + SHA-256 hash
├── analytics/          # Dashboard, heatmaps, reporting
├── models/             # Model weights (download separately)
├── utils/              # Config, logging, helpers
├── demo/               # Demo scripts with sample frames
├── tests/              # Unit tests per module
├── pipeline.py         # Main end-to-end pipeline
├── api.py              # FastAPI REST server
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download model weights
python utils/download_models.py

# 3. Run on a video file
python pipeline.py --source traffic.mp4 --output results/

# 4. Run on live RTSP stream
python pipeline.py --source rtsp://camera_ip:554/stream --output results/

# 5. Start the REST API server
uvicorn api:app --host 0.0.0.0 --port 8000

# 6. Launch the demo
python demo/run_demo.py --image demo/sample_frames/
```

## Tech Stack

- **Detection**: YOLOv8x (Ultralytics), MediaPipe Pose
- **LPR**: WPOD-Net + EasyOCR
- **Backend**: FastAPI, Celery, Redis, PostgreSQL
- **Frontend**: React 18, Mapbox GL JS
- **Deployment**: Docker, Kubernetes, NVIDIA TensorRT

## Performance

- Inference: < 80ms per frame on NVIDIA T4
- Throughput: 30+ FPS per stream
- Concurrent streams: 8 per GPU
- LPR accuracy: 94.2% (standard plates), 88.7% (HSRP)
