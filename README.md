# Motorcycle Helmet Detection

Real-time computer vision system that detects whether motorcycle riders wear a helmet, tracks each rider so
every violation is logged once, stores events in PostgreSQL, and exposes them through a REST API.

> Road-safety use case: helmet compliance monitoring from a fixed camera (traffic, campus or parking gate).

<!-- TODO: add demo GIF / video link here -->

## Features
- Object detection with a custom-trained YOLO model (transfer learning from pretrained weights)
- Live input from webcam or IP camera (RTSP/HTTP)
- Classes: motorcycle, helmet, no_helmet; a head is linked to a rider only if it sits above/within a motorcycle box
- ByteTrack tracking so each rider without a helmet is reported once
- Snapshot saved and event stored in PostgreSQL (with per-violation cooldown)
- FastAPI REST API + Docker Compose for API and database
- Periodic traffic stats: motorcycles counted and helmet compliance rate

## Architecture
```
Camera -> detect.py (YOLO + OpenCV) -> POST -> FastAPI -> PostgreSQL
                                                  |-> /snapshots (images)
                                                  `-> /stats, /violations -> Dashboard
```

## Tech stack
Python, PyTorch, Ultralytics YOLO, OpenCV, Roboflow, FastAPI, SQLAlchemy, PostgreSQL, Docker, Git/GitHub

## Dataset
- Source: own videos (frames sampled at 1 fps, split per video) + optional public data from Roboflow Universe (add link)
- Classes: motorcycle, helmet, no_helmet
- Split: train / valid / test (add image counts)

## Results
| Model | Epochs | mAP50 | mAP50-95 | FPS (device) |
|-------|--------|-------|----------|--------------|
| YOLOv8n | 50 | - | - | - |
| YOLOv8s | 50 | - | - | - |

## Quick start
```bash
git clone <your-repo-url> && cd site-safety-monitor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

# 1. Put the Roboflow export (YOLOv8 format) in data/ and check data/data.yaml
# 2. Train (or use Colab) and copy the best weights to models/best.pt
python -m src.train --data data/data.yaml --model yolov8n.pt --epochs 50

# 3. Start API + database
docker compose up --build -d

# 4. Run real-time detection
python -m src.detect
```
API docs: http://localhost:8000/docs

## API endpoints
| Method | Path | Description |
|--------|------|-------------|
| GET | /health | Health check |
| POST | /violations | Store a violation event |
| GET | /violations | Latest violations (with image URL) |
| POST | /traffic-logs | Store motorcycles / helmet counts for an interval |
| GET | /stats | Total violations, motorcycles counted, helmet compliance rate |

## Roadmap
- [ ] Week 1: dataset collected and annotated in Roboflow
- [ ] Week 2: YOLO trained, 2 model sizes compared
- [ ] Week 3: real-time detection + API + database + Docker
- [ ] Week 4: dashboard, demo video, final README
- [ ] Next: MLflow tracking, drift monitoring, ONNX export, Raspberry Pi / Jetson deployment, ESP32 sensors

## Project structure
```
src/train.py        training script
src/detect.py       real-time inference and violation logic
src/api/            FastAPI app and database models
data/data.yaml      dataset config
models/             trained weights (git-ignored)
snapshots/          violation images (git-ignored)
```

## License
MIT
