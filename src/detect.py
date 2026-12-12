"""Real-time detection: reads a camera/stream, flags PPE violations, posts them to the API.

Usage:
    python -m src.detect            # uses settings from .env
Press 'q' in the preview window to quit.
"""
import os
import time
from datetime import datetime

import cv2
import requests
from ultralytics import YOLO

from src import config


def center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def point_in_region(pt, region):
    x, y = pt
    x1, y1, x2, y2 = region
    return x1 <= x <= x2 and y1 <= y <= y2


def head_region(person_box, ratio=0.4):
    x1, y1, x2, y2 = person_box
    return x1, y1, x2, y1 + ratio * (y2 - y1)


def find_violations(detections):
    """detections: list of (class_name, xyxy, conf). Returns list of (violation_type, conf)."""
    persons = [d for d in detections if d[0] == "person"]
    helmets = [d for d in detections if d[0] == "helmet"]
    vests = [d for d in detections if d[0] == "vest"]
    out = []
    for _, pbox, pconf in persons:
        if not any(point_in_region(center(h[1]), head_region(pbox)) for h in helmets):
            out.append(("no_helmet", pconf))
        if not any(point_in_region(center(v[1]), pbox) for v in vests):
            out.append(("no_vest", pconf))
    return out


def post(path, payload):
    try:
        requests.post(f"{config.API_URL}{path}", json=payload, timeout=3)
    except requests.RequestException as e:
        print(f"[warn] API unreachable: {e}")


def main():
    os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
    model = YOLO(config.MODEL_PATH)
    src = int(config.VIDEO_SOURCE) if config.VIDEO_SOURCE.isdigit() else config.VIDEO_SOURCE
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {config.VIDEO_SOURCE}")

    last_violation = {}
    last_material_log = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Stream ended or frame read failed.")
            break

        result = model(frame, conf=config.CONF_THRESHOLD, verbose=False)[0]
        detections = [
            (result.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf))
            for b in result.boxes
        ]
        annotated = result.plot()
        now = time.time()

        for vtype, conf in find_violations(detections):
            if now - last_violation.get(vtype, 0) < config.VIOLATION_COOLDOWN_SEC:
                continue
            last_violation[vtype] = now
            fname = f"{config.CAMERA_ID}_{vtype}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            cv2.imwrite(os.path.join(config.SNAPSHOT_DIR, fname), annotated)
            post("/violations", {
                "camera_id": config.CAMERA_ID,
                "violation_type": vtype,
                "confidence": round(conf, 3),
                "image_file": fname,
            })

        if now - last_material_log >= config.MATERIAL_LOG_INTERVAL_SEC:
            last_material_log = now
            count = sum(1 for d in detections if d[0] == "material")
            post("/material-logs", {"camera_id": config.CAMERA_ID, "count": count})

        cv2.imshow("Site Safety Monitor", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
