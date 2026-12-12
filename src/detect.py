"""Real-time motorcycle rider helmet detection.

Reads a camera / video file / stream, tracks objects (ByteTrack), flags riders
without a helmet once per tracked rider, and posts events to the API.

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


def in_region(pt, region):
    x, y = pt
    x1, y1, x2, y2 = region
    return x1 <= x <= x2 and y1 <= y <= y2


def linked_to_motorcycle(head_box, motorcycles):
    """A head belongs to a rider if its center lies above/within a motorcycle box.

    The region is the motorcycle box extended upward by one motorcycle height
    (where a rider's head sits) and slightly to the sides. This filters out
    pedestrians who are not on a motorcycle.
    """
    pt = center(head_box)
    for mx1, my1, mx2, my2 in motorcycles:
        w, h = mx2 - mx1, my2 - my1
        region = (mx1 - 0.1 * w, my1 - 1.0 * h, mx2 + 0.1 * w, my2)
        if in_region(pt, region):
            return True
    return False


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

    logged_ids = set()          # track IDs already reported as violations
    last_no_id_violation = 0.0  # cooldown fallback when the tracker gives no ID
    seen_motor, seen_helmet, seen_nohelmet = set(), set(), set()
    last_log = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Stream ended or frame read failed.")
            break

        result = model.track(frame, persist=True, conf=config.CONF_THRESHOLD,
                             tracker="bytetrack.yaml", verbose=False)[0]
        dets = []
        for b in result.boxes:
            tid = int(b.id) if b.id is not None else None
            dets.append((result.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf), tid))

        motos = [d[1] for d in dets if d[0] == "motorcycle"]
        annotated = result.plot()
        now = time.time()

        for name, box, conf, tid in dets:
            if name == "motorcycle" and tid is not None:
                seen_motor.add(tid)
            if name not in ("helmet", "no_helmet") or not linked_to_motorcycle(box, motos):
                continue
            if tid is not None:
                (seen_helmet if name == "helmet" else seen_nohelmet).add(tid)
            if name != "no_helmet":
                continue

            # Report each rider without a helmet once
            if tid is not None:
                if tid in logged_ids:
                    continue
                logged_ids.add(tid)
            else:
                if now - last_no_id_violation < config.VIOLATION_COOLDOWN_SEC:
                    continue
                last_no_id_violation = now

            fname = f"{config.CAMERA_ID}_no_helmet_{datetime.now():%Y%m%d_%H%M%S}_{tid}.jpg"
            cv2.imwrite(os.path.join(config.SNAPSHOT_DIR, fname), annotated)
            post("/violations", {
                "camera_id": config.CAMERA_ID,
                "violation_type": "no_helmet",
                "confidence": round(conf, 3),
                "image_file": fname,
            })

        if now - last_log >= config.TRAFFIC_LOG_INTERVAL_SEC:
            post("/traffic-logs", {
                "camera_id": config.CAMERA_ID,
                "motorcycles": len(seen_motor),
                "with_helmet": len(seen_helmet),
                "no_helmet": len(seen_nohelmet),
            })
            seen_motor.clear(); seen_helmet.clear(); seen_nohelmet.clear()
            last_log = now

        cv2.imshow("Helmet Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
