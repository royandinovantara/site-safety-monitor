"""Train a YOLO model on the Roboflow dataset.

Usage (local or Colab):
    python -m src.train --data data/data.yaml --model yolov8n.pt --epochs 50
Run it twice with different --model (e.g. yolov8n.pt and yolov8s.pt) to compare.
"""
import argparse
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/data.yaml")
    p.add_argument("--model", default="yolov8n.pt")  # pretrained weights = transfer learning
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--name", default="safety")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, name=args.name)
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
