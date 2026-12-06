# -*- coding: utf-8 -*-
"""YOLOv8 检测器训练入口（无人机/鸟类二分类检测）。"""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/yolov8n.pt")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "dvb", "dvb.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="exp")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr0", type=float, default=0.01)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(os.path.join(ROOT, args.model) if not os.path.isabs(args.model) else args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        lr0=args.lr0,
        workers=args.workers,
        device=0,
        project=os.path.join(ROOT, "runs", "detect"),
        name=args.name,
        exist_ok=True,
        plots=True,
        val=True,
        cache=True,
        verbose=True,
    )
    print("TRAIN_DONE", os.path.join(ROOT, "runs", "detect", args.name, "weights", "best.pt"))


if __name__ == "__main__":
    main()
