# -*- coding: utf-8 -*-
"""推理入口：对图片/文件夹/视频跑检测，可选接入第二级分类器。

示例:
  python src/predict.py --weights runs/detect/n_640_s0/weights/best.pt --source demo.mp4 --out out.mp4
  python src/predict.py --weights runs/detect/n_640_s0/weights/best.pt --source data/dvb/images/test --out runs/pred_images
"""
import argparse
import os

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["drone", "bird"]
COLORS = {0: (64, 64, 255), 1: (255, 160, 64)}  # BGR


def draw(img, boxes, cls, scores):
    for b, c, s in zip(boxes, cls, scores):
        x1, y1, x2, y2 = [int(v) for v in b]
        col = COLORS.get(int(c), (0, 255, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(
            img, f"{NAMES[int(c)]} {s:.2f}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA
        )
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    src = args.source
    if os.path.isdir(src):
        os.makedirs(args.out, exist_ok=True)
        files = sorted(f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        for f in files:
            img = cv2.imread(os.path.join(src, f))
            r = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=0, verbose=False)[0]
            out = draw(img, r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
            cv2.imwrite(os.path.join(args.out, f), out)
        print(f"done {len(files)} images -> {args.out}")
        return

    ext = os.path.splitext(src)[1].lower()
    if ext in (".mp4", ".avi", ".mov", ".mkv"):
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=0, verbose=False)[0]
            frame = draw(frame, r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
            vw.write(frame)
            n += 1
        cap.release()
        vw.release()
        print(f"done {n} frames -> {args.out}")
        return

    img = cv2.imread(src)
    r = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=0, verbose=False)[0]
    out = draw(img, r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
    cv2.imwrite(args.out, out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
