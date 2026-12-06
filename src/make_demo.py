# -*- coding: utf-8 -*-
"""把测试集图像序列渲染成演示视频（数据集中无原始视频，故以图像序列合成）。"""
import argparse
import os

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["drone", "bird"]
COLORS = {0: (64, 64, 255), 1: (255, 160, 64)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "runs", "detect", "n_640_s0", "weights", "best.pt"))
    ap.add_argument("--src", default=os.path.join(ROOT, "data", "dvb", "images", "test"))
    ap.add_argument("--out", default=os.path.join(ROOT, "demo.mp4"))
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    files = sorted(f for f in os.listdir(args.src) if f.lower().endswith(".jpg"))[:120]
    W, H = 640, 480
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    for f in files:
        img = cv2.imread(os.path.join(args.src, f))
        r = model.predict(img, imgsz=640, conf=args.conf, device=0, verbose=False)[0]
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = [int(v) for v in b]
            col = COLORS.get(int(c), (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, f"{NAMES[int(c)]} {s:.2f}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        vw.write(cv2.resize(img, (W, H)))
    vw.release()
    print("saved", args.out, len(files), "frames")


if __name__ == "__main__":
    main()
