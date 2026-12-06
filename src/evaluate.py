# -*- coding: utf-8 -*-
"""在指定划分上评测检测器，输出指标 JSON + 预测结果（供级联/时序实验复用）。"""
import argparse
import json
import os
import time

import numpy as np

from eval_utils import best_f1_point, dump, evaluate, load_gt, predict_all

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dvb")
NAMES = ["drone", "bird"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    gts = {
        k: v
        for k, v in load_gt(DATA).items()
        if f"{os.sep}images{os.sep}{args.split}{os.sep}" in k
    }
    # 预热
    first = next(iter(gts))
    model.predict(first, imgsz=args.imgsz, device=0, verbose=False)
    t0 = time.time()
    preds = predict_all(model, gts, imgsz=args.imgsz, conf=args.conf, device=0)
    dt = (time.time() - t0) / max(len(gts), 1)

    metrics, curves, per_image = evaluate(preds, gts, NAMES)
    # 部署工作点：置信度阈值 0.25 下的 P/R/F1 与虚警率（AP 用全部低阈值预测计算）
    op = 0.25
    preds_op = {
        k: (v[0][v[2] >= op], v[1][v[2] >= op], v[2][v[2] >= op]) for k, v in preds.items()
    }
    m_op, cv_op, _ = evaluate(preds_op, gts, NAMES)
    metrics["op_conf"] = op
    metrics["op"] = m_op
    bf = best_f1_point(curves, None)
    if bf:
        metrics["best_f1"] = {"recall": bf[0], "precision": bf[1], "f1": bf[2]}
    metrics["ms_per_image_end2end"] = dt * 1000
    metrics["n_images"] = len(gts)
    n_param = sum(p.numel() for p in model.model.parameters())
    metrics["params_M"] = n_param / 1e6
    metrics["weights"] = os.path.basename(args.weights)
    metrics["imgsz"] = args.imgsz
    metrics["split"] = args.split
    metrics["conf_thr"] = args.conf

    dump(os.path.join(ROOT, "runs", "eval", f"{args.tag}.json"), metrics)
    with open(os.path.join(ROOT, "runs", "eval", f"{args.tag}_preds.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                k: {
                    "boxes": v[0].tolist(),
                    "cls": v[1].tolist(),
                    "scores": v[2].tolist(),
                }
                for k, v in preds.items()
            },
            f,
        )
    with open(os.path.join(ROOT, "runs", "eval", f"{args.tag}_curves.json"), "w", encoding="utf-8") as f:
        json.dump({k: [v[0].tolist(), v[1].tolist()] for k, v in curves.items()}, f)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
