# -*- coding: utf-8 -*-
"""用 Ultralytics 官方验证器在测试集上评测，输出 mAP@0.5 / mAP@0.5:0.95 等，
以保证报告中的主指标与社区口径一致（自研评测脚本只用于消融对比）。"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dvb", "dvb.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    from ultralytics import YOLO

    m = YOLO(args.weights)
    r = m.val(data=DATA, split=args.split, imgsz=args.imgsz, batch=8, device=0, plots=True, verbose=False)
    out = {
        "tag": args.tag,
        "imgsz": args.imgsz,
        "split": args.split,
        "mAP50": float(r.box.map50),
        "mAP50_95": float(r.box.map),
        "mAP75": float(r.box.map75),
        "AP50_per_class": {m.names[i]: float(a) for i, a in zip(r.box.ap_class_index, r.box.ap50)},
        "AP50_95_per_class": {m.names[i]: float(a) for i, a in zip(r.box.ap_class_index, r.box.ap)},
        "precision": float(r.box.mp),
        "recall": float(r.box.mr),
        "speed_ms": {k: float(v) for k, v in r.speed.items()},
    }
    p = os.path.join(ROOT, "runs", "eval", f"official_{args.tag}.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
