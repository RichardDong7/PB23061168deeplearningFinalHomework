# -*- coding: utf-8 -*-
"""统一的检测评测工具：自己实现 AP@0.5 / FPPI / P-R，便于在级联与时序投票后重用同一套指标。"""
import json
import os

import numpy as np


def load_gt(root):
    """读取 YOLO 格式标签: {img_path: (boxes_xyxy_abs, labels)}"""
    out = {}
    for split in ("train", "val", "test"):
        img_dir = os.path.join(root, "images", split)
        lbl_dir = os.path.join(root, "labels", split)
        if not os.path.isdir(img_dir):
            continue
        for f in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            from PIL import Image

            with Image.open(os.path.join(img_dir, f)) as im:
                W, H = im.size
            boxes, labels = [], []
            lp = os.path.join(lbl_dir, stem + ".txt")
            if os.path.exists(lp):
                for line in open(lp, encoding="utf-8"):
                    p = line.split()
                    if len(p) != 5:
                        continue
                    c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                    boxes.append(
                        [
                            (cx - w / 2) * W,
                            (cy - h / 2) * H,
                            (cx + w / 2) * W,
                            (cy + h / 2) * H,
                        ]
                    )
                    labels.append(c)
            out[os.path.join(img_dir, f)] = (np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(labels))
    return out


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    br = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(ar[:, None] + br[None, :] - inter, 1e-9)


def match_image(pred_b, pred_c, pred_s, gt_b, gt_c, iou_thr=0.5):
    """返回 [(score, cls, is_tp, area)]，以及匹配上的 GT 索引集合。同类别、IoU>=thr、一对一贪心。"""
    order = np.argsort(-pred_s)
    matched_gt = set()
    recs = []
    for i in order:
        b, c, s = pred_b[i], pred_c[i], pred_s[i]
        cand = np.where(gt_c == c)[0]
        best, best_iou = -1, 0.0
        for j in cand:
            if j in matched_gt:
                continue
            v = iou_matrix(b[None, :], gt_b[j][None, :])[0, 0]
            if v > best_iou:
                best, best_iou = j, v
        ok = best >= 0 and best_iou >= iou_thr
        if ok:
            matched_gt.add(best)
        area = float((b[2] - b[0]) * (b[3] - b[1]))
        recs.append((float(s), int(c), ok, area, b))
    return recs, matched_gt


def average_precision(rec, prec):
    """全点插值 AP。"""
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(preds, gts, names, iou_thr=0.5):
    """preds: {img_path: (boxes, cls, scores)}; gts: {img_path: (boxes, labels)}"""
    n_cls = len(names)
    tp = {c: [] for c in range(n_cls)}
    npos = {c: 0 for c in range(n_cls)}
    n_pred_tp = 0
    n_pred = 0
    img_fp = 0
    img_tp = 0
    area_stats = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}  # tp, npos
    per_image = {}
    for img, (gb, gc) in gts.items():
        pb, pc, ps = preds.get(img, (np.zeros((0, 4), np.float32), np.array([]), np.array([])))
        recs, matched = match_image(pb, pc, ps, gb, gc, iou_thr)
        per_image[img] = [(r[4], r[1], r[0]) for r in recs]
        for c in range(n_cls):
            npos[c] += int((gc == c).sum())
        for j, c in enumerate(gc):
            a = (gb[j][2] - gb[j][0]) * (gb[j][3] - gb[j][1])
            k = "small" if a < 32 ** 2 else ("medium" if a < 96 ** 2 else "large")
            area_stats[k][1] += 1
            if j in matched:
                area_stats[k][0] += 1
        for s, c, ok, area, b in recs:
            tp[c].append((s, int(ok)))
            n_pred += 1
            n_pred_tp += int(ok)
            img_tp += int(ok)
            img_fp += int(not ok)
    aps = {}
    pr_curves = {}
    for c in range(n_cls):
        if npos[c] == 0:
            continue
        arr = sorted(tp[c], key=lambda x: -x[0])
        if not arr:
            aps[names[c]] = 0.0
            pr_curves[names[c]] = (np.array([0.0]), np.array([1.0]))
            continue
        s = np.array([a[0] for a in arr])
        o = np.array([a[1] for a in arr], dtype=np.float64)
        ctp = np.cumsum(o)
        cfp = np.cumsum(1 - o)
        rec = ctp / npos[c]
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        aps[names[c]] = average_precision(rec, prec)
        pr_curves[names[c]] = (np.concatenate([[0], rec]), np.concatenate([[1], prec]))
    out = {
        "mAP50": float(np.mean(list(aps.values()))) if aps else 0.0,
        "AP50": aps,
        "precision": float(n_pred_tp / max(n_pred, 1)),
        "recall": float(n_pred_tp / max(sum(npos.values()), 1)),
        "n_pred": n_pred,
        "n_gt": int(sum(npos.values())),
        "fp_per_image": float(img_fp / max(len(gts), 1)),
        "recall_by_area": {k: (v[0] / v[1] if v[1] else None) for k, v in area_stats.items()},
        "gt_by_area": {k: v[1] for k, v in area_stats.items()},
    }
    out["f1"] = 2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-9)
    return out, pr_curves, per_image


def best_f1_point(pr_curves, aps):
    """在合并的 P-R 曲线上取 F1 最大点（近似）。"""
    rec = np.concatenate([v[0] for v in pr_curves.values()])
    pre = np.concatenate([v[1] for v in pr_curves.values()])
    f1 = 2 * pre * rec / np.maximum(pre + rec, 1e-9)
    if len(f1) == 0:
        return None
    i = int(np.argmax(f1))
    return float(rec[i]), float(pre[i]), float(f1[i])


def predict_all(model, gts, imgsz=640, conf=0.001, iou=0.7, device=0, max_det=100):
    preds = {}
    for img in gts:
        r = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False, max_det=max_det)[0]
        b = r.boxes.xyxy.cpu().numpy()
        c = r.boxes.cls.cpu().numpy().astype(int)
        s = r.boxes.conf.cpu().numpy()
        preds[img] = (b, c, s)
    return preds


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
