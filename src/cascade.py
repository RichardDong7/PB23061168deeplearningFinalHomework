# -*- coding: utf-8 -*-
"""第二级：裁剪分类器（无人机 vs 鸟），并与第一级检测结果做分数融合。

用法:
  python src/cascade.py --det runs/detect/n_640_s0/weights/best.pt --tag n_640_s0 --imgsz 640
产出:
  runs/eval/cascade_<tag>.json     级联前后指标对比
  runs/cascade/<tag>_cls.pt        分类器权重
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image

from eval_utils import dump, evaluate, load_gt, predict_all

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dvb")
NAMES = ["drone", "bird"]
SIZE = 128
PAD = 0.25  # 裁剪时在框外扩展的比例，保留上下文


def crop_box(im, box, pad=PAD):
    W, H = im.size
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - w * pad))
    y1 = max(0, int(y1 - h * pad))
    x2 = min(W, int(x2 + w * pad))
    y2 = min(H, int(y2 + h * pad))
    if x2 <= x1 or y2 <= y1:
        return None
    return im.crop((x1, y1, x2, y2)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)


def build_crops(gts, jitter=0, seed=0):
    rng = random.Random(seed)
    xs, ys = [], []
    for img, (boxes, labels) in gts.items():
        with Image.open(img) as im:
            for b, c in zip(boxes, labels):
                bb = list(b)
                if jitter:
                    w, h = b[2] - b[0], b[3] - b[1]
                    bb = [
                        b[0] + rng.uniform(-jitter, jitter) * w,
                        b[1] + rng.uniform(-jitter, jitter) * h,
                        b[2] + rng.uniform(-jitter, jitter) * w,
                        b[3] + rng.uniform(-jitter, jitter) * h,
                    ]
                c2 = crop_box(im, bb)
                if c2 is None:
                    continue
                xs.append(np.asarray(c2, dtype=np.uint8))
                ys.append(int(c))
    return np.stack(xs), np.array(ys)


def train_cls(xtr, ytr, xva, yva, epochs=18, tag="cls"):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from torchvision import models, transforms

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(dev)

    tf_tr = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3),
            transforms.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tf_va = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    class DS(torch.utils.data.Dataset):
        def __init__(self, x, y, tf):
            self.x, self.y, self.tf = x, y, tf

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.tf(Image.fromarray(self.x[i])), int(self.y[i])

    # 类别加权，缓解 drone:bird ≈ 10:1 的不平衡
    cnt = np.bincount(ytr, minlength=2).astype(np.float64)
    w = torch.tensor((cnt.sum() / (2 * np.maximum(cnt, 1))), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tl = DataLoader(DS(xtr, ytr, tf_tr), batch_size=32, shuffle=True, num_workers=0)
    vl = DataLoader(DS(xva, yva, tf_va), batch_size=64, num_workers=0)

    hist = []
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in tl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        correct = n = 0
        with torch.no_grad():
            for xb, yb in vl:
                p = model(xb.to(dev)).argmax(1).cpu()
                correct += int((p == yb).sum())
                n += len(yb)
        acc = correct / max(n, 1)
        hist.append({"epoch": ep + 1, "loss": tot / max(len(xtr), 1), "val_acc": acc})
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"cls epoch {ep + 1}/{epochs} loss={hist[-1]['loss']:.4f} val_acc={acc:.4f}", flush=True)
    if best_state:
        model.load_state_dict(best_state)
    os.makedirs(os.path.join(ROOT, "runs", "cascade"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ROOT, "runs", "cascade", f"{tag}_cls.pt"))
    return model, hist, best


def classify_boxes(model, items, batch=64):
    """items: [(img_path, box)] -> probs (N,2)"""
    import torch
    from torchvision import transforms

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    model.eval()
    out = []
    cache = {}
    cur = []
    for img, b in items:
        im = cache.get(img)
        if im is None:
            im = Image.open(img).convert("RGB")
            cache[img] = im
        c = crop_box(im, b)
        cur.append(tf(c) if c is not None else torch.zeros(3, SIZE, SIZE))
        if len(cur) == batch:
            with torch.no_grad():
                out.append(torch.softmax(model(torch.stack(cur).to(dev)), 1).cpu())
            cur = []
    if cur:
        with torch.no_grad():
            out.append(torch.softmax(model(torch.stack(cur).to(dev)), 1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--alpha", type=float, default=0.5, help="检测分数权重")
    ap.add_argument("--jitter", type=float, default=0.06)
    args = ap.parse_args()

    from ultralytics import YOLO

    allgt = load_gt(DATA)
    tr = {k: v for k, v in allgt.items() if f"{os.sep}images{os.sep}train{os.sep}" in k}
    va = {k: v for k, v in allgt.items() if f"{os.sep}images{os.sep}val{os.sep}" in k}
    te = {k: v for k, v in allgt.items() if f"{os.sep}images{os.sep}test{os.sep}" in k}

    # 训练集做两份抖动，缓解鸟类样本过少
    x1, y1_ = build_crops(tr, jitter=0.0, seed=0)
    x2, y2_ = build_crops(tr, jitter=0.08, seed=1)
    xtr = np.concatenate([x1, x2])
    ytr = np.concatenate([y1_, y2_])
    xva, yva = build_crops(va)
    print("crops train/val:", xtr.shape, xva.shape, np.bincount(ytr), flush=True)

    model, hist, val_acc = train_cls(xtr, ytr, xva, yva, epochs=args.epochs, tag=args.tag)

    # GT 裁剪上的分类上限（仅评估分类器本身）
    xte, yte = build_crops(te)
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from torchvision import transforms

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xte), 64):
            xb = torch.stack([tf(Image.fromarray(a)) for a in xte[i : i + 64]]).to(dev)
            preds.append(model(xb).argmax(1).cpu().numpy())
    preds = np.concatenate(preds) if preds else np.array([])
    cls_acc_gt = float((preds == yte).mean())
    bird_acc = float((preds[yte == 1] == 1).mean()) if (yte == 1).any() else None

    # ---------- 级联推理 ----------
    det = YOLO(args.det)
    base_preds = predict_all(det, te, imgsz=args.imgsz, conf=0.001, device=0)
    items, meta = [], []
    for img, (b, c, s) in base_preds.items():
        for i in range(len(b)):
            items.append((img, b[i]))
            meta.append((img, i))
    import time as _t
    _t0 = _t.time()
    probs = classify_boxes(model, items) if items else np.zeros((0, 2))
    cls_ms = (_t.time() - _t0) * 1000 / max(len(items), 1)

    fused = {}
    for img, (b, c, s) in base_preds.items():
        fused[img] = (b.copy(), c.copy(), s.copy())
    idx = 0
    for img, (b, c, s) in base_preds.items():
        for i in range(len(b)):
            p_cls = probs[idx]
            idx += 1
            onehot = np.zeros(2)
            onehot[c[i]] = 1.0
            pf = args.alpha * onehot + (1 - args.alpha) * p_cls
            k = int(np.argmax(pf))
            fused[img][1][i] = k
            fused[img][2][i] = s[i] * float(pf[k])

    m_base, cv_base, _ = evaluate(base_preds, te, NAMES)
    m_fuse, cv_fuse, _ = evaluate(fused, te, NAMES)
    out = {
        "tag": args.tag,
        "detector": os.path.basename(args.det),
        "imgsz": args.imgsz,
        "alpha": args.alpha,
        "cls_train_images": int(len(xtr)),
        "cls_val_acc": val_acc,
        "cls_acc_on_gt_test_crops": cls_acc_gt,
        "cls_bird_acc_on_gt_test_crops": bird_acc,
        "cls_ms_per_box": cls_ms,
        "history": hist,
        "base": m_base,
        "fused": m_fuse,
    }
    dump(os.path.join(ROOT, "runs", "eval", f"cascade_{args.tag}.json"), out)
    print(json.dumps({k: out[k] for k in ("cls_val_acc", "cls_acc_on_gt_test_crops", "cls_bird_acc_on_gt_test_crops")}, indent=2))
    print("base ", json.dumps({k: m_base[k] for k in ("mAP50", "AP50", "f1", "fp_per_image")}))
    print("fused", json.dumps({k: m_fuse[k] for k in ("mAP50", "AP50", "f1", "fp_per_image")}))


if __name__ == "__main__":
    main()
