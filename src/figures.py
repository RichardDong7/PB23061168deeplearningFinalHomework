# -*- coding: utf-8 -*-
"""生成实验报告所需的全部图表（中文字体风险规避：图内文字用英文，正文用中文说明）。"""
import argparse
import json
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from eval_utils import iou_matrix, load_gt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dvb")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
COLORS = {0: (255, 64, 64), 1: (64, 160, 255)}
NAMES = ["drone", "bird"]


def fig_data_stats():
    stats = json.load(open(os.path.join(DATA, "stats.json"), encoding="utf-8"))
    splits = ["train", "val", "test"]
    d = [stats["splits"][s]["boxes"].get("drone", 0) for s in splits]
    b = [stats["splits"][s]["boxes"].get("bird", 0) for s in splits]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    x = np.arange(3)
    ax[0].bar(x - 0.18, d, 0.36, label="drone", color="#e05252")
    ax[0].bar(x + 0.18, b, 0.36, label="bird", color="#3f8fd6")
    for i in range(3):
        ax[0].text(i - 0.18, d[i] + 8, str(d[i]), ha="center", fontsize=8)
        ax[0].text(i + 0.18, b[i] + 8, str(b[i]), ha="center", fontsize=8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(splits)
    ax[0].set_ylabel("boxes")
    ax[0].set_title("Labeled boxes per split")
    ax[0].legend(fontsize=8)

    ws, hs = [], []
    for s in splits:
        for f in os.listdir(os.path.join(DATA, "labels", s)):
            for line in open(os.path.join(DATA, "labels", s, f), encoding="utf-8"):
                p = line.split()
                if len(p) == 5:
                    ws.append(float(p[3]) * 640)
                    hs.append(float(p[4]) * 640)
    ws, hs = np.array(ws), np.array(hs)
    ax[1].hist(ws, bins=40, color="#7a7a7a", alpha=0.9)
    ax[1].set_xlabel("box width (px, @640)")
    ax[1].set_ylabel("count")
    ax[1].set_title("Object size distribution")
    ax[1].axvline(32, ls="--", c="r", lw=1)
    ax[1].text(36, ax[1].get_ylim()[1] * 0.85, "small<32px", color="r", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "data_stats.png"), dpi=200)
    plt.close(fig)


def fig_training(tag):
    p = os.path.join(ROOT, "runs", "detect", tag, "results.csv")
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(df["epoch"], df["train/box_loss"], label="box")
    ax[0].plot(df["epoch"], df["train/cls_loss"], label="cls")
    ax[0].plot(df["epoch"], df["train/dfl_loss"], label="dfl")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].legend()
    ax[0].set_title("Training losses")
    ax[1].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP@0.5")
    ax[1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("metric")
    ax[1].legend()
    ax[1].set_title("Validation mAP")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "training_curve.png"), dpi=200)
    plt.close(fig)


def fig_pr(tag):
    p = os.path.join(ROOT, "runs", "eval", f"{tag}_curves.json")
    if not os.path.exists(p):
        return
    curves = json.load(open(p, encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for name, (rec, prec) in curves.items():
        ax.plot(rec, prec, label=name)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Precision-Recall")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pr_curve.png"), dpi=200)
    plt.close(fig)



def _panel(ax, img_path, gb, gc, pb, pc, ps, title=""):
    im = np.asarray(Image.open(img_path).convert("RGB"))
    ax.imshow(im)
    from matplotlib.patches import Rectangle
    for b in gb:
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#00bb00", lw=1.6))
    for b, c, sc in zip(pb, pc, ps):
        col = "#ff3b3b" if int(c) == 0 else "#3b8bff"
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=1.6))
        ax.text(b[0], max(b[1] - 4, 8), f"{NAMES[int(c)]} {sc:.2f}", color=col, fontsize=6.5)
    ax.set_axis_off()
    ax.set_title(title, fontsize=7)


def _grid(items, out, cols=3, w=3.4):
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, w * 0.78 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, it in zip(axes, items):
        _panel(ax, *it)
    for ax in axes[len(items):]:
        ax.set_axis_off()
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def fig_examples(tag, split="test", n=6, conf=0.25):
    gts = load_gt(DATA)
    gts = {k: v for k, v in gts.items() if f"{os.sep}images{os.sep}{split}{os.sep}" in k}
    preds = json.load(open(os.path.join(ROOT, "runs", "eval", f"{tag}_preds.json"), encoding="utf-8"))
    random.seed(7)
    cand = [k for k in gts if len(gts[k][1]) > 0]
    bird_imgs = [k for k in cand if 1 in list(gts[k][1])]
    drone_imgs = [k for k in cand if 1 not in list(gts[k][1])]
    random.shuffle(bird_imgs)
    random.shuffle(drone_imgs)
    cand = bird_imgs[:3] + drone_imgs[:3]
    items = []
    for k in cand[:n]:
        b = np.array(preds[k]["boxes"]).reshape(-1, 4)
        c = np.array(preds[k]["cls"]).astype(int)
        s = np.array(preds[k]["scores"])
        keep = s >= conf
        items.append((k, gts[k][0], gts[k][1], b[keep], c[keep], s[keep], os.path.basename(k)[:22]))
    if items:
        _grid(items, os.path.join(FIG, "detections.png"))


def fig_failures(tag, split="test", n=6, conf=0.25):
    """高置信虚警 / 漏检样例"""
    gts = load_gt(DATA)
    gts = {k: v for k, v in gts.items() if f"{os.sep}images{os.sep}{split}{os.sep}" in k}
    preds = json.load(open(os.path.join(ROOT, "runs", "eval", f"{tag}_preds.json"), encoding="utf-8"))
    scored = []
    for k, (gb, gc) in gts.items():
        pb = np.array(preds[k]["boxes"]).reshape(-1, 4)
        pc = np.array(preds[k]["cls"]).astype(int)
        ps = np.array(preds[k]["scores"])
        fp = 0
        for i in range(len(ps)):
            if ps[i] < conf:
                continue
            m = iou_matrix(pb[i][None, :], gb)[0] if len(gb) else np.zeros(0)
            ok = len(gb) and m.max() >= 0.5 and gc[int(m.argmax())] == pc[i]
            if not ok:
                fp += 1
        scored.append((fp, k))
    scored.sort(key=lambda x: -x[0])
    items = []
    for fp, k in scored[:n]:
        b = np.array(preds[k]["boxes"]).reshape(-1, 4)
        c = np.array(preds[k]["cls"]).astype(int)
        s = np.array(preds[k]["scores"])
        keep = s >= conf
        items.append((k, gts[k][0], gts[k][1], b[keep], c[keep], s[keep], os.path.basename(k)[:22]))
    if items:
        _grid(items, os.path.join(FIG, "failures.png"))


def fig_confusion():
    src = None
    for tag in ("n_640_s0",):
        p = os.path.join(ROOT, "runs", "detect", tag, "confusion_matrix_normalized.png")
        if os.path.exists(p):
            src = p
            break
    if src:
        Image.open(src).save(os.path.join(FIG, "confusion_matrix.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="n_640_s0")
    a = ap.parse_args()
    fig_data_stats()
    fig_training(a.tag)
    fig_pr(a.tag)
    fig_examples(a.tag)
    fig_failures(a.tag)
    fig_confusion()
    print("figures ->", os.listdir(FIG))
