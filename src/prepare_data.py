# -*- coding: utf-8 -*-
"""COCO -> YOLO 转换 + 近似重复分组划分。

数据集: matisdsp/drone-bird-detection-dataset (HuggingFace, MIT/见原页面)
  799 张真实图像, COCO 标注, 类别: 0=drone, 1=bird

划分策略: 先按 dHash 近似重复把同源帧聚成 group, 再以 group 为单位划分,
避免相邻帧/同一视频帧同时出现在训练集与验证集造成的指标虚高。
"""
import json
import os
import random
import shutil
import statistics
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw_dvb", "valid")
OUT = os.path.join(ROOT, "data", "dvb")
SEED = 2026
random.seed(SEED)

os.makedirs(OUT, exist_ok=True)
for split in ("train", "val", "test"):
    os.makedirs(os.path.join(OUT, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels", split), exist_ok=True)


def dhash(path, size=8):
    with Image.open(path) as im:
        im = im.convert("L").resize((size + 1, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a, b):
    return (a ^ b).bit_count()


def main():
    coco = json.load(open(os.path.join(RAW, "_annotations.coco.json"), encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    names = [cats[i] for i in sorted(cats)]
    assert names == ["drone", "bird"], names

    files = sorted(f for f in os.listdir(RAW) if f.lower().endswith(".jpg"))
    by_name = {i["file_name"]: i for i in coco["images"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    # ---------- 1. 近似重复分组 (union-find) ----------
    hashes = [dhash(os.path.join(RAW, f)) for f in files]
    parent = list(range(len(files)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    TH = 6  # Hamming 距离阈值
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            if hamming(hashes[i], hashes[j]) <= TH:
                union(i, j)
    groups = defaultdict(list)
    for i, f in enumerate(files):
        groups[find(i)].append(f)
    group_list = sorted(groups.values(), key=len, reverse=True)

    # ---------- 2. 以 group 为单位划分 ----------
    target = {"train": 0.70, "val": 0.15, "test": 0.15}
    n = len(files)
    quota = {k: int(round(n * v)) for k, v in target.items()}
    cur = {k: 0 for k in quota}
    assign = {}
    # 大组优先, 保证近似重复不会跨集合
    for g in group_list:
        split = max(quota, key=lambda k: (quota[k] - cur[k]) / quota[k])
        for f in g:
            assign[f] = split
        cur[split] += len(g)

    # ---------- 3. 写 YOLO 标签并复制图像 ----------
    stat = {k: {"images": 0, "boxes": Counter(), "sizes": []} for k in quota}
    for f in files:
        split = assign[f]
        info = by_name.get(f)
        if info is None:
            continue
        W, H = info["width"], info["height"]
        lines = []
        for a in anns_by_img.get(info["id"], []):
            x, y, w, h = a["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            w, h = x2 - x1, y2 - y1
            if w < 2 or h < 2:
                continue
            cx, cy = (x1 + w / 2) / W, (y1 + h / 2) / H
            lines.append(f"{a['category_id']} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
            stat[split]["boxes"][names[a["category_id"]]] += 1
            stat[split]["sizes"].append((w, h))
        stem = os.path.splitext(f)[0]
        shutil.copyfile(os.path.join(RAW, f), os.path.join(OUT, "images", split, f))
        with open(os.path.join(OUT, "labels", split, stem + ".txt"), "w", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + ("\n" if lines else ""))
        stat[split]["images"] += 1

    # 全分辨率统计
    ws = [b[0] for s in stat.values() for b in s["sizes"]]
    hs = [b[1] for s in stat.values() for b in s["sizes"]]
    summary = {
        "n_groups": len(group_list),
        "largest_group": len(group_list[0]),
        "image_sizes": Counter(
            (i["width"], i["height"]) for i in coco["images"] if i["file_name"] in assign
        ).most_common(6),
        "bbox_median_wh": [statistics.median(ws), statistics.median(hs)],
        "bbox_p10_wh": [sorted(ws)[max(0, len(ws) // 10)], sorted(hs)[max(0, len(hs) // 10)]],
        "small_ratio_32": sum(1 for w, h in zip(ws, hs) if w < 32 or h < 32) / len(ws),
        "splits": {
            k: {"images": v["images"], "boxes": dict(v["boxes"])} for k, v in stat.items()
        },
    }
    with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    yaml = os.path.join(OUT, "dvb.yaml")
    with open(yaml, "w", encoding="utf-8") as fp:
        fp.write(
            f"path: {OUT}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            f"nc: {len(names)}\nnames: {names}\n"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
