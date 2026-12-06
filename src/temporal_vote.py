# -*- coding: utf-8 -*-
"""时序一致性投票：利用近似重复帧组成“伪视频序列”，对孤立检测做抑制。

动机：单帧检测器在天空/树影等纹理上会产生瞬时虚警；真实无人机/鸟在连续帧中
位置连续，而虚警在帧间不一致。用 IoU 关联跨帧检测并按支持帧数投票，可在几乎
不损失召回的前提下降低虚警率（干扰识别场景最关心误报）。
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image

from eval_utils import dump, evaluate, iou_matrix, load_gt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dvb")
NAMES = ["drone", "bird"]


def dhash(path, size=8):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    v = 0
    for b in (a[:, 1:] > a[:, :-1]).flatten():
        v = (v << 1) | int(b)
    return v


def build_sequences(files, th=6, min_len=3):
    parents = list(range(len(files)))

    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    hs = [dhash(f) for f in files]
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            if (hs[i] ^ hs[j]).bit_count() <= th:
                a, b = find(i), find(j)
                if a != b:
                    parents[b] = a
    g = defaultdict(list)
    for i, f in enumerate(files):
        g[find(i)].append(f)
    return [v for v in g.values() if len(v) >= min_len]


def vote_sequences(seqs, preds, k=3, iou_thr=0.3):
    """返回投票后的 {img: (boxes, cls, scores)}，以及被抑制的检测数。"""
    out = {}
    dropped = 0
    for seq in seqs:
        # 以得分最高的帧为锚，建立 track
        frames = sorted(seq, key=lambda p: -len(preds[p][2]))
        tracks = []  # each: dict(cls, boxes=[(img,box,score)])
        for img in frames:
            b, c, s = preds[img]
            used = set()
            for tb in tracks:
                if not tb["frames"]:
                    continue
                # 与 track 最近一帧的所有框比较
                last_img = tb["frames"][-1][0]
                lb = tb["frames"][-1][1]
                # 与 track 最近一帧的框做匹配：IoU 足够且类别一致才关联
                m = iou_matrix(b, lb[None, :])[:, 0]
                cand = [i for i in np.argsort(-m) if i not in used and m[i] >= iou_thr and c[i] == tb["cls"]]
                if cand:
                    i = int(cand[0])
                    used.add(i)
                    tb["frames"].append((img, b[i], float(s[i])))
            for i in range(len(b)):
                if i in used:
                    continue
                tracks.append({"cls": int(c[i]), "frames": [(img, b[i], float(s[i]))]})
        res = {img: ([], [], []) for img in seq}
        for tb in tracks:
            support = len({f[0] for f in tb["frames"]})
            if support >= k:
                for img, box, sc in tb["frames"]:
                    res[img][0].append(box)
                    res[img][1].append(tb["cls"])
                    res[img][2].append(sc)
            else:
                dropped += len(tb["frames"])
        for img in seq:
            res[img] = (
                np.array(res[img][0], dtype=np.float32).reshape(-1, 4),
                np.array(res[img][1], dtype=int),
                np.array(res[img][2], dtype=np.float32),
            )
            out[img] = res[img]
    return out, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--conf", type=float, default=0.25, help="工作点阈值，投票前后均在此阈值下比较")
    args = ap.parse_args()

    allgt = load_gt(DATA)
    gts = {k: v for k, v in allgt.items() if f"{os.sep}images{os.sep}{args.split}{os.sep}" in k}
    with open(os.path.join(ROOT, "runs", "eval", f"{args.tag}_preds.json"), encoding="utf-8") as f:
        raw = json.load(f)
    preds = {}
    for k, v in raw.items():
        b = np.array(v["boxes"], dtype=np.float32).reshape(-1, 4)
        c = np.array(v["cls"], dtype=int)
        s = np.array(v["scores"], dtype=np.float32)
        keep = s >= args.conf
        preds[k] = (b[keep], c[keep], s[keep])
    files = sorted(gts)
    seqs = build_sequences(files)
    seq_imgs = [i for s in seqs for i in s]
    print(f"sequences: {len(seqs)}, images in sequences: {len(seq_imgs)} / {len(files)}", flush=True)

    voted, dropped = vote_sequences(seqs, preds, k=args.k, iou_thr=args.iou)
    merged = dict(preds)
    merged.update(voted)

    gts_seq = {i: gts[i] for i in seq_imgs}
    m_raw, _, _ = evaluate({i: preds[i] for i in seq_imgs}, gts_seq, NAMES)
    m_vote, _, _ = evaluate({i: merged[i] for i in seq_imgs}, gts_seq, NAMES)
    m_full_raw, _, _ = evaluate(preds, gts, NAMES)
    m_full_vote, _, _ = evaluate(merged, gts, NAMES)

    out = {
        "tag": args.tag,
        "k": args.k,
        "conf": args.conf,
        "iou": args.iou,
        "n_sequences": len(seqs),
        "n_images_in_sequences": len(seq_imgs),
        "n_images_total": len(files),
        "dropped_detections": int(dropped),
        "on_sequence_subset": {"raw": m_raw, "voted": m_vote},
        "on_full_split": {"raw": m_full_raw, "voted": m_full_vote},
        "sequence_sizes": sorted([len(s) for s in seqs], reverse=True)[:20],
    }
    dump(os.path.join(ROOT, "runs", "eval", f"temporal_{args.tag}.json"), out)
    print(json.dumps({k: out[k] for k in ("n_sequences", "n_images_in_sequences", "dropped_detections")}))
    for name, d in (("subset", out["on_sequence_subset"]), ("full", out["on_full_split"])):
        print(name, "raw  ", {k: round(d["raw"][k], 4) for k in ("mAP50", "precision", "recall", "fp_per_image")})
        print(name, "voted", {k: round(d["voted"][k], 4) for k in ("mAP50", "precision", "recall", "fp_per_image")})


if __name__ == "__main__":
    main()
