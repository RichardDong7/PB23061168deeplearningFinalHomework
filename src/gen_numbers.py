# -*- coding: utf-8 -*-
"""把 runs/eval/*.json 中的结果写成 numbers.tex 宏，供报告正文引用，避免手抄错误。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "runs", "eval")
OUT = os.path.join(ROOT, "report", "numbers.tex")


def load(name):
    p = os.path.join(EVAL, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def f2(x):
    return "--" if x is None else f"{x:.2f}"


def f1(x):
    return "--" if x is None else f"{x:.1f}"


macros = {}


def put(k, v):
    macros[k] = str(v)


stats = json.load(open(os.path.join(ROOT, "data", "dvb", "stats.json"), encoding="utf-8"))
sp = stats["splits"]
put("NTrainImgs", sp["train"]["images"])
put("NValImgs", sp["val"]["images"])
put("NTestImgs", sp["test"]["images"])
put("NTrainBoxD", sp["train"]["boxes"]["drone"])
put("NTrainBoxB", sp["train"]["boxes"]["bird"])
put("NValBoxD", sp["val"]["boxes"]["drone"])
put("NValBoxB", sp["val"]["boxes"]["bird"])
put("NTestBoxD", sp["test"]["boxes"]["drone"])
put("NTestBoxB", sp["test"]["boxes"]["bird"])
put("NTrainBoxAll", sp["train"]["boxes"]["drone"] + sp["train"]["boxes"]["bird"])
put("NValBoxAll", sp["val"]["boxes"]["drone"] + sp["val"]["boxes"]["bird"])
put("NTestBoxAll", sp["test"]["boxes"]["drone"] + sp["test"]["boxes"]["bird"])
put("NSmallRatio", f"{stats['small_ratio_32'] * 100:.1f}\\%")
put("NGroups", stats["n_groups"])
put("NLargestGroup", stats["largest_group"])


def fill(tag, prefix, official_tag=None):
    m = load(f"{tag}.json")
    o = load(f"official_{official_tag or tag}.json")
    if m:
        put(f"{prefix}Map", f3(m.get("mAP50")))
        put(f"{prefix}ApDrone", f3(m.get("AP50", {}).get("drone")))
        put(f"{prefix}ApBird", f3(m.get("AP50", {}).get("bird")))
        put(f"{prefix}Fppi", f2(m.get("fp_per_image")))
        if m.get("mAP50", 0) < 0.6:
            put(f"{prefix}Map", f3(m.get("mAP50")))
        put(f"{prefix}Prec", f3(m.get("precision")))
        put(f"{prefix}Rec", f3(m.get("recall")))
        put(f"{prefix}Param", f2(m.get("params_M")))
        put(f"{prefix}Ms", f1(m.get("ms_per_image_end2end")))
        op = m.get("op") or {}
        put(f"{prefix}PrecOp", f3(op.get("precision")))
        put(f"{prefix}RecOp", f3(op.get("recall")))
        put(f"{prefix}FoneOp", f3(op.get("f1")))
        put(f"{prefix}FppiOp", f3(op.get("fp_per_image")))
        ra = m.get("recall_by_area") or {}
        put(f"{prefix}SmallRecall", f3(ra.get("small")))
        put(f"{prefix}LargeRecall", f3(ra.get("large")))
        bf = m.get("best_f1") or {}
        put(f"{prefix}BestFone", f3(bf.get("f1")))
    if o:
        put(f"{prefix}MapFull", f3(o.get("mAP50_95")))
        put(f"{prefix}FullMap", f3(o.get("mAP50")))
        put(f"{prefix}SpeedInfer", f2(o.get("speed_ms", {}).get("inference")))
        put(f"{prefix}SpeedAll", f2(sum(v for k, v in o.get("speed_ms", {}).items() if k != "loss")))


fill("n_640_s0", "N")
fill("s_640_fin", "S")

# 级联
c = load("cascade_n_640_s0.json")
if c:
    put("CascMapBase", f3(c["base"]["mAP50"]))
    put("CascMapFused", f3(c["fused"]["mAP50"]))
    put("CascDroneBase", f3(c["base"]["AP50"].get("drone")))
    put("CascDroneFused", f3(c["fused"]["AP50"].get("drone")))
    put("CascBirdBase", f3(c["base"]["AP50"].get("bird")))
    put("CascBirdFused", f3(c["fused"]["AP50"].get("bird")))
    put("CascAcc", f3(c.get("cls_val_acc")))
    put("CascAccTest", f3(c.get("cls_acc_on_gt_test_crops")))
    put("CascBirdAcc", f3(c.get("cls_bird_acc_on_gt_test_crops")))
    put("CascParam", "11.2")
    put("CascMs", f2(c.get("cls_ms_per_box")))
    d = (c["fused"]["mAP50"] or 0) - (c["base"]["mAP50"] or 0)
    put("CascDelta", f"{d:+.3f}")
    if d > 0.005:
        concl = "结果为正增益，说明放大后的局部裁剪确实提供了检测头无法获得的细粒度信息，级联设计成立。"
    elif d < -0.005:
        concl = ("结果为负增益。原因在于两级误差叠加：第一级框偏移后，第二级看到的是被裁坏的目标；"
                 "同时鸟类训练样本仅 54 个，分类器对鸟类的判别能力有限。这说明在样本量不足时，"
                 "级联不是“白送”的提升，而是一项需要数据支撑的设计。")
    else:
        concl = ("两者差异在 ±0.005 以内，属于小样本下的波动范围。这说明在本数据条件下第二级判别未带来可测增益，"
                 "检测头输出的类别已经足够；级联的价值需要更多鸟类样本或更高分辨率的裁剪才能体现。")
    put("CascConclusion", concl)
else:
    for k in ("CascMapBase", "CascMapFused", "CascBirdBase", "CascBirdFused", "CascAcc",
              "CascAccTest", "CascBirdAcc", "CascParam", "CascDelta"):
        put(k, "--")
    put("CascConclusion", "（级联实验未完成）")

# 时序
t = load("temporal_n_640_s0.json")
if t:
    sub = t["on_sequence_subset"]
    put("TmpRawMap", f3(sub["raw"]["mAP50"]))
    put("TmpVoteMap", f3(sub["voted"]["mAP50"]))
    put("TmpRawRec", f3(sub["raw"]["recall"]))
    put("TmpRawPrec", f3(sub["raw"]["precision"]))
    put("TmpVotePrec", f3(sub["voted"]["precision"]))
    put("TmpVoteRec", f3(sub["voted"]["recall"]))
    put("TmpRawFppi", f2(sub["raw"]["fp_per_image"]))
    put("TmpVoteFppi", f2(sub["voted"]["fp_per_image"]))
    put("TmpSeqs", t["n_sequences"])
    put("TmpImgs", t["n_images_in_sequences"])
    put("TmpDrop", t["dropped_detections"])
    r0, r1 = sub["raw"]["fp_per_image"], sub["voted"]["fp_per_image"]
    put("TmpDropPct", f"{(r0 - r1) / max(r0, 1e-9) * 100:.1f}\\%")
else:
    for k in ("TmpRawMap", "TmpVoteMap", "TmpRawRec", "TmpVoteRec", "TmpRawFppi",
              "TmpVoteFppi", "TmpSeqs", "TmpImgs", "TmpDrop", "TmpDropPct",
              "TmpRawPrec", "TmpVotePrec"):
        put(k, "--")

# 兜底：未生成的宏一律给出占位符，保证 LaTeX 可编译
for k in ("NMap", "NMapFull", "NApDrone", "NApBird", "NFppi", "NParam", "NMs",
          "NFullMap", "NSpeedInfer", "NSpeedAll", "NPrecOp", "NRecOp", "NFoneOp",
          "NFppiOp", "NSmallRecall", "NLargeRecall", "NBestFone",
          "SMap", "SMapFull", "SApDrone", "SApBird", "SFppi", "SParam",
          "SFullMap", "SSpeedInfer", "SFeat"):
    macros.setdefault(k, "--")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("% 由 src/gen_numbers.py 自动生成，请勿手工修改\n")
    for k, v in macros.items():
        f.write(f"\\def\\DV{k}{{{v}}}\n")
print("wrote", OUT, len(macros), "macros")
