p=r"D:\deeplearningFN\src\gen_numbers.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    if o:
        put(f"{prefix}MapFull", f3(o.get("mAP50_95")))''','''    if o:
        put(f"{prefix}MapFull", f3(o.get("mAP50_95")))
        put(f"{prefix}FullMap", f3(o.get("mAP50")))
        put(f"{prefix}SpeedInfer", f2(o.get("speed_ms", {}).get("inference")))
        put(f"{prefix}SpeedAll", f2(sum(v for k, v in o.get("speed_ms", {}).items() if k != "loss")))''')
s=s.replace('''        put(f"{prefix}Ms", f1(m.get("ms_per_image_end2end")))''','''        put(f"{prefix}Ms", f1(m.get("ms_per_image_end2end")))
        op = m.get("op") or {}
        put(f"{prefix}PrecOp", f3(op.get("precision")))
        put(f"{prefix}RecOp", f3(op.get("recall")))
        put(f"{prefix}FoneOp", f3(op.get("f1")))
        put(f"{prefix}FppiOp", f3(op.get("fp_per_image")))
        ra = m.get("recall_by_area") or {}
        put(f"{prefix}SmallRecall", f3(ra.get("small")))
        put(f"{prefix}LargeRecall", f3(ra.get("large")))
        bf = m.get("best_f1") or {}
        put(f"{prefix}BestFone", f3(bf.get("f1")))''')
s=s.replace('''for k in ("NMap", "NMapFull", "NApDrone", "NApBird", "NFppi", "NParam", "NMs",
          "SMap", "SMapFull", "SApDrone", "SApBird", "SFppi", "SParam"):''','''for k in ("NMap", "NMapFull", "NApDrone", "NApBird", "NFppi", "NParam", "NMs",
          "NFullMap", "NSpeedInfer", "NSpeedAll", "NPrecOp", "NRecOp", "NFoneOp",
          "NFppiOp", "NSmallRecall", "NLargeRecall", "NBestFone",
          "SMap", "SMapFull", "SApDrone", "SApBird", "SFppi", "SParam",
          "SFullMap", "SSpeedInfer", "SFeat"):''')
open(p,"w",encoding="utf-8").write(s)
print("ok")
