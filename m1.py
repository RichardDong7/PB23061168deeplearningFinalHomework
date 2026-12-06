import json
j=json.load(open(r"D:\deeplearningFN\runs\eval\n_640_s0.json",encoding="utf-8"))
print("AP", round(j["mAP50"],3), j["AP50"])
print("op conf", j["op_conf"], {k:round(v,3) for k,v in j["op"].items() if isinstance(v,(int,float))})
print("op AP", {k:round(v,3) for k,v in j["op"]["AP50"].items()})
print("small rec", j["recall_by_area"], j["gt_by_area"])
print("best f1", j["best_f1"])
o=json.load(open(r"D:\deeplearningFN\runs\eval\official_n_640_s0.json",encoding="utf-8"))
print("off", round(o["mAP50"],3), round(o["mAP50_95"],3), o["AP50_per_class"], {k:round(v,2) for k,v in o["speed_ms"].items()})
