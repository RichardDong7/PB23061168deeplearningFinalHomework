import json
for t in ["n_640_s0","s_640_fin"]:
    m=json.load(open(rf"D:\deeplearningFN\runs\eval\{t}.json",encoding="utf-8"))
    o=json.load(open(rf"D:\deeplearningFN\runs\eval\official_{t}.json",encoding="utf-8"))
    print(t,"mine",round(m["mAP50"],3),{k:round(v,3) for k,v in m["AP50"].items()},
          "| official",round(o["mAP50"],3),round(o["mAP50_95"],3),{k:round(v,3) for k,v in o["AP50_per_class"].items()})
