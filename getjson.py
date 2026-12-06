import urllib.request,os,json
u="https://hf-mirror.com/datasets/matisdsp/drone-bird-detection-dataset/resolve/main/valid/_annotations.coco.json"
dst=r"D:\deeplearningFN\data\raw_dvb\valid\_annotations.coco.json"
req=urllib.request.Request(u,headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64)","Referer":"https://hf-mirror.com/"})
with urllib.request.urlopen(req,timeout=120) as r, open(dst,"wb") as f:
    f.write(r.read())
print("saved",os.path.getsize(dst))
d=json.load(open(dst,encoding="utf-8"))
print("keys",list(d.keys()))
print("images",len(d["images"]),"anns",len(d["annotations"]),"cats",d["categories"])
from collections import Counter
c=Counter(a["category_id"] for a in d["annotations"]); print("per-cat",c)
print("sample img",d["images"][0]); print("sample ann",d["annotations"][0])
import statistics
ws=[a["bbox"][2] for a in d["annotations"]]; hs=[a["bbox"][3] for a in d["annotations"]]
print("bbox w median",statistics.median(ws),"h median",statistics.median(hs),"min",min(ws),min(hs),"max",max(ws),max(hs))
print("img sizes",Counter((i["width"],i["height"]) for i in d["images"]).most_common(5))
