import json,os,re,collections
root=r"D:\deeplearningFN\data\raw_dvb\valid"
d=json.load(open(os.path.join(root,"_annotations.coco.json"),encoding="utf-8"))
files=[f for f in os.listdir(root) if f.lower().endswith(".jpg")]
def group(f):
    base=f.split(".rf.")[0]            # e.g. youtube-24_jpg / drone_mil.v1i.coco_video1_2_JPEG
    base=re.sub(r'\.v\d+.*$','',base)  # strip roboflow version suffix
    m=re.match(r'^([a-zA-Z\-_]+?)(\d+)$',base)
    if m and base.lower().startswith(("youtube","video","img")): return m.group(1)
    return base[:40]
g=collections.Counter(group(f) for f in files)
print("groups",len(g))
print(g.most_common(15))
big=[k for k,v in g.items() if v>10]
print("groups>10:",len(big), "images in them:",sum(g[k] for k in big))
