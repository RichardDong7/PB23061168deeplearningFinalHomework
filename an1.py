import json,os,re,collections,statistics
root=r"D:\deeplearningFN\data\raw_dvb\valid"
d=json.load(open(os.path.join(root,"_annotations.coco.json"),encoding="utf-8"))
have=set(os.path.splitext(f)[0] for f in os.listdir(root) if f.lower().endswith(".jpg"))
print("images on disk",len(have))
byfile={i["file_name"]:i for i in d["images"]}
hit=[i for i in d["images"] if i["file_name"] in os.listdir(root)]
print("annotated images present",len(hit))
ids={i["id"] for i in hit}
anns=[a for a in d["annotations"] if a["image_id"] in ids]
print("anns for present",len(anns), collections.Counter(a["category_id"] for a in anns))
print("images with no ann", len(ids)-len({a['image_id'] for a in anns}))
ws=[a["bbox"][2] for a in anns]; hs=[a["bbox"][3] for a in anns]
print("bbox median",statistics.median(ws),statistics.median(hs),"p10",sorted(ws)[len(ws)//10],"p90",sorted(ws)[len(ws)*9//10])
print("small(<32) frac", sum(1 for w,h in zip(ws,hs) if w<32 or h<32)/len(ws))
pat=collections.Counter(re.sub(r'[0-9]+','#',f) for f in list(have)[:])
print(pat.most_common(10))
print("sample names", sorted(have)[:5], sorted(have)[-5:])
