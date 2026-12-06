import json,os,glob
s=json.load(open(r"D:\deeplearningFN\data\dvb\stats.json",encoding="utf-8"))
print("groups",s["n_groups"],"largest",s["largest_group"])
print("median",s["bbox_median_wh"],"p10",s["bbox_p10_wh"],"small_ratio",round(s["small_ratio_32"],4))
print("splits",json.dumps(s["splits"],ensure_ascii=False))
print("sizes",s["image_sizes"])
n=len([p for p in glob.glob(r"D:\deeplearningFN\data\dvb\labels\*\*.txt") if os.path.getsize(p)==0])
print("empty label files(background)",n)
