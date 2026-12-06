import json,urllib.request,collections
def tree(ds):
    url=f"https://hf-mirror.com/api/datasets/{ds}/tree/main?recursive=true&expand=false"
    try:
        d=json.load(urllib.request.urlopen(url,timeout=60))
    except Exception as e:
        return print(ds,"ERR",e)
    c=collections.Counter(x["path"].split(".")[-1] for x in d if x["type"]=="file")
    tot=sum(x["size"] for x in d if x["type"]=="file" and "size" in x)
    tops=collections.Counter("/".join(x["path"].split("/")[:-1]) for x in d if x["type"]=="file")
    print(f"{ds}: {len(d)} files, {tot/1e6:.1f} MB, ext={dict(c)}, dirs={dict(list(tops.items())[:8])}")
for ds in ["matisdsp/drone-bird-detection-dataset","masteren/DroneBird","athkot/drone-vs-bird-synthetic-10k","Salonip123/drone-bird-detection-dataset","arnobIsWorst/vip-cup-drone-and-bird","lgrzybowski/seraphim-drone-detection-dataset"]:
    tree(ds)
