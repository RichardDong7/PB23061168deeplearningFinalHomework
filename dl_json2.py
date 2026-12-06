import urllib.request,urllib.parse,json
DS="matisdsp/drone-bird-detection-dataset"
d=json.load(urllib.request.urlopen(f"https://hf-mirror.com/api/datasets/{DS}/tree/main/valid",timeout=60))
for x in d:
    if "json" in x["path"]: print(json.dumps(x,indent=1)[:800])
# try with browser headers
for ua in ["Mozilla/5.0 (Windows NT 10.0; Win64; x64)","huggingface_hub/0.26.0"]:
    u=f"https://hf-mirror.com/datasets/{DS}/resolve/main/valid/_annotations.coco.json"
    req=urllib.request.Request(u,headers={"User-Agent":ua,"Referer":"https://hf-mirror.com/"})
    try:
        r=urllib.request.urlopen(req,timeout=40)
        print("OK",r.status,len(r.read())); break
    except Exception as e: print("fail",ua,e)
