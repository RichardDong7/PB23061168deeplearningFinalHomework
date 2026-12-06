import json,urllib.request,os,concurrent.futures,time
DS="matisdsp/drone-bird-detection-dataset"
OUT=r"D:\deeplearningFN\data\raw_dvb"
os.makedirs(OUT,exist_ok=True)
d=json.load(urllib.request.urlopen(f"https://hf-mirror.com/api/datasets/{DS}/tree/main?recursive=true&expand=false",timeout=60))
files=[x["path"] for x in d if x["type"]=="file" and not x["path"].startswith(".")]
print("files:",len(files))
def get(p):
    dst=os.path.join(OUT,p.replace("/","\\"))
    if os.path.exists(dst) and os.path.getsize(dst)>0: return 0
    os.makedirs(os.path.dirname(dst),exist_ok=True)
    url=f"https://hf-mirror.com/datasets/{DS}/resolve/main/{urllib.parse.quote(p)}"
    for a in range(3):
        try:
            with urllib.request.urlopen(url,timeout=60) as r, open(dst,"wb") as f: f.write(r.read())
            return 1
        except Exception as e:
            if a==2: print("FAIL",p,e); return 0
            time.sleep(1)
t=time.time()
with concurrent.futures.ThreadPoolExecutor(16) as ex: n=sum(ex.map(get,files))
print(f"downloaded {n} in {time.time()-t:.1f}s")
