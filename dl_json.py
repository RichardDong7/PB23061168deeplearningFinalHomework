import urllib.request,urllib.parse,time,os,shutil
DS="matisdsp/drone-bird-detection-dataset"
p="valid/_annotations.coco.json"
dst=r"D:\deeplearningFN\data\raw_dvb\valid\_annotations.coco.json"
urls=[f"https://hf-mirror.com/datasets/{DS}/resolve/main/{urllib.parse.quote(p)}",
      f"https://hf-mirror.com/datasets/{DS}/resolve/main/valid/_annotations.coco.json?download=true",
      f"https://hf-mirror.com/api/datasets/{DS}/download/main/valid/_annotations.coco.json"]
for u in urls:
    for a in range(3):
        try:
            with urllib.request.urlopen(u,timeout=60) as r, open(dst,"wb") as f:
                f.write(r.read())
            print("OK",u,os.path.getsize(dst)); raise SystemExit
        except SystemExit: raise
        except Exception as e:
            print("fail",a,u,e); time.sleep(2)
