import os,re,collections
root=r"D:\deeplearningFN\data\dvb\images\test"
fs=sorted(os.listdir(root))
def g(f):
    b=f.split(".rf.")[0]
    b=re.sub(r"\.v\d+.*$","",b)
    b=re.sub(r"(_jpg|_jpeg|_png|_JPEG|_JPG)$","",b)
    m=re.match(r"^([A-Za-z]+[-_]?\d+)",b)
    return m.group(1) if m else b[:18]
c=collections.Counter(g(f) for f in fs)
print(len(fs))
for k,v in c.most_common(12): print(k,v)
print("groups>=3 images:",sum(v for v in c.values() if v>=3))
