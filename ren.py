import re,io
p=r"D:\deeplearningFN\report\report.tex"
s=open(p,encoding="utf-8").read()
s2=re.sub(r"\\(N[A-Za-z0-9]*|S[A-Za-z0-9]*|Casc[A-Za-z0-9]*|Tmp[A-Za-z0-9]*)", r"\\DV\1", s)
open(p,"w",encoding="utf-8").write(s2)
import collections
print(collections.Counter(re.findall(r"\\DV[A-Za-z0-9]*", s2)).most_common(8))
