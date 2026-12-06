import re
for p in [r"D:\deeplearningFN\report\report.tex", r"D:\deeplearningFN\src\gen_numbers.py"]:
    s=open(p,encoding="utf-8").read()
    s=s.replace("NMap5095","NMapFull").replace("SMap5095","SMapFull")
    open(p,"w",encoding="utf-8").write(s)
print("patched")
