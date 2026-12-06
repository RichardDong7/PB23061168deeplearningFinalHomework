p=r"D:\deeplearningFN\src\gen_numbers.py"
s=open(p,encoding="utf-8").read()
s=s.replace('fill("s_640_s0", "S")','fill("s_640_fin", "S")')
open(p,"w",encoding="utf-8").write(s)
print("ok")
