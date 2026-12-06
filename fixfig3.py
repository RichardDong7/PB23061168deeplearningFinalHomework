p=r"D:\deeplearningFN\src\figures.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    random.seed(7)
    cand = [k for k in gts if len(gts[k][1]) > 0]
    random.shuffle(cand)''','''    random.seed(7)
    cand = [k for k in gts if len(gts[k][1]) > 0]
    bird_imgs = [k for k in cand if 1 in list(gts[k][1])]
    drone_imgs = [k for k in cand if 1 not in list(gts[k][1])]
    random.shuffle(bird_imgs)
    random.shuffle(drone_imgs)
    cand = bird_imgs[:3] + drone_imgs[:3]''')
open(p,"w",encoding="utf-8").write(s)
print("ok")
