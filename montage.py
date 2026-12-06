import os,glob
from PIL import Image,ImageDraw
root=r"D:\deeplearningFN\data\dvb"
fs=sorted(glob.glob(os.path.join(root,"images","train","*.jpg")))[:16]
W=200; canvas=Image.new("RGB",(W*4,W*4),"white")
for k,f in enumerate(fs):
    im=Image.open(f).convert("RGB").resize((W,W))
    d=ImageDraw.Draw(im); d.text((4,4),os.path.basename(f)[:18],fill=(255,0,0))
    canvas.paste(im,((k%4)*W,(k//4)*W))
canvas.save(os.path.join(root,"..","montage_train.png"))
print("ok",len(fs))
