import os
from PIL import Image, ImageDraw
FIG=r"D:\deeplearningFN\figures"; os.makedirs(FIG,exist_ok=True)
for n in ["data_stats","training_curve","pr_curve","confusion_matrix","detections","failures"]:
    p=os.path.join(FIG,n+".png")
    if os.path.exists(p): continue
    im=Image.new("RGB",(600,360),(235,235,235)); d=ImageDraw.Draw(im); d.text((20,20),n,fill=(0,0,0))
    im.save(p)
print("ok")
