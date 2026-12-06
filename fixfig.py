p=r"D:\deeplearningFN\src\figures.py"
s=open(p,encoding="utf-8").read()
new_ex = '''def _cell(im, gb, gc, pb, pc, ps, W=300):
    """把图像等比缩放进 W×W 白底单元，并把框坐标映射过去。"""
    w, h = im.size
    sc = W / max(w, h)
    im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.BILINEAR)
    canvas = Image.new("RGB", (W, W), "white")
    ox, oy = (W - im.size[0]) // 2, (W - im.size[1]) // 2
    canvas.paste(im, (ox, oy))
    d = ImageDraw.Draw(canvas)

    def box(b, col, txt=None):
        x1, y1, x2, y2 = [float(v) * sc + o for v, o in zip(b, (ox, oy, ox, oy))]
        d.rectangle([x1, y1, x2, y2], outline=col, width=2)
        if txt:
            d.text((x1 + 2, max(oy, y1 - 10)), txt, fill=col)

    for i, b in enumerate(gb):
        box(b, (0, 190, 0))
    for i, b in enumerate(pb):
        box(b, COLORS.get(int(pc[i]), (255, 0, 0)), f"{NAMES[int(pc[i])]} {ps[i]:.2f}")
    return canvas


def fig_examples(tag, split="test", n=6, conf=0.25):
    gts = load_gt(DATA)
    gts = {k: v for k, v in gts.items() if f"{os.sep}images{os.sep}{split}{os.sep}" in k}
    preds = json.load(open(os.path.join(ROOT, "runs", "eval", f"{tag}_preds.json"), encoding="utf-8"))
    random.seed(7)
    cand = [k for k in gts if len(gts[k][1]) > 0]
    random.shuffle(cand)
    cells = []
    for k in cand[:n]:
        b = np.array(preds[k]["boxes"]).reshape(-1, 4)
        c = np.array(preds[k]["cls"]).astype(int)
        s = np.array(preds[k]["scores"])
        keep = s >= conf
        cells.append(_cell(Image.open(k).convert("RGB"), gts[k][0], gts[k][1], b[keep], c[keep], s[keep]))
    if not cells:
        return
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 300, rows * 300), "white")
    for i, im in enumerate(cells):
        canvas.paste(im, ((i % cols) * 300, (i // cols) * 300))
    canvas.save(os.path.join(FIG, "detections.png"))


def fig_failures(tag, split="test", n=6, conf=0.25):
    """高置信虚警 / 漏检样例"""
    gts = load_gt(DATA)
    gts = {k: v for k, v in gts.items() if f"{os.sep}images{os.sep}{split}{os.sep}" in k}
    preds = json.load(open(os.path.join(ROOT, "runs", "eval", f"{tag}_preds.json"), encoding="utf-8"))
    scored = []
    for k, (gb, gc) in gts.items():
        pb = np.array(preds[k]["boxes"]).reshape(-1, 4)
        pc = np.array(preds[k]["cls"]).astype(int)
        ps = np.array(preds[k]["scores"])
        fp = 0
        for i in range(len(ps)):
            if ps[i] < conf:
                continue
            m = iou_matrix(pb[i][None, :], gb)[0] if len(gb) else np.zeros(0)
            ok = len(gb) and m.max() >= 0.5 and gc[int(m.argmax())] == pc[i]
            if not ok:
                fp += 1
        scored.append((fp, k))
    scored.sort(key=lambda x: -x[0])
    cells = []
    for fp, k in scored[:n]:
        b = np.array(preds[k]["boxes"]).reshape(-1, 4)
        c = np.array(preds[k]["cls"]).astype(int)
        s = np.array(preds[k]["scores"])
        keep = s >= conf
        cells.append(_cell(Image.open(k).convert("RGB"), gts[k][0], gts[k][1], b[keep], c[keep], s[keep]))
    if not cells:
        return
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 300, rows * 300), "white")
    for i, im in enumerate(cells):
        canvas.paste(im, ((i % cols) * 300, (i // cols) * 300))
    canvas.save(os.path.join(FIG, "failures.png"))
'''
start=s.index("def _draw(")
end=s.index("def fig_confusion(")
s=s[:start]+new_ex+"\n\n"+s[end:]
s=s.replace('COLORS = {0: (255, 64, 64), 1: (64, 160, 255)}','COLORS = {0: (255, 64, 64), 1: (64, 160, 255)}\nNAMES = ["drone", "bird"]')
open(p,"w",encoding="utf-8").write(s)
print("rewritten")
