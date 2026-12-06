p=r"D:\deeplearningFN\src\figures.py"
s=open(p,encoding="utf-8").read()
new = r'''
def _panel(ax, img_path, gb, gc, pb, pc, ps, title=""):
    im = np.asarray(Image.open(img_path).convert("RGB"))
    ax.imshow(im)
    from matplotlib.patches import Rectangle
    for b in gb:
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#00bb00", lw=1.6))
    for b, c, sc in zip(pb, pc, ps):
        col = "#ff3b3b" if int(c) == 0 else "#3b8bff"
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=1.6))
        ax.text(b[0], max(b[1] - 4, 8), f"{NAMES[int(c)]} {sc:.2f}", color=col, fontsize=6.5)
    ax.set_axis_off()
    ax.set_title(title, fontsize=7)


def _grid(items, out, cols=3, w=3.4):
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, w * 0.78 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, it in zip(axes, items):
        _panel(ax, *it)
    for ax in axes[len(items):]:
        ax.set_axis_off()
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def fig_examples(tag, split="test", n=6, conf=0.25):
    gts = load_gt(DATA)
    gts = {k: v for k, v in gts.items() if f"{os.sep}images{os.sep}{split}{os.sep}" in k}
    preds = json.load(open(os.path.join(ROOT, "runs", "eval", f"{tag}_preds.json"), encoding="utf-8"))
    random.seed(7)
    cand = [k for k in gts if len(gts[k][1]) > 0]
    random.shuffle(cand)
    items = []
    for k in cand[:n]:
        b = np.array(preds[k]["boxes"]).reshape(-1, 4)
        c = np.array(preds[k]["cls"]).astype(int)
        s = np.array(preds[k]["scores"])
        keep = s >= conf
        items.append((k, gts[k][0], gts[k][1], b[keep], c[keep], s[keep], os.path.basename(k)[:22]))
    if items:
        _grid(items, os.path.join(FIG, "detections.png"))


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
    items = []
    for fp, k in scored[:n]:
        b = np.array(preds[k]["boxes"]).reshape(-1, 4)
        c = np.array(preds[k]["cls"]).astype(int)
        s = np.array(preds[k]["scores"])
        keep = s >= conf
        items.append((k, gts[k][0], gts[k][1], b[keep], c[keep], s[keep], os.path.basename(k)[:22]))
    if items:
        _grid(items, os.path.join(FIG, "failures.png"))
'''
start=s.index("def _cell(")
end=s.index("def fig_confusion(")
s=s[:start]+new+"\n\n"+s[end:]
open(p,"w",encoding="utf-8").write(s)
print("ok")
