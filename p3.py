p=r"D:\deeplearningFN\src\temporal_vote.py"
s=open(p,encoding="utf-8").read()
s=s.replace('    ap.add_argument("--iou", type=float, default=0.3)',
            '    ap.add_argument("--iou", type=float, default=0.3)\n    ap.add_argument("--conf", type=float, default=0.25, help="工作点阈值，投票前后均在此阈值下比较")')
s=s.replace('''    preds = {
        k: (np.array(v["boxes"], dtype=np.float32).reshape(-1, 4), np.array(v["cls"], dtype=int), np.array(v["scores"], dtype=np.float32))
        for k, v in raw.items()
    }''','''    preds = {}
    for k, v in raw.items():
        b = np.array(v["boxes"], dtype=np.float32).reshape(-1, 4)
        c = np.array(v["cls"], dtype=int)
        s = np.array(v["scores"], dtype=np.float32)
        keep = s >= args.conf
        preds[k] = (b[keep], c[keep], s[keep])''')
s=s.replace('        "k": args.k,','        "k": args.k,\n        "conf": args.conf,')
open(p,"w",encoding="utf-8").write(s)
print("patched")
