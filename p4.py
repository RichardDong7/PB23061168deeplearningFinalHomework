p=r"D:\deeplearningFN\src\train_detector.py"
s=open(p,encoding="utf-8").read()
s=s.replace('    ap.add_argument("--patience", type=int, default=20)',
            '    ap.add_argument("--patience", type=int, default=20)\n    ap.add_argument("--lr0", type=float, default=0.01)')
s=s.replace('        patience=args.patience,', '        patience=args.patience,\n        lr0=args.lr0,')
open(p,"w",encoding="utf-8").write(s)
print("ok")
