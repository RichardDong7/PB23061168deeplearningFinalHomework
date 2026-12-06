import re
p=r"D:\deeplearningFN\src\gen_numbers.py"
s=open(p,encoding="utf-8").read()
s=s.replace('put("CascParam", "11.2")', 'put("CascParam", "11.2")\n    put("CascMs", f2(c.get("cls_ms_per_box")))')
s=s.replace('("CascAccTest", "CascBirdAcc", "CascParam", "CascDelta")',
            '("CascAccTest", "CascBirdAcc", "CascParam", "CascDelta", "CascMs")')
open(p,"w",encoding="utf-8").write(s)

p2=r"D:\deeplearningFN\src\cascade.py"
s=open(p2,encoding="utf-8").read()
s=s.replace('    probs = classify_boxes(model, items) if items else np.zeros((0, 2))',
'''    import time as _t
    _t0 = _t.time()
    probs = classify_boxes(model, items) if items else np.zeros((0, 2))
    cls_ms = (_t.time() - _t0) * 1000 / max(len(items), 1)''')
s=s.replace('        "cls_bird_acc_on_gt_test_crops": bird_acc,',
            '        "cls_bird_acc_on_gt_test_crops": bird_acc,\n        "cls_ms_per_box": cls_ms,')
open(p2,"w",encoding="utf-8").write(s)
print("ok")
