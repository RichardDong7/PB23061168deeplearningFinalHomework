p=r"D:\deeplearningFN\src\gen_numbers.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    put("CascBirdBase", f3(c["base"]["AP50"].get("bird")))''','''    put("CascDroneBase", f3(c["base"]["AP50"].get("drone")))
    put("CascDroneFused", f3(c["fused"]["AP50"].get("drone")))
    put("CascBirdBase", f3(c["base"]["AP50"].get("bird")))''')
s=s.replace('''    put("TmpRawRec", f3(sub["raw"]["recall"]))''','''    put("TmpRawRec", f3(sub["raw"]["recall"]))
    put("TmpRawPrec", f3(sub["raw"]["precision"]))
    put("TmpVotePrec", f3(sub["voted"]["precision"]))''')
s=s.replace('''              "CascAccTest", "CascBirdAcc", "CascParam", "CascDelta", "CascMs")''','''              "CascAccTest", "CascBirdAcc", "CascParam", "CascDelta", "CascMs",
              "CascDroneBase", "CascDroneFused")''')
s=s.replace('''              "TmpVoteFppi", "TmpSeqs", "TmpImgs", "TmpDrop", "TmpDropPct"):''','''              "TmpVoteFppi", "TmpSeqs", "TmpImgs", "TmpDrop", "TmpDropPct",
              "TmpRawPrec", "TmpVotePrec"):''')
open(p,"w",encoding="utf-8").write(s)
print("ok")
