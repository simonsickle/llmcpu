"""Replay the three-arm repacked Q4_Kx8 graph study from the raw records."""
import itertools
import json
import math
from pathlib import Path
from statistics import median
import sys

def need(ok, what):
    if not ok:
        raise ValueError(what)

def audit(path, rounds, reps):
    need(6 <= rounds <= 120 and not rounds%6 and 0 < reps <= 1000 and not reps%8, "Protocol")
    widths=[(1536,8960),(8960,1536),(2560,9728),(9728,2560)]
    names=["prior","single","dual"]
    perms=list(itertools.permutations(names))
    tiles=[1,2,3,4,5,7,8,11,12,16,17,32,33]
    counts=13*9*3
    guard=f"PASS guarded comparisons={len(tiles)*counts} FP32={sum(tiles)*8*counts}"
    need((path/"guard.log").read_text().strip()==guard,"Guard results")
    need("llmcpu Q4_K GEMV AVX-512 VNNI" in (path/"trace.log").read_text().splitlines(),"Ordinary dispatch")
    rows=[json.loads(line) for line in (path/"raw.jsonl").read_text().splitlines()]
    need(len(rows)==2*4*rounds*3,"Incomplete rows")
    it=iter(rows)
    score_count=0
    for banks in (1,8):
        for k,m in widths:
            groups=[]
            for r in range(rounds):
                timings={}
                for pos,arm in enumerate(perms[r%6]):
                    obj=next(it)
                    samples=obj.pop("ms")
                    count=m*(reps+2*banks)
                    need(obj==dict(width=k,rows=m,banks=banks,round=r+1,index=pos,arm=arm,checked_fp32=count),"Record identity")
                    need(len(samples)==reps and all(type(t) is float and 0<t<math.inf for t in samples),"Elapsed times")
                    timings[arm]=median(samples)
                    score_count+=count
                groups.append(timings)
            ms={s:median(g[s] for g in groups) for s in names}
            print(f"{banks} bank(s) {k} x {m}, ms "+", ".join(f"{n}={ms[n]:.5f}" for n in names))
            for a,b in (("prior","single"),("prior","dual"),("single","dual")):
                gain=[g[a]/g[b] for g in groups]
                wins=sum(q>1 for q in gain)
                med=median(gain)
                mad=median(abs(q-med) for q in gain)
                print(f"  {a}/{b} median={med:.4f}x wins={wins}/{rounds} MAD={mad:.4f}")
    print("Checked FP32 values including warmup",score_count)

if __name__=="__main__":
    audit(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
