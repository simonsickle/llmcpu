"""Check every arm, CPU, shape, rotation and clock in the KV lookahead transcript."""
from itertools import permutations
from pathlib import Path
from statistics import median
import sys

HEAD = ["PASS scalar oracle 23520 scores and 122880 value coordinates per arm",
        "PASS 48 worker chunks, 99840 FP32 per arm, 24 explicit declines"]
NAMES = ["A-original", "B-packed", "C-packed-hints", "D-hints"]
CASES = ((2304,2049),(3840,3585))
BASE = [(0,1,2,3),(0,1,3,2),(0,2,3,1),(0,2,1,3),(0,3,1,2),(0,3,2,1)]


def need(test,message):
    if not test:
        raise ValueError(message)


def order(r):
    return (0,1,2,3) if r < 0 else tuple((x+r+r//4)%4 for x in BASE[r//4])


def parse(lines):
    schedule = [order(r) for r in range(24)]
    need(sorted(schedule)==list(permutations(range(4))),"All 24 permutations required")
    need(lines[:2]==HEAD,"Guard transcript differs")
    rows = iter(lines[2:])
    active = None
    cases = {}
    for padded,visible in CASES:
        records = []
        for run in range(-1,24):
            times = {}
            for place,arm in enumerate(order(run)):
                line = next(rows,"")
                fields = line.split()
                need(len(fields)==9 and fields[0]=="interval","Missing trial")
                cpu,k,n,r,j,which,wall,thread = map(int,fields[1:])
                need(line=="interval "+" ".join(map(str,(cpu,k,n,r,j,which,wall,thread))),"Malformed row")
                need((k,n,r,j,which)==(padded,visible,run,place,arm),"Unexpected shape, order or arm")
                if active is None:
                    active = cpu
                need(cpu==active and cpu>=0 and wall>0 and thread>0,"CPU drift or invalid timer")
                times[arm] = (place,wall,thread)
            if run>=0:
                records.append(times)
        expected = f"PASS {visible} visible rows, 8 layers, 24 permutations, all partials exact"
        need(next(rows,None)==expected,"Missing checked workload")
        cases[visible] = records
    need(next(rows,None) is None,"Unclaimed records")
    return active,cases


def comparison(rows,field,a,b):
    ratios = [t[a][field]/t[b][field] for t in rows]
    center = median(ratios)
    def split(earlier):
        values = [v for t,v in zip(rows,ratios) if (t[a][0]<t[b][0])==earlier]
        need(len(values)==12,"Unbalanced orders")
        return median(values)
    return dict(median=center, wins=sum(x>1 for x in ratios), mad=median(abs(x-center) for x in ratios),
                first=split(True), second=split(False), total=sum(t[a][field] for t in rows)/sum(t[b][field] for t in rows),
                ratios=ratios)


def summarize(lines):
    cpu,cases = parse(lines)
    print("CPU",cpu,"serial split partials, 8 synthetic layers, times per layer")
    for n,rows in cases.items():
        for field,kind in enumerate(("wall","thread"),1):
            ms = [median(t[i][field] for t in rows)/8e6 for i in range(4)]
            print(n,kind," ".join(f"{k} {v:.4f}ms" for k,v in zip(NAMES,ms)))
            # Separate the two interventions without adding their effects.
            for a,b in ((0,1),(0,3),(0,2),(1,2),(3,2),(1,3)):
                s = comparison(rows,field,a,b)
                print(n,kind,NAMES[a],"/",NAMES[b],f"{s['median']:.4f}x {s['wins']}/24 wins",
                      f"MAD {s['mad']:.4f} earlier first {s['first']:.4f}x earlier second {s['second']:.4f}x",
                      f"total {s['total']:.4f}x")
    print("PASS 192 measured intervals and 8 warmups checked")


if __name__=="__main__":
    summarize(Path(sys.argv[1]).read_text(encoding="ascii").splitlines())
