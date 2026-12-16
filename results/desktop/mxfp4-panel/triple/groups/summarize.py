"""Check the grouped MXFP4 sweep and apply the multiple-group pilot rule."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import geometric_mean, median
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = Path("results/desktop/mxfp4-panel/triple")
PRIOR = next(p/BASE for p in HERE.parents if (p/BASE/"probe.cpp").is_file())
SCRIPT = PRIOR/"summarize.py"
body = SCRIPT.read_bytes()
if sha256(body).hexdigest()!="d51a22deb0ce4de17e9ada357d96d3c9ea56d0e7bd96775893a9487e5961c5ce":
    raise ValueError("Unexpected single-group archive helper")
previous = ModuleType("single_group")
previous.__file__ = str(SCRIPT)
exec(compile(body,str(SCRIPT),"exec"),previous.__dict__)
require,parse,stats,manifest = previous.require,previous.parse,previous.stats,previous.manifest
FIELDS = previous.FIELDS
PLAN = [(2880,r,16*g,512,12,512,s,20201+i)
        for i,(r,g,s) in enumerate((r,g,s) for r in (64,128) for g in (1,2,4,8) for s in (1,4))]
FILES = {"-".join(map(str,shape))+".jsonl":shape for shape in PLAN}


def inputs(path):
    names = ["build.sh","probe.cpp","sweep.sh","summarize.py","triple.hpp","triple.inc"]
    hashes = manifest(PRIOR,names)
    require(sha256(hashes).hexdigest()=="04d85e45b26f19561cbc2656cf762987b789cdcae663d946bf570514dd87ecc8",
            "Parent benchmark changed")
    src = (PRIOR/"probe.cpp").read_bytes()
    changed = src[:src.index(b"void time_cases(")]+(HERE/"multi.cpp").read_bytes()+src[src.index(b"} // namespace"):]
    expected = hashes.replace(sha256(src).hexdigest().encode(),sha256(changed).hexdigest().encode())
    require((path/"probe.sha256").read_bytes()==expected,"Composite harness or kernel changed")


def report(path,shape):
    lines = path.read_text().splitlines()
    require(len(lines)==14,"score coverage")
    plan,*samples,footer = map(parse,lines)
    k,rows,n,banks,rounds,visits,step,seed = shape
    cpu = plan.get("cpu")
    require(type(cpu) is int and cpu>=0,"CPU")
    scores = rows*n*banks
    require(shape in PLAN and plan==dict(kind="plan",cpu=cpu,**dict(zip(FIELDS,shape,strict=True)),
            groups=n//16,ring=16,weight_bytes=banks*rows*1530,input_span=n*step*3060*16,
            original_panel=48960,triple_panel=107640,reference_scores=scores),"geometry or panel")
    require(footer==dict(kind="pass",checked_scores=26*scores),"score coverage")
    for i,s in enumerate(samples):
        first = "triple" if (i^(i>>1)^(i>>2)^seed)&1 else "original"
        a,b = s.get("original_ns"),s.get("triple_ns")
        require(type(a) is int and type(b) is int and 0<min(a,b)<=max(a,b)<2**63 and
                s==dict(kind="pair",id=i+1,first=first,original_ns=a,triple_ns=b),"pair order or time")
    return plan,samples,footer["checked_scores"]


# The parent guards, generated binary receipts, timing manifest and CPU
# consistency checks are unchanged. Only the inner sweep differs.
previous.FILES,previous.inputs,previous.report = FILES,inputs,report
guards,compare = previous.guards,previous.compare


def gate(results):
    require(len(results)==16 and {tuple(p[k] for k in FIELDS) for p,_,_ in results}==set(PLAN),
            "incomplete sweep")
    cases = []
    for plan,samples,_ in results:
        require(len(samples)==12 and all(sum(s["first"]==a for s in samples)==6
                for a in ("original","triple")),"unbalanced case")
        if plan["groups"]>=2:
            cases.append(samples)
    all_pairs = [s for samples in cases for s in samples]
    require(len(cases)==12 and len(all_pairs)==144,"multiple-group cases")
    center = geometric_mean(s["original_ns"]/s["triple_ns"] for s in all_pairs)
    _,_,ab,ba,wins = stats(all_pairs)
    slowest = min(stats(samples)[0] for samples in cases)
    passed = center>1.06 and min(ab,ba)>1.03 and wins>=96 and slowest>=0.97
    return passed,center,ab,ba,wins,slowest


def summary(results):
    passed,center,ab,ba,wins,slowest = gate(results)
    lines = ["| Rows | Groups | Spacing | x8 µs | x16 µs | Paired x8/x16 | MAD | x8 first | x16 first | x16 wins |",
             "|"+" ---: |"*10]
    for p,samples,_ in results:
        a,b = [median(s[k+"_ns"] for s in samples)/p["visits"]/1000 for k in ("original","triple")]
        ratio,mad,first,last,n = stats(samples)
        lines.append(f"| {p['rows']} | {p['groups']} | {p['input_step']} | {a:.3f} | {b:.3f} | "
                     f"{ratio:.4f} | {mad:.4f} | {first:.4f} | {last:.4f} | {n}/12 |")
    control = [s for p,samples,_ in results if p["groups"]==1 for s in samples]
    med,_,a,b,n = stats(control)
    lines += ["","Times are medians per strip visit, including all its groups of 16 positions. "
              "Paired ratios above one favor x16. MAD is the median absolute deviation of paired ratios.","",
              f"Across 144 pairs with two or more groups, the geometric mean was {center:.4f}×. "
              f"The x8-first median was {ab:.4f}× and the x16-first median was {ba:.4f}×. "
              f"x16 won {wins}/144. The lowest of the 12 case medians was {slowest:.4f}×.","",
              f"The independent one-group control gave a paired median of {med:.4f}× and {n}/48 x16 wins. "
              f"The order medians were {a:.4f}× and {b:.4f}×. This control is excluded from the pilot decision.","",
              f"PASS on CPU {results[0][0]['cpu']} across 192 pairs and {sum(v for _,_,v in results):,} checked scores. "
              f"The multiple-group pilot gate is {'OPEN' if passed else 'CLOSED'}."]
    return "\n".join(lines)+"\n"


def tsv(results):
    keys = ["cpu",*FIELDS,"groups","ring","id","first","original_ns","triple_ns"]
    rows = ["\t".join(keys)]
    for plan,samples,_ in results:
        rows.extend("\t".join(str((plan|sample)[k]) for k in keys) for sample in samples)
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",nargs="?",type=Path)
    cli.add_argument("--native",type=Path)
    cli.add_argument("--tsv",action="store_true")
    args = cli.parse_args()
    if args.folder:
        print((tsv if args.tsv else summary)(compare(args.folder,args.native)),end="")
    elif args.native and not args.tsv:
        guards(args.native)
        print("PASS mxtriple controls")
    else:
        cli.error("supply a timing folder or --native")
