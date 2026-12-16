"""Validate the MXFP4 x16 comparison and summarize matched intervals."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
KERNEL = HERE if (HERE/"triple.inc").is_file() else HERE.parent/"kernel"
FIELDS = "width rows inputs banks pairs visits input_step seed".split()
COPIES = ["binary.sha256", "guards.sha256", "probe.sha256"]
GUARDS = sorted("guards/"+k+".log" for k in
                ("normal", "stock", "AVX512=0", "AVX512=256", "VNNI=0", "NO_MXFP4=1", "NO_PAIRS=1"))
PLAN = [(2880,rows,16,banks,12,512,step,20101+i)
        for i,(rows,step,banks) in enumerate((r,s,b) for r in (64,128) for s in (1,4) for b in (1,512))]
FILES = {"-".join(map(str,shape))+".jsonl":shape for shape in PLAN}


def require(test, why):
    if not test:
        raise ValueError(why)


def manifest(path, names):
    return "".join(f"{sha256((path/name).read_bytes()).hexdigest()}  {name}\n" for name in names).encode()


def inputs(path):
    expected = manifest(HERE, ["build.sh","probe.cpp","sweep.sh","summarize.py"])
    expected += manifest(KERNEL, ["triple.hpp","triple.inc"])
    require((path/"probe.sha256").read_bytes()==expected,"changed harness or kernel")


def guards(native):
    inputs(native)
    names = sorted(COPIES+["includes.sha256","source.sha256","static.sha256"])
    require(manifest(native,names+["tools.txt"])==(native/"SHA256SUMS").read_bytes(),"native manifest")
    require(manifest(native,GUARDS)==(native/"guards.sha256").read_bytes(),"guards manifest")
    require(sorted(p.name for p in (native/"guards").iterdir())==[Path(k).name for k in GUARDS],"guards")
    for name in GUARDS:
        stats = ("enabled=1 cases=240 checked=387072 declined=4172"
                 if name=="guards/normal.log" else "enabled=0 cases=0 checked=0 declined=90")
        require((native/name).read_bytes()==f"PASS mxtriple {stats}\n".encode(),name)
    for file, entries in [("binary.sha256",["probe","test.S","test.o"]),
                          ("static.sha256",["libggml-cpu.a","libggml.a","libggml-base.a"])]:
        lines=(native/file).read_text().splitlines()
        require(len(lines)==len(entries) and all(re.fullmatch("[0-9a-f]{64}  "+re.escape(k),line)
                for k,line in zip(entries,lines,strict=True)),file)
    # An offline copy can omit both binaries. Check every byte in a live build.
    if (native/"probe").exists() or (native/"test.o").exists():
        require(manifest(native,["probe","test.S","test.o"])==(native/"binary.sha256").read_bytes(),"binaries")


def parse(line):
    def pairs(fields):
        require(len(dict(fields))==len(fields),"duplicate field")
        return dict(fields)
    row=json.loads(line,object_pairs_hook=pairs)
    require(type(row) is dict and all(type(v) in (str,int) for v in row.values()),"unexpected row type")
    return row


def report(path, shape):
    plan,*samples,footer=map(parse,path.read_text().splitlines())
    k,rows,n,banks,rounds,visits,step,seed=shape
    cpu=plan["cpu"]
    require(type(cpu) is int and cpu>=0,"CPU")
    scores=rows*n*banks
    require(plan==dict(kind="plan",cpu=cpu,**dict(zip(FIELDS,shape,strict=True)),
                       weight_bytes=banks*rows*(k//32)*17,input_span=banks*n*step*(k//32)*34,
                       original_panel=(k//64)*1088,triple_panel=(k//64)*2392,
                       reference_scores=scores),"unexpected shape or panel")
    require(footer==dict(kind="pass",checked_scores=2*scores*(rounds+1)) and
            len(samples)==rounds,"score coverage")
    for i,s in enumerate(samples):
        first="triple" if (i^(i>>1)^(i>>2)^seed)&1 else "original"
        a,b=s["original_ns"],s["triple_ns"]
        require(type(a) is int and type(b) is int and 0<min(a,b)<=max(a,b)<2**63 and
                s==dict(kind="pair",id=i+1,first=first,original_ns=a,triple_ns=b),"pair order or time")
    return plan,samples,footer["checked_scores"]


def compare(folder, native=None):
    if native:
        guards(native)
        for name in COPIES+["native.sha256"]:
            src="SHA256SUMS" if name=="native.sha256" else name
            require((folder/name).read_bytes()==(native/src).read_bytes(),"changed "+name)
    inputs(folder)
    require(sorted(p.name for p in folder.glob("*.jsonl"))==sorted(FILES),"case list")
    names=sorted(COPIES+["native.sha256"])+sorted(FILES)
    require(manifest(folder,names)==(folder/"SHA256SUMS").read_bytes(),"sample manifest")
    results=[report(folder/name,shape) for name,shape in FILES.items()]
    require(len({plan["cpu"] for plan,_,_ in results})==1,"CPU changed")
    return results


def stats(samples):
    ratios=[s["original_ns"]/s["triple_ns"] for s in samples]
    center=median(ratios)
    split=[median(r for s,r in zip(samples,ratios) if s["first"]==arm) for arm in ("original","triple")]
    return center,median(abs(r-center) for r in ratios),*split,sum(r>1 for r in ratios)


def gate(results):
    stream=[s for plan,samples,_ in results if plan["banks"]==512 for s in samples]
    ratios=[s["original_ns"]/s["triple_ns"] for s in stream]
    require(len(ratios)==48 and all(sum(s["first"]==a for s in stream)==24
            for a in ("original","triple")),"stream order balance")
    _,_,ab,ba,wins=stats(stream)
    slowest=min(stats(samples)[0] for _,samples,_ in results)
    center=geometric_mean(ratios)
    passed=center>1.03 and min(ab,ba)>1 and wins>=32 and slowest>=0.97
    return passed,center,ab,ba,wins,slowest


def summary(results):
    lines=["| Rows | Banks | Input spacing | Original µs | Triple µs | Original GB/s | Triple GB/s | Ratio | MAD | Original first | Triple first | Wins |",
           "|"+" ---: |"*12]
    total=0
    for plan,samples,checked in results:
        total+=checked
        x,y=[median(s[arm+"_ns"] for s in samples)/plan["visits"] for arm in ("original","triple")]
        size=plan["weight_bytes"]//plan["banks"]
        ratio,mad,ab,ba,wins=stats(samples)
        lines.append(f"| {plan['rows']} | {plan['banks']} | {plan['input_step']} | {x/1000:.3f} | {y/1000:.3f} | "
                     f"{size/x:.3f} | {size/y:.3f} | {ratio:.4f} | {mad:.4f} | {ab:.4f} | {ba:.4f} | "
                     f"{wins}/{len(samples)} |")
    passed,center,ab,ba,wins,slowest=gate(results)
    lines.extend(["","Rates count one logical copy of the MXFP4 weight strip per visit. They exclude activations and repeated loads.",
                  "",f"Across the 48 streaming pairs, the geometric mean ratio was {center:.4f}× with {wins} wins. "
                  f"The original-first median was {ab:.4f}× and the triple-first median was {ba:.4f}×. "
                  f"The lowest of the eight case medians was {slowest:.4f}×.","",
                  f"PASS on CPU {results[0][0]['cpu']} across 96 pairs and {total:,} checked scores. "
                  f"The model trial gate is {'OPEN' if passed else 'CLOSED'}."])
    return "\n".join(lines)+"\n"


def tsv(results):
    keys=["cpu"]+FIELDS+["id","first","original_ns","triple_ns"]
    rows=["\t".join(keys)]
    for plan,samples,_ in results:
        rows.extend("\t".join(str((plan|sample)[k]) for k in keys) for sample in samples)
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",nargs="?",type=Path)
    cli.add_argument("--native",type=Path)
    cli.add_argument("--tsv",action="store_true")
    args=cli.parse_args()
    if args.folder:
        print((tsv if args.tsv else summary)(compare(args.folder,args.native)),end="")
    elif args.native and not args.tsv:
        guards(args.native)
        print("PASS mxtriple controls")
    else:
        cli.error("supply a timing folder or --native for guard checks")
