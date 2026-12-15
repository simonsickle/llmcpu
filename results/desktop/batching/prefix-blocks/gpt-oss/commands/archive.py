"""Recheck GPT-OSS command transcripts, model-free score controls and balanced pair summaries."""
import argparse
from pathlib import Path
import sys

import validate as v
from validate import need

HERE = Path(__file__).resolve().parent
PAPERS = v.SUITE/"integrated/raw"
NAMES = {case:"oss-cli58-"+case for case in v.SCENARIOS}
FILES = ("README.md","archive.py","run.py","stream.py","test_commands.py","validate.py")
DRIVERS = {
    "run.py":"ebd5987726449b7898a4143deef2047389d2bbc9a4f5cb8cc8a1bb87bead7a63",
    "stream.py":"ff1954d0efbe3d9e740ab1df3243a6a616733a5920a0b89de07e1cd3e7638cff",
    "validate.py":"e4e38e119d14e734dc70b42e84bab8bf4845238a1ac2f9f5244dd84f6df31b1a",
}


def read(path):
    need(path.is_file() and not path.is_symlink(),"Missing regular file "+path.name)
    return path.read_bytes()


def middle(values):
    a=sorted(values)
    n=len(a)
    need(n and n%2==0,"Expected complete pairs of opposite order")
    return (a[n//2-1]+a[n//2])/2


def check_times(records,summary):
    # Recompute directly from launch positions, independently of order() and compare().
    sequence="ABBA" if len(records)==8 else "ABBABAAB"
    need(len(records)==2*len(sequence),"Incomplete schedule")
    before,after=[],[]
    for i,first in enumerate(sequence):
        pair=records[2*i:2*i+2]
        x,y=pair if first=="A" else reversed(pair)
        need((x["arm"],y["arm"])==(v.A,v.B) and x["pair"]==y["pair"]==i+1,"Unbalanced order")
        before.append(x)
        after.append(y)
    metrics=dict(command=lambda r:r["elapsed_ns"],first=lambda r:r["arrivals_ns"][0],
                 last=lambda r:r["arrivals_ns"][-1],following=lambda r:r["arrivals_ns"][-1]-r["arrivals_ns"][0])
    for key,get in metrics.items():
        a,b=list(map(get,before)),list(map(get,after))
        ratios=[x/y for x,y in zip(a,b)]
        blocks=[(a[i]+a[i+1])/(b[i]+b[i+1]) for i in range(0,len(a),2)]
        expected=dict(recompute_s=middle(a)/1e9,reuse_s=middle(b)/1e9,paired=middle(ratios),ratios=ratios,
                      wins=sum(x>y for x,y in zip(a,b)),blocks=blocks,saved_s=middle([x-y for x,y in zip(a,b)])/1e9,
                      recompute_first=middle([r for r,o in zip(ratios,sequence) if o=="A"]),
                      reuse_first=middle([r for r,o in zip(ratios,sequence) if o=="B"]))
        v.equal(summary[key],expected,"Independent arithmetic for "+key)


def record(case,body,log,proof_dir):
    doc=v.a.parse(body)
    need(v.encode(doc)==body and doc["meta"]["case"]==case,"Changed document or label")
    full=case!="smoke"
    need(doc["meta"]["pairs"] in ((4,8) if full else (0,)),"Missing balanced measurements or timed smoke")
    proof=proof_dir/("ossblocks58-"+v.SCENARIOS[case]+".json") if full else None
    v.verify(doc,proof)
    if full:
        check_times(doc["launches"],doc["summary"])
    lines=[v.line(r) for r in doc["launches"]]
    lines.append(f"Verified {NAMES[case]}.json {v.digest(body)}")
    need(log==("\n".join(lines)+"\n").encode(),"Changed transcript")
    return doc


def table(docs):
    lines=["# GPT-OSS 20B MXFP4 command observations","",
           "Both commands returned identical JSON Lines on every launch in each row.","",
           "| Input | Pairs | Prompt lengths | Output lengths | Stops | Exact observed replies matching score control |",
           "|---|---:|---|---|---|---:|"]
    for case,d in docs.items():
        m,rows=d["meta"],d["answers"]
        def field(k):
            return ", ".join(str(r[k]) for r in rows)
        reference="–"
        if m["evidence"]:
            count=sum((r["generated_tokens"],r["stop"],v.digest(r["response"].encode()))==
                      (s["outputs"],s["stop"],s["response_sha256"])
                      for r,s in zip(rows,m["evidence"]["reference"],strict=True))
            reference=f"{count}/{len(rows)}"
        n=m["pairs"] or "1 untimed"
        lines.append(f"| {case} | {n} | {field('prompt_tokens')} | {field('generated_tokens')} | {field('stop')} | {reference} |")
    if len(docs)>1:
        lines.extend(["","Times are medians in seconds. Each ratio divides recomputation by reuse. "
                      "The two order columns group pairs by the command that ran first.","",
                      "| Input | Interval | Recompute | Reuse | Paired ratio | Wins | Recompute first | Reuse first | Four-launch ratios |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---|"])
        for case,d in docs.items():
            if case=="smoke":
                continue
            for key in ("command","first","last","following"):
                t=d["summary"][key]
                blocks=", ".join(f"{n:.3f}" for n in t["blocks"])
                lines.append(f"| {case} | {key} | {t['recompute_s']:.3f} | {t['reuse_s']:.3f} | "
                             f"{t['paired']:.3f} | {t['wins']}/{d['meta']['pairs']} | {t['recompute_first']:.3f} | "
                             f"{t['reuse_first']:.3f} | {blocks} |")
    lines.extend(["","A match to the score control checks UTF-8 reply bytes, generated length and stop. "
                  "The raw score control ignores EOS. The CLI allows EOS on both inputs. "
                  "See [measurement details](README.md) for the timing boundaries and scope."])
    return ("\n".join(lines)+"\n").encode()


def build(files,proof_dir,complete):
    docs={}
    for k,pin in DRIVERS.items():
        need(v.digest(files[k])==pin,"Changed measurement driver "+k)
    expected=set(FILES)
    for case,label in NAMES.items():
        raw,log=("raw/"+label+ext for ext in (".json",".log"))
        if raw in files:
            expected.update((raw,log))
            need(log in files,"Missing transcript")
            docs[case]=record(case,files[raw],files[log],proof_dir)
    need(set(files)==expected and "smoke" in docs,"Extraneous file or missing smoke")
    need(not complete or set(docs)==set(NAMES),"Incomplete command series")
    if "chat" in docs:
        for x,y in zip(docs["chat"]["answers"],docs["smoke"]["answers"],strict=True):
            need(x["prompt_tokens"]==y["prompt_tokens"],"Smoke uses a different chat template")
    index=table(docs)
    checks={**files,"summary.md":index}
    sums="".join(f"{v.digest(b)}  {k}\n" for k,b in sorted(checks.items())).encode()
    return docs,{"summary.md":index,"SHA256SUMS":sums}


def repeat(path,server,docs):
    doc=v.a.parse(read(path))
    case=v.verify(doc,None,server)
    need(doc["meta"]["pairs"]==0 and case in docs,"Only untimed repeats of archived workloads")
    need(v.serialize(doc["answers"],doc["meta"])==v.serialize(docs[case]["answers"],docs[case]["meta"]),
         "Different stdout on repeat")
    return case


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complete",action="store_true")
    p.add_argument("--proof-dir",type=Path,default=PAPERS)
    p.add_argument("--repeat",nargs="+",type=Path,help="Check untimed reports against the archived output")
    p.add_argument("--server-sha",default=v.SERVER)
    p.add_argument("--stdin",choices=NAMES,help="Write one verified queue as JSON Lines")
    args=p.parse_args()
    files={name:read(HERE/name) for name in FILES}
    files.update({"raw/"+path.name:read(path) for path in (HERE/"raw").iterdir()})
    docs,generated=build(files,args.proof_dir,args.complete)
    for name,data in generated.items():
        need(read(HERE/name)==data,"Changed "+name)
    if args.stdin:
        need(args.stdin in docs and not args.repeat,"Choose one archived input")
        sys.stdout.buffer.write(v.payload(args.stdin,v.ROOT/v.a.FIXTURE))
        return
    for path in args.repeat or ():
        print("Matched rebuilt server",repeat(path,args.server_sha,docs))
    print("Verified command reports, transcripts and summaries for",", ".join(docs))


if __name__=="__main__":
    main()
