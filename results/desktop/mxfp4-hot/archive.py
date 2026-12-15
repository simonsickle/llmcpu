"""Import complete CPU expert-cache runs or check the retained evidence."""
from argparse import ArgumentParser
from pathlib import Path
import json

import admission
import audit
import flow
import journal
import report
import verify
from audit import digest, require
from verify import HERE, CASES, FLOWS

RAW = HERE/"raw"
NAMES = {k:f"mxhot53-{k}" for k in CASES}
HELPERS = ("build.json","build.sh","native.sh","admission.py","verify.py","report.py",
           "archive.py","test_archive.py")


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def decode(data):
    return json.loads(data,object_pairs_hook=audit.unique,
                      parse_constant=lambda s:require(False,"Nonfinite "+s))


def console(case, doc, raw):
    lines=[]
    if case in FLOWS:
        for item in doc["trials"]:
            stable,rev=item["stable"],item["reverse"]
            result=flow.convert(item,doc["steps"],stable,rev)
            lines.append(f"{stable} {rev} {result}")
        lines.append(json.dumps(doc["summary"],indent=2))
    else:
        lines.append(f"Pinned model and binaries {doc['meta']['sha256']}")
        if case=="time":
            lines.append("Checking conversion and reuse in an untimed candidate server pass")
            lines.append(f"Cache {doc['diagnostic']['trace']['counts']}")
            for i,pair in enumerate(doc["rounds"],1):
                for arm,r in pair.items():
                    lines.append(f"Launching {i} {arm}")
                    w=r["requests"][-1]
                    lines.append(f"{i} {arm} setup {r['setup_s']:.3f}s, warm {w['wall_s']:.3f}s, "
                                 f"after first token {127/w['tail_s']:.3f} IDs/s, "
                                 f"peak {w['after']['peak_kib']/1024:.1f} MiB")
            for m in ("setup_s","launch_first_s","first_wall_s","first_tail_s",
                      "warm_prompt_ms","warm_tail_s","warm_wall_s","process_s"):
                r=doc["summary"][m]
                lines.append(f"{m} {r['paired']:.4f}x, wins {r['wins']}/4")
        else:
            for arm,r in doc["runs"].items():
                lines.append(f"Checking {case} {arm}")
                s=r["scores"]
                lines.append(f"{arm} {s['logits']} FP32 values {s['logits_sha256']} trace {r['trace']['markers']}")
        lines.append(f"Verified {NAMES[case]}.json {digest(raw)}")
    return ("\n".join(lines)+"\n").encode()


def evaluate(records,complete=False):
    require("best" in records and records.keys()<=NAMES.keys(),"Missing original flow or unexpected labels")
    if complete:
        require(records.keys()==NAMES.keys(),"Missing "+", ".join(sorted(NAMES.keys()-records.keys())))
    build=verify.build()
    native=verify.native(verify.native_log())
    hashes={k:digest(raw) for k,(raw,_) in records.items()}
    require(hashes["best"]==verify.BEST,"Changed initial flow")
    docs={k:decode(records[k][0]) for k in CASES if k in records}
    for case in FLOWS:
        if case in docs:
            verify.synthetic(docs[case],case,build)
    verify.model(docs,hashes,build)
    data={}
    for case,doc in docs.items():
        raw,log=records[case]
        require(log==console(case,doc,raw),"Different transcript "+case)
        item=dict(bytes=len(raw),sha256=hashes[case],log_sha256=digest(log))
        if case not in FLOWS:
            item["journal_sha256"]=digest(journal.rebuild(doc,raw))
        data[NAMES[case]]=item
    table=report.render(docs,native)
    meta=dict(inputs={k:digest((HERE/k).read_bytes()) for k in HELPERS},records=data,
              native=native,trace_sha256=admission.TRACE,tables_sha256=digest(table))
    return {"manifest.json":encoded(meta),"tables.md":table}


def archived():
    if not RAW.exists():
        require(not (HERE/"manifest.json").exists() and not (HERE/"tables.md").exists(),
                "Missing raw directory")
        return {}
    records={}
    found={p.name for p in RAW.iterdir()}
    for case,name in NAMES.items():
        if name+".json" in found:
            pair=(name+".json",name+".log")
            records[case]=tuple((RAW/f).read_bytes() for f in pair)
            found.difference_update(pair)
    require(not found,"Unrecognized raw evidence")
    return records


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--add",nargs="+",type=Path,help="Original JSON reports with adjacent logs and model journals")
    p.add_argument("--complete",action="store_true",help="Require both synthetic sweeps and all four model runs")
    args=p.parse_args()
    old=archived()
    if old and args.add:
        for f,content in evaluate(old).items():
            require((HERE/f).read_bytes()==content,"Existing archive changed "+f)
    data=dict(old)
    names={v:k for k,v in NAMES.items()}
    for path in args.add or []:
        require(path.suffix==".json" and path.stem in names,"Unexpected source "+path.name)
        case=names[path.stem]
        raw=path.read_bytes()
        log=path.with_suffix(".log").read_bytes()
        if case not in FLOWS:
            require(journal.rebuild(decode(raw),raw)==path.with_suffix(".json.rows").read_bytes(),
                    "Launch journal differs "+case)
        require((raw,log)==data.setdefault(case,(raw,log)),"Refusing changed replacement "+case)
    generated=evaluate(data,args.complete)
    if args.add:
        RAW.mkdir(exist_ok=True)
        for k in data.keys()-old.keys():
            for ext,content in zip((".json",".log"),data[k],strict=True):
                with (RAW/(NAMES[k]+ext)).open("xb") as out:
                    out.write(content)
        for f,content in generated.items():
            (HERE/f).write_bytes(content)
    for f,content in generated.items():
        require((HERE/f).read_bytes()==content,"Changed result "+f)
    require(data==archived(),"Report round trip")
    print("Verified",len(data),"of",len(CASES),"original reports and 10 native controls")
    if len(data)<len(CASES):
        print("Pending",", ".join(k for k in CASES if k not in data))


if __name__=="__main__":
    main()
