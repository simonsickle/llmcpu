"""Verify the native final-chunk study from exact source, console and score receipts."""
from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path
import re

import spec as p
import fields
from spec import HERE,need,eq,sha,parse,read

BASE="a6b57ee70d148c1c404cbe330ff324a19937be417c0c1dbf3dd0848b06928373"
TREE="849d4288129763e3708c196f0349a4f71f297b32606050eeb9cee24e9f55be7f"
BINARY="9f1b418d05a5783fda2dff8d758b53ea4ace4fb7150d55037e059c3bc47c0866"
STAGED="919aaf8f8b3674e32c709ae6446490dcfc7df7518a64e1eaa9f51c1269a7be51"
PILOTS={"quick":"0e66d96379ffbe837fdfe7d1009409145ab0823f6f21bef141daabebb3a675f5",
        "edges":"4889079b0290fb3f007d7200d449b83418f6309caddf6a51022e4588cfecd3ce",
        "edges-avx2":"c72bcc1616dec4bcaa600b437fa5f5d9e99e89e2682228ac912a77fa5b3cb84b"}
RECEIPTS=HERE/"receipts"
RAW=HERE/"raw"
CORE=(*p.PROFILES,"edges-avx2","raw-avx2","chat-avx2")
PROFILES=(*CORE,"fields","fields-avx2")
EXPECTED={"qpartial66-"+s for s in PROFILES}


def patch(data,sources):
    """Apply both unified diffs to the same four pinned preimages without Git."""
    outputs={}
    for section in data.decode().split("diff --git ")[1:]:
        header,*lines=section.splitlines(True)
        a,b=header.strip().split()
        key=a[2:]
        need(a=="a/"+key and b=="b/"+key and key not in outputs,"Patch headers")
        old=sources[key].splitlines(True)
        marker=lines.index("+++ "+b+"\n")
        need(lines[marker-1]=="--- "+a+"\n","Unexpected patch")
        lines=lines[marker+1:]
        out=[]
        cursor=0
        while lines:
            h=re.fullmatch(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@.*\n",lines.pop(0))
            need(h,"Hunk header")
            start,n,end,m=map(int,h.groups())
            need(start>cursor,"Overlapping hunk")
            out.extend(old[cursor:start-1])
            cursor=start-1
            need(len(out)==end-1,"Position")
            while lines and not lines[0].startswith("@@"):
                row=lines.pop(0)
                need(row[0] in " +-","Hunk")
                if row[0]!="+":
                    need(row[1:]==old[cursor],"Preimage mismatch")
                    cursor+=1
                if row[0]!="-":
                    out.append(row[1:])
            need(cursor==start-1+n and len(out)==end-1+m,"Hunk length")
        outputs[key]="".join(out+old[cursor:])
    eq({k:sha(v.encode()) for k,v in outputs.items()},p.MANIFEST["after"],"Patched file hashes")
    return outputs


def source(repo=None):
    g=p.original
    t=p.tools()
    eq(t,{"spec.py":"e752fa5c746cb7d2723d0960202275a0e178c7162ae738d6f2ba2c89285a5294",
          "collect.py":"abf2d1c5ff08ccac400c99dab8cce72dfaa1b6ec580fe9a5d2ccf3e5c80718e0",
          "candidate.json":p.RECEIPT,"../gate.py":p.GATE},"Measured scripts")
    read(HERE/"fields.py","1e2f2baf03a676e7297aa9c4b4d737222ee9d6c889bbc96f9bea840f3797dca3")
    read(HERE/"timing.py","8d75908584a1c370f8724ee3a6c8be2cd8b2d0a3b4013c8a135754d3e96586e1")
    for name,content in (("base",BASE),("tree",TREE),("binaries.sha256",BINARY+"  build/qpartial66/llama-server")):
        need((RECEIPTS/name).read_bytes()==(content+"\n").encode(),"Build receipt "+name)
    before=parse(decompress((RECEIPTS/"preimage.json.gz").read_bytes()))
    eq({k:sha(v.encode()) for k,v in before.items()},p.MANIFEST["before"],"Preimage")
    for path,pin in ((HERE/"candidate.patch.gz",p.MANIFEST["sha256"]),(RECEIPTS/"release.patch.gz",STAGED)):
        data=decompress(path.read_bytes())
        need(sha(data)==pin,"Native patch identity")
        patch(data,before)
    if repo:
        for key,pin in {**p.MANIFEST["after"],**g.SOURCE["helper_sha256"]}.items():
            read(repo/key,pin)
    return dict(base=BASE,tree=TREE,binary_sha256=BINARY,tools=t,earlier=PILOTS,
                author_sha256=p.MANIFEST["sha256"],staged_sha256=STAGED,gguf=p.MODEL,
                question_sha256=p.SCENARIOS,helpers=g.SOURCE["helper_sha256"])


def transcript(name,doc,pin):
    rows=[]
    if doc["meta"]["profile"]=="fields":
        rows=[r["role"]+" "+p.digest(r) for r in doc["runs"]]
        verdict="PASS" if doc["result"]["passed"] else "REJECT"
        result=json.dumps(fields.report(doc["result"]),sort_keys=True)
        rows.append(f"{verdict} local-runs/mx18/{name}.json {pin} {result}")
        return ("\n".join(rows)+"\n").encode()
    for run in doc["runs"]:
        for i,r in zip(doc["inputs"],run["rows"],strict=True):
            c,a=r["counts"],r["answer"]
            values=[run["role"],i["name"],len(i["ids"]),c["cache_n"],c["prompt_n"],c["predicted_n"],
                    a["stop_type"],p.digest(a["tokens"])[:12]]
            rows.append(" ".join(map(str,values)))
    verdict="PASS" if doc["result"]["passed"] else "REJECT"
    rows.append(f"{verdict} local-runs/mx18/{name}.json {pin} "+json.dumps(doc["result"],sort_keys=True))
    return ("\n".join(rows)+"\n").encode()


def inspect(name,raw,log):
    doc=parse(raw)
    need(set(doc)=={"meta","runs","inputs","result"},"Malformed receipt")
    result=(fields.evaluate if doc["meta"]["profile"]=="fields" else p.evaluate)(doc,BINARY)
    eq(result,doc["result"],"Claimed result")
    profile=result["profile"]
    suffix="-avx2" if result["avx2"] else ""
    need(name=="qpartial66-"+profile+suffix and name in EXPECTED,"Wrong profile")
    need(log==transcript(name,doc,sha(raw)),"Changed console")
    if profile in p.SHAPES:
        prior=HERE.parent/"raw"/("partial64-"+profile+"-qwen3-0.6b"+suffix+".json.gz")
        original=decompress(prior.read_bytes())
        need(sha(original)==PILOTS[profile+suffix],"Changed no-build pilot")
        old=parse(original)
        eq([r["ids"] for r in doc["inputs"]],[r["ids"] for r in old["cases"]],"Pilot inputs")
        eq(doc["runs"][0]["rows"],old["runs"][0]["rows"],"Earlier fresh rows")
    if profile in p.NATURAL:
        for (name_,text,ids),item in zip(p.questions(),doc["inputs"],strict=True):
            if profile=="chat":
                ids=fields.FRONT+ids+fields.BACK
                text=fields.PREFIX+text+fields.SUFFIX
            eq([item["name"],item["ids"],item["rendered"]],[name_,ids,text],"Exact rendered question")
            pieces=b"".join(t["piece"].encode() if type(t["piece"]) is str else bytes(t["piece"])
                            for t in item["pieces"])
            need(pieces==text.encode(),"Token bytes")
    grades={}
    if profile in (*p.NATURAL,"fields"):
        for run in doc["runs"]:
            grade=fields.grade(run)
            grades[run["role"]]={k:grade[k] for k in ("exact","trimmed","eos")}
    credits=result["credit"]
    saved=result["additional"]
    n=result["input_ids"]
    hit=sum(x>y for x,y in zip(credits["partial"],credits["blocks"],strict=True))
    return dict(profile=profile,isa="AVX2" if suffix else "AVX-512 VNNI",passed=result["passed"],
                requests=len(doc["inputs"]),outputs=result["outputs"],eos=result["eos"],fp32=result["fp32"],
                evaluated={k:n-sum(v) for k,v in credits.items()},extra=saved,extended_requests=hit,
                differences=result["differences"],inputs_sha256=p.digest(doc["inputs"]),**({"grades":grades} if grades else {}))


def identity(raw,log,packed):
    return dict(sha256=sha(raw),length=len(raw),gzip_sha256=sha(packed),console_sha256=sha(log))


def load(name,row):
    pack=(RAW/(name+".json.gz")).read_bytes()
    raw=decompress(pack)
    log=(RAW/(name+".log")).read_bytes()
    eq(row["bytes"],identity(raw,log,pack),"Raw bytes")
    return raw,log


def summary(records):
    lines=["# Guarded Qwen3 0.6B final-chunk results","",
           "Evaluated IDs count actual prompt positions processed over the sequence. A hit here means a request that earned "
           "extra credit over complete blocks. EOS counts and FP32 values refer to the fresh arm. A row digest covers "
           "all 151,936 scores before sampling.","",
           "| Profile | Dispatch | Requests | Fresh | Blocks | Partial | Extra IDs reused | Hits | EOS | Outputs | FP32 values | Result |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name in ["qpartial66-"+s for s in PROFILES]:
        if name not in records:
            continue
        r=records[name]["summary"]
        e=r["evaluated"]
        status="Pass" if r["passed"] else "Reject"
        lines.append(f'| [{r["profile"]}](raw/{name}.json.gz) | {r["isa"]} | {r["requests"]} | {e["fresh"]:,} | '
                     f'{e["blocks"]:,} | {e["partial"]:,} | {r["extra"]:,} | {r["extended_requests"]} | '
                     f'{r["eos"]} | {r["outputs"]} | {r["fp32"]:,} | [{status}](raw/{name}.log) |')
    graded=[value["summary"] for _,value in sorted(records.items()) if "grades" in value["summary"]]
    if graded:
        lines.extend(["","## Exact answers on the eight natural questions","",
                      "Each cell shows exact visible answers, answers matching after trimming surrounding whitespace, "
                      "and EOS stops. These are three separate counts out of eight requests.","",
                      "| Profile | Dispatch | Fresh | Blocks | Partial |","|---|---|---:|---:|---:|"])
        for row in graded:
            cells=[" / ".join(str(row["grades"][role][k]) for k in ("exact","trimmed","eos")) for role in p.ROLES]
            lines.append("| "+" | ".join([row["profile"],row["isa"],*cells])+" |")
    return ("\n".join(lines)+"\n").encode()


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--only",choices=sorted(EXPECTED))
    parser.add_argument("--complete",action="store_true")
    parser.add_argument("--source",type=Path,help="Check the four patched files and launcher source in this export")
    parser.add_argument("--extract",type=Path,help="Write expanded reports to a fresh directory")
    args=parser.parse_args()
    manifest=parse((HERE/"manifest.json").read_bytes())
    eq(manifest["source"],source(args.source),"Measured source")
    records=manifest["reports"]
    need(records and set(records)<=EXPECTED and (not args.only or args.only in records),"Unexpected or missing report")
    if args.complete:
        need(not args.only and set(records)==EXPECTED,"Missing required reports")
    need({p.name for p in RAW.iterdir()}=={n+ext for n in records for ext in (".json.gz",".log")},"Raw file list")
    need(summary(records)==(HERE/"summary.md").read_bytes(),"Different result table")
    for profile in ("edges","raw","chat","fields"):
        pair=["qpartial66-"+profile+x for x in ("","-avx2")]
        pins={records[n]["summary"]["inputs_sha256"] for n in pair if n in records}
        need(len(pins)<=1,"Different ISA inputs")
    if args.extract:
        args.extract.mkdir()
    for name,record in sorted(records.items()):
        raw,log=load(name,record)
        if args.only and name!=args.only:
            continue
        observed=inspect(name,raw,log)
        eq(observed,record["summary"],"Changed verdict")
        print("VERIFIED",name,sha(raw),"Pass" if observed["passed"] else "Reject")
        if args.extract:
            with (args.extract/(name+".json")).open("xb") as stream:
                stream.write(raw)


if __name__=="__main__":
    main()
