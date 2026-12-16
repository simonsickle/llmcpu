"""Append an original two-command dense chat check and independently recover its transcript."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
import html
from io import StringIO
import json
from pathlib import Path

import check as c

HERE=Path(__file__).resolve().parent
LABELS={"chat103-q2-check":"qwen2.5-1.5b","chat103-q4-check":"qwen3-4b"}
PINS="launch.sha256"
FIXED=("README.md","check.py","observe.py","collect.py","test_check.py","test_collect.py")
INDEX=("summary.md","captures.json","SHA256SUMS")


def pair(label):
    return (label+".json",label+".log")


def read(path):
    c.need(path.stem in LABELS and path.suffix==".json" and not path.with_suffix(".rejected.json").exists(),
           "Unexpected or rejected report")
    return {k:(path.parent/k).read_bytes() for k in pair(path.stem)}


def render(root,raw,pins,server):
    lines=["# Chat with a shared staff directory","",
           "[Method](README.md) · [Deployment](launch.sha256) · [Capture identities](captures.json)","",
           "Each mode received four questions in input order. The two complete JSON Lines outputs matched "
           "byte for byte on each model. The second lookup reused whole blocks. Neither the unrelated question "
           "nor the repeated first question following it earned cache credit.","",
           "| Model | Prompt IDs | Evaluated with reuse | Reused | Exact field answers |",
           "| --- | ---: | ---: | ---: | ---: |"]
    reports={}
    replies=[]
    seen=set()
    for label,alias in LABELS.items():
        report,log=pair(label)
        if report not in raw:
            continue
        seen.update((report,log))
        doc=json.loads(raw[report])
        data=c.validate(doc,pins,server)
        c.need(data["alias"]==alias,"Wrong model for label")
        out=StringIO()
        with redirect_stdout(out):
            c.show(doc,pins,server)
        c.need(out.getvalue().encode()==raw[log],"Changed check transcript")
        hashes={k:c.digest(raw[k]) for k in pair(label)}
        reports[label]=dict(result=data,files=hashes)
        total=sum(data["prompt"])
        credited=sum(data["credits"])
        lines.append(f"| [{alias}](raw/{report}.gz) · [Log](raw/{log}.gz) | {total:,} | "
                     f"{total-credited:,} | {credited:,} | {sum(data['expected'])}/4 |")
        for i,(key,_) in enumerate(c.questions()):
            text=html.escape(json.dumps(data["text"][i],ensure_ascii=False)).replace("|","&#124;")
            row=(f"| {alias} | {key} | {data['prompt'][i]} | {data['credits'][i]} | "
                 f"{data['stop'][i]} | {data['generated_ids'][i]} | <code>{text}</code> |")
            replies.append(row)
    c.need(seen and seen==set(raw),"Missing or extra files")
    lines+=["","The answer column counts matches to Paris, Vancouver, 4 and Paris after removing surrounding "
            "whitespace. A factual error in both modes still counts as an error. Output identity uses the full "
            "command output including spacing. A zero in the ID column means the server omitted output token "
            "IDs for a chat completion. The comparison still checks the generation count and stop reason.","",
            "| Model | Request | Input IDs | Cached | Stop | Output IDs reported | Reply |",
            "| --- | --- | ---: | ---: | --- | ---: | --- |",*replies,""]
    info=dict(server=server,manifest=c.digest(pins),captures=reports)
    return {"summary.md":"\n".join(lines).encode(),
            "captures.json":(json.dumps(info,indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode()}


def generate(root,blobs,pins,server):
    raw={k:gzip.decompress(body) for k,body in blobs.items()}
    out=render(root,raw,pins,server)
    files={k:(root/k).read_bytes() for k in FIXED} | out | {PINS:pins}
    files.update({"raw/"+k+".gz":v for k,v in blobs.items()})
    out["SHA256SUMS"]=c.ledger({k:c.digest(v) for k,v in files.items()})
    return out


def main(argv=None,root=HERE):
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    cli.add_argument("--initialize",action="store_true")
    cli.add_argument("--server-sha")
    cli.add_argument("--pins",type=Path)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--complete",action="store_true")
    args=cli.parse_args(argv)
    raw=root/"raw"
    old={}
    if raw.exists():
        c.need(not args.initialize,"Archive exists")
        pins=(root/PINS).read_bytes()
        server=json.loads((root/"captures.json").read_bytes())["server"]
        for p in raw.iterdir():
            c.need(p.is_file() and p.suffix==".gz" and p.stem not in old,"Unexpected archive member")
            old[p.stem]=p.read_bytes()
        c.need(generate(root,old,pins,server)=={k:(root/k).read_bytes() for k in INDEX},"Archive changed")
    else:
        c.need(args.add and args.pins and args.server_sha and all(not (root/k).exists() for k in (*INDEX,PINS)),
               "Provide fresh archive inputs")
        pins,server=args.pins.read_bytes(),args.server_sha
    if args.pins:
        c.need(pins==args.pins.read_bytes(),"Different deployment")
    if args.source:
        c.need(pins==c.source(args.source.resolve()),"Different source or binary")
    if args.server_sha:
        c.need(server==args.server_sha,"Unexpected server hash")
    blobs=old.copy()
    for path in args.add:
        for key,body in read(path).items():
            if key in blobs:
                c.need(gzip.decompress(blobs[key])==body,"Changed capture "+key)
            else:
                blobs[key]=gzip.compress(body,mtime=0)
    if args.complete:
        c.need(set(blobs)=={k for label in LABELS for k in pair(label)},"Missing model")
    if args.compare:
        for label in LABELS:
            if label+".json" in blobs:
                for key,body in read(args.compare/(label+".json")).items():
                    c.need(gzip.decompress(blobs[key])==body,"Original differs "+key)
    outputs=generate(root,blobs,pins,server)
    if blobs!=old:
        if not old:
            raw.mkdir()
            with (root/PINS).open("xb") as f:
                f.write(pins)
        for k in blobs.keys()-old.keys():
            with (raw/(k+".gz")).open("xb") as f:
                f.write(blobs[k])
        for k,data in outputs.items():
            (root/k).write_bytes(data)
    c.need(all((root/k).read_bytes()==v for k,v in outputs.items()) and
           all((raw/(k+".gz")).read_bytes()==v for k,v in blobs.items()),"Archive readback")
    print("PASS chat commands, directory credits and original logs",sorted(k for k in blobs if k.endswith(".json")))


if __name__=="__main__":
    main()
