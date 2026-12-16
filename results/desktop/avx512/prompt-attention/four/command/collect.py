"""Append the original 4B command runs and audit their exact source, output and timing transcripts."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

import chat
from chat import need

HERE = Path(__file__).resolve().parent
PARENT = chat.ROOT/"results/desktop/batching/prefix-blocks/dense/combined/integrated"
CHANGES = {"scripts/local.py","tests/test_desktop.py"}
PHASES = ("q4chat104-check","q4chat104-time")
FIXED = ("README.md","chat.py","collect.py","test_chat.py","test_collect.py")
GENERATED = ("summary.md","captures.json","SHA256SUMS")
PINS, PATCH = "after.sha256","release.patch.gz"


def digest(raw):
    return sha256(raw).hexdigest()


def previous(root):
    # Recreate the integrated launcher before applying the two-file command change.
    raw = (PARENT/"source.sha256").read_bytes()
    need(digest(raw)==chat.PARENT, "Changed parent source")
    files = chat.manifest(raw)
    receipt = json.loads((PARENT/"link.json").read_bytes())
    need(receipt["binary"]==chat.BINARY,"Changed parent executable")
    archive = json.loads(gzip.decompress((PARENT/"originals.json.gz").read_bytes()))
    for k,body in archive["files"].items():
        need(k in files,"Unexpected parent file")
        (root/k).parent.mkdir(exist_ok=True,parents=True)
        (root/k).write_bytes(body.encode())
    apply(root,gzip.decompress((PARENT/PATCH).read_bytes()))
    need(all(digest((root/k).read_bytes())==files[k] for k in archive["files"]),"Parent reconstruction")
    return files


def apply(root,delta):
    sp.run(["patch","--no-backup-if-mismatch","--batch","--forward","-F0","-p1","-s"],
           cwd=root,input=delta,check=True)


def reconstruct(pins,delta,source=None,parent=None):
    changed = chat.manifest(pins)
    need(set(changed)==CHANGES,"Expected two launcher inputs")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        files = previous(root)
        original = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        apply(root,delta)
        final = files|changed
        seen = {str(p.relative_to(root)):digest(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
        need(original==seen.keys() and all(seen.get(k)==h and files[k]!=h for k,h in changed.items())
             and all(final.get(k)==h for k,h in seen.items()),"Wrong launcher patch")
    for folder,expected in [(parent,files),(source,final)]:
        if folder:
            for k,h in (expected|{chat.SERVER:chat.BINARY}).items():
                need(digest((folder/k).read_bytes())==h,"Changed input "+k)


def names(label):
    return (label+".json",label+".log")


def ingest(raw,path):
    need(path.suffix==".json" and path.stem in PHASES and not path.with_suffix(".rejected.json").exists(),
         "Unexpected or rejected input")
    for k in names(path.stem):
        body = (path.parent/k).read_bytes()
        if k in raw:
            need(gzip.decompress(raw[k])==body,"Cannot replace "+k)
        else:
            raw[k] = gzip.compress(body,mtime=0)


def summary(docs):
    lines = ["# Qwen3 4B with packed prompt attention", "",
             "[Method](README.md) · [Capture hashes](captures.json) · [Source change](release.patch.gz)", "",
             "Both commands use mapped Q4_K_M weights and paired decoding with prefetch. "
             "A selects the decode operations manually. B uses the candidate preset and also enables "
             "wide prompt products, transposed keys and uniform mask shortcuts. Each command processed "
             "3,264 uncached prompt tokens and produced eight tokens. Each returned `oak, ash, birch`.", ""]
    for phase,title in zip(PHASES,("Command check","Four timed pairs"),strict=True):
        if phase in docs:
            lines += [f"[{title}](raw/{phase}.json.gz) · [Console](raw/{phase}.log.gz)",""]
    if PHASES[1] in docs:
        lines += ["Times are separate medians in milliseconds. Each paired ratio divides A by B in the "
                  "same round. Above one favors B. AB and BA are the median ratios in each launch order. "
                  "Combined divides the two total times. The check pair is excluded.", "",
                  "| Interval | A ms | B ms | Paired median | B wins | AB | BA | Combined |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key,title in (("command_ms","Launch to process exit"),("stdout_ms","Launch to first stdout byte"),
                          ("prompt_ms","Server prompt processing"),("ttft_ms","Request to first output event"),
                          ("visible_ms","Request to first visible event")):
            r = docs[PHASES[1]]["summary"][key]
            lines.append(f'| {title} | {r["a_ms"]:.2f} | {r["b_ms"]:.2f} | {r["median"]:.4f}× | '
                         f'{r["wins"]}/4 | {r["a_first"]:.4f}× | {r["b_first"]:.4f}× | {r["combined"]:.4f}× |')
        lines += ["", "Every invocation starts a new server. Only the launch intervals include setup. "
                  "The file cache can retain model pages.", ""]
    return "\n".join(lines).encode()


def generate(folder,records,pins,packed):
    need(set(records) in (set(names(PHASES[0])),set(names(PHASES[0])+names(PHASES[1]))),"Incomplete runs")
    raw = {k:gzip.decompress(v) for k,v in records.items()}
    docs = {k:json.loads(raw[k+".json"]) for k in PHASES if k+".json" in raw}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/PINS).write_bytes(pins)
        for label in docs:
            report,log = names(label)
            (root/report).write_bytes(raw[report])
            proof = [] if label==PHASES[0] else ["--proof",root/(PHASES[0]+".json")]
            console = sp.check_output([sys.executable,"-BS",chat.__file__,"audit","--out",root/report,
                                       "--pins",root/PINS,"--server-sha",chat.BINARY,*proof])
            need(console==raw[log],"Unexpected console "+log)
    capture = dict(server=chat.BINARY,parent=chat.PARENT,earlier=chat.EARLIER,pins=digest(pins),
                   patch=digest(gzip.decompress(packed)),files={k:digest(v) for k,v in raw.items()})
    result = {"captures.json":(json.dumps(capture,indent=2,sort_keys=True)+"\n").encode(),
              "summary.md":summary(docs)}
    all_files = {k:(folder/k).read_bytes() for k in FIXED}|result|{PINS:pins,PATCH:packed}
    all_files.update({"raw/"+k+".gz":v for k,v in records.items()})
    result["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(all_files.items())).encode()
    return result


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--initialize",action="store_true")
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    for opt in ("pins","patch","source","parent","compare"):
        cli.add_argument("--"+opt,type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--complete",action="store_true")
    args = cli.parse_args(argv)
    need(not args.server_sha or args.server_sha==chat.BINARY,"Server hash")
    raw = folder/"raw"
    if args.initialize:
        need(args.pins and args.patch and args.add and args.server_sha and
             all(not (folder/k).exists() for k in (*GENERATED,"raw",PINS,PATCH)),"Fresh archive required")
        pins = args.pins.read_bytes()
        packed = gzip.compress(args.patch.read_bytes(),mtime=0)
        old = {}
    else:
        pins,packed = [(folder/k).read_bytes() for k in (PINS,PATCH)]
        old = {p.stem:p.read_bytes() for p in raw.iterdir() if p.suffix==".gz" and p.is_file()}
        need(len(old)==len(list(raw.iterdir())),"Unexpected raw file")
        need(generate(folder,old,pins,packed)=={k:(folder/k).read_bytes() for k in GENERATED},"Archive changed")
    delta = gzip.decompress(packed)
    need(not args.pins or pins==args.pins.read_bytes(),"Different source pins")
    need(not args.patch or delta==args.patch.read_bytes(),"Different patch")
    reconstruct(pins,delta,args.source,args.parent)
    records = old.copy()
    for path in args.add:
        ingest(records,path)
    need(not args.complete or PHASES[1]+".json" in records,"Missing timings")
    if args.compare:
        for label in PHASES:
            if label+".json" in records:
                ingest(records,args.compare/(label+".json"))
    if old!=records:
        output = generate(folder,records,pins,packed)
        if args.initialize:
            raw.mkdir()
            for k,body in [(PINS,pins),(PATCH,packed)]:
                with (folder/k).open("xb") as f:
                    f.write(body)
        for key in records.keys()-old.keys():
            with (raw/(key+".gz")).open("xb") as f:
                f.write(records[key])
        for k,body in output.items():
            (folder/k).write_bytes(body)
        need({k:(folder/k).read_bytes() for k in GENERATED}==output and
             all((raw/(k+".gz")).read_bytes()==v for k,v in records.items()), "Archive readback")
    print("PASS",len(records)//2,"4B command reports, both launcher inputs and console logs")


if __name__=="__main__":
    main()
