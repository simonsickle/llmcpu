"""Recheck and append fresh process comparisons of the Qwen schema forecast option."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
from tempfile import TemporaryDirectory

import command

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/grammar-qwen/forecast/serve").is_dir())
PARENT = ROOT/"results/desktop/grammar-qwen/forecast"
BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
CHANGES = ("scripts/local.py","tests/test_desktop.py")
SCHEMA = "tests/qwen/string-list.json"
MODELS = {"q3":"qwen3-0.6b","q2":"qwen2.5-1.5b"}
CASES = {tag+"-"+phase:(model,phase) for tag,model in MODELS.items() for phase in ("check","time")}
TOOLS = ("command.py","test_command.py","collect.py","test_collect.py","README.md")
META = ("launch.sha256","after.sha256","release.patch.gz")
OUT = ("summary.md","captures.json","SHA256SUMS")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def hashes(raw):
    rows = [line.split("  ",1) for line in raw.decode().splitlines()]
    table = {k:h for h,k in rows}
    need(len(table)==len(rows) and all(re.fullmatch("[0-9a-f]{64}",h) for h in table.values()),"Bad source manifest")
    return table


def manifest(pins,after,patch,source=None,history=False):
    base = hashes((ROOT/"results/desktop/avx512/prompt-attention/variants/source.sha256").read_bytes())
    updated = hashes(after)
    need(set(updated)==set(CHANGES) and all(base[k]!=updated[k] for k in CHANGES),"Expected two launcher edits")
    fence = PARENT/"fence"
    server = json.loads((fence/"link.json").read_bytes())["products"]["bin/llama-server"]
    expected = hashes((fence/"launch.sha256").read_bytes())
    need(expected["build/linux/bin/llama-server"]==server and expected[CHANGES[0]]==base[CHANGES[0]],
         "Different server or launcher parent")
    for key in ("run.py","schema_protocol.py"):
        need(expected["driver/"+key]==digest((PARENT/"serve"/key).read_bytes()),"Different score checker")
    expected[CHANGES[0]] = updated[CHANGES[0]]
    expected[SCHEMA] = base[SCHEMA]
    expected["driver/command.py"] = digest(Path(command.__file__).read_bytes())
    need(pins=="".join(h+"  "+k+"\n" for k,h in sorted(expected.items())).encode(),"Different command inputs")
    headers = [line for line in patch.decode().splitlines() if line.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in CHANGES],"Unexpected patch targets")
    if source:
        for k,h in (expected|updated).items():
            if not k.startswith("driver/"):
                need(digest((source/k).read_bytes())==h,"Changed source or executable "+k)
    if history:
        with TemporaryDirectory() as work:
            for k in CHANGES:
                path = Path(work)/k
                body = sp.check_output(["git","show",BASE+":"+k],cwd=ROOT)
                need(digest(body)==base[k],"Different parent source "+k)
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(body)
            sp.run(["git","apply","--no-index","--whitespace=error-all","-"],cwd=work,input=patch,check=True)
            need({str(f.relative_to(work)):digest(f.read_bytes()) for f in Path(work).rglob("*") if f.is_file()}
                 ==updated,"Launcher patch differs from the measured version")


def name(key,ext):
    return "schema112-"+key+"."+ext


def read_pair(path):
    need(path.name in {name(k,"json") for k in CASES},"Unknown report")
    need(not path.with_suffix(".rejected.json").exists(),"Rejected report")
    return {f.name:f.read_bytes() for f in (path,path.with_suffix(".log"))}


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Incomplete or unknown reports")
    captures = {}
    for key in keys:
        model,phase = CASES[key]
        proof = None
        if phase=="time":
            check = key.split("-")[0]+"-check"
            need(check in captures,"Missing command check")
            proof = raw[name(check,"json")]
        doc = command.validate(raw[name(key,"json")],pins,proof)
        need(doc["model"]==model and doc["phase"]==phase,"Wrong model or phase")
        need(command.console(doc)==raw[name(key,"log")],"Different transcript "+key)
        captures[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                             reference=doc["reference"],summary=doc["summary"])
    return captures


def summary(captures):
    lines = ["# Qwen JSON lists from a fresh command","",
             "[Method](README.md) · [Statistics](captures.json) · [Launcher change](release.patch.gz) · "
             "[Source and binary hashes](launch.sha256)","",
             "A uses the existing 15-token schema setting. B requests an early list proposal and up to 63 "
             "verified guesses. Each command must return the same 24 names, in order, one name per line.",""]
    for key,item in captures.items():
        model,phase = CASES[key]
        lines.extend([f"## {model} · {phase}","",
                      f"[Report](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)",""])
        if phase=="check":
            r = item["reference"]
            lines.extend([f"Each diagnostic request used {r['prompt']:,} input IDs and produced {r['output']:,} "
                          f"output IDs. All {r['fp32']:,} committed vocabulary scores per setting matched direct "
                          f"decoding. B accepted {r['accepted']} of {r['offered']} proposals. Its widest "
                          f"verification batch included {r['width']} positions.",""])
            continue
        lines.extend(["Times are medians in milliseconds. Ratios divide A by B within pairs. "
                      "A ratio above one favors B. The order columns split the pairs by which command ran first. "
                      "The final column divides total A time by total B time.","",
                      "| Interval | A ms | B ms | Paired median | B wins | A first | B first | Overall |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for metric,label in (("stdout_ms","Launch to first answer byte"),("command_ms","Launch to exit"),
                              ("visible_ms","Request to first visible text"),("request_ms","Whole request"),
                              ("gap_ms","Longest gap between chunks")):
            m = item["summary"][metric]
            lines.append(f"| {label} | {m['a_ms']:,.2f} | {m['b_ms']:,.2f} | {m['median']:.4f}× | "
                         f"{m['wins']}/{len(m['ratios'])} | {m['a_first']:.4f}× | {m['b_first']:.4f}× | "
                         f"{m['combined']:.4f}× |")
        lines.append("")
    return ("\n".join(lines).rstrip()+"\n").encode()


def generate(folder,meta,packed):
    pins = meta[META[0]]
    captures = replay({k:gzip.decompress(v) for k,v in packed.items()},pins)
    index = dict(launch_sha256=digest(pins),patch_sha256=digest(gzip.decompress(meta[META[2]])),captures=captures)
    outputs = {"summary.md":summary(captures),
               "captures.json":(json.dumps(index,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()}
    files = {k:(folder/k).read_bytes() for k in TOOLS}|meta|outputs|{"raw/"+k+".gz":v for k,v in packed.items()}
    outputs["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    return outputs,captures


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    for key in ("pins","after","patch","source","compare"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--preflight",action="store_true")
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    cli.add_argument("--require",choices=CASES)
    cli.add_argument("--complete",action="store_true")
    args = cli.parse_args(argv)
    paths = (args.pins,args.after,args.patch)
    raw = folder/"raw"
    fresh = not (folder/"SHA256SUMS").exists()
    if fresh:
        need(all(paths) and not any((folder/k).exists() for k in (*META,*OUT,"raw")),"Need fresh archive and inputs")
        meta = {k:p.read_bytes() for k,p in zip(META,paths,strict=True)}
        meta[META[2]] = gzip.compress(meta[META[2]],mtime=0)
    else:
        meta = {k:(folder/k).read_bytes() for k in META}
        for k,p in zip(META,paths,strict=True):
            if p:
                data = gzip.decompress(meta[k]) if k==META[2] else meta[k]
                need(data==p.read_bytes(),"Different original "+k)
    manifest(meta[META[0]],meta[META[1]],gzip.decompress(meta[META[2]]),args.source,args.history)
    if args.preflight:
        need(not (args.add or args.compare or args.require or args.complete),"Preflight checks only inputs")
        print("PASS CLI patch, driver and server")
        return
    old = {}
    if not fresh:
        need(all(f.is_file() and f.suffix==".gz" for f in raw.iterdir()),"Unknown capture")
        old = {f.stem:f.read_bytes() for f in raw.iterdir()}
        outputs,captures = generate(folder,meta,old)
        need(outputs=={k:(folder/k).read_bytes() for k in OUT},"Stored reports changed")
    packed = old.copy()
    for path in args.add:
        for k,v in read_pair(path).items():
            if k in packed:
                need(gzip.decompress(packed[k])==v,"Conflicting original "+k)
            else:
                packed[k] = gzip.compress(v,mtime=0)
    if fresh or packed!=old:
        outputs,captures = generate(folder,meta,packed)
    need(not args.complete or set(captures)==set(CASES),"Incomplete command comparison")
    need(not args.require or args.require in captures,"Missing "+str(args.require))
    if args.compare:
        for key in captures:
            for k,v in read_pair(args.compare/name(key,"json")).items():
                need(gzip.decompress(packed[k])==v,"Original changed "+k)
    if packed!=old:
        if fresh:
            raw.mkdir()
            for k,v in meta.items():
                with (folder/k).open("xb") as f:
                    f.write(v)
        for k in sorted(packed.keys()-old.keys()):
            with (raw/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,v in outputs.items():
            (folder/k).write_bytes(v)
        need(all((raw/(k+".gz")).read_bytes()==v for k,v in packed.items()) and
             all((folder/k).read_bytes()==v for k,v in (meta|outputs).items()),"Archive write failed")
    print("PASS command records and transcripts",list(captures))


if __name__=="__main__":
    main()
