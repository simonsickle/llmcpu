"""Verify the two Linux executables and replay each of the paired Qwen3 checks."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
BASE = next(p/"results/desktop/avx512/prompt-attention" for p in HERE.parents
            if (p/"results/desktop/avx512/prompt-attention/reductions/windows/both/build.json").is_file())
NATIVE = BASE/"reductions/windows/both"
if not (HERE/"abi.py").is_file():
    sys.path.insert(0,str(HERE.parent/"model"))
import abi

MODES = {"check":"Automatic", "avx2":"AVX2 control"}
FIXED = ("README.md","link.py","link.json","abi.py","test_abi.py","collect.py","test_collect.py")
OUTPUT = ("summary.md","captures.json","SHA256SUMS")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def verify_build(path):
    """Use the public verifiers with independent module namespaces."""
    linker = HERE/"link.py" if (HERE/"link.py").is_file() else HERE.parent/"native/link.py"
    commands = [(linker,path), (NATIVE/"verify.py",),
                (BASE/"reductions/both/serve/collect.py","--complete","--require","avx2"),
                (BASE/"windows/serve/collect.py","--complete")]
    for cmd in commands:
        sp.run([sys.executable,"-BS",*cmd],check=True,stdout=sp.DEVNULL)
    body = path.read_bytes()
    record = json.loads(body)
    native = (NATIVE/"build.json").read_bytes()
    need(digest(native)=="20d14e4f3c1efca82b9d9d002628cc2ffddcf675def1cc5f3e1cbbe51a368e3b", "Unexpected native build")
    need(record["source"]==json.loads(native)["source"]["manifest"],"Different source manifest")
    return body


def names(mode):
    return tuple(f"abi119-{mode}.{ext}" for ext in ("json","log"))


def original(path):
    modes = [k for k in MODES if path.name==names(k)[0]]
    need(len(modes)==1,"Unknown capture "+path.name)
    mode, = modes
    need(not path.with_suffix(".rejected.json").exists(),"Rejected capture "+mode)
    log = path.with_suffix(".log").read_bytes()
    data = path.read_bytes()
    need(log and data,"Empty input "+mode)
    return mode, (data,log)


def replay(mode,data,log,link):
    doc = abi.validate(data,link)
    need(doc["phase"]==mode and doc["link_sha256"]==digest(link),"Different phase or build")
    need(abi.console(doc)==log,"Changed console "+mode)
    s = doc["summary"]
    need((s["prompt_ids"],s["output_ids"],s["fp32_per_arm"])==(512+2048+4096,12,12*151936),
         "Changed workload")
    marks = s["markers"]
    flags = sorted(abi.EXPECTED) if mode=="check" else []
    need(set(marks)=={"normal","external"} and all(sorted(values)==flags for values in marks.values()),
         "Different first-use markers")
    prior = json.loads((BASE/"windows/serve/captures.json").read_bytes())["captures"]
    keys = ("normal","external") if mode=="check" else ("restricted",)
    need(all(s["trajectory"]==prior[k]["trajectory_sha256"] for k in keys),"Earlier score or decision changed")
    build = json.loads(link)
    servers = {k:build["products"][k] for k in ("normal","external")}
    need(doc["runs"]["server_sha256"]==servers,"Changed server selection")
    files = {k:dict(bytes=len(raw),sha256=digest(raw)) for k,raw in zip(names(mode),(data,log),strict=True)}
    return dict(files=files,summary=s)


def summary(records):
    lines = ["# Qwen3 0.6B scores through the Microsoft x64 calling convention","",
             "[Method](README.md) · [Capture hashes](captures.json) · [Linux server builds](link.json)","",
             "Each check compares the GCC attention code with a GCC caller using Windows-targeted instructions. "
             "Both servers run on Linux. Token and score counts are per server. The final two columns count "
             "distinct prompt operations observed in each process.","",
             "| Dispatch | Transcript | Input IDs | Output IDs | FP32 scores | GCC | Microsoft x64 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for mode,label in MODES.items():
        if mode in records:
            data,log = names(mode)
            s = records[mode]["summary"]
            marks = s["markers"]
            lines.append(f"| [{label}](raw/{data}.gz) | [Log](raw/{log}.gz) | {s['prompt_ids']:,} | "
                         f"{s['output_ids']} | {s['fp32_per_arm']:,} | {len(marks['normal'])} | "
                         f"{len(marks['external'])} |")
    lines.extend(["","Each row matched the model decisions and full score digests of its corresponding "
                  "[Linux reduction](../../../both/serve/summary.md) and "
                  "[earlier Windows object](../../../../windows/serve/summary.md) controls. "
                  "These tests establish score parity on the listed inputs. Native Windows speed remains unmeasured.",""])
    return "\n".join(lines).encode()


def generate(folder,link,packed):
    files = {k:(folder/k).read_bytes() for k in FIXED}
    need(files["link.json"]==link,"Changed link inputs")
    records = {}
    for mode,blobs in packed.items():
        data,log = map(gzip.decompress,blobs)
        records[mode] = replay(mode,data,log,link)
        files.update({"raw/"+k+".gz":b for k,b in zip(names(mode),blobs,strict=True)})
    build = json.loads(link)
    index = dict(link_sha256=digest(link),sources_sha256=build["source"],servers=build["products"],captures=records)
    out = {"summary.md":summary(records),"captures.json":encode(index)}
    out["SHA256SUMS"] = "".join(f"{digest(raw)}  {k}\n" for k,raw in sorted((files|out).items())).encode()
    return out


def readback(folder,link):
    raw = folder/"raw"
    present = {p.name for p in raw.iterdir()}
    records = {k:tuple((raw/(name+".gz")).read_bytes() for name in names(k)) for k in MODES
               if all(name+".gz" in present for name in names(k))}
    need(records and present=={name+".gz" for k in records for name in names(k)},"Incomplete or unknown raw file")
    for k,body in generate(folder,link,records).items():
        need((folder/k).read_bytes()==body,"Changed archive "+k)
    return records


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--preflight",metavar="LINK",type=Path)
    cli.add_argument("--add",nargs="+",type=Path,default=[])
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--complete",action="store_true")
    cli.add_argument("--require",choices=tuple(MODES))
    args = cli.parse_args(argv)
    link = verify_build(args.preflight or folder/"link.json")
    if args.preflight:
        need(not (args.add or args.compare or args.require or args.complete),"Preflight only")
        print("PASS paired links and both prior score archives")
        return
    raw = folder/"raw"
    if raw.exists():
        old = readback(folder,link)
    else:
        need(args.add and not any((folder/k).exists() for k in OUTPUT),"Missing captures")
        old = {}
    packed = old.copy()
    for path in args.add:
        mode,originals = original(path)
        if mode in packed:
            need(tuple(map(gzip.decompress,packed[mode]))==originals,"Cannot replace "+mode)
        else:
            packed[mode] = tuple(gzip.compress(data,mtime=0) for data in originals)
    need(not args.require or args.require in packed,"Missing required check")
    need(not args.complete or packed.keys()==MODES.keys(),"Incomplete coverage")
    if args.compare:
        for mode,blobs in packed.items():
            _,source = original(args.compare/names(mode)[0])
            need(tuple(map(gzip.decompress,blobs))==source,"Different originals "+mode)
    if packed!=old:
        out = generate(folder,link,packed)
        raw.mkdir(exist_ok=True)
        for mode in packed.keys()-old.keys():
            for name,blob in zip(names(mode),packed[mode],strict=True):
                with (raw/(name+".gz")).open("xb") as f:
                    f.write(blob)
        for k,body in out.items():
            (folder/k).write_bytes(body)
        need(readback(folder,link)==packed,"Readback failure")
    print("PASS Linux links and original transcripts",sorted(packed))


if __name__=="__main__":
    main()
