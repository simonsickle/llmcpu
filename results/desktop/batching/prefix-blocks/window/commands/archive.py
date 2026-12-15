"""Verify original prefix-window command reports and console transcripts without a server."""
import argparse
import gzip
import json
from pathlib import Path
import runpy
import sys

import audit
import report
from audit import digest, need, same

HERE = Path(__file__).resolve().parent
SCORES = HERE.parent/"scores"
RAW = HERE/"raw"
KINDS = ("smoke","raw","chat")
LABELS = {f"window52-{kind}_{model}":(model,kind) for model in audit.MODELS for kind in KINDS}
PINS = argparse.Namespace(command_sha=audit.SCHEDULER,local_sha=audit.SHARED[audit.LOCAL],
                          questions_sha=audit.FIXTURE,server_sha=audit.SERVER)


def encode(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def command(name):
    model,kind = LABELS[name]
    flag = {"smoke":" --smoke","raw":" --raw","chat":""}[kind]
    return (f'taskset -c 0,2,4 python3 -BuS "$commands/run.py" {model} --repo "$source" '
            f'--questions "$scores/questions.py" --server-sha "$server_sha" --steps 8{flag} '
            f'--out "$out/{name}.json" > "$out/{name}.log" 2>&1')


def transcript(doc,h):
    m = doc["meta"]
    lines = []
    for t in doc["launches"]:
        clocks = "smoke" if m["smoke"] else (
            f'first {t["arrivals_ns"][0]/1e9:.3f}s total {t["elapsed_ns"]/1e9:.3f}s')
        lines.append(f'{m["model"]} {t["pair"]} {t["arm"]} {clocks} 8 answers {t["stdout_sha256"]}')
    return ("\n".join([*lines,h+" saved"])+"\n").encode()


def stdin():
    fixture = SCORES/"questions.py"
    need(digest(fixture.read_bytes())==audit.FIXTURE,"Changed question driver")
    q = runpy.run_path(str(fixture))
    need(digest(q["SOURCE"].read_bytes())==audit.SHARED[audit.STAFF],"Changed staff data")
    return audit.input_data(q["documents"]())


def lengths():
    # These raw-input lengths are shared with the score study. The chat
    # template and the CLI's natural stopping have separate semantics.
    manifest = audit.parse((SCORES/"manifest.json").read_bytes())
    result = {}
    for model in audit.MODELS:
        label = "window52-proof_"+model
        raw = gzip.decompress((SCORES/"raw"/(label+".json.gz")).read_bytes())
        need(digest(raw)==manifest["reports"][label]["sha256"],"Changed fixed-output proof")
        rows = audit.parse(raw)["runs"]["fresh"]["rows"]
        result[model] = [(r["name"],len(r["ids"])) for r in rows]
    return result


def inspect(path,expected):
    key = path.stem
    need(path.suffix==".json" and key in LABELS,"Unexpected capture "+path.name)
    model,kind = LABELS[key]
    raw = path.read_bytes()
    h = digest(raw)
    doc = audit.parse(raw)
    audit.verify(doc,PINS)
    same(doc["meta"],audit.metadata(model,kind=="raw",kind=="smoke",PINS),"Mislabelled command")
    if kind=="raw":
        same([(r["id"],r["prompt_tokens"]) for r in doc["answers"]],expected[model],
             "Raw input lengths differ from the score proof")
    log = path.with_suffix(".log").read_bytes()
    need(log==transcript(doc,h),"Wrong command log "+key)
    return dict(sha256=h,console_sha256=digest(log),command=command(key),
                stdout_sha256=doc["launches"][0]["stdout_sha256"])


def ordered(paths):
    files = {}
    for path in paths:
        need(path.stem in LABELS and path.suffix==".json" and path.stem not in files,
             "Unknown or duplicate record "+path.name)
        files[path.stem] = path
    return files


def output(files,complete):
    need(files and (not complete or files.keys()==LABELS.keys()),"Missing command reports")
    expected = lengths()
    captures = {key:inspect(files[key],expected) for key in LABELS if key in files}
    result = report.collect(files.values(),PINS)
    pins = {k:digest((HERE/k).read_bytes()) for k in ("run.py","audit.py","report.py","test_window.py",
                                                      "archive.py","test_archive.py")}
    source = audit.parse((HERE.parent/"source.json").read_bytes())
    for name,h in source["files"].items():
        if name.startswith("commands/"):
            need(pins[Path(name).name]==h,"Changed command driver "+name)
    meta = dict(files=pins,stdin_sha256=digest(stdin()),records=captures,
                scores_sha256=digest((SCORES/"manifest.json").read_bytes()))
    need(meta["scores_sha256"]==source["files"]["scores/manifest.json"],"Wrong linked scores")
    return {"manifest.json":encode(meta),"summary.json":encode(result),"summary.md":report.render(result).encode()}


def check(result):
    need(all((HERE/name).read_bytes()==data for name,data in result.items()),"Altered archive or summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--add",type=Path,nargs="+",help="Append original JSON files with adjoining console logs")
    mode.add_argument("--commands",action="store_true",help="Emit the complete replay schedule")
    mode.add_argument("--stdin",action="store_true",help="Write the exact JSONL input to stdout")
    parser.add_argument("--complete",action="store_true",help="Require both models in smoke, raw and chat")
    args = parser.parse_args()
    if args.stdin:
        sys.stdout.buffer.write(stdin())
        return
    if args.commands:
        for key in LABELS:
            print(command(key))
        return
    files = ordered(RAW.glob("*.json"))
    need({p.name for p in RAW.iterdir()}=={k+ext for k in files for ext in (".json",".log")},
         "Unexpected captures")
    if files or any((HERE/k).exists() for k in ("summary.md","summary.json","manifest.json")):
        check(output(files,args.complete and not args.add))
    if args.add:
        incoming = ordered(args.add)
        for key in files.keys()&incoming.keys():
            for ext in (".json",".log"):
                need(incoming[key].with_suffix(ext).read_bytes()==files[key].with_suffix(ext).read_bytes(),
                     "Refusing to replace an original")
        result = output({**files,**incoming},args.complete)
        for key in incoming.keys()-files.keys():
            for ext in (".json",".log"):
                with (RAW/(key+ext)).open("xb") as out:
                    out.write(incoming[key].with_suffix(ext).read_bytes())
        for key,data in result.items():
            (HERE/key).write_bytes(data)
        files = ordered(RAW.glob("*.json"))
        check(output(files,args.complete))
    need(files,"No command reports")
    print("Verified",len(files),"command reports with their exact input and console logs.")


if __name__=="__main__":
    main()
