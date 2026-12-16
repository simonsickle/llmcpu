"""Append and replay complete CSV instruction comparisons."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"value.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import value as v
from value import need,digest

CASES = {f"value147-{tag}-check":tag for tag in ("q2","q3")}
TOOLS = ("README.md","value.py","collect.py","test_value.py")


def pair(path):
    bad = path.with_suffix(".rejected.json")
    need(path.name==path.stem+".json" and path.stem in CASES and not bad.exists() and not bad.is_symlink(),
         "Unknown or rejected input")
    return {f.name:f.read_bytes() for f in (path,path.with_suffix(".log"))}


def counts(doc,label):
    # Count matches and regressions directly from the delivered answers.
    cases = ("focus","extra") if label!="stock" else ("stock",)
    arm = "value" if label=="stock" else label
    rows = {(r["case"],r["arm"]):[json.loads(line) for line in r["stdout"].splitlines()] for r in doc["runs"]}
    n = exact = eos = better = worse = 0
    for case in cases:
        targets = v.setup(case,arm)[2]
        for i,(expected,row) in enumerate(zip(targets,rows[case,arm],strict=True)):
            correct = row["response"].strip()==expected
            n += 1
            exact += correct
            eos += row["stop"]=="eos"
            if label=="value":
                before = rows[case,"original"][i]["response"].strip()==expected
                better += correct and not before
                worse += before and not correct
    need(n==(10 if label=="stock" else 15),"Question count")
    return n,exact,eos,better,worse


def generate(folder,packed):
    raw = {k:gzip.decompress(b) for k,b in packed.items()}
    jobs = [k for k in CASES if k+".json" in raw]
    need(jobs and set(raw)=={k+e for k in jobs for e in (".json",".log")},"Incomplete capture")
    lines = ["# Asking for the exact CSV value","",
             "[Method and fixed instructions](README.md) · [Responses and expected fields](captures.json) · "
             "[Model and source hashes](../launch.sha256)","",
             "These are counts of answers after trimming outer whitespace. EOS counts natural stops independently. "
             "Gains and losses count previously wrong answers that became correct and previously correct answers "
             "that became wrong. The stock sheet has no comparison instruction.","",
             "| Model | Input | Instruction | Exact | EOS | Gains | Losses |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    captures = {}
    for k in jobs:
        body,log = raw[k+".json"],raw[k+".log"]
        doc = v.validate(body)
        need(doc["config"]["key"]==CASES[k] and log==v.console(doc),"Wrong job or console output")
        captures[k] = dict(summary=doc["summary"],json_sha256=digest(body),log_sha256=digest(log))
        for label in ("original","value","stock"):
            n,exact,eos,better,worse = counts(doc,label)
            title = "Stock sheet" if label=="stock" else "Directory"
            change = f"{better} | {worse}" if label=="value" else "— | —"
            mode = "Original" if label=="original" else "Value only"
            lines.append(f"| [{doc['config']['model']}](raw/{k}.json.gz) · [Log](raw/{k}.log.gz) | {title} | "
                         f"{mode} | {exact}/{n} | {eos}/{n} | {change} |")
    lines.extend(["","The original directory runs must reproduce the previous [selected-row replies](../summary.md) "
                  "byte for byte. A different instruction changes the prompt and can change the answer."])
    out = {"summary.md":("\n".join(lines)+"\n").encode(),
           "captures.json":(json.dumps(captures,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode()}
    files = {k:(folder/k).read_bytes() for k in TOOLS}|out|{"raw/"+k+".gz":b for k,b in packed.items()}
    out["SHA256SUMS"] = "".join(digest(b)+"  "+k+"\n" for k,b in sorted(files.items())).encode()
    return out,jobs


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--complete",action="store_true")
    args = cli.parse_args(argv)
    raw = folder/"raw"
    old = {}
    if (folder/"SHA256SUMS").exists():
        need(all(k.is_file() and k.suffix==".gz" for k in raw.iterdir()),"Unexpected file")
        old = {k.stem:k.read_bytes() for k in raw.iterdir()}
        out,_ = generate(folder,old)
        need(all((folder/k).read_bytes()==b for k,b in out.items()),"Changed archive")
    else:
        need(args.add and not raw.exists() and not any((folder/k).exists() for k in ("captures.json","summary.md")),
             "Incomplete archive")
    packed = old.copy()
    if args.add:
        for k,b in pair(args.add).items():
            packed.setdefault(k,gzip.compress(b,mtime=0))
            need(gzip.decompress(packed[k])==b,"Conflicting original "+k)
    out,jobs = generate(folder,packed)
    need(not args.complete or len(jobs)==len(CASES),"Missing model")
    if args.compare:
        for name in jobs:
            need(all(gzip.decompress(packed[k])==b for k,b in pair(args.compare/(name+".json")).items()),
                 "Mismatched original "+name)
    if old!=packed:
        raw.mkdir(exist_ok=True)
        for k in packed.keys()-old.keys():
            with (raw/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,b in out.items():
            (folder/k).write_bytes(b)
    print("PASS exact value, grades and original bytes",jobs)


if __name__=="__main__":
    main()
