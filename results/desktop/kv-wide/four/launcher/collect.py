"""Verify the two-file launcher delta and original Qwen3 4B chat captures."""
from argparse import ArgumentParser
import gzip
from html import escape
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import chat
from chat import need

HERE = Path(__file__).resolve().parent
BASE = chat.STUDY/"four/preset"
spec = spec_from_file_location("previous_qwen", BASE/"collect.py")
old = module_from_spec(spec)
spec.loader.exec_module(old)
from archive import digest, files, hashes, ledger

PATCH = "7ceabcf8cdbd6f9d4df1f1d6293c1e711aa4dc5c71a7ad4eb2b96ec0a4c0d6f0"
TARGETS = {"scripts/local.py":"d8e4f7b074eb473c1a199584390cdaeaad73e5b1141feb54dd3ac5a08ac40630",
           "tests/test_desktop.py":"c91a4660034044537ebabf841a101d7df139d4467b108228ef3c472d52e8b4f5"}
LABELS = {"cli98-chat":"Automatic", "cli98-chat-avx2":"AVX2 fallback"}
FIXED = ["README.md","chat.py","collect.py"]
PINS = "after.sha256"
DELTA = "release.patch.gz"


def inputs(stage, export):
    prior = {k:(BASE/k).read_bytes() for k in old.SOURCE}
    old.source(prior, None)
    if stage:
        need((stage/"base").read_text().strip() == old.TREE, "Wrong parent")
        objects = {PINS:(stage/PINS).read_bytes(),
                   DELTA:gzip.compress((stage/"release.patch").read_bytes(), mtime=0)}
    else:
        objects = {k:(HERE/k).read_bytes() for k in (PINS,DELTA)}
    delta = gzip.decompress(objects[DELTA])
    need(digest(delta) == PATCH and objects[PINS] == ledger(TARGETS), "Different candidate")
    original = json.loads(gzip.decompress(prior["source.json.gz"]))["originals"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path,body in original.items():
            (root/path).parent.mkdir(parents=True, exist_ok=True)
            (root/path).write_bytes(body.encode())
        for change, expected in [(gzip.decompress(prior[DELTA]),old.AFTER),(delta,TARGETS)]:
            subprocess.run(["patch","--batch","-s","--forward","-p1","-F0"],cwd=root,input=change,check=True)
            need({k:chat.digest(root/k) for k in expected} == expected, "Changed launcher sources")
        if export:
            history = json.loads((chat.STUDY/"long/build.json").read_bytes())["sources"]
            for d in (old.native.BASE,old.FOUR):
                history.update(hashes((d/PINS).read_text()))
            need(files(export) == history | old.AFTER | TARGETS, "Export mismatch")
    return objects


def capture(path):
    need(path.stem in LABELS and path.suffix == ".json" and not path.with_suffix(".rejected.json").exists(),
         "Unknown or rejected capture")
    return {p.name:p.read_bytes() for p in (path,path.with_suffix(".log"))}


def render(objects, raw):
    rows = ["# Qwen3 4B loading and attention selection", "",
            "[Method](README.md) · [Server](../build.json) · [Launcher change](release.patch.gz)", "",
            "The ordinary command used mapped weights. The preset used its default loading option. "
            "Within each pair, both processes reported mapped weights and matched on batch settings, "
            "output bytes, token counts and termination.", "",
            "| Dispatch | Prompt IDs | Output IDs | Preset markers | Answer | Log |",
            "| --- | ---: | ---: | ---: | --- | --- |"]
    with TemporaryDirectory() as tmp:
        manifest = Path(tmp)/PINS
        manifest.write_bytes(objects[PINS])
        for name,label in LABELS.items():
            if name+".json" not in raw:
                continue
            path = Path(tmp)/(name+".json")
            path.write_bytes(gzip.decompress(raw[path.name]))
            flags = ["--avx2"] if name.endswith("-avx2") else []
            console = subprocess.check_output([sys.executable,"-BS",HERE/"chat.py","audit",
                                               "--pins",manifest,"--out",path,*flags])
            need(gzip.decompress(raw[name+".log"]) == console, "Console "+name)
            result = json.loads(path.read_bytes())["requests"][1]
            answer = escape(json.dumps(result["answer"],ensure_ascii=False)).replace("|","&#124;")
            rows.append(f'| [{label}](raw/{name}.json.gz) | {result["prompt"]:,} | {result["predicted"]} | '
                        f'{len(result["markers"])} | <code>{answer}</code> | [Log](raw/{name}.log.gz) |')
    bundle = {k:(HERE/k).read_bytes() for k in FIXED} | objects | {"raw/"+k+".gz":v for k,v in raw.items()}
    bundle["summary.md"] = ("\n".join(rows)+"\n").encode()
    return {"summary.md":bundle["summary.md"],"SHA256SUMS":ledger({k:digest(v) for k,v in bundle.items()})}


def main():
    cli = ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--preflight",type=Path)
    group.add_argument("--initialize",type=Path)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--add",nargs="+",type=Path,default=[])
    cli.add_argument("--complete",action="store_true")
    cli.add_argument("--compare",type=Path)
    args = cli.parse_args()
    objects = inputs(args.initialize or args.preflight,args.source)
    if args.preflight:
        print("PASS original two release patches and source pins")
        return
    directory = HERE/"raw"
    raw = {}
    if args.initialize:
        need(args.add and all(not (HERE/k).exists() for k in (*objects,"raw","SHA256SUMS","summary.md")),
             "Fresh archive and capture required")
    else:
        for path in directory.iterdir():
            need(path.is_file() and not path.is_symlink() and path.suffix == ".gz", "Unexpected entry")
            raw[path.stem] = path.read_bytes()
        allowed = {label+ext for label in LABELS for ext in (".json",".log")}
        need(raw and raw.keys() <= allowed and all((n+".json" in raw)==(n+".log" in raw) for n in LABELS),
             "Invalid capture set")
        for k,v in render(objects,raw).items():
            need((HERE/k).read_bytes() == v, "Changed "+k)
    added = {}
    for path in args.add:
        for k,data in capture(path).items():
            if k in raw:
                need(gzip.decompress(raw[k]) == data, "Refusing to overwrite "+k)
            else:
                added[k] = raw[k] = gzip.compress(data,mtime=0)
    need(not args.complete or len(raw) == 4, "Missing paired checks")
    if args.compare:
        for k,v in raw.items():
            need(gzip.decompress(v) == (args.compare/k).read_bytes(), "Changed "+k)
    if added:
        report = render(objects,raw)
        if args.initialize:
            directory.mkdir()
            for k,v in objects.items():
                with (HERE/k).open("xb") as stream:
                    stream.write(v)
        for k,v in added.items():
            with (directory/(k+".gz")).open("xb") as stream:
                stream.write(v)
        for k,v in report.items():
            (HERE/k).write_bytes(v)
        need(all((HERE/k).read_bytes() == v for k,v in (report | objects).items()) and
             {p.stem:p.read_bytes() for p in directory.iterdir()} == raw, "Archive readback")
    print("PASS two launcher patches, original outputs and console logs", sorted(raw))


if __name__ == "__main__":
    main()
