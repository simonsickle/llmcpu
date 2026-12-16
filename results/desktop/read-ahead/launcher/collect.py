"""Recheck the two original CLI transcripts and preserve the exact controller output."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path

import check
from check import need, digest, ledger

HERE=Path(__file__).resolve().parent
LABEL="oss101-check"
SCRIPT=("README.md","check.py","collect.py","test_check.py")
DATA=("launch.sha256","raw/"+LABEL+".json.gz","raw/"+LABEL+".log.gz")
GENERATED=("summary.md","SHA256SUMS")


def capture(path,pins):
    need(path.name==LABEL+".json" and not path.with_suffix(".rejected.json").exists(),"Unexpected capture")
    return dict(zip(DATA,(pins.read_bytes(),gzip.compress(path.read_bytes(),mtime=0),
                         gzip.compress(path.with_suffix(".log").read_bytes(),mtime=0)),strict=True))


def render(original,server=None):
    pins,report,log=(original[k] for k in DATA)
    raw=gzip.decompress(report)
    doc=json.loads(raw)
    inputs=doc["inputs"]
    server=server or inputs["server"]
    data=check.validate(doc,pins,server)
    stream=StringIO()
    with redirect_stdout(stream):
        check.show(doc,pins,server)
        print("PASS report",digest(raw))
    need(stream.getvalue().encode()==gzip.decompress(log),"Console log mismatch")
    page=[
        "# GPT-OSS 20B current-layer reads on Linux", "",
        "[Method](README.md) · [Original commands](raw/oss101-check.json.gz) · "
        "[Console log](raw/oss101-check.log.gz) · [Build and launcher hashes](launch.sha256)", "",
        "The manual command and the preset loaded the original MXFP4 GGUF in streaming mode. "
        f"Both received the same {len(data['prompt'])} prompt IDs and returned the same 16 greedy IDs and text. "
        "The comparison also checks the selected expert volume on each graph.", "",
        "| Command | Graphs | Layers per graph | Projections per graph | Fallbacks |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| Manual | 20 | 24 | 72 | 0 |","| Preset | 20 | 24 | 72 | 0 |", "",
        "Each process first generated four warm-up tokens and then generated the 16 comparison tokens. "
        "The 20 graphs include both prompts. These checks establish routing and token agreement on one "
        "input. Loading and inference durations depend on the page cache and launch order.", "",
        "Both processes used the AVX-512 VNNI Q8_0 and MXFP4 row kernels. Neither reported next-layer "
        "predictions or early router loading.", "",
        f"Server SHA-256 is `{server}`.", "",
        f"Model SHA-256 is `{inputs['model_sha256']}`.", "",
    ]
    body="\n".join(page).encode()
    files={k:(HERE/k).read_bytes() for k in SCRIPT} | original | {"summary.md":body}
    return {"summary.md":body,"SHA256SUMS":ledger({k:digest(v) for k,v in files.items()})}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--record",type=Path,help="Original oss101-check.json")
    cli.add_argument("--pins",type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--compare",type=Path,help="Directory with original .json and .log")
    cli.add_argument("--source",type=Path)
    args=cli.parse_args()
    if args.record:
        need(args.server_sha and args.pins and all(not (HERE/k).exists() for k in (*GENERATED,*DATA)),
             "Fresh archive, server hash and source manifest required")
        inputs=capture(args.record,args.pins)
        if args.source:
            need(check.snapshot(args.source.resolve())==inputs[DATA[0]],"Different source export")
        outputs=render(inputs,args.server_sha)
        (HERE/"raw").mkdir(exist_ok=True)
        for key,body in (inputs|outputs).items():
            with (HERE/key).open("xb") as f:
                f.write(body)
    saved={k:(HERE/k).read_bytes() for k in DATA}
    need(render(saved,args.server_sha)=={k:(HERE/k).read_bytes() for k in GENERATED},"Archive mismatch")
    if args.pins:
        need(saved[DATA[0]]==args.pins.read_bytes(),"Different pins")
    if args.source:
        need(check.snapshot(args.source.resolve())==saved[DATA[0]],"Different launcher or binary")
    if args.compare:
        for key in DATA[1:]:
            name=Path(key).stem
            need(gzip.decompress(saved[key])==(args.compare/name).read_bytes(),"Original "+name)
    print("PASS GPT-OSS launcher, current-layer coverage, generated IDs and original logs")


if __name__=="__main__":
    main()
