"""Verify an AVX-512 Q4_K strip serving four inputs and compare matched times."""
from argparse import ArgumentParser
from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
from tarfile import open as tar_open
from types import ModuleType
from hashlib import sha256

HERE = Path(__file__).resolve().parent
BASE = "5495e178bde42581a17be317cfd67ec0d4bde4045a52ea196d05ea5297a5dd41"
PRIOR = Path("results/desktop/avx512/q4-decode/two/streams")
SHARED = "f77dfe30bcddc725c93c18cabfb3919c54d135326d3877643a39ed4a80c74681"
PREVIOUS = "8d6ebb110390e7117764d16f72f5ed00b85c999d572dcae14713720160938d85"
SOURCES = "93d36624335a02c90ddbd2638cfb369c63cb74e1dafb67c028876a6cb36fa4f1"
GUARD = b"PASS Q4_K quad traversal guarded inputs and four independent score streams\n"
INPUTS = ("build.sh","run.sh","quad.inc","word.inc","check.cpp","bench.cpp","sources.sha256","capture.py")
TOOLS = (*INPUTS,"test_capture.py","README.md")
PRODUCTS = ("variants.S","variants.o","check","bench")
RAW = ("guard.log","check.log","timings.tsv")
ARMS = ("x1","split","word")
PAIRS = 12
CONTROL = {
    "llmcpu_q4rows_pack4": ["deacbbb1aa53d29538ca4e327c6b9af50046713630746110aae4e9dad1689583",
                            "4790faa650278c3cc725ba6ea4bd66801cc931a0f186185e74641f64ecd0fdc1"],
    "llmcpu_q4rows_4": ["9349357f01776c4cd7daa83a6147159b5f622b4099e6e187dd66d70d42e4bdfa",
                        "867e7b149d98cf4062167e1e0808825ba022bcbec7ca4c45ff034ab5c5bbcf42"],
}
KERNEL = "llmcpu_q4quad_split"
WORD = "llmcpu_q4quad_word"
CANDIDATE = ["017ad273d6597c24652a5cd8aab949e5f02f5a3e7126f41e67a1c9a1b574a5f8",
             "277a64c2cedf534fb7f7aad256da1ec5291e235c4e2ff221175c3a0f3975d60d"]
ALTERNATE = ["1aa7dff40d657d62354283e8e6f9f70010cff1dc6a479174d6fcbad9011495a6",
             "e9b0b08eae4b240c83c0c399b1e8f4ddb7102e6c2f3424e414b17eb8c6c72e3b"]
REFERENCE = "41045e48814587e0237d8c852819c6ba28e6cfc888115f10e91c068377c6d4cd"


ROOT = next(d for d in HERE.parents if (d/PRIOR/"capture.py").is_file())


def shared():
    root = ROOT/PRIOR
    old = ModuleType("two")
    old.__file__ = str(root/"capture.py")
    code = Path(old.__file__).read_bytes()
    previous = (root/"check.log").read_bytes()
    if sha256(code).hexdigest()!=SHARED or sha256(previous).hexdigest()!=PREVIOUS:
        raise ValueError("Changed two-input study")
    exec(compile(code,old.__file__,"exec"),old.__dict__)
    return old, old.scores(previous)


two, ANCHORS = shared()
need, ledger, encoded, digest, geometry = two.need, two.ledger, two.encoded, two.digest, two.geometry


def controls(source):
    locks = re.findall(rb"0x([0-9a-f]{16})ULL",source)
    need([v.decode() for v in locks]==ANCHORS,"Different historical scores")


def scores(raw):
    rows = two.lines(raw,15)
    need(rows[-1]=="PASS","Missing independent reference checks")
    expected = []
    for i,line in enumerate(rows[:-1]):
        fields = line.split("\t")
        need(fields[:-1]==list(map(str,geometry(i))) and re.fullmatch("[0-9a-f]{16}",fields[-1]),
             "Unexpected workload or score digest")
        expected.append(fields[-1])
    need(expected[7]==expected[5] and len(set(expected))==13,"Score digests or 64-row traversal")
    return expected


def order(r):
    positions = ("012","021","120","102","201","210")
    return tuple(ARMS[int(i)] for i in positions[r%6])


def stats(raw,expected):
    need(len(expected)==14,"Fourteen references required")
    rows = iter(two.lines(raw,len(expected)*PAIRS*len(ARMS)))
    result = {k:[] for k in ARMS[1:]}
    for i,code in enumerate(expected):
        k,strip,n,passes = geometry(i)
        durations = {a:[] for a in ARMS}
        for r in range(PAIRS):
            for j,a in enumerate(order(r)):
                fields = next(rows).split("\t")
                need(fields[:-2]==list(map(str,(k,strip,n,passes,r,j,a))) and
                     re.fullmatch("[1-9][0-9]{0,18}",fields[-2]) and int(fields[-2])<2**63 and
                     fields[-1]==code,f"Invalid timing at case {i} round {r} slot {j}")
                durations[a].append(int(fields[-2]))
        weights = k//256*144*strip*n*passes
        a = durations["x1"]
        for key,values in result.items():
            b = durations[key]
            ratios = [Fraction(u,v) for u,v in zip(a,b,strict=True)]
            early = [order(r).index("x1")<order(r).index(key) for r in range(PAIRS)]
            need(sum(early)==PAIRS//2,"Unbalanced order")
            values.append(dict(paired=median(ratios),wins=sum(v>1 for v in ratios),
                               ab=median(x for x,e in zip(ratios,early) if e),
                               ba=median(x for x,e in zip(ratios,early) if not e),
                               a=weights/median(a),b=weights/median(b)))
    return result


def sites(w):
    result = None
    for name in ("variants.o","check","bench"):
        symbols = two.assembly(w/name,(*CONTROL,KERNEL,WORD))
        current = {k:[code,data] for k,(code,data,_) in symbols.items()}
        need({k:current[k] for k in CONTROL}==CONTROL,"Different packer or control kernel")
        need(current[KERNEL]==CANDIDATE,"Candidate instructions or data changed")
        need(current[WORD]==ALTERNATE,"Alternate instructions or data changed")
        if result is not None:
            need(result==current,"Link changed instructions or referenced tables")
        for key,opcode in ((KERNEL,"vpdpbusd"),(WORD,"vpmaddubsw")):
            ops = [op.split()[0] for _,op in symbols[key][2]]
            need(ops.count(opcode)==64 and ops.count("vfmadd231ps")==12 and
                 "vpdpwssd" in ops and "vcvtdq2ps" in ops and
                 not any(s.startswith(("call","prefetch")) for s in ops),"Unexpected loop in "+key)
        result = current
    return result


def history(manifest):
    paths = [v.split("  ")[1] for v in manifest.decode().splitlines()]
    raw = sp.check_output(["git","archive",BASE,*paths],cwd=ROOT)
    with tar_open(fileobj=BytesIO(raw)) as tree:
        files = {k:tree.extractfile(k).read() for k in paths}
    need(ledger(files)==manifest,"Historical source changed")
    main = files["src/desktop/kquants_vl.S"]
    anchor = b'#include "q4rows_512.inc"\n'
    need(main.count(anchor)==1,"Insertion point")
    return main.replace(anchor,anchor+b'#include "quad.inc"\n#include "word.inc"\n')+b'.comm ggml_table_f32_f16,262144,64\n'


def capture(w,data):
    inputs = ledger({k:data[k] for k in INPUTS})
    need((w/"inputs.sha256").read_bytes()==inputs,"Changed harness")
    files = {k:(w/k).read_bytes() for k in (*PRODUCTS,*RAW,"tools","inputs.sha256","cpu")}
    for f,keys in (("native",(*PRODUCTS,"guard.log","check.log","tools","inputs.sha256")),
                   ("timing",("timings.tsv","cpu"))):
        need((w/(f+".sha256")).read_bytes()==ledger({k:files[k] for k in keys}),"Changed "+f)
    need(re.fullmatch(rb"(0|[1-9][0-9]*)\n",files["cpu"]),"CPU affinity")
    model = next(s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                 if s.startswith("model name"))
    return encoded(dict(base=BASE,processor=model,cpu=int(files["cpu"]),functions=sites(w),
                        compilers=files["tools"].decode().splitlines(),products={k:digest(files[k]) for k in PRODUCTS},
                        inputs=digest(ledger({k:data[k] for k in TOOLS})),logs={k:digest(files[k]) for k in RAW}))


def validate(data,check_history):
    need(digest(data["sources.sha256"])==SOURCES,"Wrong reference files")
    controls(data["bench.cpp"])
    r = json.loads(data["receipt.json"])
    need(encoded(r)==data["receipt.json"] and set(r)=={"base","processor","cpu","functions","compilers",
         "products","inputs","logs"} and r["base"]==BASE and r["processor"] and
         type(r["cpu"]) is int and r["cpu"]>=0 and len(r["compilers"])==3 and all(r["compilers"]) and
         set(r["products"])==set(PRODUCTS) and len(set(r["products"].values()))==len(PRODUCTS) and
         all(re.fullmatch("[0-9a-f]{64}",s) for s in r["products"].values()) and
         r["functions"]==CONTROL|{KERNEL:CANDIDATE,WORD:ALTERNATE} and r["inputs"]==digest(ledger({k:data[k] for k in TOOLS})) and
         r["logs"]=={k:digest(data[k]) for k in RAW},"Inconsistent build receipt")
    need(data["guard.log"]==GUARD and digest(data["check.log"])==REFERENCE,"Reference or guard check changed")
    if check_history:
        need(digest(history(data["sources.sha256"]))==r["products"]["variants.S"],"Generated assembly changed")
    return report(stats(data["timings.tsv"],scores(data["check.log"])),r)


def report(results,record):
    text = ["# Four Q4_K inputs and four weight streams","",
            "[Procedure](README.md) · [All 504 intervals](timings.tsv) · [Reference checks](check.log) · "
            "[Build](receipt.json)","",
            f"These synthetic projections ran on one Linux worker ({record['processor']}, CPU {record['cpu']}). "
            "The first three ratios are geometric means across six streaming shapes. The lowest ratio "
            "covers all 14 cases. Qualification calls for a separate full-model trial.","",
            "| Loop | Paired | Original first | New first | Stream wins | Lowest | Qualifies |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for key,rows in results.items():
        overall,ab,ba,wins,floor,passed = two.aggregate(rows)
        text.append(f"| {key} | {overall:.4f}× | {ab:.4f}× | {ba:.4f}× | {wins}/72 | "
                    f"{floor:.4f}× | {'Yes' if passed else 'No'} |")
    text += ["","Each case compares the original four-input kernel (A) with one candidate (B) over 12 pairs. "
             "Paired is the median of A time divided by B time within a round. Values above one favor B. "
             "Rates divide logical weight bytes by median elapsed time. Timings include activation preparation "
             "and stores. They exclude checking the scores.",""]
    for key,rows in results.items():
        text += ["## "+key,"",
                 "| Weights | Columns | Rows per strip | A GB/s | B GB/s | Paired | B wins | A first | B first |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for i,r in enumerate(rows):
            k,strip,n,_ = geometry(i)
            text.append(f"| {'Stream' if n>1 else 'Reuse'} | {k:,} | {strip} | {r['a']:.2f} | {r['b']:.2f} | "
                        f"{float(r['paired']):.4f}× | {r['wins']}/12 | {float(r['ab']):.4f}× | {float(r['ba']):.4f}× |")
        text.append("")
    return "\n".join(text).encode()


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("native","write","objects"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--history",action="store_true")
    args = cli.parse_args()
    if args.objects:
        need(not (args.write or args.native or args.history),"Object verification only")
        controls((HERE/"bench.cpp").read_bytes())
        print("PASS verified object and both executables",sites(args.objects))
        return
    need(not args.write or args.native,"Need --native for a new archive")
    data = {k:(HERE/k).read_bytes() for k in TOOLS}
    data.update({k:((args.native or HERE)/k).read_bytes() for k in RAW})
    data["receipt.json"] = (capture(args.native,data) if args.native else (HERE/"receipt.json").read_bytes())
    data["summary.md"] = validate(data,args.history)
    data["SHA256SUMS"] = ledger(dict(sorted(data.items())))
    dest = args.write or HERE
    if args.write:
        dest.mkdir(parents=True)
        for name,raw in data.items():
            with (dest/name).open("xb") as f:
                f.write(raw)
    need(all((dest/k).read_bytes()==v for k,v in data.items()),"Different archive bytes")
    print(data["summary.md"].decode().strip())
    print("PASS",len(data),"files")


if __name__=="__main__":
    main()
