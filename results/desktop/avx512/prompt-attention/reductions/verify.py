"""Recreate one attention reduction and check its native and graph records without a model."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
STUDY = Path("results/desktop/avx512/prompt-attention")
ROOT = next(p for p in HERE.parents if (p/STUDY/"windows/verify.py").is_file())
BASE = ROOT/STUDY
MODES = {"normal":"linux", "restricted":"desktop-avx2"}
PROBES = {"max":("maximum.cpp","maximum.sh"), "softmax":("probe.cpp","softmax.sh")}
UPSTREAM = {
    "ggml-impl.h":"dd1a14239cc07eadf5b32af66fc1c294831033d42507a80c5aae18279e39f51b",
    "vec.cpp":"2e47f9b781d8b708282655a57a8b8b5e575146ecd524af0420d24ac461bb705b",
    "vec.h":"438716d27a30d8229ce6107ee0bd25741ed146fb4b7fdb8cf9e29cac03b3212a",
    "ops.cpp":"dfd01f07a87fa0d49264917d1adf9a3665c459231cc4aafd4743d238ba066de8",
}
CONTROL = "95f6d63a464e99f46509901f7bb7633cd4e478146f79797b60f9367d6fc4be5f"
PARENT = "4a5efd0336b7f758e4456e7d9a84582c9daa43648cfa6f31fc134ae04f6b5f1f"
PATCH = {"max":"5e3876ddddd15de7a76e4273279ba841bc7055e07d805ef147ef74ee7d460f9f",
         "softmax":"ac4e5ab1059c5a37aaeba78a6eb56ef283cc597d99fe5b3528363640880b0903"}
ORIGINAL = ("src/desktop/CMakeLists.txt","src/desktop/fa512.inc")


def load(path):
    spec = spec_from_file_location("reduction_"+path.parent.name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


parent = load(BASE/"windows/verify.py")
from check import files, hashes, digest, ledger, need, encode
from relink import CPU, OBJECT, SERVER, GGML, sha


def sources(name, data, delta, changed):
    need(sha(BASE/"windows/build.json")==PARENT, "Parent build")
    pins = parent.verify()["sources"].copy()
    before = data["before"]
    need(set(before)==set(ORIGINAL) and all(digest(body.encode())==pins[k] for k,body in before.items()),
         "Original source files")
    need(digest(delta)==data["patch"]==PATCH[name], "Patch identity")
    # Reconstruct just the two edited files and the new implementation.
    outputs = parent.apply(before, delta)
    need(set(outputs)=={*ORIGINAL,"src/desktop/fa512_"+name+".inc"} and ledger(outputs)==changed,
         "Reconstructed patch")
    pins.update(outputs)
    stage = data["stage"]
    need(all(line in stage for line in (data["patch"], changed.decode(),
         f"PASS {len(pins)} {digest(ledger(pins))}", "PASS "+name+" source export")), "Source manifest")
    return pins


def direct(folder, raw, pins, control):
    name = folder.name
    body = raw["run.log"]
    need(hashes(raw["receipts.sha256"])=={k:digest(raw[k].encode()) for k in ("inputs.sha256","run.log")},
         "Direct receipts")
    inputs = hashes(raw["inputs.sha256"])
    by_name = {Path(k).name:h for k,h in inputs.items()}
    want = {k:sha(folder/k) for k in PROBES[name]}
    for file in ("CMakeLists.txt","fa512.inc","fa512_"+name+".inc","fa512_math.inc","fa512_external.h"):
        want[file] = pins["src/desktop/"+file]
    for file in ("vec.h","ops.cpp","ggml-impl.h" if name=="max" else "vec.cpp"):
        want[file] = UPSTREAM[file]
    want.update({Path(k).name:control[k] for k in GGML})
    program = Path(PROBES[name][1]).stem
    need(len(inputs)==len(by_name)==len(want)+1 and re.fullmatch("[0-9a-f]{64}",by_name[program])
         and by_name==want | {program:by_name[program]}, "Direct input hashes")
    # Require the complete transcript checked by the direct driver.
    script = (folder/PROBES[name][1]).read_text()
    conclusions = re.findall(r"^grep -Fxq '(PASS [^']+)' ",script,re.M)
    marker = f"llmcpu tiled attention {name} AVX-512"
    need(len(conclusions)>=3 and body.splitlines()==["llmcpu F32 AVX2-FMA",marker,*conclusions],
         "Direct numerical checks")
    return dict(executable=by_name[program], checks=conclusions)


def graph_check(folder, mode, graph, transcript, link, physical):
    wide = mode=="normal"
    audit = load(folder/"graph.py")
    need(graph["wide"]==wide and graph["pack"] is True, "Wrong graph variant")
    stream = StringIO()
    with redirect_stdout(stream):
        audit.audit(graph, physical)
    rows = graph["cases"]
    checks = [f"PASS {r['test']['name']} {r['test']['values']}" for r in rows]
    need(checks+stream.getvalue().splitlines()==transcript.splitlines(), "Graph console output")
    for arm,key in (("previous","control"),("candidate","candidate")):
        linked = {Path(k).name:h for k,h in graph["links"][arm]["files"].items()}
        need(all(linked[Path(k).name]==link[key][k] for k in GGML), "Wrong graph libraries")
    def hits(marker):
        return sum(r["candidate"]["trace"].count(marker) for r in rows)
    first = hits("llmcpu tiled attention "+folder.name+" AVX-512")
    counts = tuple(hits(m) for m in (audit.guard.GEMM,audit.guard.PACK,audit.guard.MASK))
    total = sum(r["test"]["values"] for r in rows)
    need(len(rows)==66 and total==11364352, "Graph coverage")
    need(counts==((28,24,12) if wide else (0,0,0)) and (first>0)==wide, "Graph dispatch")
    return dict(pairs=len(rows),elements=total,products=counts[0],transpose=counts[1],
                mask=counts[2],selections=first)


def inspect(folder, data, delta, changed, physical=False):
    name = folder.name
    pins = sources(name,data,delta,changed)
    previous = BASE/"mask/rows/native.json.gz"
    need(sha(previous)==CONTROL, "Row-bound control")
    prior = json.loads(gzip.decompress(previous.read_bytes()))["links"]
    builds = {}
    for mode in MODES:
        link = json.loads(data["links"][mode])
        original = prior[mode]
        for k in ("control","compile","link","restricted","pack","members","products"):
            need(link[k]==original[k], "Changed link inputs or products "+k)
        new = link["candidate"]
        need(set(new)=={SERVER,OBJECT,"desktop-ops.cpp",*GGML} and
             all(new[k]==link["control"][k] for k in GGML-{CPU}), "Candidate link")
        sites = link["evex_sites"]
        need((sites>0 if mode=="normal" else sites==0) and
             f"PASS {new[SERVER]} EVEX {sites} " in data["link_log"], "Instruction audit")
        graph = json.loads(data["graphs"][mode])
        summary = graph_check(folder,mode,graph,data["console"][mode],link,physical)
        builds[mode] = summary | dict(server=new[SERVER],operator=new[OBJECT],cpu=new[CPU],evex=sites)
    need(list(hashes(data["servers"]).values())==[builds[k]["server"] for k in MODES], "Server hashes")
    probe = direct(folder,data["direct"],pins,prior["normal"]["control"])
    return dict(sources_sha256=digest(ledger(pins)), patch=digest(delta), records=digest(encode(data)),
                parent=PARENT, previous=CONTROL, binary=builds["normal"]["server"], builds=builds, direct=probe)


def sums(folder):
    keys = ["README.md","graph.py",*PROBES[folder.name],"after.sha256","release.patch.gz",
            "native.json.gz","build.json"]
    return ledger({k:sha(folder/k) for k in keys})


def shared():
    return ledger({k:sha(HERE/k) for k in ("verify.py","record.py","README.md")})


def verify(name):
    folder = HERE/name
    need(shared()==(HERE/"SHA256SUMS").read_bytes() and sums(folder)==(folder/"SHA256SUMS").read_bytes(),
         "Archive digests")
    data = json.loads(gzip.decompress((folder/"native.json.gz").read_bytes()))
    info = inspect(folder,data,gzip.decompress((folder/"release.patch.gz").read_bytes()),
                   (folder/"after.sha256").read_bytes())
    need(encode(info)==(folder/"build.json").read_bytes(), "Different build summary")
    return info


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("name",choices=PROBES)
    cli.add_argument("--source",type=Path)
    args = cli.parse_args()
    result = verify(args.name)
    if args.source:
        need(digest(ledger(files(args.source)))==result["sources_sha256"], "Source bytes")
    print("PASS",args.name,"source, direct comparisons, 132 graph pairs and two links",result["binary"])
