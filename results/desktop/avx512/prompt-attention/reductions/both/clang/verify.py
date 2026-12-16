"""Check Clang against both GCC builds and their original arithmetic probes."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location('joint',HERE.parent/'verify.py')
joint = module_from_spec(spec)
spec.loader.exec_module(joint)
from check import digest, encode, hashes, need
from relink import CPU, GGML, sha

ORIGIN = Path("/dev/shm/clang105")
GRAPHS = Path("/dev/shm/clang105-graphs")
PROBES = Path("/dev/shm/clang105-direct")
DEST = HERE/"run.json.gz"
single = joint.single


def capture():
    folder = single.ROOT/"local-runs/slot105"
    result = {k:(folder/k).read_text() for k in ("clang.log", "graph.log", "direct.log")}
    result["probes"] = {}
    for key in joint.NAMES:
        result["probes"][key] = row = {k:(PROBES/key/k).read_text()
                                       for k in ("inputs.sha256","run.log","receipts.sha256")}
        for p,h in hashes(row["inputs.sha256"]).items():
            need(sha(single.ROOT/p)==h,"Direct input changed "+p)
    for name in single.MODES.values():
        path = GRAPHS/("guard-"+name)/"proof.json"
        obj = sha(ORIGIN/(name+".o"))
        need(sha(GRAPHS/name/"desktop-ops.cpp.o")==obj,"Object changed "+name)
        result[name] = dict(graph=json.loads(path.read_bytes()),object=obj)
    for k in ("probes.sh","graphs.sh"):
        need(sha(HERE/k)==sha(folder/k),k)
    return result


def direct(raw, prior, sources):
    lines = raw["direct.log"].splitlines()
    need(lines[:4]==raw["clang.log"].splitlines()[:4],"Clang version")
    logs = []
    libraries = json.loads(prior["links"]["normal"])["control"]
    for key in joint.NAMES:
        data = raw["probes"][key]
        need(hashes(data["receipts.sha256"])=={k:digest(data[k].encode()) for k in ("run.log","inputs.sha256")},
             "Direct measurements")
        rows = hashes(data["inputs.sha256"])
        actual = {Path(p).name:h for p,h in rows.items()}
        name = single.PROBES[key][0]
        files = ("CMakeLists.txt","fa512.inc","fa512_math.inc","fa512_external.h","fa512_max.inc","fa512_softmax.inc")
        expected = {p:sources["src/desktop/"+p] for p in files} | single.UPSTREAM
        expected[name] = sha(HERE.parents[1]/key/name)
        expected.update({Path(p).name:libraries[p] for p in GGML})
        for k in ("probe","probe.o"):
            expected[k] = rows[str(PROBES/key/k)]
        need(actual==expected and len(actual)==len(rows),"Arithmetic probe inputs")
        need(data["run.log"]==prior["direct"][key]["run.log"],"Clang numerical results "+key)
        logs.extend(data["run.log"].splitlines())
    need(lines[4:]==logs,"Arithmetic transcript")
    print("PASS both arithmetic probes and floating-point status")


def checks(raw, physical):
    joint.verify()
    prior = json.loads(gzip.decompress((HERE.parent/"native.json.gz").read_bytes()))
    sources = single.parent.verify()["sources"] | hashes((HERE.parent/"after.sha256").read_text())
    direct(raw,prior,sources)
    build = raw["clang.log"]
    need(build.startswith("clang version 20.1.2") and build.count("-target x86_64-linux-gnu")==2,"Compiler")
    logs = []
    for mode,name in single.MODES.items():
        wide = mode=="normal"
        data = raw[name]
        graph = data["graph"]
        gcc = json.loads(prior["graphs"][mode])
        link = json.loads(prior["links"][mode])
        obj = data["object"]
        n = 886 if wide else 0
        need(f"PASS {name} evex {n} functions" in build and f"{obj} {ORIGIN}/{name}.o" in build,"EVEX or object")
        need(f"{link['candidate']['desktop-ops.cpp']} /dev/shm/reduce102/src/build/{name}/desktop-ops.cpp" in build,
             "Different generated source")
        need(graph["wide"] is wide and graph["pack"] is True,"Dispatch")
        logs.append(f"{obj}  {GRAPHS}/{name}/desktop-ops.cpp.o")
        for arm in ("previous","candidate"):
            files = graph["links"][arm]["files"]
            for k in sorted(GGML,key=lambda p:("libggml.a","libggml-base.a","libggml-cpu.a").index(Path(p).name)):
                value, = (v for p,v in files.items() if p.endswith("/"+k))
                if arm=="previous" or k!=CPU:
                    need(value==link["control"][k],"Changed reference "+k)
                if arm=="candidate":
                    need(files[str(GRAPHS/name/k)]==value,"Link path")
                    logs.append(f"{value}  {GRAPHS}/{name}/{k}")
        report = StringIO()
        with redirect_stdout(report):
            joint.GRAPH.audit(graph,physical)
        for a,b in zip(graph["cases"],gcc["cases"],strict=True):
            need(a["test"]==b["test"],"Different test")
            for k in ("inputs","outputs","trace"):
                need(a["candidate"][k]==b["candidate"][k],"Different "+k+" in "+a["test"]["name"])
            logs.append(f"PASS {a['test']['name']} {a['test']['values']}")
        logs.extend(report.getvalue().splitlines()*2)
        print(report.getvalue(),end="")
    need(logs==raw["graph.log"].splitlines(),"Graph transcript")
    print("PASS identical Clang and GCC attention results and dispatch")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record",action="store_true")
    mode.add_argument("--compare",action="store_true")
    opts = parser.parse_args()
    if opts.record or opts.compare:
        raw = capture()
        checks(raw,True)
        if opts.record:
            with DEST.open("xb") as f:
                f.write(gzip.compress(encode(raw),mtime=0))
        need(gzip.decompress(DEST.read_bytes())==encode(raw),"Archived bytes")
    else:
        checks(json.loads(gzip.decompress(DEST.read_bytes())),False)
