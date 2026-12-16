"""Check the original GCC graphs against two generated attention units compiled by Clang."""
import gzip
import json
from argparse import ArgumentParser
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import guard
from relink import GGML, sha, need


def encode(data):
    return (json.dumps(data,indent=2,sort_keys=True)+"\n").encode()


def record(folder):
    root = Path("/dev/shm/clang98-pack-graphs")
    logs = {k:(folder/k).read_text() for k in ("clangpack.log", "clangpack-graphs.log")}
    for b in ("linux","desktop-avx2"):
        proof = json.loads((root/("guard-"+b)/"proof.json").read_bytes())
        guard.audit(proof, True)
        obj = root/b/"desktop-ops.cpp.o"
        need(sha(obj) == sha(Path("/dev/shm/clang98-pack")/(b+".o")), "Changed object")
        logs[b] = dict(graph=proof, object=sha(obj))
    with (HERE/"run.json.gz").open("xb") as f:
        f.write(gzip.compress(encode(logs),mtime=0))


def verify():
    original = json.loads(gzip.decompress((HERE.parent/"native.json.gz").read_bytes()))
    raw = json.loads(gzip.decompress((HERE/"run.json.gz").read_bytes()))
    build = raw["clangpack.log"]
    need(build.startswith("clang version 20.1.2") and build.count("-target x86_64-linux-gnu")==2, "Compiler")
    for b, mode, n in [("linux","normal",740),("desktop-avx2","restricted",0)]:
        data = raw[b]
        graph = data["graph"]
        guard.audit(graph, False)
        need(graph["wide"] == (mode == "normal") and graph["pack"] is True, "Dispatch")
        need(f"PASS {b} evex {n} functions" in build and data["object"]+" /dev/shm/clang98-pack/"+b+".o" in build,
             "Object inspection")
        links = original["links"][mode]
        need(links["candidate"]["desktop-ops.cpp"] in build, "Operator source")
        need(data["object"]+"  /dev/shm/clang98-pack-graphs/"+b+"/desktop-ops.cpp.o" in raw["clangpack-graphs.log"],
             "Replaced object")
        for arm in ("previous","candidate"):
            libs = graph["links"][arm]["files"]
            for path in GGML:
                v, = [h for file,h in libs.items() if file.endswith("/"+path)]
                if arm == "previous":
                    need(links["control"][path] == v, "Control library")
                else:
                    need(v+"  /dev/shm/clang98-pack-graphs/"+b+"/"+path in raw["clangpack-graphs.log"], "Library input")
        for first, second in zip(graph["cases"], original["graphs"][mode]["cases"], strict=True):
            need(first["test"] == second["test"], "Different case")
            for key in ("inputs","outputs"):
                need(first["candidate"][key] == second["candidate"][key], "Different GCC and Clang graph")
    print("PASS matching GCC and Clang graphs in both builds")


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,help="Original logs on the recording machine")
    opts=parser.parse_args()
    if opts.record:
        record(opts.record)
    verify()
