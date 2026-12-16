"""Replay the score patch, both compiler probes and the original wide and restricted graphs."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import subprocess as sp
from tempfile import TemporaryDirectory

import graph
from graph import need
import patch as proposal

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/graph.PATH/"graph.py").is_file())
LINK = graph.BASE.parents[1]/"variants/score107.json"
BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
BEFORE = ("src/desktop/CMakeLists.txt","src/desktop/fa512.inc")
NEW = "src/desktop/fa512_scores.inc"
PATCHES = {"candidate.patch":"1b560b13c2b33036cb490047254cb58826ae12ace12b0a6d453ccfc00eb5c535",
           "release.patch":"46e0523bc384dc0eb8477080c43dc9b48166cc53e8ac31a98451cfb09bb248f5"}
MODES = {"wide":"linux","restricted":"desktop-avx2"}
TOOLS = {"gcc":"g++ (Debian 14.2.0-19) 14.2.0","clang":"clang version 20.1.2"}
LIB = "llama/ggml/src/"
CPU = LIB+"libggml-cpu.a"
FIXED = ("README.md","record.py","verify.py","patch.py","fa512_scores.inc","graph.py","probe.cpp","probe.sh")
DATA = ("candidate.patch.gz","release.patch.gz","after.sha256","native.json.gz","build.json")


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value,indent=2,sort_keys=True)+"\n").encode()


def hashes(text):
    rows = text.splitlines()
    result = {name:h for h,name in (s.split("  ",1) for s in rows)}
    need(len(result)==len(rows) and all(re.fullmatch("[a-f0-9]{64}",h) for h in result.values()),"Digest list")
    return result


def sums():
    return "".join(digest((HERE/k).read_bytes())+"  "+k+"\n" for k in sorted(FIXED+DATA)).encode()


def sources(raw,data,link,history):
    before = raw["originals"]
    parent = hashes((graph.BASE/"after.sha256").read_text())
    need({k:digest(v.encode()) for k,v in before.items()}=={k:parent[k] for k in BEFORE},"Base sources")
    if history:
        def git(*args):
            return sp.check_output(["git","-C",ROOT,*args])
        need(not git("ls-tree",BASE,"--",NEW),"Unexpected scores header")
        for k,v in before.items():
            need(git("show",BASE+":"+k)==v.encode(),"Different base revision file "+k)
    changed = hashes(data["after.sha256"].decode())
    need(set(changed)=={*BEFORE,NEW} and changed==link["changed"],"Source manifest")
    need(link["root"]==BASE and link["patch"]==PATCHES["release.patch"],"Link source version")
    for name,h in PATCHES.items():
        delta = gzip.decompress(data[name+".gz"])
        need(digest(delta)==h and h+"  " in raw["stage.log"],"Patch identity "+name)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"src/desktop").mkdir(parents=True)
            for path,body in before.items():
                (folder/path).write_bytes(body.encode())
            if name=="candidate.patch":
                need(proposal.generate(folder)==delta,"Patch generator output")
            sp.run(["patch","-p1","-F0","--batch","--forward","--no-backup-if-mismatch","-s"],
                   input=delta,cwd=folder,check=True)
            outputs = {str(p.relative_to(folder)):digest(p.read_bytes()) for p in folder.rglob("*") if p.is_file()}
            need(outputs==changed,"Different archive contents "+name)
    need(digest((HERE/"fa512_scores.inc").read_bytes())==changed[NEW],"New kernel")
    need(raw["stage.log"].splitlines()[1:4]==sorted(changed) and raw["stage.log"].endswith("PASS stage\n"),
         "Incomplete source check")
    return changed


def probes(raw,prior,changed):
    # Reuse the exact checked dependencies of the original arithmetic run.
    prior_files = {}
    for row in prior["direct"].values():
        prior_files.update({Path(k).name:h for k,h in hashes(row["inputs.sha256"]).items()})
    shared = ("fa512_math.inc","fa512_external.h","fa512_max.inc","fa512_softmax.inc",
              "ggml-impl.h","ops.cpp","vec.cpp","vec.h",*graph.guard.LIBS)
    expected = {k:prior_files[k] for k in shared}
    expected.update({Path(k).name:h for k,h in changed.items()})
    expected.update({k:digest((HERE/k).read_bytes()) for k in ("probe.cpp","probe.sh")})
    conclusions = re.findall(r"^grep -Fxq '(PASS [^']+)' ",(HERE/"probe.sh").read_text(),re.M)
    wanted = ["PASS disabled selector"]*3+["llmcpu F32 AVX2-FMA",graph.guard.GEMM,graph.SCORES,*conclusions]
    transcript = ["OK"]
    programs = {}
    for key,version in TOOLS.items():
        row = raw["probes"][key]
        need(hashes(row["receipts.sha256"])=={k:digest(row[k].encode()) for k in ("compiler.log","inputs.sha256","run.log")},
             "Direct receipts "+key)
        files = hashes(row["inputs.sha256"])
        actual = {Path(k).name:h for k,h in files.items()}
        products = {k:actual[k] for k in ("probe","probe.o")}
        need(len(files)==len(actual) and actual==expected|products,"Probe inputs "+key)
        need(version in row["compiler.log"] and "-O3 -DNDEBUG -std=c++17" in row["compiler.log"],"Compiler "+key)
        need(len(conclusions)==3 and row["run.log"].splitlines()==wanted,"Arithmetic comparison "+key)
        programs[key] = products
        transcript.extend([*wanted,"PASS "+key+" score probe"])
    need(raw["probe.log"].splitlines()==transcript+["PASS arithmetic"],"Probe transcript")
    return programs


def graphs(raw,prior,link,physical):
    log = raw["compile.log"]
    need(log.endswith("PASS both CPU objects\n"),"Missing compilation")
    inputs = hashes("\n".join(s for s in log.splitlines() if re.match(r"^[a-f0-9]{64}  /",s)))
    need(len(inputs)==10,"Operator inputs")
    builds,transcript,totals = {},[],[]
    for mode,folder in MODES.items():
        wide = mode=="wide"
        root = "/dev/shm/score107/src/build/"+folder+"/"
        prev = json.loads(prior["links"]["normal" if wide else "restricted"])["control"]
        proof = json.loads(raw["graphs"][mode])
        need(proof["wide"] is wide and proof["pack"] is True,"Graph mode")
        stream = StringIO()
        with redirect_stdout(stream):
            graph.audit(proof,physical)
        lines = stream.getvalue().splitlines()
        rows = proof["cases"]
        transcript.extend(f"PASS {r['test']['name']} {r['test']['values']}" for r in rows)
        transcript.extend(lines)
        totals.extend(lines)
        files = proof["links"]["candidate"]["files"]
        for k in graph.guard.LIBS:
            path = root+LIB+k
            need(files[path]==inputs[path] and (LIB+k==CPU or files[path]==prev[LIB+k]),"Graph libraries "+k)
        sites, = re.findall("^"+folder+r" EVEX (\d+)$",log,re.M)
        need((int(sites)>0)==wide,"Instruction encoding")
        obj, = [h for k,h in inputs.items() if k.startswith(root) and k.endswith("/desktop-ops.cpp.o")]
        src = inputs[root+"desktop-ops.cpp"]
        if wide:
            need(link["objects"]["desktop-ops.cpp.o"]["sha256"]==obj and link["generated"]["desktop-ops.cpp"]==src
                 and link["archives"][CPU]["after"]==files[root+CPU],"Server and graph object identity")
        builds[mode] = dict(operator=obj,generated=src,cpu=files[root+CPU],evex=int(sites),pairs=len(rows),
                            values=sum(r["test"]["values"] for r in rows),
                            fused=sum(r["candidate"]["trace"].count(graph.SCORES) for r in rows))
    need(raw["graphs.log"].splitlines()==transcript+totals+["PASS"],"Graph transcript")
    need(builds["wide"]["generated"]==builds["restricted"]["generated"],"Generated sources differ")
    return builds


def inspect(data,history=False,physical=False):
    body = gzip.decompress(data["native.json.gz"])
    raw = json.loads(body)
    link = json.loads(LINK.read_bytes())
    need(link["candidate"]=="score107","Different server variant")
    prior = json.loads(gzip.decompress(graph.pinned("native.json.gz")))
    changed = sources(raw,data,link,history)
    programs = probes(raw,prior,changed)
    builds = graphs(raw,prior,link,physical)
    return dict(base=BASE,patches=PATCHES,changed=changed,records=digest(body),
                link=digest(LINK.read_bytes()),binary=link["products"]["bin/llama-server"],probes=programs,builds=builds)


def verify(history=False):
    need((HERE/"SHA256SUMS").read_bytes()==sums(),"Archive hashes")
    data = {k:(HERE/k).read_bytes() for k in DATA}
    result = inspect(data,history)
    need(data["build.json"]==encode(result),"Build summary")
    return result


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--source",type=Path)
    args = cli.parse_args()
    result = verify(args.history)
    if args.source:
        for name,h in result["changed"].items():
            need(digest((args.source/name).read_bytes())==h,"Changed source "+name)
    print("PASS both patches, GCC and Clang probes and 162 graph pairs",result["binary"])
