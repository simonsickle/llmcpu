"""Replay both GPT-OSS queue patches and the recorded three-worker fixture offline."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/read-ahead/down/verify.py").is_file())
DOWN = ROOT/"results/desktop/read-ahead/down"
for name,h in (("verify.py","9a896c54824751e1d7b415202db9fd97e5f75b8da7746af959c4302fa4e10478"),
               ("prepare.py","52cbb886c36fdaf369f892f15f989e1433c23352fba522214ad2f246dacbfba0"),
               ("routes.py","fe483df68b2f86b4099145667a8dc8a4292a89a2821f317d5de54e33bf727caf")):
    if sha256((DOWN/name).read_bytes()).hexdigest()!=h:
        raise ValueError("Changed reference "+name)
sys.path.insert(0,str(DOWN))
spec = spec_from_file_location("down_check",DOWN/"verify.py")
down = module_from_spec(spec)
spec.loader.exec_module(down)
sys.path.pop(0)
need,sha = down.need,down.sha

BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
BEFORE = {
    "src/desktop/CMakeLists.txt":"b3a22a337301b900f34e854996ec7f376c4cadcea86a325a4e504cee1ccee2cb",
    "src/desktop/dispatch.cpp":"be2a228058f145aaa2924b2a8de67430b8c3e91a69ff92c95dc26ad7635e3b80",
    "src/desktop/raw_demand.hpp":"d5d437887dd9d573d1edc4c7e06961ebfa236cbc06f96969c5c625a946fa1d2f",
    "src/desktop/rows.h":"7e41d618cf579fd95afcc34735afc131051dfb67b807447057165ac67ae47eb2",
    "src/desktop/weights.cpp":"c3bd78e80f0290fbe736b34b7cf9b31ab3a3982d09a757b1c4abedcba6386767",
}
NEW = "src/desktop/raw_team.hpp"
PATCHES = {"candidate.patch":"527d4095bec030685f507daffc9a985d0cbed78ba76c4204625c2e01c0e6b8ba",
           "release.patch":"d63f373fd328b4844ee8183cce6ef7128a862316213efc5f475212bfa0abf6b8"}
PROGRAMS = {"trace":"703b433204af1d846bddc1ec739aaeb9044f109b0cfc0f643360a789f06525d4",
            "sanitize":"a47a61926716d000e341b173e50ee7805fb716498da80f9a6c1b185aaf196fac"}
LOGS = ("files.sha256","inputs.sha256","compiler.log","outputs.sha256","result.log")
FIXED = ("README.md","verify.py","record.py","patch.py","raw_team.hpp","trace.cpp","trace.sh")
DATA = ("after.sha256","candidate.patch.gz","release.patch.gz","native.json.gz","result.log")


def sums():
    return ledger({name:sha((HERE/name).read_bytes()) for name in (*FIXED,*DATA)})


def ledger(files):
    return "".join(f"{h}  {name}\n" for name,h in sorted(files.items())).encode()


def export(files,root):
    for name,body in files.items():
        path = root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as out:
            out.write(body)


def sources(raw,data,history):
    before = {k:v.encode() for k,v in raw["originals"].items()}
    need(raw["base"]==BASE and {k:sha(v) for k,v in before.items()}==BEFORE,"Original source files")
    if history:
        def git(*args):
            return sp.check_output(["git","-C",ROOT,*args])
        need(not git("ls-tree",BASE,"--",NEW),"Unexpected team header in base")
        for name,body in before.items():
            need(git("show",BASE+":"+name)==body,"Different base commit file "+name)
    patches = {k:gzip.decompress(data[k+".gz"]) for k in PATCHES}
    need({k:sha(v) for k,v in patches.items()}==PATCHES,"Different patch")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        export(before,root)
        sp.run([sys.executable,"-BS",HERE/"patch.py",root,root/"new.patch"],check=True,stdout=sp.PIPE)
        need((root/"new.patch").read_bytes()==patches["candidate.patch"],"Changed patch generator")
    preimages = before | {NEW:b""}
    generated,released = (down.apply_diff(p,preimages) for p in patches.values())
    need(generated.keys()==preimages.keys() and generated==released,"Different staged files")
    need(generated[NEW]==(HERE/"raw_team.hpp").read_bytes(),"Changed queue header")
    need(data["after.sha256"]==ledger({k:sha(v) for k,v in generated.items()}),"Changed file hashes")
    lines = raw["stage.log"].splitlines()
    need(lines[-1]=="PASS source" and lines[-11:-5]==sorted(generated),"Source log")
    for name,h in PATCHES.items():
        need(f"{h}  /workspace/llmcpu/local-runs/slot106/team106/{name}" in lines,"Missing patch identity")
    return generated


def expected():
    # Enumerate the actual page starts for the 23 wide routes. Each
    # plane occurs in both gate/up orders and all three page states.
    rows = down.counts((ROOT/down.TRACE).read_bytes())
    counts = "".join(" ".join(map(str,row))+"\n" for row in rows).encode()
    need(len(rows)==1560 and sha(counts)=="a318a50d5234ab3aeff30f6fd3e39e4d34c022fc407f16ff8b492ea27f06ba3a",
         "Route counts")
    eligible = cases = windows = advice = 0
    for layer,row in enumerate(rows):
        if sum(n>0 for n in row)<16:
            continue
        need(layer<23 and sum(row)==128,"Unexpected eligible layer")
        eligible+=1
        cases+=12
        for first,n in down.spans(row):
            for plane in range(3):
                for skew in (0,4095):
                    start = ((4*layer+plane+1)<<28)+first*down.STRIDE+skew
                    end = start+n*down.STRIDE
                    for addr in range(start-start%down.PAGE,end,down.WINDOW):
                        mixed = (addr//down.PAGE+addr//down.WINDOW)%7<3
                        windows+=6
                        advice+=2*(1+mixed)
    need((eligible,cases,windows,advice)==(23,276,46476,22126),"Different window counts")
    enabled = (f"PASS 1560 routes, {eligible} eligible, {cases} cases, {windows} windows, "
               f"{advice} advised ranges per policy\n"
               "PASS dense and alternating selections, advice failures, malformed inputs and mailbox reuse\n")
    return counts,"PASS disabled\n"*10+enabled*2


def check_fixture(row,files,counts,body,program,fresh=False):
    need(row["result.log"]==body,"Native test transcript")
    need(row["files.sha256"].encode()==ledger({k:sha((HERE/k).read_bytes()) for k in ("trace.cpp","trace.sh")}),
         "Fixture hashes")
    inputs = row["inputs.sha256"].splitlines()
    headers = ("raw_team.hpp","raw_demand.hpp")
    prefix = "/dev/shm/team106/src/src/desktop/"
    if fresh:
        prefix = inputs[0].split("  ",1)[1][:-len(headers[0])]
    sources = [(prefix+k,sha(files["src/desktop/"+k])) for k in headers]
    sources += [(str((DOWN/"routes.py").relative_to(ROOT)),sha((DOWN/"routes.py").read_bytes())),
                (down.TRACE,down.ROUTE_SHA),
                (".deps/llama.cpp/ggml/include/ggml.h","2c37ae7e63c6b1db28891fea892d5001d24c27b9bc13dfad8b487f3909b2ba35"),
                (".deps/llama.cpp/ggml/include/ggml-backend.h","31879e16308b7894f2156d34d0fb4fbf62e919c11799ebe656e5f9b2d2415052")]
    need(inputs==[h+"  "+p for p,h in sources],"Fixture inputs")
    if not fresh:
        need(sha(row["compiler.log"].encode())=="5f6798e87440f1e8b88bf6822c33bebe434f83374640a7f8ba967902ee1ea098",
             "Different compiler")
    outputs = {k:sha(row[k].encode()) for k in LOGS if k!="outputs.sha256"}
    outputs.update(counts=sha(counts),trace=program)
    order = ("files.sha256","inputs.sha256","counts","trace","compiler.log","result.log")
    need(row["outputs.sha256"]=="".join(f"{outputs[k]}  {k}\n" for k in order),"Fixture output hashes")


def verify(data,history=False,fresh=()):
    raw = json.loads(gzip.decompress(data["native.json.gz"]))
    files = sources(raw,data,history)
    counts,body = expected()
    need(raw["counts"].encode()==counts and data["result.log"]==body.encode(),"Fixture data")
    text = "OK\n"+body*2
    for mode,program in PROGRAMS.items():
        check_fixture(raw[mode],files,counts,body,program)
        text+=f"{program}  /dev/shm/team106/{mode}/trace\n"
    need(raw["fixture.log"]==text+"PASS native schedule and sanitizer replay\n","Driver transcript")
    for folder in fresh:
        need((folder/"counts").read_bytes()==counts,"Replay changed count data")
        row = {k:(folder/k).read_bytes().decode() for k in LOGS}
        check_fixture(row,files,counts,body,sha((folder/"trace").read_bytes()),True)
    print("PASS both patches, both native builds, 46,476 probes and 22,126 simulated advice ranges per policy")
    return files


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--unpack",type=Path,help="Write six patched files to a new directory")
    cli.add_argument("--fresh",nargs="+",type=Path,default=[])
    args = cli.parse_args()
    need((HERE/"SHA256SUMS").read_bytes()==sums(),"Native archive changed")
    files = verify({k:(HERE/k).read_bytes() for k in DATA},args.history,args.fresh)
    if args.unpack:
        args.unpack.mkdir()
        export(files,args.unpack)
