"""Replay both proposal patches and verify the native JSON array fixture."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/grammar-qwen.md").is_file())
LINK = ROOT/"results/desktop/avx512/prompt-attention/variants/schema108.json"
BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
SRC = "src/desktop/"
BEFORE = {
    SRC+"CMakeLists.txt":"b3a22a337301b900f34e854996ec7f376c4cadcea86a325a4e504cee1ccee2cb",
    SRC+"row_forecast.hpp":"01f590e524f8a5ca99343c3bdc6a4469b6e249a1fb17207734812f725397cb79",
    SRC+"suffix.cpp":"824ef63b327da4a403a6953777c8507b95d2c141cd12cd5cdb780f35ac5e75c7",
    SRC+"suffix.hpp":"c6492c8914c613d622e28e57576aad931e20dbc8ce41f10a4f2ee26480d8a329",
    SRC+"splice.hpp":"0f19f37eab61a11112ded17c43e0e6435a9decc25e7bbb7e77086f670aa9e94f",
}
PATCHES = {"candidate.patch":"7ce9f037bc52a1055a78da825e6fcb480819e130eb94ad363ae5f6b12a11fdb3",
           "release.patch":"a38420abf38c6c04a34f1b51b02386914316960ec57b4d3b27be3d962c32333c"}
PROGRAMS = {"native":"a9aff96195e879619dde782c36641258ac894f2df82eac8b8f6c7f2d5ad9029b",
            "sanitized":"e72a25d3919a35ad871f36c9552efc2b0a22363bef90f60a9f23ebaa87caed50"}
RESULT = ("PASS independent controls, exact flag values and unsupported combinations\n"
          "PASS exact JSON prefix, first three values, rejection, retry, clipping and request reset\n"
          "PASS 120 aligned budgets, exact tail, suffix recovery and rollback\n")
LOGS = ("inputs.sha256","native.log","sanitized.log","SHA256SUMS")
TOOLS = ("trace.sh","trace.cpp","patch.py")
INPUTS = ("CMakeLists.txt","suffix.hpp","suffix.cpp","splice.hpp","row_forecast.hpp","schema_forecast.hpp")
FIXED = ("README.md","verify.py","record.py","schema_forecast.hpp",*TOOLS)
DATA = ("after.sha256","candidate.patch.gz","release.patch.gz","native.json.gz","result.log")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def ledger(files):
    return "".join(f"{h}  {name}\n" for name,h in sorted(files.items())).encode()


def sums():
    return ledger({k:sha((HERE/k).read_bytes()) for k in (*FIXED,*DATA)})


def export(files,root):
    for name,body in files.items():
        path = root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(body)


def apply(before,patch):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        export(before,root)
        sp.run(["patch","-p1","-F0","--batch","--forward","--no-backup-if-mismatch","-s"],
               cwd=root,input=patch,check=True)
        return {str(p.relative_to(root)):p.read_bytes() for p in root.rglob("*") if p.is_file()}


def sources(raw,data,history):
    before = {k:v.encode() for k,v in raw["originals"].items()}
    need({k:sha(v) for k,v in before.items()}==BEFORE,"Original proposal files")
    new = SRC+"schema_forecast.hpp"
    if history:
        def git(*args):
            return sp.check_output(["git","-C",ROOT,*args])
        need(not git("ls-tree",BASE,"--",new),"Unexpected header in base")
        for k,body in before.items():
            need(git("show",BASE+":"+k)==body,"Different base "+k)
    patches = {k:gzip.decompress(data[k+".gz"]) for k in PATCHES}
    need({k:sha(v) for k,v in patches.items()}==PATCHES,"Changed patch")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        export(before,path)
        sp.run([sys.executable,"-BS",HERE/"patch.py",path,path/"trial.patch"],check=True)
        need((path/"trial.patch").read_bytes()==patches["candidate.patch"],"Changed patch generator")
    files = apply(before,patches["candidate.patch"])
    need(files==apply(before,patches["release.patch"]),"Different staged source")
    need(set(files)=={SRC+k for k in INPUTS} and files[new]==(HERE/"schema_forecast.hpp").read_bytes(),
         "Unexpected fixture source")
    changed = {k:sha(v) for k,v in files.items() if v!=before.get(k)}
    need(len(changed)==4 and ledger(changed)==data["after.sha256"],"Candidate source hashes")
    link = json.loads(LINK.read_bytes())
    need(raw["link_sha256"]==sha(LINK.read_bytes()) and link["root"]==BASE and
         link["candidate"]=="schema108" and link["changed"]==changed and
         link["patch"]==PATCHES["release.patch"],"Different variant")
    stage = raw["stage.log"]
    need(stage.splitlines()[1:5]==sorted(changed) and stage.endswith("PASS source\n"+RESULT*2),
         "Native build transcript")
    for k,h in PATCHES.items():
        need(f"{h}  /workspace/llmcpu/local-runs/slot108/schema108/{k}\n" in stage,"Stage patch "+k)
    return files


def fixture(logs,files,programs):
    need(logs["native.log"]==logs["sanitized.log"]==RESULT,"Fixture output")
    expected = [(k,sha((HERE/k).read_bytes())) for k in TOOLS]
    expected.extend((k,sha(files[SRC+k])) for k in INPUTS)
    actual = [row.split("  ",1) for row in logs["inputs.sha256"].splitlines()]
    need([(Path(p).name,h) for h,p in actual]==expected,"Fixture inputs")
    outputs = {"inputs.sha256":sha(logs["inputs.sha256"].encode()),**programs}
    outputs.update({k+".log":sha(RESULT.encode()) for k in PROGRAMS})
    need(logs["SHA256SUMS"]=="".join(h+"  "+k+"\n" for k,h in outputs.items()),"Build receipts")


def verify(data,history=False,fresh=None):
    raw = json.loads(gzip.decompress(data["native.json.gz"]))
    files = sources(raw,data,history)
    need(data["result.log"]==RESULT.encode(),"Published transcript")
    fixture(raw["logs"],files,PROGRAMS)
    if fresh:
        logs = {k:(fresh/k).read_bytes().decode() for k in LOGS}
        fixture(logs,files,{k:sha((fresh/k).read_bytes()) for k in PROGRAMS})
    print("PASS identical proposal patches, native and sanitized fixtures and 120 aligned budgets")
    return files


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--history",action="store_true")
    parser.add_argument("--fresh",type=Path)
    parser.add_argument("--unpack",type=Path,help="Reconstruct fixture sources in a new directory")
    args = parser.parse_args()
    need((HERE/"SHA256SUMS").read_bytes()==sums(),"Archive hashes")
    files = verify({k:(HERE/k).read_bytes() for k in DATA},args.history,args.fresh)
    if args.unpack:
        args.unpack.mkdir()
        export(files,args.unpack)
