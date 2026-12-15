"""Link a fresh Linux probe, then compare its check runs to the archived Q8 proofs."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

STUDY = Path(__file__).resolve().parent.parent
if sha256((STUDY/"run.py").read_bytes()).hexdigest() != "b29863a9316a6a13730100265815823468d0abae6e0e3f63a2d4648fb030536d":
    raise ValueError("Changed original driver")
sys.path.insert(0,str(STUDY))
import run
from run import digest, hashes, load, need, same

DESKTOP = "16d732493d79e5ccf27426a20f26af883122ba75028c95f53ec258b0e8e67606"
UPSTREAM = "88405c1afe4557e6e90e078650d94d61a3a568aa"
CHECKER = Path("build/upstream/bin/check-desktop-logits")
PROOFS = {
    run.QWEN:"b5e3ac8789ce4d5c23f478228a20d1543f82430a732aeaa9a1fada2467efd523",
    run.OSS:"9084f412e36678a48ecb93ddaa9fe00a8ce0d55e2fb388adb7f4e82d89236899",
}


def original(alias):
    path = STUDY/"raw"/f"q8replica63-{alias}-check.json"
    need(digest(path)==PROOFS[alias],"Changed historical proof")
    doc = run.verify(load(path))
    need(doc["settings"]["model"]==alias and doc["settings"]["check"],"Wrong proof")
    return doc


def desktop(folder):
    # The pinned native subtree is flat, with 119 regular, non-executable blobs.
    def oid(kind,raw):
        return sha256(kind+b" "+str(len(raw)).encode()+b"\0"+raw).digest()
    tree = bytearray()
    for path in sorted(folder.iterdir(), key=lambda p:p.name.encode()):
        need(path.is_file() and not path.is_symlink() and not path.stat().st_mode & 0o111,"Unexpected "+str(path))
        tree += b"100644 "+path.name.encode()+b"\0"+oid(b"blob",path.read_bytes())
    need(oid(b"tree",tree).hex()==DESKTOP,"Desktop source differs from 522acd6")


def inputs():
    desktop(Path("src/desktop"))
    for name,pin in hashes(STUDY/"source.sha256").items():
        need(digest(Path(name))==pin,"Changed source "+name)
    llama = Path(".deps/llama.cpp").resolve()
    def git(*args):
        return subprocess.check_output(["git","-C",str(llama),*args], text=True).strip()
    need(git("rev-parse","HEAD")==UPSTREAM and not git("status","--porcelain","--untracked-files=all"),
         "Use a clean b13171 checkout")
    for name,reference in (("linux","OFF"),("upstream","ON")):
        cache = (Path("build")/name/"CMakeCache.txt").read_text()
        for field in ("CMAKE_BUILD_TYPE:STRING=Release","BUILD_SHARED_LIBS:BOOL=OFF",
                      "GGML_NATIVE:BOOL=OFF","GGML_OPENMP:BOOL=OFF","GGML_CPU_REPACK:BOOL=ON",
                      "LLMCPU_REFERENCE_ONLY:BOOL="+reference,"LLAMA:PATH="+str(llama),
                      "CMAKE_HOME_DIRECTORY:INTERNAL="+str(Path("src/desktop").resolve())):
            need(field in cache.splitlines(),"Unexpected CMake setting "+field)
        need(not re.search(r"(?m)^LLMCPU_(?:PROFILE|TEST_AVX2_ONLY):[^=]+=ON$",cache),"Specialized build")
    archives = {name:digest(Path(name)) for name in hashes(STUDY/"static.sha256")}
    return {"archives":archives,"checker":digest(CHECKER)}


def drivers(local):
    # Never edit the archive. The two pins derive from the new files before linking.
    src = {name:(STUDY/name).read_bytes() for name in run.DRIVERS}
    src["static.sha256"] = "".join(f"{local['archives'][k]}  {k}\n"
                                  for k in hashes(STUDY/"static.sha256")).encode()
    for old,new in ((run.PINS["static.sha256"],sha256(src["static.sha256"]).hexdigest()),
                    (run.UPSTREAM,local["checker"])):
        need(src["run.py"].count(old.encode())==1,"Expected one literal digest")
        src["run.py"] = src["run.py"].replace(old.encode(),new.encode())
    return src


def receipt(work,local):
    linked = work/"probe"
    files = drivers(local)
    for name,raw in files.items():
        need((work/"driver"/name).read_bytes()==raw,"Changed local driver "+name)
    source = {k:sha256(v).hexdigest() for k,v in files.items()}
    guards = run.expected_guards()
    need(hashes(linked/"drivers.sha256")==source and hashes(linked/"guards.sha256")==guards,
         "Driver or guard inventory")
    for name,h in guards.items():
        need(digest(linked/name)==h,"Missing or changed control "+name)
    binary = {"replica":digest(linked/"replica")}
    need(hashes(linked/"binary.sha256")==binary,"Probe changed")
    build = dict(drivers=source,guards=guards,binary=binary,archives=local["archives"])
    return dict(build=build,checker=local["checker"],desktop=DESKTOP,upstream=UPSTREAM)


def link(work):
    for alias in PROOFS:
        original(alias)
    local = inputs()
    work.mkdir()
    (work/"driver").mkdir()
    for name,data in drivers(local).items():
        (work/"driver"/name).write_bytes(data)
    subprocess.run(["bash",work/"driver/build.sh",work/"probe"],check=True,
                   env=dict(PATH=os.environ["PATH"],LC_ALL="C",TMPDIR=os.getenv("TMPDIR","/dev/shm")))
    need(inputs()==local,"Native files changed while linking")
    with (work/"runtime.json").open("x") as output:
        json.dump(receipt(work,local),output,indent=2)
        output.write("\n")


def compare(alias,stamp,doc,console):
    archived = original(alias)
    expected = archived | {"build":stamp["build"],"upstream":archived["upstream"] | {"binary":stamp["checker"]}}
    need(same(doc,expected),"Rebuilt check differs from the archived proof")
    transcript = StringIO()
    with redirect_stdout(transcript):
        run.show(archived)
    need(console==transcript.getvalue().encode(),"Console mismatch")


def check(work,alias,capture):
    original(alias)
    stamp = receipt(work,inputs())
    need(same(load(work/"runtime.json"),stamp),"Local runtime changed since linking")
    target = work/(alias+"-check.json")
    log = target.with_suffix(".log")
    if capture:
        need(not target.exists(),"Use a fresh check output")
        with log.open("xb") as console:
            subprocess.run([sys.executable,"-BuS",work/"driver/run.py","check",alias,
                            "--work",work/"probe","--out",target],stdout=console,stderr=subprocess.STDOUT,
                           env=dict(PATH=os.environ["PATH"],LC_ALL="C"),check=True)
        need(same(receipt(work,inputs()),stamp),"Local runtime changed during capture")
    compare(alias,stamp,load(target),log.read_bytes())
    print("Matched",alias,"against proof",PROOFS[alias])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("link","check","audit"))
    parser.add_argument("work",type=Path)
    parser.add_argument("alias",nargs="?",choices=PROOFS)
    args = parser.parse_args()
    if (args.action=="link") != (args.alias is None):
        parser.error("Only check and audit require a model alias")
    if args.action=="link":
        link(args.work.resolve())
    else:
        check(args.work.resolve(),args.alias,args.action=="check")
