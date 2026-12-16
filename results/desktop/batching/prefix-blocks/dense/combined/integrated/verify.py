"""Check the combined prompt, dense queue and selected expert launchers in either application order."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

import link
from link import need, encode, sha, BASE, SERVER, BUILD

HERE = Path(__file__).resolve().parent
PROMPT = BASE/"avx512/prompt-attention/command/rebuild"
DENSE = BASE/"batching/prefix-blocks/dense/combined"
sys.path.insert(0,str(BASE/"kv-wide/four"))
from check import digest, files, hashes, ledger

EDITS = {"scripts/local.py","scripts/batch_prompts.py","tests/test_prefix_blocks.py","tests/test_desktop.py",
         "src/desktop/prefix_blocks.cmake","src/desktop/slot_context.inc","src/desktop/slots.hpp"}
RECORDS = ("README.md","verify.py","link.py","link.json","release.patch.gz","expert.patch.gz",
           "source.sha256","originals.json.gz","dense.sha256","oss.sha256","versions.json")
PROGRAM = BUILD+"/"+SERVER


def apply(data,*patches):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for key,body in data.items():
            (root/key).parent.mkdir(parents=True,exist_ok=True)
            (root/key).write_bytes(body.encode())
        for delta in patches:
            sp.run(["patch","--no-backup-if-mismatch","-p1","-F0","-s","--batch","--forward"],
                   input=delta,check=True,cwd=root)
        return {str(p.relative_to(root)):sha(p) for p in root.rglob("*") if p.is_file()}


def inspect(archive,receipt):
    for directory in (PROMPT,DENSE):
        sp.run([sys.executable,"-BS",directory/"verify.py"],check=True,stdout=sp.DEVNULL)
    start = hashes((PROMPT/"source.sha256").read_text())
    content = json.loads(gzip.decompress(archive["originals.json.gz"]))
    original = content["files"]
    need(set(original)==EDITS and all(digest(v.encode())==start[k] for k,v in original.items()),
         "Starting files")
    delta = gzip.decompress(archive["release.patch.gz"])
    expert = gzip.decompress(archive["expert.patch.gz"])
    queue = gzip.decompress((DENSE/"release.patch.gz").read_bytes())
    part = apply(original,queue)
    final = apply(original,delta)
    need(set(final)==EDITS and final==apply(original,expert,queue)==apply(original,queue,expert),
         "Changes do not commute")
    need({k for k in part if final[k]!=part[k]}=={"tests/test_desktop.py","scripts/local.py"},
         "Expert preset scope")
    all_files = start|final
    need(archive["source.sha256"]==ledger(all_files), "Combined source identity")
    native = link.parents()[1]
    need({k:h for k,h in all_files.items() if k.startswith("src/")}==native,"Server identity")
    programs = {k:h for k,h in all_files.items()
                if (k.startswith("scripts/") and k.endswith(".py") and len(Path(k).parts)==2)
                or (k.startswith("src/desktop/") and len(Path(k).parts)==3)}
    for key,test in (("dense","tests/test_prefix_blocks.py"),("oss","tests/test_desktop.py")):
        need(archive[key+".sha256"]==ledger(programs|{PROGRAM:receipt["binary"],test:final[test]}),
             "Different CLI plan "+key)
    logs = content["logs"]
    need("252 synthetic dense prefix gate checks passed" in logs["stage"] and
         "Exact candidate "+str(len(start))+" "+digest(ledger(start|part)) in logs["stage"],
         "Initial selector gate")
    for k,h in receipt["controls"].items():
        need("PASS "+k+" "+h in logs["relink"],"Control "+k)
    need("PASS combined "+receipt["binary"] in logs["relink"],"Server log")
    need("Ran 393 tests" in logs["coverage"] and "OK (skipped=1)" in logs["coverage"] and
         "PASS test coverage matches the union" in logs["coverage"], "First integration")
    qa = logs["combine"]
    need("Ran 396 tests" in qa and "Windows processor registry" in qa and "OK (skipped=1)" in qa
         and "PASS test coverage matches the union of both parent suites" in qa and
         "PASS combined MoE and dense launcher" in qa and
         "PASS both application orders "+str(len(start))+" "+digest(archive["source.sha256"]) in qa,
         "Launcher checks")
    return dict(binary=receipt["binary"],clean=receipt["controls"]["clean"],parents=receipt["controls"],
                inputs=digest(ledger(start)),source=digest(ledger(all_files)),changed=final,
                patches={"dense":digest(queue),"expert":digest(expert),"combined":digest(delta)})


def seal():
    return ledger({k:sha(HERE/k) for k in RECORDS})


def record(folder,source,parent,receipt):
    # Record only the changed originals and exact command transcripts.
    stage = folder/"all103"
    data = dict(files={k:(parent/k).read_bytes().decode() for k in EDITS},
                logs={k:(folder/(k+".log")).read_bytes().decode() for k in ("stage","relink","coverage","combine")})
    archive = {k:(stage/k).read_bytes() for k in ("source.sha256","dense.sha256","oss.sha256")}
    archive["originals.json.gz"] = gzip.compress(encode(data),mtime=0)
    archive["release.patch.gz"] = gzip.compress((stage/"release.patch").read_bytes(),mtime=0)
    archive["expert.patch.gz"] = gzip.compress((folder.parent/"slot101/oss101-mask/release.patch").read_bytes(),mtime=0)
    need((stage/"tested").is_file() and files(parent)==hashes((PROMPT/"source.sha256").read_text()),
         "Previous preset")
    need(files(source)==hashes(archive["source.sha256"].decode()) and sha(source/PROGRAM)==receipt["binary"],
         "Merged launcher")
    archive["versions.json"] = encode(inspect(archive,receipt))
    need(not any((HERE/k).exists() for k in (*archive,"SHA256SUMS")),"Use an empty archive")
    for k,body in archive.items():
        with (HERE/k).open("xb") as out:
            out.write(body)
    with (HERE/"SHA256SUMS").open("xb") as out:
        out.write(seal())


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record",type=Path,help="Private integration logs from the original host")
    cli.add_argument("--parent",type=Path,help="Unmodified command export for recording")
    cli.add_argument("--build",type=Path,help="Configured tree used for the original link")
    cli.add_argument("--source",type=Path,help="Complete combined launcher export")
    args = cli.parse_args()
    receipt = link.verify(HERE/"link.json",args.build.resolve() if args.build else None)
    if args.record:
        need(args.source and args.parent and args.build,"Original source and link exports required")
        record(args.record,args.source,args.parent,receipt)
    need((HERE/"SHA256SUMS").read_bytes()==seal(),"Archive hashes")
    archive = {k:(HERE/k).read_bytes() for k in RECORDS}
    need(encode(inspect(archive,receipt))==archive["versions.json"],"Build summary")
    if args.source:
        need(files(args.source)==hashes(archive["source.sha256"].decode()) and
             sha(args.source/PROGRAM)==receipt["binary"],"Combined runtime")
    print("PASS identical results in both patch orders and verified merged launcher and server")
