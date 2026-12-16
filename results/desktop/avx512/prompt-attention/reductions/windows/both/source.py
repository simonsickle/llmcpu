"""Reconstruct both softmax experiments and the complete change over the original source."""
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess as sp
import tarfile
from tempfile import TemporaryDirectory

import patch
import final
from graphs import P, need, read

HERE = Path(__file__).resolve().parent
PARENT = P/"reductions/windows/max"
BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
MAXIMUM = "654c654eaf8403f3cd22e583c8bbdd4db3711e9d8aa39eab2043315d7b7ae82d"
FIRST = "8b11c91b768bd12ae88e6966a8045ef44a293075c56a911c1ecea9dbeda5b7a9"
FIRST_OBJ = "507ca2e9553c08b6a358b4916530857ddd94adfe8df772eefab14e444cb31e2f"
RELOCATION = "0000000000001644 IMAGE_REL_AMD64_REL32  __real@00000000ffffffff"
SOFT = "src/desktop/fa512_softmax.inc"
CHANGED = ("src/desktop/CMakeLists.txt","src/desktop/fa512.inc","src/desktop/fa512_external.cpp",
           "src/desktop/fa512_external.h",SOFT)
SRC = Path("/dev/shm/final114/src")
WORK = Path("/dev/shm/final114-proof")


def digest(data):
    return sha256(data).hexdigest()


def ledger(files):
    return "".join(f"{files[k]}  {k}\n" for k in sorted(files)).encode()


def hashes(data):
    entries = [s.split("  ",1) for s in data.splitlines()]
    result = {k:h for h,k in entries}
    need(len(entries)==len(result), "Duplicate file")
    return result


def history(root, base, maximum, trial, accepted, joint, tree):
    """Keep the index and all generated Git objects outside the checkout."""
    data = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","llmcpu.ps1","Makefile"])
    with tarfile.open(fileobj=BytesIO(data)) as tar:
        saved = {f.name:digest(tar.extractfile(f).read()) for f in tar if f.isfile()}
    need(saved==base, "Historical source manifest")
    objects = root/"objects"
    objects.mkdir()
    old = sp.check_output(["git","rev-parse","--path-format=absolute","--git-path","objects"],text=True).strip()
    env = dict(os.environ,GIT_INDEX_FILE=str(root/"index"),GIT_OBJECT_DIRECTORY=str(objects),
               GIT_ALTERNATE_OBJECT_DIRECTORIES=old)
    for parent,delta,expected in ((BASE,maximum,MAXIMUM),(MAXIMUM,trial,FIRST),
                                  (MAXIMUM,accepted,tree),(BASE,joint,tree)):
        sp.run(["git","read-tree",parent],env=env,check=True)
        sp.run(["git","apply","--cached","--whitespace=error-all","-"],input=delta,env=env,check=True)
        need(sp.check_output(["git","write-tree"],env=env,text=True).strip()==expected,"Historical Git tree")


def sources(raw, release, joint, after, historical=False, source=None):
    base = hashes(read(P/"variants/source.sha256",
                       "fadfe908272666e1afbf0cccc92724d5f0e3d61594e508da15176adb518f4177").decode())
    parent = json.loads(gzip.decompress((PARENT/"native.json.gz").read_bytes()))
    maximum = gzip.decompress((PARENT/"release.patch.gz").read_bytes())
    need(digest(maximum)=="85f1b06558e5a8eee6e3aa7a4fed48f5657e381320377ee4e04d2ea09bd8664f",
         "Maximum source change")
    original = parent["before"] | {SOFT:raw["original_softmax"]}
    need(len(base)==351 and set(original)==set(CHANGED) | {"src/desktop/fa512_max.inc"}
         and set(after)==set(CHANGED), "Source scope")
    need(all(digest(v.encode())==base[k] for k,v in original.items()), "Original file content")
    stage = hashes((PARENT/"after.sha256").read_text())
    receipt = raw["source"]
    need(receipt["base"]==MAXIMUM and digest(release)==receipt["release"] and digest(joint)==receipt["all"],
         "Softmax changes")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"src/desktop").mkdir(parents=True)

        def load(files, delta=None):
            for k,v in files.items():
                (root/k).write_bytes(v.encode())
            if delta is not None:
                sp.run(["patch","-p1","-F0","--batch","--forward","--no-backup-if-mismatch","-s"],
                       cwd=root,input=delta,check=True)
            return {k:(root/k).read_bytes().decode() for k in files}

        before = load(original,maximum)
        need(all(digest(v.encode())==(base | stage)[k] for k,v in before.items()), "Maximum parent")
        trial, accepted = patch.render(root), final.render(root)
        need(digest(trial)=="b30c4413a3968e8136798d39c18aa2b1f5b970855ac2969bc93a885a0a60194d"
             and digest(accepted)==receipt["candidate"], "Regenerated change")
        first = load(before,trial)
        need({k:digest(first[k].encode()) for k in CHANGED}==raw["first_after"], "Initial source")
        result = load(before,accepted)
        need(result==load(before,release)==load(original,joint), "Combined and incremental changes")
        need({k for k in result if result[k]!=first[k]}=={"src/desktop/fa512_external.h",SOFT},
             "Unexpected change beyond caller mask")
        need({k:digest(v.encode()) for k,v in result.items() if before[k]!=v}==after, "Final source")
        if historical:
            history(root,base,maximum,trial,accepted,joint,receipt["tree"])
    pins = base | stage | after
    need(digest(ledger(pins))==receipt["manifest"], "Candidate source manifest")
    if source:
        for k,h in pins.items():
            read(source/k,h)
    return pins
