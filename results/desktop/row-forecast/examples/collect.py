"""Replay the example-guided Python tasks with the original score and clock checks."""
from pathlib import Path
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"examples.py").is_file():
    sys.path.insert(0,str(HERE.parent/"questions"))
import examples

r = examples.r
BASE = r.ROOT/"results/desktop/row-forecast/json"


def helper(name,sha):
    path = BASE/name
    raw = path.read_bytes()
    r.need(r.digest(raw)==sha,"Changed "+name)
    module = ModuleType("prior_"+path.stem)
    module.__file__ = str(path)
    with patch.object(sys,"path",[str(BASE),*sys.path]),patch.dict(sys.modules,{"records":r}):
        exec(compile(raw,str(path),"exec"),module.__dict__)
    return module


# The two case IDs keep the first experiment's request order. Both now
# request Python. Its collector independently replays the committed score
# digests, text, grades, proposal counts, six launch orders and timings.
prior = helper("collect.py","9bd39da26d470e2e13e383ffe2e568f24215d201fc5f19cfd57e7a0869ded190")
prior.LABELS.update(csv="Original records",code="New records")


def manifest(meta,_link,source=None,history=False):
    original,pins = meta["original.sha256"],meta["launch.sha256"]
    r.need(original==examples.OLD,
           "Different baseline")
    hashes = r.identity(pins)
    extra = {"driver/examples.py":r.digest(Path(examples.__file__).read_bytes()),
             "cases/questions.json":r.digest(r.encode(r.TASKS))}
    r.need(r.table(pins)==r.table(original)|extra,"Different server, source or tasks")
    if source:
        r.snapshot(source.resolve(),pins)
    if history:
        sp.run([sys.executable,"-BS",BASE/"collect.py","--history"],check=True)
    return dict(hashes,original=r.digest(original),questions=extra["cases/questions.json"],
                wrapper=extra["driver/examples.py"])


def name(key,ext):
    return f"examples298-{key}.{ext}"


def report(records):
    title = "# Python statements with one example"
    intro = ("Each request shows the first line and asks for all 16 statements. The strict grade checks "
             "the exact text and order, allows one final newline and requires a natural stop. See the "
             "[earlier trial](../json/summary.md) for the prompt without an example.")
    body = prior.report(records).decode().split("\n\n",2)[2]
    return (title+"\n\n[Method](README.md) · [Statistics](captures.json) · "
            "[Original build](../json/build.json)\n\n"+intro+"\n\n"+body).encode()


archive = prior.archive
archive.TOOLS = ("README.md","examples.py","test_examples.py","collect.py","test_collect.py")
archive.INPUTS = dict(pins="launch.sha256",link="original.sha256")
archive.manifest,archive.report = manifest,report
archive.name = prior.name = name

if __name__=="__main__":
    archive.main(folder=HERE)
