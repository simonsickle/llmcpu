"""Repeat both JSON-to-Python tests with one worked example per request."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch


BASE = Path("results/desktop/row-forecast/json")
HERE = Path(__file__).resolve()
ORIGINAL = next(d/BASE for d in HERE.parents if (d/BASE/"records.py").is_file())
OLD = (ORIGINAL/"launch.sha256").read_bytes()
if sha256(OLD).hexdigest() != "bc99abcc434d269bcea5018b95ddf869cb56af11161546897309e180f6d5c56c":
    raise ValueError("Changed JSON experiment")
body = (ORIGINAL/"records.py").read_bytes()
if sha256(body).hexdigest() != "bb0f59dec1dbee82699b8aa3fc2f036d48336e3e91cd66e03f9fff3b2ad8e151":
    raise ValueError("Changed JSON driver")
r = ModuleType("records")
r.__file__ = str(ORIGINAL/"records.py")
exec(compile(body,r.__file__,"exec"),r.__dict__)


def question(rows):
    target = "\n".join(f'print("{x["City"]}: {x["Name"]}")' for x in rows)
    source = json.dumps(rows,separators=(",",":"))
    prompt = ("Convert this JSON array into exactly 16 lines of Python code, one print statement "
              "per object in input order. Print the city value, a colon and a space, then the name "
              "value in double quotes. Return only the code, without Markdown. "
              "Include this exact first line and continue for the other 15 objects:\n"
              +target.splitlines()[0]+"\n\n"+source)
    return prompt,None,target,256


# Preserve the two internal case keys for the original replay and rotation.
ALIASES = {"original":"csv","new":"code"}
first = json.loads(r.TASKS["code"][0].split("\n\n")[1])
names = "Alice Ben Chloe David Eva Felix Grace Henry Iris Jack Katie Leo Mila Nathan Oscar Priya".split()
cities = "Boston Cairo Dublin Edinburgh Florence Geneva Hanoi Istanbul Jakarta Kyoto Lisbon Miami Oslo Prague Seattle Vienna".split()
second = [dict(Name=n,City=c) for n,c in zip(names,cities,strict=True)]
r.TASKS.update(csv=question(first),code=question(second))


# The old ledger covers the entire source tree, original driver and executable.
# Bind two more entries to the new driver and exact serialized prompts and answers.
def extra():
    return {"driver/examples.py":r.runner.sha(HERE),"cases/questions.json":r.digest(r.encode(r.TASKS))}


def original(pins):
    files = r.table(pins)
    for key,h in extra().items():
        r.need(files.pop(key,None)==h,"Changed example input "+key)
    old = r.table(OLD)
    r.need(r.BINARY in files and files==old|{r.BINARY:files[r.BINARY]},"Different JSON source or driver")
    return r.ledger(files)


identify,check,make = r.identity,r.snapshot,r.prepare


def identity(pins):
    return dict(identify(original(pins)),launch=r.digest(pins))


def snapshot(source,pins):
    base = original(pins)
    with patch.object(r,"identity",identify):
        check(source,base)
    return identity(pins)


def prepare(source,folder,server):
    with patch.multiple(r,identity=identify,snapshot=check):
        base = make(source,folder,server)
    pins = r.ledger(r.table(base)|extra())
    identity(pins)
    return pins


r.identity,r.snapshot,r.prepare = identity,snapshot,prepare


if __name__=="__main__":
    if "--case" in sys.argv:
        i = sys.argv.index("--case")+1
        if i<len(sys.argv):
            sys.argv[i] = ALIASES.get(sys.argv[i],sys.argv[i])
    r.main()
