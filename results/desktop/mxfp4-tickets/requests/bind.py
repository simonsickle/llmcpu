"""Bind the local link receipt to a fresh launcher folder."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys


def checks(file, local):
    names={}
    for line in file.read_text().splitlines():
        key,name=line.split("  ",1)
        if not re.fullmatch("[a-f0-9]{64}",key):
            raise ValueError("Bad tool digest")
        p=Path(name)
        if p.parent.resolve()==local.resolve():
            name=p.name
        if name in names or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Duplicate or absolute key")
        names[name]=key
    return dict(sorted(names.items()))


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    binary=Path(sys.argv[1])
    inputs=checks(binary/"inputs.sha256",here)
    outputs=checks(binary/"outputs.sha256",binary)
    if len(inputs)!=29 or set(outputs)!={"llama-server","verify.o"}:
        raise ValueError("Incomplete link receipt")
    for name in ("build.sh","verify.cpp"):
        if inputs[name]!=sha256((here/name).read_bytes()).hexdigest():
            raise ValueError("Changed "+name)
    with (here/"build.json").open("x") as f:
        json.dump(dict(inputs=inputs,outputs=outputs),f,indent=2)
        f.write("\n")
