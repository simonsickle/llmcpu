"""Repeat the long-context Qwen3 check with the six-file Windows portability change."""
from hashlib import sha256
from pathlib import Path
from contextlib import contextmanager
import gzip
import json
import runpy
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/long/serve").is_dir())
REF = ROOT/"results/desktop/kv-wide/long/serve"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def pin(path,expected):
    data=path.read_bytes()
    need(sha256(data).hexdigest()==expected,f"Unexpected {path.name}")
    return data


pin(REF/"long.py","1625bae60bd4e0be0b839a76e4be50e7ee422139cda449f0358e9634dff632d0")
pin(REF/"test_long.py","5a1566738632469bbd9dd7c0393b2d587ec67b3461adcce49a5d4c37bf42bb49")
AFTER=pin(HERE/"after.sha256","9a9524ffe3b8cde0ce81c856aed4d4d6f91013edfab1eaec2d5e98a6de3aa9fa")
sys.path.insert(0,str(REF))
import long as protocol
need(Path(protocol.__file__).resolve()==REF/"long.py","Wrong protocol module")
protocol.PINS.update({row[66:]:row[:64] for row in AFTER.decode().splitlines()})
original=protocol.driver


@contextmanager
def driver():
    with original() as (p,serve,bank):
        tools=p.tools
        p.tools=lambda:tools() | {"linked.py":p.digest(Path(__file__))}
        yield p,serve,bank


protocol.driver=driver


def compare(doc):
    raw=gzip.decompress((REF/"raw/long91-3-mapped-check.json.gz").read_bytes())
    need(sha256(raw).hexdigest()=="8c1e86ac6317ec57b43984eb058aff29e6a9625c19186f97cee196bd03ce3d0d",
         "Changed Qwen3 reference")
    old=json.loads(raw)
    for field in ("bank","settings","summary"):
        need(doc[field]==old[field],"Changed "+field)
    for row,prior in zip(doc["rows"],old["rows"],strict=True):
        for field in ("tokens","case","text","input_sha256"):
            need(row[field]==prior[field],"Changed "+field)
    for arm in ("paired","long"):
        a,b=doc["launches"][arm],old["launches"][arm]
        for field in ("exit_status","env","flags","counts","masks"):
            need(a[field]==b[field],"Changed "+arm+" "+field)
        def scores(launch):
            return [x for x in launch["events"] if x.startswith("llmcpu slots scores ")]
        need(len(scores(a))==85 and scores(a)==scores(b),"Changed FP32 digest or token position")
    print("PASS against original long-context build, 85 vectors and 12,914,560 FP32 values per arm")


if __name__=="__main__":
    if sys.argv[1]=="test":
        del sys.argv[1]
        runpy.run_path(str(REF/"test_long.py"),run_name="__main__")
    else:
        need(sys.argv[1] in ("check","audit") and "--proof" not in sys.argv,"Score check only")
        protocol.main()
        compare(json.loads(Path(sys.argv[sys.argv.index("--out")+1]).read_bytes()))
