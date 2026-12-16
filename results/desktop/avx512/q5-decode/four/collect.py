"""Replay mapped Q5_K accuracy checks, both worker paths and all eight rounds."""
import gzip
from io import BytesIO
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
if not (HERE/"gemv.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import gemv
import native
from gemv import need,digest

# Share the original score decoder, build audit, archive of raw
# measurements and table format. The extra include is new in this patch.
base = build.prior("collect.py","da9a33b79c80801eae8a8349107ac40185376c4e6059ef126fb4dc52c6c0822d")
archive = base.archive
archive.TOOLS = ("README.md","gemv.py","test_gemv.py","native.py","check.cpp",
                 "collect.py","test_collect.py","build.py")
CASES = {t+"-"+p:(t,p) for p in ("check","avx2","time") for t in gemv.MODELS}


def verify_tree(commit,before,after,delta):
    # Recreate the entire source tree at the named commit. Apply and undo
    # the exact delta, including the new assembler fragment, in isolation.
    data = sp.check_output(["git","archive","--format=tar",commit,"--",
                            "src","scripts","tests","examples","Makefile","llmcpu.ps1"],cwd=gemv.ROOT)
    with TemporaryDirectory() as work:
        root = Path(work)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            for member in tree:
                if not member.isfile():
                    continue
                path = root/member.name
                need(path.resolve().is_relative_to(root),"Source path")
                path.parent.mkdir(exist_ok=True,parents=True)
                with path.open("xb") as f:
                    f.write(tree.extractfile(member).read())

        def check(files):
            actual = {p.relative_to(root).as_posix():digest(p.read_bytes())
                      for p in root.rglob("*") if p.is_file()}
            need(actual==files,"Unexpected Git source")

        check(before)
        for flags,expected in (([],after),(["--reverse"],before)):
            sp.run(["git","apply","--no-index","--whitespace=error-all",*flags,"-"],
                   input=delta,cwd=root,check=True)
            check(expected)


def manifest(meta,_link,source=None,history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]),"Expected SHA-256 commit")
    commit = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    gemv.identity(pins)
    files = gemv.table(pins)
    server = files.pop(gemv.BINARY)
    need(files.pop(gemv.DRIVER)==digest(Path(gemv.__file__).read_bytes()),"Different driver")
    parent = files|gemv.BEFORE
    del parent[gemv.NEW]
    updated = {k:files[k] for k in gemv.CHANGES}
    for key,table in (("parent",parent),("source",files),("before",gemv.BEFORE),("after",updated)):
        need(gemv.ledger(table)==meta[key+".sha256"],"Changed "+key)
    code = digest(meta["source.sha256"])
    delta = gzip.decompress(meta["release.patch.gz"])
    names = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(names==[f"diff --git a/{k} b/{k}" for k in sorted(updated)],"Different patch targets")
    need(meta["native.log"]==native.expected(),"Native checks")
    base.check_build(meta["build.json"],server,code,digest(delta))
    if source:
        gemv.snapshot(source.resolve(),pins)
        need(build.receipt(source,code,digest(delta))==meta["build.json"],"Changed build")
    if history:
        verify_tree(commit,parent,files,delta)
    return dict(base=commit,server=server,source=code,manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),build=digest(meta["build.json"]))



def name(key,ext):
    return f"gemv301-{key}.{ext}"


def verify_times(doc):
    launches = doc["launches"]
    order = "AB BA BA AB BA AB AB BA".split()
    need(len(launches)==2*len(order),"Expected eight pairs")
    pairs = []
    for i,settings in enumerate(order):
        pair = {}
        for pos,letter in enumerate(settings):
            run = launches[2*i+pos]
            arm = "plain" if letter=="A" else "x4"
            need(run["arm"]==arm and run["pair"]==i+1,"Launch rotation")
            values = pair[arm] = {}
            tasks = ["cache","brief"] if not i%2 else ["brief","cache"]
            need([r["name"] for r in run["rows"]]==["warm",*tasks],"Request order")
            for row in run["rows"][1:]:
                key = row["name"]
                c = row["clock"]
                need(len(c)==(50 if key=="cache" else 66),"Wrong clock count")
                values[key] = dict(first=c[1]-c[0],body=c[-2]-c[1],wall=c[-1]-c[0],
                                   decode=row["predicted_ms"]/1000)
                need(all(0<v and isfinite(v) for v in values[key].values()),"Invalid clocks")
            values["total"] = {k:values["cache"][k]+values["brief"][k] for k in base.METRICS}
        pairs.append(pair)
    for key in base.TASKS:
        for metric in base.METRICS:
            a,b = [[p[arm][key][metric] for p in pairs] for arm in ("plain","x4")]
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            ab,ba = [median(r for r,o in zip(ratios,order,strict=True) if o==group)
                     for group in ("AB","BA")]
            stats = doc["summary"][key][metric]
            expected = dict(plain=median(a),x4=median(b),paired=median(ratios),
                            plain_first=ab,x4_first=ba,overall=sum(a)/sum(b))
            need(stats["wins"]==sum(x>y for x,y in zip(a,b,strict=True))
                 and len(stats["ratios"])==len(ratios)
                 and all(isclose(x,y,rel_tol=1e-12) for x,y in zip(stats["ratios"],ratios))
                 and all(isclose(stats[k],v,rel_tol=1e-12) for k,v in expected.items()),
                 "Clock statistics "+key+" "+metric)


def report(records):
    text = base.report(records).decode()
    need(text.count("mapped Q4_K")==1 and text.count("six A/B times")==sum(k.endswith("-time") for k in records),
         "Earlier report headings changed")
    text = text.replace("mapped Q4_K","mapped Q5_K").replace("six A/B times","eight A/B times")
    return text.replace("AVX2 must leave it at zero.",
        "AVX2 must leave it at zero. These are fixed-length requests with EOS ignored. "
        "The checks include 16 warm-up tokens and 112 measured tokens.").encode()


archive.CASES = base.CASES = CASES
archive.name = base.name = name
base.verify_times = verify_times
archive.manifest,archive.report = manifest,report

if __name__=="__main__":
    base.main(folder=HERE)
