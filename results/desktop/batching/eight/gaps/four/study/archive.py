"""Verify and import four-slot reports, linked score proofs and exact console logs offline."""
from argparse import ArgumentParser
import gzip
from pathlib import Path
import re

import audit
import paired
import report
import work as w
from work import HERE, equal, need

NATIVE="7d90db774c31f30e55f1ea666db73fe08153dfe9013e44f22eb171b8cdda5774"
AVX2_CHECK="bd6122813060645a46ad79f3a615d873f0ce5afb7a62907afd4d2634ef4c9617"
DRIVERS={
    "audit.py":"4a7f736be9f7c407139a040e217a2683fc9277ddbbce04e9d11b3c8561bed02a",
    "bench.py":"1cf9347eed479c2013de42fbab037e96b1ea503728181eeacb3ceb2dbbb1ea2b",
    "work.py":"e709db81ea3d3e9adca3b148e4ee9ddb00069bef4aec4cdeda8b9d6e124fc32b",
    "paired.py":"bb258a71761c02afc3a9475eb9abe5ccb072c4d9eb6082f71d0f4c05125c1ffd",
}
FILES=(*DRIVERS,"archive.py","report.py","README.md","test_four.py","test_archive.py")
SHORT={"qwen3-0.6b":"q3","granite-moe":"granite"}
RAW=HERE/"raw"


def read(path):
    need(path.is_file() and not path.is_symlink(),"Need a regular file "+str(path))
    return path.read_bytes()


def native(path):
    data=read(path/"build.json")
    need(w.sha(data)==NATIVE,"Expected the fourgap64 native receipt")
    native=w.read(data)
    patch=read(path/"release.patch.gz")
    need(native["tag"]=="fourgap64" and w.sha(patch)==native["patch_gzip_sha256"] and
         w.sha(gzip.decompress(patch))==native["release"],"Different four-slot candidate")
    source={**native["sources"],**{k:h for k,h in native["extra"].items() if k in w.FILES},
            "tests/slot_natural.py":w.HELPERS["tests/slot_natural.py"],"scripts/check_desktop_avx2.py":AVX2_CHECK}
    need(set(source)==set(w.FILES),"Source manifest coverage")
    return native["binary"],source


def label(k):
    need(type(k) is str and re.fullmatch(r"four64-(q3|granite)-(mapped|repack)-(auto|avx2)-(scores|time[46]-(256|512))",k),
         "Wrong report label")
    return k


def contents(k):
    return tuple(gzip.decompress(read(RAW/(label(k)+s))) for s in (".json.gz",".log.gz"))


def line(e):
    prefix=f'{e["ctx"]} {e["arm"]}'
    if "pair" in e:
        values=" ".join(f'{k} {t["wall_ns"]}ns/{t["metrics"]["calls"]}' for k,t in e["intervals"].items())
        return f'{prefix} pair {e["pair"]} {values}'
    m=e["metrics"]
    return f'{prefix} scored {m["tokens"]} prompts {m["prompt"]} calls {m["calls"]}'


def verify(k,body,log,identity,load):
    label(k)
    doc=w.read(body)
    need(w.encode(doc)+b"\n"==body,"Changed report serialization")
    timed=doc["meta"]["format"]=="four64-time-1"
    m=doc["meta"]["profile"] if timed else doc["meta"]
    equal([m["server_sha256"],m["sources"]],identity,"Mixed native build or helpers")
    prefix=f'four64-{SHORT[m["alias"]]}-{m["weights"]}-{m["isa"]}'
    result=dict(kind="time" if timed else "scores",alias=m["alias"],weights=m["weights"],isa=m["isa"],
                sha256=w.sha(body),log_sha256=w.sha(log))
    if timed:
        ctx,pairs=doc["meta"]["ctx"],doc["meta"]["pairs"]
        need(k==f"{prefix}-time{pairs}-{ctx}","Wrong timing profile")
        key=prefix+"-scores"
        raw,_=load(key)
        result.update(proof=key,proof_sha256=w.sha(raw),ctx=ctx,pairs=pairs,stats=paired.verify(body,raw))
    else:
        need(k==prefix+"-scores","Wrong proof profile")
        stats=audit.proof(body)[-1]
        # The one-slot schedule is deterministic. Record hashes separately to
        # report any differences across precision paths without conflating them.
        solo={}
        for e in doc["launches"]:
            if e["arm"]!="solo": continue
            key=str(e["ctx"])
            scores=[x for x in e["trace"] if x.startswith("llmcpu slots scores ")]
            solo[key]={"answers":w.digest(e["waves"]),"scores":w.digest(scores)}
        result.update(stats=stats,solo=solo)
    lines=[line(e) for e in doc["launches"]]+[f"Verified {k}.json {w.sha(body)}"]
    need(log==("\n".join(lines)+"\n").encode(),"Console transcript mismatch")
    return result


def coverage(index,require_scores,complete):
    scores=set()
    clocks=set()
    for k,r in index.items():
        label(k)
        if r["kind"]=="scores":
            scores.add(k)
        else:
            need(index[r["proof"]]["sha256"]==r["proof_sha256"],"Clock did not use this proof")
            clocks.add(k)
    if require_scores or complete:
        want={f"four64-{model}-{mode}-{isa}-scores" for model in SHORT.values()
              for mode in w.WEIGHTS for isa in w.ISAS}
        need(scores==want,"Need both context sizes, models, weight layouts and ISA profiles")
    if complete:
        want={f"four64-{model}-{mode}-auto-time6-{ctx}" for model in SHORT.values()
              for mode in w.WEIGHTS for ctx in w.CONTEXTS}
        need(want<=clocks,"Missing six-pair automatic-dispatch timings")


def generate(index):
    docs={"captures.json":w.encode(index,True)+b"\n","summary.md":report.render(index)}
    expected={label(k)+suffix for k in index for suffix in (".json.gz",".log.gz")}
    need(RAW.is_dir() and not RAW.is_symlink() and {p.name for p in RAW.iterdir()}==expected,"Raw stream inventory")
    all_data={**docs,**{k:read(HERE/k) for k in FILES},**{"raw/"+p:read(RAW/p) for p in expected}}
    docs["SHA256SUMS"]="".join(f"{w.sha(body)}  {k}\n" for k,body in sorted(all_data.items())).encode()
    return docs


def verify_index(index):
    for name,b in generate(index).items(): need(read(HERE/name)==b,"Changed "+name)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,default=HERE.parent)
    p.add_argument("--scores",action="store_true",help="Require all eight proof profiles")
    p.add_argument("--complete",action="store_true",help="Also require six matched timing pairs per layout")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--add",type=Path,nargs="+")
    g.add_argument("--only",nargs="+")
    args=p.parse_args()
    for name,pin in DRIVERS.items(): need(w.sha(read(HERE/name))==pin,"Changed driver "+name)
    identity=native(args.native)
    index={}
    if (HERE/"captures.json").exists():
        index=w.read(read(HERE/"captures.json"))
        verify_index(index)
    if args.add:
        incoming={}
        for p in args.add:
            key=label(p.stem)
            need(p.suffix==".json" and key not in incoming,"Expected unique JSON reports")
            data=read(p),read(p.with_suffix(".log"))
            if key in index: need(contents(key)==data,"Different original capture")
            else: incoming[key]=data
        def load(key):
            return incoming[key] if key in incoming else contents(key)
        index.update({k:verify(k,*data,identity,load) for k,data in incoming.items()})
        coverage(index,args.scores,args.complete)
        RAW.mkdir(exist_ok=True)
        need(not RAW.is_symlink(),"Unexpected raw archive directory")
        for k,data in incoming.items():
            for suffix,body in zip((".json.gz",".log.gz"),data,strict=True):
                compressed=gzip.compress(body,compresslevel=4,mtime=0)
                need(gzip.decompress(compressed)==body,"Lossy archive")
                with (RAW/(k+suffix)).open("xb") as f: f.write(compressed)
        for name,body in generate(index).items():
            need(not (HERE/name).is_symlink(),"Unexpected output path")
            (HERE/name).write_bytes(body)
        verify_index(index)
    else:
        need(index,"Missing indexed captures")
        coverage(index,args.scores,args.complete)
        for k in args.only or index:
            equal(verify(k,*contents(k),identity,contents),index[k],"Changed replay "+k)
    print("Verified",len(index),"indexed reports",len(args.only or args.add or index),"selected")


if __name__=="__main__":
    main()
