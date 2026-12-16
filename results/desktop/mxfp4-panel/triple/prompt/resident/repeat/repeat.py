"""Compare an additional cache observation against both earlier runs."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0,str(PARENT))

import collect as parent
from resident import digest, need, validate


def load(report):
    data = validate(report)
    return data["trial"],data["summary"]


def supplementary(record,earlier,raw):
    old,old_status = load(earlier)
    new,_ = load(raw)
    need(old_status["full"] is False and earlier!=raw,"The previous repeat must be distinct")
    parent.same_work(new,old)
    need(new["config"]==old["config"] and new["phase"]=="time","Different workload")
    observations = json.loads(raw)["observations"]
    first = observations[0]["before"]
    prior = json.loads(earlier)["observations"]
    need(first["ns"]>prior[-1]["after"]["ns"],"Repeat order")
    primes=[]
    for i in (1,2):
        prime = json.loads((HERE/f"read{i}.json").read_bytes())
        need(prime["sha256"]==new["config"]["model_sha256"],"Different model read")
        need(prime["budget"]==parent.r.budget(prime["budget"]["cgroup"]),"Read budget")
        primes.append(prime)
    need(primes[0]["after"]==primes[1]["before"] and primes[1]["after"]==parent.r.PAGES,
         "Expected a complete second pass")
    summary=parent.report(record).decode().replace(
        "[Pilot](../summary.md)", "[Pilot](../../summary.md) · [First repeat](../summary.md)")
    summary=summary.replace("## Follow-up intervals","## Second repeat intervals")
    s=summary.splitlines()
    header=next(i for i,x in enumerate(s) if x.startswith("| 128 | Pilot |"))
    extra=[]
    for n in parent.old.LENGTHS:
        k=str(n)
        extra.append(next(x for x in s if x.startswith(f"| {n} | Pilot |")))
        v=old["summary"]["metrics"][k]["prompt_ms"]
        extra.append(f"| {n} | First repeat | {1000*n/v['plain_ms']:.2f} | {1000*n/v['triple_ms']:.2f} | "
                     f"{v['median_ratio']:.4f}× | {v['wins']}/6 | {v['plain_first']:.4f}× | {v['triple_first']:.4f}× |")
        extra.append(next(x for x in s if x.startswith(f"| {n} | Follow-up |")).replace("Follow-up","Second repeat"))
    s[header:header+4] = extra
    return ("\n".join(s)+"\n").encode()


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path)
    cli.add_argument("--compare",type=Path)
    args=cli.parse_args()
    parent.archive(PARENT)
    prev=gzip.decompress((PARENT/"raw/resident.json.gz").read_bytes())
    raw_folder=HERE/"raw"
    if args.add:
        pair=parent.pair(args.add)
        parent.replay(pair)
        raw_folder.mkdir()
        for name,content in pair.items():
            with (raw_folder/(name+".gz")).open("xb") as f:
                f.write(gzip.compress(content,mtime=0))
    packed={str(q.relative_to(HERE)):q.read_bytes() for q in raw_folder.iterdir()}
    need(set(packed)=={"raw/"+k+".gz" for k in parent.RAW},"Unexpected capture")
    raw={k:gzip.decompress(packed["raw/"+k+".gz"]) for k in parent.RAW}
    for path in (args.add,args.compare):
        if path:
            need(raw==parent.pair(path),"Different original files")
    record=parent.replay(raw)
    summary=supplementary(record,prev,raw["resident.json"])
    out={"summary.md":summary,
         "captures.json":(json.dumps(record,allow_nan=False,sort_keys=True,indent=2)+"\n").encode()}
    files=out|packed|{name:(HERE/name).read_bytes() for name in ("README.md","repeat.py","read1.json","read2.json")}
    out["SHA256SUMS"]="".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    for key,body in out.items():
        if args.add:
            with (HERE/key).open("xb") as f:f.write(body)
        need((HERE/key).read_bytes()==body,"Different "+key)
    print("PASS three matched workloads and two cache records")


if __name__=="__main__":
    main()
