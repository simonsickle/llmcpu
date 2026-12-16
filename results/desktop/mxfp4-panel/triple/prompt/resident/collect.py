"""Replay the GPT-OSS pilot and the follow-up with GGUF file-cache observations."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"resident.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import resident as r
from resident import PILOT, digest, need

TOOLS = ("README.md","collect.py","test_collect.py","resident.py","test_resident.py")
RAW = ("resident.json","resident.log")
MIB = 1<<20

# resident pins every pilot file. Reuse its independent clock checks, build
# verification and history replay without modifying the earlier collector.
old = ModuleType("pilot_archive")
old.__file__ = str(PILOT/"collect.py")
with patch.dict(sys.modules,{"prompt":r.p}),patch.object(sys,"path",[str(PILOT),*sys.path]):
    for name in ("build","native"):
        sys.modules.pop(name,None)
    exec(compile(Path(old.__file__).read_bytes(),old.__file__,"exec"),old.__dict__)


def pair(path):
    need(path.suffix==".json" and not path.name.endswith(".rejected.json"),"Expected a JSON report")
    for ext in (".rejected.json",".trial.rejected.json"):
        reject = path.with_suffix(ext)
        need(not reject.exists() and not reject.is_symlink(),"Rejected capture")
    raw = path.read_bytes()
    need(path.with_suffix(".trial.json").read_bytes()==r.encode(json.loads(raw)["trial"]),
         "Different original timing record")
    return dict(zip(RAW,(raw,path.with_suffix(".log").read_bytes()),strict=True))


def same_work(timing,prior):
    need(timing["config"]==prior["config"] and timing!=prior,"Expected a new run of the pilot workload")
    fields = ("n","pair","place","arm","input_sha256","output_sha256","text_sha256",
              "stop","prompt_n","cached","predicted_n")
    for a,b in zip(timing["rows"],prior["rows"],strict=True):
        need(all(a[k]==b[k] for k in fields),"Different requests or answers")
    return old.independent(timing)


def observations(doc):
    """Inspect both cache snapshots per request and count active-server reads."""
    groups = {}
    samples = []
    for row,probe in zip(doc["trial"]["rows"],doc["observations"],strict=True):
        need(all(row[k]==probe[k] for k in ("arm","pair","place","n")),"Wrong memory sample")
        arm = row["arm"]
        a,b = probe["before"],probe["after"]
        if row["pair"]>=0:
            clock = row["clocks"]
            start = clock["start_ns"]
            need(a["ns"]<start<start+clock["wall_ns"]<b["ns"],"Probe inside request clock")
        key = "Warm-up" if row["pair"]<0 else str(row["n"])+(" A" if arm=="plain" else " B")
        g = groups.setdefault(key,dict(full=0,samples=0,missing=0,majflt=0,read_bytes=0))
        for sample in (a,b):
            pages = sample["resident"]
            need(type(pages) is int and 0<=pages<=r.PAGES,"GGUF page count")
            samples.append(sample)
            g["full"] += int(pages==r.PAGES)
            g["samples"] += 1
            g["missing"] = max(g["missing"],r.PAGES-pages)
        for k in ("majflt","read_bytes"):
            g[k] += b["processes"][arm][k]-a["processes"][arm][k]
    need(len(groups)==5 and all(g["samples"]==12 for g in groups.values()),"Expected 60 probes")
    s = doc["summary"]
    for k in ("majflt","read_bytes"):
        first,last = (samples[i]["processes"] for i in (0,-1))
        need(sum(last[a][k]-first[a][k] for a in old.ARMS)==s[k],"Process counter "+k)
    full = doc["loaded"]==r.PAGES and all(g["missing"]==0 for g in groups.values()) and s["majflt"]==0
    need(s["full"] is full,"Incorrect residency label")
    spans = {}
    for field in ("current","anon","shmem","file"):
        values = [p["cgroup"][field] for p in samples]
        spans[field] = [min(values),max(values)]
    return dict(groups=groups,spans=spans)


def replay(raw):
    need(set(raw)==set(RAW),"Unexpected or missing raw data")
    doc = r.validate(raw[RAW[0]])
    need(raw[RAW[1]]==r.console(doc),"Different console transcript")
    trial = doc["trial"]
    return dict(pilot=r.ARCHIVE,driver=digest(Path(r.__file__).read_bytes()),
                originals={k:digest(v) for k,v in raw.items()},trial=digest(r.encode(trial)),
                first_use=same_work(trial,r.ORIGINAL),summary=trial["summary"],
                budget=doc["budget"],loaded=doc["loaded"],memory=doc["summary"],**observations(doc))


def report(record):
    s = record["memory"]
    status = ("All GGUF pages were present at every sample and neither server recorded a major fault."
              if s["full"] else "The run did not meet the full residency criterion. All pairs are included.")
    b = record["budget"]
    lo,hi = record["spans"]["shmem"]
    lines = ["# GPT-OSS 20B prompt timing with file-cache observations","",
             "[Method](README.md) · [Pilot](../summary.md) · [Statistics](captures.json) · "
             "[Raw observations](raw/resident.json.gz) · [Log](raw/resident.log.gz)","",
             f"**{status}** The loader saw {record['loaded']:,} of {r.PAGES:,} pages after hashing. "
             f"The initial memory budget was {b['available']/MIB:,.1f} MiB against a requirement of "
             f"{b['required']/MIB:,.1f} MiB. Shared memory ranged from {lo/MIB:,.1f} to {hi/MIB:,.1f} MiB "
             f"under a cgroup limit of {b['cgroup']['limit']/MIB:,.1f} MiB. "
             f"The servers recorded {s['majflt']:,} major faults and {s['read_bytes']:,} bytes of storage "
             f"reads between the first and last sample. The entire cgroup recorded {s['cgroup_majflt']:,} major faults. "
             "Snapshots cannot establish what stayed in memory between them.","",
             "A uses the standard mapped path. B enables the three-row AVX-512 VNNI kernel. "
             f"B first reported it at {record['first_use']} prompt tokens. Inputs, generated IDs and text "
             "matched the pilot by digest. Each setting evaluated 6,281 input tokens and generated 120 "
             "tokens across 15 requests, including warm-up. No prompt tokens were reused.","",
             "| Requests | All pages present | Most missing pages | Active major faults | Active reads, bytes |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for key in ("Warm-up","128 A","128 B","767 A","767 B"):
        g = record["groups"][key]
        lines.append(f"| {key} | {g['full']}/{g['samples']} | {g['missing']:,} | "
                     f"{g['majflt']:,} | {g['read_bytes']:,} |")
    lines += ["","## Prompt processing in each run","",
              "Rates divide prompt length by median server prompt time. Each ratio compares A with B "
              "within the same run. The pilot had no page samples. Changes between runs cannot be "
              "attributed to file residency alone.","",
              "| Prompt | Run | A tokens/s | B tokens/s | Paired A/B | B wins | A first | B first |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n in old.LENGTHS:
        for label,source in (("Pilot",r.ORIGINAL["summary"]),("Follow-up",record["summary"])):
            m = source["metrics"][str(n)]["prompt_ms"]
            lines.append(f"| {n} | {label} | {1000*n/m['plain_ms']:.2f} | {1000*n/m['triple_ms']:.2f} | "
                         f"{m['median_ratio']:.4f}× | {m['wins']}/6 | {m['plain_first']:.4f}× | {m['triple_first']:.4f}× |")
    lines += ["","## Follow-up intervals","",
              "Times are medians in milliseconds. Paired A/B is the median of six time ratios. "
              "Values above one favor B. Overall divides the sums of all six times per setting.","",
              "| Prompt | Interval | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n in old.LENGTHS:
        for field,label in old.INTERVALS.items():
            m = record["summary"]["metrics"][str(n)][field]
            lines.append(f"| {n} | {label} | {m['plain_ms']:,.2f} | {m['triple_ms']:,.2f} | "
                         f"{m['median_ratio']:.4f}× | {m['wins']}/6 | {m['plain_first']:.4f}× | "
                         f"{m['triple_first']:.4f}× | {m['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


def generate(folder,packed):
    record = replay({k:gzip.decompress(v) for k,v in packed.items()})
    out = {"captures.json":(json.dumps(record,allow_nan=False,sort_keys=True,indent=2)+"\n").encode(),
           "summary.md":report(record)}
    files = out|{k:(folder/k).read_bytes() for k in TOOLS}|{"raw/"+k+".gz":v for k,v in packed.items()}
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    return out


def archive(folder,add=None,compare=None):
    raw = folder/"raw"
    if add and compare:
        need(pair(add)==pair(compare),"Different original files")
    if add and not raw.exists():
        packed = {k:gzip.compress(v,mtime=0) for k,v in pair(add).items()}
        out = generate(folder,packed)
        need(not any((folder/f).exists() for f in out),"Use a fresh archive")
        raw.mkdir()
        for name,body in (out|{"raw/"+k+".gz":v for k,v in packed.items()}).items():
            with (folder/name).open("xb") as f:
                f.write(body)
    need({p.name for p in raw.iterdir()}=={k+".gz" for k in RAW},"Unexpected raw file")
    packed = {k:(raw/(k+".gz")).read_bytes() for k in RAW}
    for k,v in generate(folder,packed).items():
        need((folder/k).read_bytes()==v,"Changed archive file "+k)
    for path in (add,compare):
        if path:
            need(pair(path)=={k:gzip.decompress(v) for k,v in packed.items()},"Conflicting report")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--preflight",action="store_true")
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--add",type=Path)
    cli.add_argument("--compare",type=Path)
    args = cli.parse_args()
    old.archive.main(["--complete"]+(["--history"] if args.history else []),folder=PILOT)
    if args.preflight:
        need(args.add is None,"Preflight cannot add files")
        if args.compare:
            replay(pair(args.compare))
    else:
        archive(HERE,args.add,args.compare)
    print("PASS pilot and follow-up" if not args.preflight or args.compare else "PASS pilot")


if __name__=="__main__":
    main()
