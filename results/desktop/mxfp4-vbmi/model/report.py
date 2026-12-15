"""Validate every VBMI trial, reconstruct its launch journal and regenerate the tables."""
import argparse
import json
from pathlib import Path
import re

import audit as a
from audit import require
import journal

ROOT=Path(__file__).resolve().parent
SOURCES=("run.py","audit.py","fixtures.py","test_runner.py","test_report.py","journal.py","report.py","protocol.md")
BASE="567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a"
PATCH="b482f51504367bfceeecc19efc606142e07dd88faf534a6f8a08190520027359"
TREE="e7a954a4d7f038c54b8126f4e77eb76f297df4bc4bd15f7da698ab38b3346c8f"
UPSTREAM="88405c1afe4557e6e90e078650d94d61a3a568aa"
STAGES=("step","full","time","history")


def collect(paths,*,live=False):
    """Validate all score arms, execution order and dependencies before producing any tables."""
    docs={}
    files={}
    by_sha={}
    first=None
    for p in sorted(paths,key=lambda path:path.name):
        key=p.stem
        require(p.is_file() and not p.is_symlink() and p.suffix==".json"
                and re.fullmatch("[a-zA-Z0-9_-]+",key) and key not in docs,"Ambiguous report")
        raw=p.read_bytes()
        require(all(v not in raw for v in (b"/workspace/",b"/home/",b"/tmp/",b"127.0.0.1",
                                          b"/dev/shm",b"Bearer ",b"LLAMA_API_KEY")),"Unexpected path or host")
        doc=a.load(p)
        require(doc["case"] in STAGES,"Unknown trial")
        a.check_meta(doc["meta"])
        if first is None:
            first=doc["meta"]
        require(first==doc["meta"],"Separate differing builds, CPU assignments or environments")
        digest=a.digest(raw)
        require(digest not in by_sha,"Duplicate raw trial")
        expected=journal.rebuild(doc,raw)
        log=p.with_name(p.name+".rows")
        if live or log.exists():
            require(log.read_bytes()==expected,"Journal differs for "+p.name)
        by_sha[digest]=key
        docs[key]=doc
        files[key]=dict(case=doc["case"],sha256=digest,bytes=len(raw),
                        journal_sha256=a.digest(expected),journal_bytes=len(expected))
    require(docs,"Missing reports")

    def follow(digest,case):
        require(digest in by_sha and docs[by_sha[digest]]["case"]==case,"Missing "+case+" reference")
        return by_sha[digest]

    def controls(t):
        require(set(t["proofs"])=={"step","full"},"Unexpected control")
        return [docs[follow(t["proofs"][case],case)] for case in ("step","full")]

    histories={}
    for key,doc in docs.items():
        kind=doc["case"]
        if kind in ("step","full"):
            a.score_report(doc)
            require(list(doc["runs"])==list(a.EXACT),"Checker run order")
        elif kind=="time":
            a.timing_report(doc,*controls(doc))
        else:
            require(list(doc["runs"])==list(a.EXACT),"History run order")
            index=follow(doc["timing"],"time")
            t=docs[index]
            a.history_report(doc,t,*controls(t))
            histories.setdefault(index,[]).append(key)
    # Independent checks without a linked timing still share the fixed input.
    steps=[d for d in docs.values() if d["case"]=="step"]
    fulls=[d for d in docs.values() if d["case"]=="full"]
    for s in steps:
        for f in fulls:
            a.proofs(s,f)
    manifest=dict(format=1,base=BASE,tree=TREE,patch_sha256=PATCH,llama_cpp=UPSTREAM,meta=first,raw=files,
                  helpers={name:a.digest((ROOT/name).read_bytes()) for name in SOURCES})
    return docs,manifest,histories


def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in
                     [head,["---"]+["---:"]*(len(head)-1),*rows])


def link(name):
    return f"[{name}](raw/{name}.json)"


def widths(row):
    return " + ".join("x"+str(n) for n in row["trace"]["vbmi_widths"])


def score_tables(docs):
    lines=[]
    for stage in ("step","full","history"):
        for name,d in docs.items():
            if d["case"]!=stage:
                continue
            ref=d["runs"]["upstream"]
            stats=ref["scores"]
            lines.append([link(name),stage,len(ref["prefix"]),stats["positions"],f"{stats['logits']:,}",
                          widths(d["runs"]["candidate"]),stats["logits_sha256"][:16]])
    return ["## Numerical comparisons",
            "Each row compares three processes. The original b13171 checker, the accelerated mapped "
            "control and the same accelerated checker with VBMI enabled must agree on the input IDs, "
            "all greedy winners and SHA-256 of every FP32 score vector. The full stream must also "
            "match the [published independent reference](../../avx512/gpt-oss-20b-layouts.json).",
            table(["Report","Test","Prefix","Scored positions","FP32 values per arm","Observed widths",
                   "Score digest prefix"],lines),
            "A prefix produces only its last output. The step and history checkers compare the "
            "subsequent positions. The full check collects every output of all nine chunks. "
            "Each checked position covers 201,088 scores. These workloads overlap.",
            "x1 and x2 identify one and two activation vectors routed to the same expert. "
            "The runtime logs each selected width once per process. Those markers establish dispatch, "
            "without counting calls. Only the full check requires both widths. Shorter prompts may "
            "exercise x1 alone. Every candidate run must reach x1, and the two controls must "
            "produce no VBMI markers."]


def pair_values(stat,key,fmt=".3f"):
    return " → ".join(format(stat[key][arm],fmt) for arm in a.COMPARE)


def by_arm(stat,key,field="median",fmt=".1f"):
    return " → ".join(format(stat[arm][key][field],fmt) for arm in a.COMPARE)


def gain(stat,key):
    item=stat[key]
    return f"{item['paired']:.3f}× ({item['wins']}/{len(item['ratios'])})"


def costs(rec):
    first,*rest=rec["requests"]
    def mean(key):
        return sum(r[key] for r in rest)/len(rest)
    def delta(key):
        return sum(r["after"][key]-r["before"][key] for r in rest)
    return (f"{rec['setup_s']:.3f}",f"{first['start_s']+first['ttft_s']:.3f}",f"{first['end_s']:.3f}",
            f"{mean('tail_s'):.3f}",f"{mean('wall_s'):.3f}",
            f"{rest[-1]['after']['peak_kib']/1024:.1f}",f"{delta('read_bytes')/2**20:.1f}",delta("major_faults"))


def warm_tables(name,t,history):
    s=t["summary"]
    setup=t["settings"]
    n=setup["rounds"]
    sample=t["diagnostic"]["requests"][0]
    responses=2*n*(1+setup["repeats"])
    confirmed=", ".join(map(link,history)) if history else "Pending"
    lines=[f"## {link(name)}",
           f"The request used {setup['prompt_n']} prompt IDs and {setup['steps']} output IDs. "
           f"The {n} process pairs served {responses} responses including warm-ups. All matched the "
           f"untimed candidate request in the sequence of delivered IDs and the output text hash. "
           f"The ID digest begins with {sample['delivered_sha256'][:16]}. "
           f"Post-prefill replay status is {confirmed}.",
           f"Warm time after the first token gave **{gain(s,'warm_tail_s')}**. "
           f"The whole warm reply gave **{gain(s,'warm_wall_s')}**. "
           f"Median post-first-token throughput in IDs/s was "
           f"**{by_arm(s,'post_first_ids_s',fmt='.2f')}**.",
           "Arrows go from ordinary mapping to the VBMI candidate. Durations and rates are "
           "separate medians. Speedup is the median of control time divided by candidate time "
           "within matched pairs. A value below one means the candidate took longer. Counts "
           "in parentheses give faster candidate pairs. Repeated requests within one process "
           "are averaged before comparison. MAD is median absolute deviation of the ratios."]
    metrics=[("Server ready (s)","setup_s"),("Launch to first ID (s)","launch_ttft_s"),
             ("Launch to first reply (s)","launch_first_s"),("First reply (s)","first_wall_s"),
             ("First reply after first ID (s)","first_tail_s"),("Warm prefill (ms)","warm_prompt_ms"),
             ("Warm first ID (s)","warm_ttft_s"),("Warm prediction (ms)","warm_predicted_ms"),
             ("Warm after first ID (s)","warm_tail_s"),("Whole warm reply (s)","warm_wall_s"),
             ("Process lifetime (s)","process_s")]
    rows=[]
    for label,key in metrics:
        item=s[key]
        ratios=[f"{item[k]:.3f}" if item[k] is not None else "—" for k in ("mapped_first","candidate_first")]
        rows.append([label,pair_values(s,key),gain(s,key),f"{item['mad']:.3f}",*ratios])
    lines.append(table(["Metric","Median","Paired speedup","MAD","Control first","VBMI first"],rows))
    lines.append("The last two columns separate the paired medians by launch order. Startup uses fresh "
                 "processes with uncontrolled file residency. Reading the GGUF for hashing and performing "
                 "the diagnostic pass can warm the page cache.")
    process=[]
    for i,pair in enumerate(t["rounds"],1):
        for arm,r in pair.items():
            arm_name="VBMI" if arm=="candidate" else "Mapped"
            process.append([i,arm_name,widths(r) or "—",*costs(r)])
    lines.append(table(["Pair","Arm","Widths","Ready s","First ID s","First reply s","Warm tail s",
                        "Warm reply s","Peak MiB","Warm reads MiB","Warm major faults"],process))
    lines.append(f"The untimed diagnostic selected {widths(t['diagnostic'])}. First ID and first reply "
                 "in the process table start at launch. Peak denotes the server's largest resident set "
                 "through the last measured request. Warm reads and major faults sum all measured "
                 "repeats within a process. The median resident set was "
                 f"{by_arm(s,'ready_rss_mib')} MiB when ready and {by_arm(s,'final_rss_mib')} MiB after "
                 f"the last request. The maximum recorded peak was {by_arm(s,'peak_mib','maximum')} MiB.")
    return lines


def render(docs,manifest,histories):
    meta=manifest["meta"]
    timings=[(key,doc) for key,doc in docs.items() if doc["case"]=="time"]
    lines=["# GPT-OSS 20B with AVX-512 VBMI",
           "The [experimental patch](../candidate.patch) uses byte permutations to decode the "
           "mapped MXFP4 expert rows when an expert has one or two input vectors. "
           "The control uses the same mapped weights and the same binary with that option off. "
           "Both use the existing AVX-512 VNNI arithmetic. See the [native tests](../README.md) "
           "and [model protocol](protocol.md).",
           f"This run used {meta['host']['cpu']} under Linux, three workers on logical CPUs "
           f"{', '.join(map(str,meta['cpus']))}, and zero GPU layers. No GPU was timed."]
    if timings:
        for name,t in timings:
            lines.extend(warm_tables(name,t,histories.get(name,[])))
    else:
        lines.append("This stage checks numerical equivalence. No warm generation timing is included.")
    lines.extend(score_tables(docs))
    lines.extend(["## Evidence",
                  "The [manifest](manifest.json) binds the raw reports, launch journals, helpers, "
                  "model and executables by SHA-256. The archive keeps the original JSON files. "
                  "A replay rebuilds the launch records in order and checks their digests. "
                  "Generation and history refer to the exact report files they used.",
                  table(["Component","SHA-256"],[[key,digest] for key,digest in meta["sha256"].items()]),
                  "From this directory, run the following offline checks with Python 3.11 or newer.",
                  "~~~bash\npython3 -BS report.py\npython3 -BS fixtures.py\npython3 -BS test_runner.py\n"
                  "python3 -BS test_report.py\n~~~"])
    return "\n\n".join(lines)+"\n"


def evidence(paths,*,live=False):
    docs,manifest,histories=collect(paths,live=live)
    return {"README.md":render(docs,manifest,histories).encode(),
            "manifest.json":(json.dumps(manifest,indent=2,allow_nan=False)+"\n").encode()}


def verify(folder):
    paths=sorted((folder/"raw").glob("*.json"))
    for name,raw in evidence(paths).items():
        require((folder/name).read_bytes()==raw,"Stale "+name)
    for name in SOURCES:
        require((folder/name).read_bytes()==(ROOT/name).read_bytes(),"Helper changed "+name)
    build=folder.parent/"build.json"
    if build.exists():
        meta=a.load(build)
        identities=a.load(folder/"manifest.json")["meta"]["sha256"]
        require(meta["base"]==BASE and meta["tree"]==TREE and meta["llama.cpp"]==UPSTREAM
                and meta["patch_sha256"]==PATCH,"Changed native build")
        require(meta["binaries"]["check-desktop-logits"]==identities["checker"]
                and meta["binaries"]["llama-server"]==identities["server"],"Native build mismatch")
    return paths


def package(folder,add,prior):
    require(not folder.exists(),"Use a fresh destination")
    old=verify(prior) if prior else []
    for path in add:
        raw=path.read_bytes()
        require(path.with_name(path.name+".rows").read_bytes()==journal.rebuild(a.load(path),raw),
                "Launch journal mismatch")
    paths=[*old,*add]
    outputs=evidence(paths)
    folder.mkdir()
    (folder/"raw").mkdir()
    for name in SOURCES:
        (folder/name).write_bytes((ROOT/name).read_bytes())
    for path in paths:
        (folder/"raw"/path.name).write_bytes(path.read_bytes())
    for name,raw in outputs.items():
        (folder/name).write_bytes(raw)
    return verify(folder)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="Create an archive in a fresh directory")
    p.add_argument("--add",type=Path,nargs="+",help="Completed reports with launch journals")
    p.add_argument("--prior",type=Path,help="Extend a verified archive using the same helpers")
    p.add_argument("--patch",type=Path,default=ROOT.parent/"candidate.patch")
    p.add_argument("--check",action="store_true",help="Verify the archive here (default)")
    args=p.parse_args()
    if bool(args.out)!=bool(args.add) or (args.prior and not args.out) or (args.check and args.out):
        p.error("Use --out with --add and optional --prior, or check the existing archive")
    require(a.digest(args.patch.read_bytes())==PATCH,"Candidate patch changed")
    saved=package(args.out,args.add,args.prior) if args.out else verify(ROOT)
    print("Validated",len(saved),"raw reports and journal fingerprints")
    for path in saved:
        print(path.name,a.digest(path.read_bytes()))
