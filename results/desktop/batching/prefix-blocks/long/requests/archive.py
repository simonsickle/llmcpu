"""Check, extract or append long-context CPU prefix measurements."""
import argparse
from gzip import GzipFile, decompress
from io import BytesIO
import json
from pathlib import Path

import protocol as p
from protocol import need

HERE=Path(__file__).resolve().parent
PINS="50b199aba018be4de147d996183ab26dc5ea342fa6718034a85f983fc5d212f2"
PHASES=("scores","avx2","time")
LABELS={f"long64-{phase}-{ctx}-{alias}":(alias,ctx,phase)
        for alias,contexts in p.CONTEXTS.items() for ctx in contexts for phase in PHASES}
GENERATED=("manifest.json","summary.json","summary.md")
INPUTS=("sources.json","run.py","protocol.py","check.py","test_cli.py","test_records.py",
        "archive.py","test_archive.py","README.md")


def encoded(data):
    return (json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


def pins(repo=None):
    raw=(HERE/"sources.json").read_bytes()
    need(p.sha(raw)==PINS,"Changed study pins")
    sources=p.audit.decode(raw)
    for name,expected in sources["harness"].items():
        need(p.file_sha(HERE/name)==expected,"Changed measurement input "+name)
    need(sources["shared"]==dict(staff=p.STAFF_SHA,audit=p.AUDIT_SHA,**p.audit.SOURCES),
         "Wrong shared files")
    for n,expected in sources["documents"].items():
        need(p.audit.digest([p.documents(int(n)),p.SHORT])==expected,"Wrong prompt fixture")
    if repo:
        need(p.sources(repo)==sources["scripts"],"Wrong scripts in checkout")
    return sources


def command(name):
    alias,ctx,phase=LABELS[name]
    mode={"scores":"--scores","avx2":"--scores --avx2",
          "time":f'--proof "$out/long64-scores-{ctx}-{alias}.json"'}[phase]
    return (f'taskset -c 0,2,4 python3 -BuS "$study/run.py" {alias} --repo "$source" '
            f'--binary "$binary" --ctx {ctx} --binary-sha "$server_sha" {mode} '
            f'--out "$out/{name}.json" > "$out/{name}.log" 2>&1')


def transcript(doc):
    lines=[]
    for i,group in enumerate(doc["rounds"],1):
        for arm,run in group.items():
            hits=[row["cache_n"] for row in run["rows"]]
            lengths=[len(row["ids"]) for row in run["rows"]]
            timing="" if doc["scores"] else f" queue {run['queue_s']:.6f}s"
            lines.append(f"{i} {arm} prompts {lengths} cache {hits}{timing}")
    lines.append("PASS "+json.dumps(p.summarize(doc),separators=(",",":")))
    return ("\n".join(lines)+"\n").encode()


def read_inputs(paths):
    pairs={}
    for path in paths:
        name=path.stem
        need(path.suffix==".json" and name in LABELS and name not in pairs,"Invalid or duplicate filename")
        pairs[name]=path.read_bytes(),path.with_suffix(".log").read_bytes()
    return pairs


def reference_name(alias,ctx):
    return f"long64-scores-{ctx}-{alias}"


def requirements(names,required):
    need(bool(names) and set(names)<=set(LABELS),"Unknown or empty study")
    for name,(alias,ctx,phase) in LABELS.items():
        if phase in required:
            need(name in names,"Missing "+name)
        if name in names:
            need(reference_name(alias,ctx) in names,"Missing normal score proof for "+name)


def inspect(pairs,sources,required=(),binary=None):
    requirements(pairs,required)
    server=binary or sources["server"]
    p.audit.sha(server,"Expected server")
    summaries={}
    baseline={}
    for name,(alias,ctx,phase) in LABELS.items():
        if name not in pairs:
            continue
        raw,log=pairs[name]
        doc=p.audit.decode(raw)
        m=doc["meta"]
        need((m["model"],m["context"],m["avx2"],doc["scores"])==
             (alias,ctx,phase=="avx2",phase!="time"),"Report label and settings disagree for "+name)
        ref=reference_name(alias,ctx)
        proof=pairs[ref][0] if phase=="time" else None
        fresh=p.verify(doc,server,sources["scripts"],proof)
        need(transcript(doc)==log,"Console evidence differs for "+name)
        if phase=="scores":
            baseline[ref]=fresh
        elif phase=="avx2":
            for observed,expected in zip(fresh,baseline[ref],strict=True):
                p.same_result(observed,expected,True,"Cross-ISA "+name)
        summaries[name]=p.summarize(doc)
    return summaries,baseline


def render(summaries):
    lines=["# Long shared prompts on a single CPU slot","",
           "Each score run compares a fresh server, block-enabled recomputation and block reuse. "
           "The three arms matched on every prompt ID, generated ID, response text and pre-sampling "
           "FP32 score digest for the nine requests. Each arm generated 72 IDs. "
           "The [protocol](README.md) describes the directory and boundary controls.","",
           "## Directory questions","","The first three requests ask for different fields of the same directory. "
           "These counts include the initial fill. The baseline recomputes every input token.","",
           "| Score run | Context | Input tokens | Reused | Evaluated with reuse | FP32 values per arm, all nine |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,s in summaries.items():
        alias,ctx,phase=LABELS[name]
        if phase=="time":
            continue
        label=alias+(" AVX2" if phase=="avx2" else " AVX-512 VNNI")
        lines.append(f"| [{label}](raw/{name}.json.gz) | {ctx:,} | {s['inputs']:,} | {s['cached']:,} | "
                     f"{s['evaluated']:,} | {s['fp32_per_arm']:,} |")
    lines+=["","## Boundaries","",
            "The first continuation appends one actual generated ID to the boundary prompt. "
            "The matched answer and the last prompt token are ineligible for reuse. "
            "Repeating the longer prompt makes the full boundary block eligible.","",
            "| Normal build log | Context | Boundary | Short miss | Below | At boundary | Continuation | Repeat | At limit |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,s in summaries.items():
        alias,ctx,phase=LABELS[name]
        if phase=="scores":
            credits=" | ".join(f"{n:,}" for n in s["credits"][3:])
            lines.append(f"| [{alias}](raw/{name}.log) | {ctx:,} | {ctx//2:,} | {credits} |")
    times=[(name,s) for name,s in summaries.items() if LABELS[name][-1]=="time"]
    if times:
        lines+=["","## Three-request queue time","",
                "A recomputes every prompt. B reuses complete blocks. Queue time includes tokenization, "
                "the initial fill, streaming and output handling. Server setup is separate. "
                "Only the normal AVX-512 VNNI configuration is timed. Each value is a median. "
                "Ratios divide A by B within pairs, so a value above one favors reuse.","",
                "| Timing run | Context | A s | B s | Paired ratio | B wins | A first | B first |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name,s in times:
            alias,ctx,_=LABELS[name]
            timing=s["queue_s"]
            lines.append(f"| [{alias}](raw/{name}.json.gz) | {ctx:,} | {timing['recompute']:.3f} | "
                         f"{timing['reuse']:.3f} | {timing['paired']:.3f}× | {timing['wins']}/4 | "
                         f"{timing['recompute_first']:.3f}× | {timing['reuse_first']:.3f}× |")
        lines+=["","### Server setup and first-token latency","",
                "First-token latency starts with the streamed completion request, after tokenization. "
                "Follow-up values summarize the second and third questions within each launch.","",
                "| Timing log | Context | Setup A ms | Setup B ms | Initial A ms | Initial B ms | Follow-up A ms | Follow-up B ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name,s in times:
            alias,ctx,_=LABELS[name]
            metrics=("setup_s","initial_ttft_s","followup_ttft_s")
            values=" | ".join(f"{1000*s[k][arm]:.1f}" for k in metrics for arm in p.ARMS[1:])
            lines.append(f"| [{alias}](raw/{name}.log) | {ctx:,} | {values} |")
    else:
        lines+=["","The stored runs cover correctness only. No timing comparison is included."]
    lines+=["","[All measurements](summary.json) · [Report identities](manifest.json) · [Source pins](sources.json)"]
    return ("\n".join(lines)+"\n").encode()


def generated(stored,pairs,summaries):
    reports={}
    for label in LABELS:
        if label not in pairs:
            continue
        raw,log=pairs[label]
        reports[label]=dict(bytes=len(raw),sha256=p.sha(raw),gzip_sha256=p.sha(stored[label]),
                            log_sha256=p.sha(log),command=command(label))
    manifest=dict(inputs={name:p.file_sha(HERE/name) for name in INPUTS},reports=reports)
    return dict(zip(GENERATED,(encoded(manifest),encoded(summaries),render(summaries)),strict=True))


def read_saved(directory):
    files={f.name for f in directory.iterdir()}
    stored,pairs={},{}
    for label in LABELS:
        data,console=label+".json.gz",label+".log"
        if data not in files:
            continue
        need(console in files,"Missing log for "+label)
        files.remove(data)
        files.remove(console)
        stored[label]=(directory/data).read_bytes()
        need(stored[label][:8]==bytes.fromhex("1f8b080000000000"),"Changed gzip metadata")
        pairs[label]=decompress(stored[label]),(directory/console).read_bytes()
    need(not files,"Unrecognized archive entries")
    return stored,pairs


def check_saved(sources,required=()):
    stored,pairs=read_saved(HERE/"raw")
    summaries,baseline=inspect(pairs,sources,required)
    for name,data in generated(stored,pairs,summaries).items():
        need((HERE/name).read_bytes()==data,"Changed report, measurements or "+name)
    return summaries,baseline,pairs


def packed(raw):
    buf=BytesIO()
    with GzipFile(filename="",fileobj=buf,mode="wb",mtime=0,compresslevel=5) as out:
        out.write(raw)
    result=buf.getvalue()
    need(decompress(result)==raw,"Lossless gzip failure")
    return result


def checksums(members):
    return "".join(f"{p.sha(members[k])}  {k}\n" for k in sorted(members)).encode()


def members(stored,pairs,summaries):
    files={name:(HERE/name).read_bytes() for name in INPUTS}
    files.update(generated(stored,pairs,summaries))
    for name,(raw,log) in pairs.items():
        files["raw/"+name+".json.gz"]=stored[name]
        files["raw/"+name+".log"]=log
    return files


def append(paths,sources,required):
    fresh=read_inputs(paths)
    folder=HERE/"raw"
    sums=HERE/"SHA256SUMS"
    stored,pairs={},{}
    if folder.exists() or sums.exists() or any((HERE/name).exists() for name in GENERATED):
        stored,pairs=read_saved(folder)
        old,_=inspect(pairs,sources)
        prior=members(stored,pairs,old)
        need(sums.read_bytes()==checksums(prior),"Previous archive hashes changed")
        for name in GENERATED:
            need((HERE/name).read_bytes()==prior[name],"Previous "+name+" changed")
    need(all(name not in pairs or pairs[name]==data for name,data in fresh.items()),
         "Cannot replace a previously measured capture")
    new=set(fresh)-set(pairs)
    pairs.update(fresh)
    summaries,_=inspect(pairs,sources,required)
    if new:
        for name in new:
            stored[name]=packed(pairs[name][0])
        files=members(stored,pairs,summaries)
        folder.mkdir(exist_ok=True)
        for name in sorted(new):
            for suffix in (".json.gz",".log"):
                key="raw/"+name+suffix
                with (HERE/key).open("xb") as out:
                    out.write(files[key])
        for name in GENERATED:
            (HERE/name).write_bytes(files[name])
        sums.write_bytes(checksums(files))
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--add",type=Path,nargs="+",help="Append original-server reports and matching logs")
    mode.add_argument("--extract",type=Path,help="Recover exact original JSON and logs in a new directory")
    mode.add_argument("--commands",action="store_true",help="List replay commands for archived runs")
    mode.add_argument("--fresh",type=Path,nargs="+",help="Compare new same-name reports with the archive")
    parser.add_argument("--repo",type=Path,help="Also verify the operator scripts")
    parser.add_argument("--binary-sha",help="New local executable identity for --fresh")
    parser.add_argument("--complete",action="store_true",help="Require scores on all three supported settings")
    parser.add_argument("--require",action="append",choices=PHASES,default=[],
                        help="Require this additional phase on all three settings")
    args=parser.parse_args()
    if bool(args.fresh)!=bool(args.binary_sha):
        parser.error("Supply --fresh and --binary-sha together")
    required=set(args.require)
    if args.complete:
        required.add("scores")
    sources=pins(args.repo)
    if args.add:
        summaries=append(args.add,sources,required)
    else:
        summaries,baseline,pairs=check_saved(sources,required)
    if args.commands:
        for name in summaries:
            print(command(name))
        return
    if args.fresh:
        fresh=read_inputs(args.fresh)
        summaries,new=inspect(fresh,sources,required,args.binary_sha)
        for ref,rows in new.items():
            need(ref in baseline,"No archived reference for "+ref)
            for observed,expected in zip(rows,baseline[ref],strict=True):
                p.same_result(observed,expected,True,"Published reference "+ref)
    if args.extract:
        args.extract.mkdir()
        for name,(raw,log) in pairs.items():
            (args.extract/(name+".json")).write_bytes(raw)
            (args.extract/(name+".log")).write_bytes(log)
    print("PASS",len(summaries),"long-prefix reports,",sum(s.get("fp32_per_arm",0) for s in summaries.values()),
          "FP32 values per proof arm, including repeated settings.")


if __name__=="__main__":
    try:
        main()
    except (OSError,KeyError,TypeError,ValueError,RuntimeError,EOFError,IndexError) as error:
        raise SystemExit("DECLINED archived long-prefix comparison. "+str(error)) from error
