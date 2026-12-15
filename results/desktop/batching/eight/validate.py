"""Verify archived eight-slot CPU evidence and reproduce its tables, offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from protocol import MODELS, paired, require, sha, validate

HERE=Path(__file__).resolve().parent
RAW=HERE/"raw"
FIXED=("raw/version.txt","raw/base.txt","raw/tree.txt","raw/binaries.sha256","raw/window.txt",
       "raw/index.txt","raw/hashes.txt","pilot.patch","source.json","protocol.py","replay.py",
       "audit.py","fixtures.py","validate.py","test_validate.py")


def fingerprint(name,raw):
    return {"file":name,"bytes":len(raw),"sha256":sha256(raw).hexdigest()}


def source_files(root=None,patched=None):
    source=json.loads((HERE/"source.json").read_bytes())
    require((RAW/"base.txt").read_text().strip()==source["base"] and
            (RAW/"tree.txt").read_text().strip()==source["tree"],"Build identities")
    patch=(HERE/"pilot.patch").read_bytes()
    require(sha256(patch).hexdigest()==source["patch_sha256"],"Patch")
    # Git emits a space on each unchanged empty context line. Restore
    # only those markers to verify the exact diff retained at build time.
    raw=b"".join((b" \n" if line==b"\n" else line) for line in patch.splitlines(keepends=True))
    require(sha256(raw).hexdigest()==source["git_patch_sha256"],"Original Git patch")
    require((RAW/"window.txt").read_text()=="window checks passed\n" and
            (RAW/"index.txt").read_text()=="Verified staged bytes of 5 source inputs against eight47\n",
            "Missing build checks")
    require((RAW/"version.txt").read_text().splitlines()==[
        "version: 1.1.1-dev (build 13171, commit 88405c1af)",
        "built with GNU 14.2.0 for Linux x86_64"],"Build version")
    binaries={}
    for row in (RAW/"binaries.sha256").read_text().splitlines():
        match=re.fullmatch(r"([0-9a-f]{64})  build/eight47/(llama-server|check-slot-windows)",row)
        require(match and match[2] not in binaries,"Unexpected binary manifest")
        binaries[match[2]]=match[1]
    require(set(binaries)=={"llama-server","check-slot-windows"},"Missing binary")
    require((RAW/"hashes.txt").read_text().splitlines()==[
        f"build/eight47/{name}: OK" for name in binaries],"Build hash check")
    for name,digest in source["scripts"].items():
        require(sha256((HERE/name).read_bytes()).hexdigest()==digest,"Changed pilot helper "+name)
    if root is not None:
        for group in ("before","helpers"):
            for name,digest in source[group].items():
                require(sha256((root/name).read_bytes()).hexdigest()==digest,"Source mismatch "+name)
    if patched is not None:
        for name,digest in source["after"].items():
            require(sha256((patched/name).read_bytes()).hexdigest()==digest,"Patched source mismatch "+name)
    return binaries


def safe(doc):
    """Permit only the fixed benchmark format in raw publication files."""
    top={"model","weights","forced_avx2","server_sha256","gguf_sha256","cpus","mask",
         "slot_ctx","scenario","requests","steps_base","logit_audit","rounds","summary"}
    arm={"slots","kernels","probe_sha256","eight_graph","output_ids","calls","busy_per_call",
         "refills","rows","different_ids","changed_requests"}
    row={"case","slot","prompt_n","output_n","input_sha256","output_sha256","different_ids"}
    if doc["logit_audit"]:
        arm|={"widths","probe_views","active_refills","different_vectors","different_vectors_same_input"}
        row|={"scores_sha256","different_vectors"}
    else:
        top.add("proof_sha256")
        arm|={"wall_s","ids_s","requests_s"}
        row|={"queue_s","ttft_s","latency_s","completed_s"}
        require(sha(doc["proof_sha256"]),"Unpaired timing")
    require(set(doc)==top,"Unknown report field")
    for group in doc["rounds"]:
        for run in group.values():
            require(set(run)==arm and all(set(item)==row for item in run["rows"]),"Unknown trial field")
            require(all(re.fullmatch(r"llmcpu [A-Za-z0-9_ -]+",op) for op in run["kernels"]),
                    "Unknown dispatch field")


def identity(doc):
    return (doc["model"],doc["weights"],doc["mask"],doc["forced_avx2"])


def inspect(paths,server):
    records={}
    prompts={}
    by_hash={}
    for path in paths:
        raw=path.read_bytes()
        digest=sha256(raw).hexdigest()
        require(re.fullmatch(r"slots8-[a-z0-9-]+\.json",path.name) and path.name not in records and
                digest not in by_hash,"Unexpected or duplicate raw report")
        doc=json.loads(raw)
        safe(doc)
        require(doc["server_sha256"]==server,"Different server")
        ids=validate(doc)
        key=(*identity(doc),doc["scenario"],doc["requests"],doc["steps_base"])
        require(ids==prompts.setdefault(key,ids),"Prompt or answer mismatch across files")
        records[path.name]=(raw,doc)
        by_hash[digest]=path.name
    require(records,"No results")
    matches={}
    for name,(_,doc) in records.items():
        if not doc["logit_audit"]:
            base=by_hash.get(doc["proof_sha256"])
            require(base is not None,"Missing paired score file for "+name)
            paired(records[base][1],doc)
            matches[name]=base
    return records,matches


def invocation(name,doc,proof):
    cmd=["taskset","-c",",".join(map(str,doc["cpus"])),"python3","-B","replay.py",doc["model"],
         "--binary","$SERVER","--weights",doc["weights"],"--scenario",doc["scenario"],
         "--steps",str(doc["steps_base"]),"--rounds",str(len(doc["rounds"]))]
    if doc["scenario"]!="widths":
        cmd+=["--requests",str(doc["requests"])]
    if doc["forced_avx2"]:
        cmd.append("--avx2")
    cmd+=["--scores"] if proof is None else ["--proof","$OUT/"+proof]
    return cmd+["--out","$OUT/"+name]


def manifest(records,matches,binaries):
    reports=[]
    # Score replays come first because timed replays check their results.
    for name in sorted(records,key=lambda name:(name in matches,name)):
        raw,doc=records[name]
        entry=fingerprint("raw/"+name,raw)
        entry.update(model=doc["model"],weights=doc["weights"],gguf_sha256=doc["gguf_sha256"][0],
                     forced_avx2=doc["forced_avx2"],cpus=doc["cpus"],requests=doc["requests"],
                     steps_base=doc["steps_base"],scenario=doc["scenario"],rounds=len(doc["rounds"]),
                     mode="scores" if doc["logit_audit"] else "timing",
                     proof=matches.get(name),replay=invocation(name,doc,matches.get(name)))
        reports.append(entry)
    return dict(executables=binaries,files=[fingerprint(name,(HERE/name).read_bytes()) for name in FIXED],
                reports=reports)


def table(columns,rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in
                     (columns,["---"]+["---:"]*(len(columns)-1),*rows))


def mark(name):
    return f"[{Path(name).stem.removeprefix('slots8-')}](raw/{name})"


def render(records,matches):
    scores=[]
    calls_by_shape=[]
    rates=[]
    delays=[]
    checks=[]
    positions=values=0
    seen={}
    for name,(_,doc) in records.items():
        groups=doc["rounds"]
        active=[g["pool8"] for g in groups]
        desc=mark(name)
        if doc["logit_audit"]:
            wide=doc["summary"]["wide_graphs"]
            seen.setdefault(identity(doc),set()).update(wide)
            n=doc["summary"]["ids_per_arm"]
            count=n*MODELS[doc["model"]][0]
            positions+=n
            values+=count
            rows=sum(int(k)*v for r in active for k,v in r["widths"].items() if int(k)>4)
            eight=sum(r["widths"].get("8",0) for r in active)
            wide_isa=all(any(k.endswith(" AVX-512 VNNI") for k in r["kernels"]) for r in active)
            dispatch="AVX2 controls" if doc["forced_avx2"] else "AVX-512 VNNI" if wide_isa else "Automatic"
            scores.append([desc,doc["model"],dispatch,
                           n,f"{count:,}",", ".join(map(str,wide)),rows,eight])
            prompt_total=sum(r["prompt_n"] for run in active for r in run["rows"])
            calls_by_shape.append([desc,doc["scenario"],prompt_total,
                    *(sum(g[a]["calls"] for g in groups) for a in ("solo","exact","cap4","pool8")),
                    sum(r["active_refills"] for r in active)])
        else:
            stats=doc["summary"]
            def ratestr(arm):
                return f"{stats[arm]['ids_s']:.2f}"
            def gain(arm):
                info=stats["pool8"]["vs_"+arm]
                return f"{info['paired_median']:.3f}× ({info['wins']}/{info['pairs']})"
            rates.append([desc,*(ratestr(a) for a in ("solo","exact","cap4","pool8")),
                          *(gain(a) for a in ("solo","exact","cap4"))])
            def pair(field):
                return " → ".join(f"{stats[a][field]:.3f}" for a in ("exact","pool8"))
            delays.append([desc,pair("wall_s"),pair("ttft_s"),pair("latency_s"),pair("completed_p95_s")])
            visible=sum(r["eight_graph"] for r in active)
            calls=" → ".join(f"{stats[a]['calls']:g}" for a in ("exact","pool8"))
            refills=" → ".join(f"{stats[a]['refills']:g}" for a in ("exact","pool8"))
            checks.append([desc,mark(matches[name]),f"{visible}/{len(groups)}",calls,refills])
    base=(RAW/"base.txt").read_text().strip()
    aliases={"qwen3-0.6b":"Qwen3 0.6B Q8_0","granite-moe":"Granite 3.0 1B A400M Q4_K_M"}
    models=" and ".join(aliases[k] for k in aliases if any(d["model"]==k for _,d in records.values()))
    out=["# Eight independent CPU requests per model",
         "This experiment lets one CPU server process up to eight independent continuations in a single graph. The [pilot patch](pilot.patch) adds two opt-in policies. The normal four-slot setting stays unchanged. We tested "+models+".",
         "## Controls",
         table(["Name","Slots","Maximum rows","Purpose"],[
            ["solo",1,1,"Single-user reference"],
            ["exact",4,4,"Existing ordered policy"],
            ["cap4",8,4,"Eight active clients with four-row arithmetic"],
            ["pool8",8,8,"Eight active clients with wider graphs"]]),
         "The two new settings use an explicit \x60LLMCPU_SLOT_POLICY\x60 value. They require eight separate 256-position contexts with FP16 flash attention and the existing CPU and worker constraints. Each prompt stays in one call. Only adjacent slot IDs can share a one-token continuation graph. The server keeps the original key, value and mask ownership for each slot and applies the same quantized and FP32 projection ordering as the four-slot policy."]
    if rates:
        out.extend(["## End-to-end queue throughput",
            "Rates are median delivered IDs per second. Each gain is the median of paired control queue times divided by the corresponding pool8 time. Counts in parentheses give faster rounds out of all rounds. Values below 1× mean the wider queue took longer.",
            table(["Timing file","solo","exact","cap4","pool8","Vs solo","Vs exact","Vs cap4"],rates),
            "## Latency in seconds",
            "Each cell goes from four-slot exact to pool8. Queue time runs from the initial release barrier to the final completed response. Time to first ID and request latency start at individual submission. Queue completion starts at the common barrier. The first three columns use medians and the last uses nearest-rank p95.",
            table(["Timing file","Queue","First ID","Request latency","Queue completion p95"],delays),
            "## Actual work",
            "The server emits a one-time trace when it accepts an ordered eight-row graph. The marker column counts timed pool8 rounds that reported it. Calls and active refills are medians for exact and pool8. A refill means a new user on a previously occupied slot received a token while another user continued generating.",
            table(["Timing file","Score proof","Eight-row marker","Calls","Active refills"],checks),
            "Every timed trial checks delivered token IDs against its one-user reference and the paired score workload. The two runs can group requests differently as clients finish. Only score runs hash full vectors. All four policies share the same requests in each rotation. A block of four rotations balances the execution positions and every directed pair of consecutive policies. The measurements include prompt evaluation, generation, slot refill and loopback delivery. Startup, tokenization, warmup and reset checks are excluded."])
    out.extend(["## Numerical evidence",
        f"Across all score reports, pool8 matched the one-user output at **{positions:,} positions** and **{values:,} FP32 vocabulary scores**. The counts include repeated settings. The four-slot and capped controls also matched the same reference within each run. Each SHA-256 covers a complete FP32 row before sampling. The checker verifies stream ownership, position, vocabulary width and projection order. The table counts only requests in each workload.",
        table(["Score file","Model","Dispatch","IDs","FP32 scores","Widths above four","IDs in wide graphs","Eight-row calls"],scores),
        "The following call counts include prompt evaluation and exclude warmup and reset probes. Active reuse counts a new prompt in a previously used slot while another user still had a live generation in the server trace. For timings the client also checks actual response timestamps. Fewer calls alone do not establish a speedup.",
        table(["Score file","Scenario","Prompt IDs","solo calls","exact calls","cap4 calls","pool8 calls","Active reuse"],calls_by_shape),
        table(["Model","Layout","Worker mask","Dispatch control","Verified wide shapes"],
              [[model,layout,mask,"AVX2" if avx else "Automatic",", ".join(map(str,sorted(widths)))]
               for (model,layout,mask,avx),widths in sorted(seen.items())]),
        "The steady queue immediately refills free slots. The optional widths diagnostic launches waves of 8, 7, 6 and 5 requests to cover infrequent shapes. Its rate is excluded. No score or timing claim is made for a different checkpoint, CPU, weight layout or worker configuration. Software AVX2 controls run on the same host.",
        "## Workload and reproduction"])
    configs=sorted({(d["requests"],d["scenario"],d["steps_base"],d["weights"],d["mask"],tuple(d["cpus"]))
                    for _,d in records.values()})
    out.extend([table(["Scenario","Requests","Base output length","Weights","Worker mask","Logical CPUs"],
                      [[scenario,n,steps,layout,mask,", ".join(map(str,cpus))] for n,scenario,steps,layout,mask,cpus in configs]),
        "The test uses distinct public prompts and fixed greedy output lengths, with EOS suppressed for equal work. Each arm checks eight warmup prompts and eight reset prompts separately. Different layouts can [change the result](../../weight-layouts.md), so all comparisons use identical weights and settings.",
        "The [manifest](raw-map.json) contains the raw report hashes and replay arguments. The [source identities](source.json) include the local Git base and tree, plus hashes of the five files before and after the patch. Only the empty context lines lose their leading space in the published patch. The validator restores those markers when checking the original Git diff digest. Check the [executable digests](raw/binaries.sha256), [version](raw/version.txt) and [window fixture](raw/window.txt). The runtime uses b13171 with the Linux CPU backend and zero GPU layers. The [public HTTP helper](../../../../tests/slot_replay.py) provides the original sampler, cache checks and loopback client.",
        "Check the archived evidence from this directory without a model.",
        "\x60\x60\x60bash\npython3 -BS validate.py\npython3 -BS fixtures.py\npython3 -BS test_validate.py\n\x60\x60\x60",
        "The pilot targets the historical source at `"+base+"`. Use a separate checkout of that revision with the pinned [b13171 dependency](../../../../DESKTOP.md). Copy this entire report directory into `results/desktop/batching/eight` in that checkout before running these commands from its root. Later revisions may have different slot policies and patch contexts.",
        "\x60\x60\x60bash\nD=results/desktop/batching/eight\npython3 -BS \"$D/validate.py\" --check-source .\ngit apply --check \"$D/pilot.patch\"\ngit apply \"$D/pilot.patch\"\npython3 -BS \"$D/validate.py\" --check-patched .\ncmake -S src/desktop -B build/eight-local -G Ninja -DCMAKE_BUILD_TYPE=Release\ncmake --build build/eight-local --target llama-server\nc++ -std=c++17 tests/slot_windows.cpp -o build/eight-local/check-slot-windows\nbuild/eight-local/check-slot-windows\n\x60\x60\x60",
        "Use the [replay arguments](raw-map.json) from this directory, replacing \x60$SERVER\x60 with the new absolute server path and \x60$OUT\x60 with a fresh local directory. Run score commands before the paired timings. Select CPU IDs available on the test host for both halves. Pass the resulting JSON files to \x60python3 -BS audit.py\x60 for an offline check of your own build. New runs compare their own binary hashes, prompts, outputs and settings."])
    return "\n\n".join(out)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-source",type=Path)
    p.add_argument("--check-patched",type=Path)
    p.add_argument("--source",type=Path,help="Verify original measured reports against the stored copies")
    p.add_argument("--generate",action="store_true",help="Collect new reports from --source into the bundle")
    args=p.parse_args()
    if args.generate and args.source is None:
        p.error("Provide the original directory with --source")
    binaries=source_files(args.check_source,args.check_patched)
    paths=sorted((args.source or RAW).glob("slots8-*.json"))
    records,matches=inspect(paths,binaries["llama-server"])
    for name,(raw,_) in records.items():
        path=RAW/name
        if args.generate and not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        require(raw==path.read_bytes(),"Changed source report "+name)
    require({p.name for p in RAW.glob("*.json")}==set(records),"Stale or missing report")
    data=manifest(records,matches,binaries)
    for name,text in (("raw-map.json",json.dumps(data,indent=2,allow_nan=False,sort_keys=True)+"\n"),
                      ("README.md",render(records,matches))):
        if args.generate:
            (HERE/name).write_text(text,encoding="utf-8")
        require((HERE/name).read_text(encoding="utf-8")==text,"Changed table or raw map "+name)
    print(f"Validated {len(records)} report{'s' if len(records)!=1 else ''} including "
          f"{len(matches)} paired timing run{'s' if len(matches)!=1 else ''}")


if __name__=="__main__":
    main()
