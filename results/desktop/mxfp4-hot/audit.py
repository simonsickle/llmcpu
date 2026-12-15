"""Validate GPT-OSS mapped storage, hot expert counts and complete score rows."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import struct

MODEL = "gpt-oss-20b"
GGUF = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
SIZE = 12_109_566_624
WIDTH = 201_088
# results/desktop/avx512/gpt-oss-20b-layouts.json, independent b13171 build.
FULL_IDS = "828c7cbac0741b618a32c43b0803fd55a6748cd73b84d4bf95d7e13995ec8578"
GOLD = {
    "mapped": ("4d5608ff820ad1d26f0db007e93a5470de1c6b482c5309a6b09a8164dbce49c0",
               "64d064938733a3c8452177aaab26fbe30e44c47bd6330bb1d6ccef204fcc56c9"),
}
CHUNKS = [1, 3, 4, 7, 8, 17, 32, 128, 256]
PLAN = {"full": CHUNKS, "step": [32]+[1]*16}
EXACT = ("upstream", "mapped", "candidate")
COMPARE = EXACT[1:]
UPSTREAM = "llmcpu checker upstream b13171"
ROW_MAJOR = "llmcpu checker repack disabled"
MX = "llmcpu MXFP4"
AVX = " AVX-512 VNNI"
RAW = MX + " rows" + AVX
Q8 = "llmcpu Q8_0 rows" + AVX
GREEDY = "llmcpu greedy AVX2"
SKIP = "llmcpu gpt-oss partial rollback, no probe"
DISPATCH = "LLMCPU_MX_CACHE=2 LLMCPU_MX_CACHE_MIN=4"
RESERVE = MX+" hot slots=2 min=4 matrices=72 bytes=634521600"
CONVERT = MX+" hot convert"+AVX+" rows=64"
REUSE = MX+" hot reuse"+AVX+" rows=64"
STATS = re.compile(r"llmcpu MXFP4 hot observations=(\d+) admitted=(\d+) built=(\d+) reused=(\d+) busy=(\d+)")
BUFFERS = re.compile(r"\b(CPU\w*)\s+model buffer size\s*=\s*([0-9]+\.[0-9]+) MiB")
COUNTERS = ("major_faults", "minor_faults", "read_bytes")
MEMORY = ("rss_kib","peak_kib","anon_kib","file_kib","swap_kib")
GUEST = ("memory_max", "cpu_max", "page_bytes", "cpu")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def sha(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value)


def ids_hash(ids):
    return digest(struct.pack(f"<{len(ids)}i",*ids))


def tokens(seq, n):
    return isinstance(seq,list) and len(seq)==n and all(type(t) is int and 0<=t<WIDTH for t in seq)


def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "Duplicate field " + key)
        out[key] = value
    return out


def load(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique,
                      parse_constant=lambda x: require(False,"Nonfinite JSON value"))


def counts(lines):
    stats=[STATS.fullmatch(s) for s in lines if STATS.fullmatch(s)]
    require(len(stats)<=1,"Repeated model counter output")
    return list(map(int,stats[0].groups())) if stats else []


def check_trace(trace, arm, plan, *, server_graphs=False):
    checking = plan is not None and not server_graphs
    candidate = arm=="candidate"
    require(arm in EXACT and trace["repack_mib"]==[] and trace["cpu_mib"]==11536.18,
            "Expected the complete CPU_Mapped model")
    lines = trace["markers"]
    require(isinstance(lines,list) and lines==sorted(lines),"Trace order")
    expected = [ROW_MAJOR] if checking else [GREEDY,SKIP]
    expected.extend([UPSTREAM] if arm=="upstream" else [MX+" AVX-VNNI",Q8,RAW])
    if candidate:
        expected.append(RESERVE)
        if plan!=CHUNKS:
            expected.extend((CONVERT,REUSE))
    require([s for s in lines if not STATS.fullmatch(s)]==sorted(expected),
            f"Wrong CPU kernels, cache state or startup mode on {arm}: {lines}")
    actual=counts(lines)
    require(actual==trace["counts"],"Counter record mismatch")
    require(bool(actual)==(candidate and plan is not None),"Counter launch policy")
    if not actual:
        return
    seen,slots,built,reused,busy=actual
    # The full-score checker only submits one singleton. For prefix checks
    # b13171 crops the final FFN to one column, then decodes one at a time.
    if plan==CHUNKS:
        require(actual==[72,0,0,0,0],"Unexpected prefill conversion")
    else:
        require(plan[0] in (32,128) and plan[1:]==[1]*(len(plan)-1),"Observation schedule")
        require(seen==72*(len(plan)-1)+3,"Singleton graph count")
        require(0<slots<=144 and built==45*slots and not busy,"Duplicate or lost conversion")
        require(0<reused and reused%45==0 and reused+built<=90*seen,"Cache hit count")


def trace(lines, arm, plan=None, *, server_graphs=False):
    lines = [s.strip() for s in lines]
    for s in lines:
        require(not any(t in s.lower() for t in ("failed to set affinity", "not enough set bits",
                "threadpool create failed", "using device cuda", "gpu model buffer size", "llmcpu slots ",
                "llmcpu verified batch", "llmcpu bounded greedy", "llmcpu raw gguf demand",
                "llmcpu enabled gguf expert streaming", "llmcpu mapped ")), "Unexpected backend or mode")
    buffers = BUFFERS.findall("\n".join(lines))
    require(buffers and not any("model buffer size" in s and not BUFFERS.search(s) for s in lines),
            "Missing model buffer or non-CPU weights")
    cpu = [float(v) for k,v in buffers if k!="CPU_REPACK"]
    repack = [float(v) for k,v in buffers if k=="CPU_REPACK"]
    require(all(k=="CPU_Mapped" for k,_ in buffers),"Expected mmap-backed weights only")
    marks=[s for s in lines if s.startswith(("llmcpu checker ",MX)) or s in (GREEDY,Q8,SKIP)
           or s.endswith(" rollback, no probe")]
    result = dict(markers=sorted(marks),counts=counts(marks),
                  cpu_mib=round(sum(cpu),2), repack_mib=sorted(repack))
    check_trace(result,arm,plan,server_graphs=server_graphs)
    return result


def check_meta(meta):
    hashes = meta["sha256"]
    require(meta["model"]==MODEL and meta["bytes"]==SIZE and hashes["model"]==GGUF,"Pinned 20B GGUF")
    require(set(hashes)=={"checker","reference","server","model"} and all(map(sha,hashes.values()))
            and len(set(hashes.values()))==4,"Binary identities")
    cpus = meta["cpus"]
    require(len(cpus)==3 and cpus==sorted(set(cpus)) and all(type(c) is int and 0<=c<512 for c in cpus),
            "Three distinct guest CPUs required")
    require(meta["mask"]==hex(sum(1<<c for c in cpus)) and meta["threads"]==3 and meta["gpu_layers"]==0,
            "Worker or GPU settings")
    host = meta["host"]
    require(set(host)==set(GUEST) and host["page_bytes"]>=4096 and host["cpu"],"Host description")
    require(meta["format"]==3 and meta["dispatch"]==DISPATCH,"Dispatch version")


def row_check(row, case, arm, plan):
    scores = row["scores"]
    check_trace(row["trace"],arm,plan)
    n = sum(plan) if case=="full" else len(plan)-1
    prefix = [] if case=="full" else plan[:1]
    require(tokens(row["prefix"],sum(prefix)) and tokens(row["inputs"],n) and tokens(row["winners"],n),
            "Invalid checker IDs")
    require(scores["width"]==WIDTH and scores["positions"]==n and scores["logits"]==n*WIDTH,
            "Missing score vectors")
    require(scores["input_sha256"]==ids_hash(row["inputs"]) and
            scores["top_sha256"]==ids_hash(row["winners"]) and sha(scores["logits_sha256"]),
            "Invalid score fingerprint")
    require(len(row["rows"])==n and all(map(sha,row["rows"])),"Per-position score digests")
    if case=="full":
        gold = GOLD["mapped"]
        require(scores["input_sha256"]==FULL_IDS and
                (scores["top_sha256"],scores["logits_sha256"])==gold,
                "Different full result from published b13171 mapped")
    require(math.isfinite(row["elapsed_s"]) and row["elapsed_s"]>0,"Probe duration")


def score_report(doc):
    check_meta(doc["meta"])
    case = doc["case"]
    plan = doc["plan"]
    if case=="history":
        require(plan and plan[0] in (32,128) and len(plan) in (8,16,32,64,128,256) and plan[1:]==[1]*(len(plan)-1),
                "Bad history schedule")
    else:
        require(case in PLAN and plan==PLAN[case],"Bad score schedule")
    runs = doc["runs"]
    require(set(runs)==set(EXACT),
            "Missing score arm")
    gold = runs["upstream"]
    for arm,row in runs.items():
        row_check(row,case,arm,plan)
        same = ("prefix","inputs","winners","scores","rows")
        for k in same:
            if row[k]!=gold[k]:
                i=next((j for j,(a,b) in enumerate(zip(row[k],gold[k])) if a!=b),None) if k=="rows" else None
                raise ValueError(f"{case} {arm} differs from b13171 in {k}"+(f" at {i}" if i is not None else ""))
    return gold


def proofs(step,full):
    s, f = score_report(step),score_report(full)
    require(step["case"]=="step" and full["case"]=="full" and step["meta"]==full["meta"],
            "Both checker studies must use the same binaries, host and model")
    require(s["prefix"]+s["inputs"]==f["inputs"][:48],"Prefix/step verification input differs")
    return f["inputs"]


def order(i):
    return COMPARE if i%2==0 else COMPARE[::-1]


def snapshot(sample):
    require(set(sample)==set(COUNTERS+MEMORY) and all(type(x) is int and x>=0 for x in sample.values()),
            "Memory and process counters")
    require(0<sample["rss_kib"]<=sample["peak_kib"] and sample["anon_kib"]<=sample["rss_kib"]
            and sample["file_kib"]<=sample["rss_kib"],"RSS accounting")


def trial_check(item,steps,prompt_n):
    require(tokens(item["ids"],steps) and item["delivered_sha256"]==ids_hash(item["ids"]) and
            sha(item["text_sha256"]),"Stream and delivery trace disagree")
    require(item["cache_n"]==item["draft_n"]==0 and item["predicted_n"]==steps and
            item["prompt_n"]==prompt_n,"Expected fixed work without prompt reuse or drafts")
    for k in ("wall_s","ttft_s","prompt_ms","predicted_ms","end_s","tail_s"):
        require(math.isfinite(item[k]) and item[k]>0,"Bad duration")
    require(item["ttft_s"]<item["wall_s"] and item["tail_s"]==item["wall_s"]-item["ttft_s"],
            "Bad first-to-last interval")
    require(0<item["start_s"]<item["end_s"] and item["end_s"]-item["start_s"]>=item["wall_s"]-1e-6,
            "Bad launch clock")
    snapshot(item["before"])
    snapshot(item["after"])
    require(all(item["after"][k]>=item["before"][k] for k in COUNTERS),"Counters reset")


def server_plan(settings):
    # The first delivered ID comes from prefill, then one graph per remaining ID.
    return [settings["prompt_n"]]+[1]*(settings["steps"]-1)


def launch_check(run,arm,settings,*,inspect=False):
    check_trace(run["trace"],arm,server_plan(settings) if inspect else None,server_graphs=inspect)
    require(run["weights"]=="mapped","Wrong weight mode")
    require(0<run["setup_s"]<=run["requests"][0]["start_s"],"Bad setup timing")
    require(len(run["requests"])==(1 if inspect else 1+settings["repeats"]),"Missing warmup or repeat")
    require(0<=run["resident_pages"]<=math.ceil(SIZE/settings["page_bytes"]),"Residency count")
    prev = run["setup_s"]
    answer = None
    for i,item in enumerate(run["requests"]):
        trial_check(item,settings["steps"],settings["prompt_n"])
        require(item["start_s"]>=prev and item["index"]==i,"Unexpected request order")
        prev = item["end_s"]
        current = item["ids"],item["text_sha256"]
        if i==0:
            answer = current
        require(answer==current,"Warm reply changed")
    require(run["process_s"]>=prev,"Shutdown cost missing")
    return answer


def paired(a,b):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    mid = median(ratios)
    return dict(mapped=median(a),candidate=median(b),paired=mid,
                mad=median(abs(v-mid) for v in ratios),wins=sum(v>1. for v in ratios),
                ratios=ratios, mapped_first=median(ratios[::2]),
                candidate_first=median(ratios[1::2]) if len(ratios)>1 else None)


def summary(doc):
    groups = doc["rounds"]
    def measure(run):
        first, *warm = run["requests"]
        n = len(warm)
        value = dict(setup_s=run["setup_s"],launch_first_s=first["end_s"],
                     launch_ttft_s=first["start_s"]+first["ttft_s"],first_wall_s=first["wall_s"],
                     first_tail_s=first["tail_s"],first_predicted_ms=first["predicted_ms"],
                     process_s=run["process_s"])
        value.update({"warm_"+k:sum(r[k] for r in warm)/n
                      for k in ("ttft_s","wall_s","tail_s","prompt_ms","predicted_ms")})
        return value
    times = [{k:measure(g[k]) for k in COMPARE} for g in groups]
    result = {key:paired(*([g[arm][key] for g in times] for arm in COMPARE))
              for key in times[0]["mapped"]}
    for arm in COMPARE:
        warm = [g[arm]["requests"][1:] for g in groups]
        stats = {"ready_rss_mib":[g[arm]["requests"][0]["before"]["rss_kib"]/1024 for g in groups],
                 "ready_anon_mib":[g[arm]["requests"][0]["before"]["anon_kib"]/1024 for g in groups],
                 "after_first_anon_mib":[g[arm]["requests"][0]["after"]["anon_kib"]/1024 for g in groups],
                 "final_anon_mib":[w[-1]["after"]["anon_kib"]/1024 for w in warm],
                 "final_rss_mib":[w[-1]["after"]["rss_kib"]/1024 for w in warm],
                 "peak_mib":[w[-1]["after"]["peak_kib"]/1024 for w in warm],
                 "post_first_ids_s":[(doc["settings"]["steps"]-1)/g[arm]["warm_tail_s"] for g in times]}
        for k in COUNTERS:
            stats["warm_"+k] = [sum(row["after"][k]-row["before"][k] for row in w) for w in warm]
        result[arm] = {k:dict(median=median(v),maximum=max(v)) for k,v in stats.items()}
    return result


def timing_report(doc,step,full):
    check_meta(doc["meta"])
    settings = doc["settings"]
    prompt_n = settings["prompt_n"]
    require(prompt_n in (32,128) and settings["steps"] in (8,16,32,64,128,256) and
            settings["repeats"] in (1,2,3,4) and settings["rounds"] in (1,2,4,6,8,12),
            "Bad timing plan")
    require(settings["startup_probe"] is False and settings["warmup"] is False,"Startup controls changed")
    require(settings["page_bytes"]==doc["meta"]["host"]["page_bytes"] and
            settings["ctx"]==2048 and settings["cache_prompt"] is False,"Wrong context")
    require(doc["meta"]==full["meta"] and doc["prompt"]==proofs(step,full)[:prompt_n],
            "Timing and score settings differ")
    require(len(doc["rounds"])==settings["rounds"],"Missing paired trials")
    answer = launch_check(doc["diagnostic"],"candidate",settings,inspect=True)
    for i,g in enumerate(doc["rounds"]):
        require(list(g)==list(order(i)),"Launch order")
        for arm,record in g.items():
            current = launch_check(record,arm,settings)
            require(answer==current,"Delivered output, order or text changed")
    require(doc["summary"]==summary(doc),"Summary drift")
    return answer[0]


def history_report(doc,timing,step,full):
    ids = timing_report(timing,step,full)
    require(doc["meta"]==timing["meta"] and doc["case"]=="history","Different verifier")
    r = score_report(doc)
    require(doc["runs"]["candidate"]["trace"]["counts"]==timing["diagnostic"]["trace"]["counts"],
            "Replayed expert hit counts differ from the diagnostic server")
    require(r["prefix"]==timing["prompt"] and r["inputs"]==ids[:-1] and r["winners"]==ids[1:],
            "Replay differs from delivered greedy sequence")


def report(path):
    raw = Path(path).read_bytes()
    return digest(raw),load(path)


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("step","full","timing","history"):
        p.add_argument("--"+key,type=Path)
    args = p.parse_args()
    if not (args.step or args.full) or (args.timing and not (args.step and args.full)) or (args.history and not args.timing):
        p.error("Use --step or --full. Timing requires both reports. History requires timing.")
    docs = {}
    hashes = {}
    for k,path in vars(args).items():
        if path:
            hashes[k],docs[k] = report(path)
    for name in ("step","full"):
        if name in docs:
            doc = docs[name]
            require(doc["case"]==name,"Wrong report")
            print(name,score_report(doc)["scores"]["logits"],"FP32 scores matched upstream")
    if "step" in docs and "full" in docs:
        proofs(docs["step"],docs["full"])
    if args.timing:
        t = docs["timing"]
        require(t["proofs"]=={k:hashes[k] for k in ("step","full")},"Score file fingerprints")
        timing_report(t,docs["step"],docs["full"])
        print(json.dumps(t["summary"],indent=2))
    if args.history:
        h = docs["history"]
        require(h["timing"]==hashes["timing"],"Timing file fingerprint")
        history_report(h,t,docs["step"],docs["full"])
        print("Post-prefill history matched all",h["runs"]["upstream"]["scores"]["logits"],"scores")


if __name__=="__main__":
    main()
