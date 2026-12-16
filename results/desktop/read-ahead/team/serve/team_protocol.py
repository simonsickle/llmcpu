"""Offline protocol for cooperative GPT-OSS expert-read trials on Linux."""
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = Path("results/desktop/read-ahead/down/live/raw")
SCORES = ("full", "decode")
PROMPTS = {"code": "Write a Python function that returns the mean of a list of numbers.\n"
                   "Include a docstring and handle empty input.\n\ndef mean(numbers):\n",
           "short": "What is the capital of France? Reply with the city name only.", "tiny": "The"}
CASES = ("smoke", *SCORES, *PROMPTS)
CPUS = [0, 2, 4]
MASK = "0x15"
MODEL = "gpt-oss-20b-MXFP4.gguf"
MODEL_SHA = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
SIZE = 12_109_566_624
SERVER = "build/linux/bin/llama-server"
CHECKER = "build/linux/bin/check-desktop-logits"
FILES = {SERVER,CHECKER,"scripts/bench_gguf_reads.py","scripts/bench_reads.py","scripts/check_desktop.py",
         "scripts/bench_desktop.py","scripts/weight_cache.py","scripts/local.py","scripts/fetch_desktop.py",
         "src/desktop/raw_demand.hpp","src/desktop/weights.cpp","src/desktop/CMakeLists.txt",
         "src/desktop/dispatch.cpp","src/desktop/rows.h","src/desktop/raw_team.hpp",
         "tests/desktop_logits.cpp"}
CAPTURES = {
    "code": "412d93f846b678b95578b91acb2486233fc7fb2dd5dd1240f518f64af68914f4",
    "short": "7f35893c388a31c809a5c23efd3a7e5d86be950ac748c0b97c3a5ab1bce78be2",
    "tiny": "4329e2225511d28ee2b3b1ff16cc37d1a27141f60c21e7c83725737397e2ae68",
    "full": "a9a22f93ab21736961fedec487082ab7b3da97b5d90f0ebafe13cb22a6ba8cbe",
    "decode": "69a64ed623e5a4e55ebf846f2ce0e909a0b944348bb94325f33f1655b113c27a",
}
FLAGS = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
         "-c 2048 -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
         "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 "
         "--cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup").split()
POOL = dict(threads=3,mask=MASK,strict=False,min_tokens=2,expert_rows=0,matrix_rows=0,expert_strip=0)
DEMAND = re.compile(r"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes ([0-9]+) "
                    r"hint_bytes ([0-9]+) fallback 0")
TEAM = re.compile(r"llmcpu raw GGUF team routes ([0-9]+) windows ([0-9]+) helper_windows ([0-9]+) "
                  r"selected_bytes ([0-9]+) hint_bytes ([0-9]+) errors 0")
REQUIRED = {"llmcpu Q8_0 rows AVX-512 VNNI","llmcpu MXFP4 rows AVX-512 VNNI",
            "llmcpu enabled GGUF expert streaming"}
CHECK_MARKER = "llmcpu checker repack disabled"
DENSE = "llmcpu prefetched dense GGUF tensors"
EXPERT = 3*4_406_400
WINDOW = 2 << 20
STEPS = 8
IO = ("read_bytes","minor_faults","major_faults")


def need(test, reason):
    if not test:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def eq(a, b, reason):
    need(encode(a)==encode(b),reason)


def ledger(files):
    return "".join(f"{h}  {k}\n" for k,h in sorted(files.items())).encode()


def identity(pins):
    found = {}
    for line in pins.decode().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([.a-zA-Z0-9_/-]+)",line)
        need(m and ".." not in Path(m[2]).parts and not Path(m[2]).is_absolute()
             and str(Path(m[2]))==m[2],"Invalid pin")
        found[m[2]] = m[1]
    need(FILES<=found.keys() and ledger(found)==pins,"Missing, repeated or out-of-order source pin")
    return dict(manifest=digest(pins),server=found[SERVER],checker=found[CHECKER])


def reference(case):
    """The earlier run records both full layer demand and eligible down projections."""
    key = "code" if case=="smoke" else case
    stem = key if key in SCORES else "compare-"+key
    root = next(p/DATA for p in HERE.parents if (p/DATA).is_dir())
    packed = (root/("demand75-"+stem+".json.gz")).read_bytes()
    need(digest(packed)==CAPTURES[key],"Historical capture changed")
    doc = json.loads(gzip.decompress(packed))
    need(doc["config"]["model_sha256"]==MODEL_SHA and doc["config"]["drop_gguf"] is True,"Reference model")
    layer = doc["arms"]["layer"]
    counts = layer["summary"]["layer_selected_bytes"]
    groups = doc["arms"]["observe"]["summary"]["groups"]
    eligible = [[row["eligible"],3*row["down_bytes"]] for row in groups]
    need(len(eligible)==len(counts)=={"full":9,"decode":17}.get(key,2*STEPS),"Reference length")
    need(sum(n for n,_ in eligible)=={"full":59,"decode":0,"code":46,"short":32,"tiny":0}[key],
         "Eligible graph coverage")
    result = dict(reference=CAPTURES[key],logical=counts,eligible=eligible)
    if key in SCORES:
        result.update(scores=layer["scores"])
    else:
        result.update(prompt=PROMPTS[key],input_sha256=layer["input_sha256"],
                      output_sha256=layer["first"]["output_sha256"])
    return result


def prerequisites(case):
    need(case in CASES,"Unknown case")
    return () if case=="smoke" else ("smoke",) if case in SCORES else ("smoke",*SCORES)


def order(case):
    ab = ["layer","team"]
    return [ab,ab[::-1],ab[::-1],ab] if case in PROMPTS else [ab]


def config(case, pins, records):
    prior = {k:digest(records[k]) for k in prerequisites(case)}
    return dict(format=1,case=case,build=identity(pins),prior=prior,cpus=CPUS,threads=3,
                model=MODEL,model_bytes=SIZE,model_sha256=MODEL_SHA,drop_gguf=True,
                weights="stream-gguf",page_bytes=4096,order=order(case),
                steps=None if case=="full" else 16 if case=="decode" else STEPS,
                ctx=None if case in SCORES else 2048,mask=None if case in SCORES else MASK,
                drivers={k:digest((HERE/k).read_bytes()) for k in ("team.py","team_protocol.py")},
                **reference(case))


def options(arm):
    need(arm in ("layer","team"),"Unknown arm")
    return dict(LLMCPU_RAW_DEMAND="1",LLMCPU_RAW_META="0",LLMCPU_RAW_NEXT="0",
                LLMCPU_RAW_TEAM="1" if arm=="team" else "0")


def controls(case, arm):
    env = options(arm) | dict(LLMCPU_DEMAND="1",LLMCPU_TRACE="1",LLMCPU_PREFETCH="gguf",LLMCPU_STOCK="0")
    if case in SCORES:
        return env | dict(LLMCPU_CHECK_ROW_MAJOR="1")
    return env | dict(LLMCPU_INDEPENDENT="kv",LLMCPU_GREEDY="1",LLMCPU_BATCH_MIN="2",
                      LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0")


def flags(case):
    if case in SCORES:
        return ["3","3"]+([] if case=="full" else ["1","1","16"])
    return FLAGS


def events(lines):
    return [s for s in lines if s.startswith(("llmcpu raw GGUF","llmcpu raw down","llmcpu route metadata",
            "llmcpu next ","llmcpu checker repack","llmcpu Q8_0 rows ","llmcpu MXFP4 rows ",
            "llmcpu enabled GGUF expert","llmcpu GGUF expert read-ahead","llmcpu prefetched dense GGUF"))]


def trace(cfg, arm, lines):
    need(lines==events(lines),"Unexpected event")
    required = REQUIRED | ({CHECK_MARKER} if cfg["case"] in SCORES else set())
    markers = [s for s in lines if not s.startswith("llmcpu raw GGUF ")]
    need(set(markers) in (required,required|{DENSE}) and len(markers)==len(set(markers)),
         "Unexpected kernels, predictor, layout or per-tensor fallback")
    records = iter(s for s in lines if s.startswith("llmcpu raw GGUF "))
    hints, windows, assisted, team_bytes = [],[],[],[]
    for logical,(routes,selected) in zip(cfg["logical"],cfg["eligible"],strict=True):
        use = arm=="team" and routes>0
        if use:
            m = TEAM.fullmatch(next(records,""))
            need(m,"Missing team trace or errors")
            n,w,h,x,y = map(int,m.groups())
            need(n==routes and x==selected and 16*n*EXPERT<=x<=32*n*EXPERT and x%EXPERT==0,
                 "Cooperative selection changed")
            need(x<=w*WINDOW and w<=9*(x//EXPERT) and 2*n<=h<=w-n,"Worker window coverage")
        else:
            w,h,x,y = 0,0,0,0
        match = DEMAND.fullmatch(next(records,""))
        need(match,"Demand coverage or event order")
        total,hinted = map(int,match.groups())
        need(total==logical and 0<=y<=x and 0<=hinted-y<=total-x,"Expert bytes changed")
        hints.append(hinted)
        windows.append(w)
        assisted.append(h)
        team_bytes.append(y)
    need(next(records,None) is None,"Extra team or demand graph")
    end = len(hints) if cfg["case"] in SCORES else STEPS
    need(sum(hints[:end])>0,"No expert reads at cold launch")
    if any(windows):
        need(sum(team_bytes[:end])>0,"No cooperative hints at cold launch")
    if end==STEPS:
        need(windows[:end]==windows[end:],"Repeat window coverage")
    return dict(hints=hints,windows=windows,assisted=assisted,team_hints=team_bytes)


def positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0


def costs(cfg, r, stats):
    need(set(r)==set("setup_s input_sha256 ready launch first repeat through_repeat first_minus_repeat".split()),
         "Request fields")
    need(positive(r["setup_s"]) and r["input_sha256"]==cfg["input_sha256"],"Changed input IDs or startup")
    result = dict(setup_s=r["setup_s"],first_advised=sum(stats["hints"][:STEPS]),
                  repeat_advised=sum(stats["hints"][STEPS:]))
    for key in ("ready","launch","first","repeat","through_repeat"):
        item = r[key]
        fields = set(IO)
        if key in ("launch","first","repeat"):
            fields.update(("ttft_s","wall_s"))
            need(positive(item["ttft_s"]) and positive(item["wall_s"]) and item["ttft_s"]<item["wall_s"],
                 "Invalid timing")
            result[key+"_after_s"] = item["wall_s"]-item["ttft_s"]
        if key in ("first","repeat"):
            fields.add("output_sha256")
            need(item["output_sha256"]==cfg["output_sha256"],"Output IDs changed")
        need(set(item)==fields and all(type(item[k]) is int and item[k]>=0 for k in IO),"I/O counters")
        result.update({key+"_"+k:v for k,v in item.items() if k!="output_sha256"})
    first, repeat, launch = r["first"],r["repeat"],r["launch"]
    need(launch["ttft_s"]>=r["setup_s"]+first["ttft_s"]-1e-7 and
         abs((launch["wall_s"]-launch["ttft_s"])-(first["wall_s"]-first["ttft_s"]))<1e-7,
         "Launch accounting")
    for k in IO:
        need(launch[k]==r["ready"][k]+first[k] and r["through_repeat"][k]>=launch[k]+repeat[k],
             "Inconsistent "+k)
    eq(r["first_minus_repeat"],{k:first[k]-repeat[k] for k in ("ttft_s","wall_s",*IO)},"Repeat accounting")
    return result


def check_row(cfg, row, index, position):
    case = cfg["case"]
    arm = order(case)[index][position]
    eq(sorted(row),"arm controls cpus events flags index pool position resident result status".split(),
       "Launch fields")
    eq([row[k] for k in ("arm","index","position","resident","cpus","controls","flags","pool")],
       [arm,index,position,0,CPUS,controls(case,arm),flags(case),None if case in SCORES else POOL],
       "Wrong order, placement, controls, flags, cache or worker pool")
    # The one-shot launcher terminates a healthy server after both requests.
    need(type(row["status"]) is int and row["status"] in ((0,) if case in SCORES else (0,-15)),
         "Unexpected subprocess exit")
    stats = trace(cfg,arm,row["events"])
    if case in SCORES:
        eq(row["result"],cfg["scores"],"Changed logits, input or top IDs")
        return {}
    return costs(cfg,row["result"],stats)


def metrics(cfg, runs):
    need(len(runs)==len(cfg["order"]),"Incomplete pairs")
    rows = []
    coverage = None
    for i,pair in enumerate(runs):
        need(len(pair)==2,"Missing arm")
        values = {}
        for j,row in enumerate(pair):
            values[row["arm"]] = check_row(cfg,row,i,j)
            if row["arm"]=="team":
                windows = trace(cfg,"team",row["events"])["windows"]
                need(coverage is None or coverage==windows,"Window count changed between launches")
                coverage = windows
        rows.append(values)
    if cfg["case"] not in PROMPTS:
        return {}
    result = {}
    for key in sorted(rows[0]["layer"]):
        a = [r["layer"][key] for r in rows]
        b = [r["team"][key] for r in rows]
        record = dict(layer=median(a),team=median(b),layer_total=sum(a),team_total=sum(b),
                      delta=median(y-x for x,y in zip(a,b)))
        if key.endswith("_s"):
            ratios = [x/y for x,y in zip(a,b)]
            def first(arm):
                return median(q for q,arms in zip(ratios,cfg["order"]) if arms[0]==arm)
            record.update(ratios=ratios,paired=median(ratios),wins=sum(x>1 for x in ratios),
                          layer_first=first("layer"),team_first=first("team"),combined=sum(a)/sum(b))
        result[key] = record
    return result


def validate(records, pins, case):
    """Audit the full prerequisite chain. Hash the original, uncompressed bytes."""
    for key in (*prerequisites(case),case):
        raw = records[key]
        doc = json.loads(raw)
        need(encode(doc)==raw and set(doc)=={"config","runs","summary"},"Noncanonical JSON or fields")
        cfg = config(key,pins,records)
        eq(doc["config"],cfg,"Source, order, model or reference mismatch")
        eq(doc["summary"],metrics(cfg,doc["runs"]),"Summary differs")
    return doc


def progress(case, row):
    if case in SCORES:
        value = str(row["result"]["logits"])+" scores"
    else:
        value = f'{row["result"]["launch"]["wall_s"]:.6f} launch seconds'
    return f'{case} {row["index"]+1} {row["position"]+1} {row["arm"]} {value}'


def end(doc):
    case = doc["config"]["case"]
    if case in PROMPTS:
        for key in ("launch_ttft_s","launch_wall_s","repeat_wall_s"):
            x = doc["summary"][key]
            yield (f'{key} {x["layer"]:.6f} {x["team"]:.6f} paired {x["paired"]:.4f}x '
                   f'wins {x["wins"]}/4 layer first {x["layer_first"]:.4f}x '
                   f'team first {x["team_first"]:.4f}x combined {x["combined"]:.4f}x')
    yield "PASS "+case+" cold GGUF comparison"


def console(doc):
    messages = [progress(doc["config"]["case"],r) for pair in doc["runs"] for r in pair]
    return ("\n".join([*messages,*end(doc)])+"\n").encode()
