"""Check the source, build, four-slot assignments, score records and paired clocks."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"holds.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import native
import holds as r
from build import digest

CHANGED = {"scripts/local.py","scripts/batch_prompts.py","tests/test_prefix_blocks.py",
           build.HEADER,build.RULE,build.CONTEXT}
ROOT = build.ROOT
WRITER = ROOT/"results/desktop/batching/prefix-blocks/dense/partial/collect.py"
MODELS = {"granite":("Granite",49155),"q3":("Qwen3 0.6B",151936)}
CASES = {f"{tag}-{phase}":(tag,phase) for tag in MODELS for phase in ("check","avx2","time")}
ARMS = {"one":1,"four":4}
SLOTS = {"eight":[0,1,2,0,1,2,0,1],"edges":[0,1,2,3,0,1,2]}
HEX = "[a-f0-9]{64}"


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Share the archive writer and the independent history replay of both patches.
archive = ModuleType("holds_archive")
archive.__file__ = str(WRITER)
with patch.dict(sys.modules,{"partial":r}):
    helper = WRITER.read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Changed archive helper")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").exists() else HERE.parent/"merge"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",link="base.txt",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","build.py","patch.py","native.py",
                 "gates.cpp","holds.py","test_holds.py")
archive.CASES = CASES


def check_build(data,files,base,parent,code,delta):
    info = json.loads(data)
    need(data==build.encode(info) and info["options"]==build.OPTIONS and info["base"]==base and
         info["parent"]==parent and info["source"]==code and info["patch"]==delta and
         info["server"]==files[r.BINARY],"Different build or server")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()) and
         re.fullmatch(HEX,info["database"]),"Build tools or compiler database")
    need(info["headers"]=={k:files[k] for k in build.pages.HEADERS} and
         info["inputs"]=={k:files[k] for k in (build.HEADER,build.RULE,build.CONTEXT)} and
         set(info["units"])==set(build.UNITS),"Compiled dependencies")
    for name,obj in ({"memory":info}|info["units"]).items():
        flags = obj["command"].split()
        need(all(re.fullmatch(HEX,obj[k]) for k in ("upstream","unit","object")) and
             {"-O3","-DNDEBUG","-c","-o"}<=set(flags) and
             not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for k in flags),
             "Compiler settings or object digests")
        unit = flags[flags.index("-c")+1]
        need(unit==f"$ROOT/build/linux/desktop-{name}.cpp" or
             name=="context" and "/Unity/" in unit and unit.endswith(".cxx"),"Wrong translation unit")


def manifest(meta,_link,source=None,history=False):
    need(re.fullmatch(rb"[a-f0-9]{64}\n",meta["base.txt"]),"Expected a Git revision")
    base = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    prior = (ROOT/build.KV.parent/"source.sha256").read_bytes()
    need(digest(prior)=="8ef63846587afa735bd371b03ff6927726661603027fe9a1515a659d7286e371",
         "Unexpected previous inventory")
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and parent.keys()==r.table(prior).keys() and
         all(parent[k]==r.table(prior)[k] for k in build.pages.HEADERS) and
         set(before)==set(after)==CHANGED and parent|after==code and
         all(parent[k]==before[k]!=after[k] for k in CHANGED),"Different source or patch targets")
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Different launch manifest")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGED)],"Patch files")
    need(meta["native.log"]==native.expected(),"Unexpected native evidence")
    ids = (base,digest(meta["parent.sha256"]),digest(meta["source.sha256"]),digest(delta))
    check_build(meta["build.json"],files,*ids)
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,*ids)==meta["build.json"],"Changed build")
    if history:
        data = sp.check_output(["git","archive",base,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                               cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            original = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==original,"Historical source changed")
        archive.replay_patch(base,before,after,delta)
    return dict(base=base,parent=ids[1],source=ids[2],patch=ids[3],launch=digest(pins),driver=files[r.DRIVER],
                server=files[r.BINARY],build=digest(meta["build.json"]),native=digest(meta["native.log"]))


def common(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))


def route(previous,last,ids):
    # Count common *prompt* blocks, reserving both terminal tokens. A
    # partially shared branch need not displace an existing document.
    lengths = [max(0,min(common(old,ids),len(old)-1,len(ids)-1))//256*256 for old in previous]
    hit = max(lengths)
    lru = lambda i: (last[i],i)
    candidates = [i for i,n in enumerate(lengths) if n==hit]
    index = max(candidates,key=lambda i:last[i]) if hit else min(candidates,key=lru)
    free = [i for i,p in enumerate(previous) if len(p)<=256]
    if free and (not hit or hit<(min(len(previous[index]),len(ids))-1)//256*256):
        index = min(free,key=lru)
    return index,lengths[index]


def diagnostics(doc):
    model = doc["config"]["key"]
    width = MODELS[model][1]
    need(width==doc["config"]["width"] and len(doc["launches"])==4,"Model shape")
    for case,route4 in SLOTS.items():
        s = doc["summary"][case]
        trials = [e for e in doc["launches"] if e["case"]==case]
        need([e["arm"] for e in trials]==list(ARMS),"Missing slot policies")
        shared = None
        for e in trials:
            arm = e["arm"]
            count = ARMS[arm]
            states = e["launch"]["slots"]
            need(len(states)==count and sorted(state["id"] for state in states)==list(range(count)) and
                 all(state["llmcpu_prefix_block"]==256 and state.get("llmcpu_prefix_slots")==
                     (4 if count==4 else None) for state in states),"Missing prefix slots")
            prior = [[] for _ in states]
            live = [[] for _ in states]
            last = [-1]*count
            trace,choices,hits,reference,best = [],[],[],[],[]
            for i,row in enumerate(e["rows"]):
                ids,a = row["ids"],row["answer"]
                slot,credit = route(prior,last,ids)
                need(row["index"]==i and row["slot"]==slot and row["cached"]==credit and
                     a["prompt_tokens"]==len(ids),"Wrong input order, slot or cache credit")
                choices.append(slot)
                hits.append(credit)
                best.append(max((min(common(x[0],ids),len(x[0])-1,len(ids)-1)//256*256
                                 for x in reference),default=0))
                if prior[slot]:
                    prefix = common(live[slot],ids)
                    trace.append(f"llmcpu prefix blocks {prefix} {len(prior[slot])} {len(ids)} {credit}")
                tokens,scores = [],[]
                lines = row["trace"]
                need(len(lines)==3*a["generated_tokens"]>0,"Score count")
                for j in range(a["generated_tokens"]):
                    pos = len(ids)-1+j
                    score = re.fullmatch(f"llmcpu slots scores {slot} {pos} {int(j==0)} {width} ({HEX})",
                                         lines[3*j+1])
                    token = re.fullmatch(r"llmcpu delivered ([0-9]+)",lines[3*j+2])
                    need(score and token and int(token[1])<width,"Score or token trace")
                    tokens.append(int(token[1]))
                    scores.append(score[1])
                prior[slot],live[slot],last[slot] = ids,ids+tokens[:-1],i
                reference.append((ids,row["template"],a,tokens,scores))
            need(len(reference)==len(route4) and (count!=4 or choices==route4)
                 and trace==e["prefix"] and choices==s[arm]["slots"] and hits==s[arm]["cached"] and
                 best==s[arm]["best"] and sum(hits)==s[arm]["total"],
                 "Wrong slot schedule, prefix marker or hit count")
            peaks = e["vmhwm_kib"]
            need(len(peaks)==len(reference) and all(type(x) is int and x>0 for x in peaks) and
                 max(peaks)==s[arm]["peak_kib"],"Memory accounting")
            need(sum(len(row[0]) for row in reference)==s["prompt"] and
                 [row[2] for row in reference]==s["answers"] and
                 sum(row[2]["stop"]=="eos" for row in reference)==s["eos"] and
                 sum(len(row[3]) for row in reference)==s["generated"] and
                 s["generated"]*width==s["fp32"],"Work or score accounting")
            if shared is None:
                shared = (reference,e["stdout"])
            else:
                need(shared==(reference,e["stdout"]),"Different inputs, answers, IDs or vocabulary scores")


METRICS = {"first_ms":("First reply",0,1),"second_ms":("Second reply",0,2),
           "last_ms":("Last reply",0,8),"whole_ms":("Through exit",0,9),
           "follow_ms":("First to last reply",1,8)}


def balance(doc):
    commands = doc["launches"]
    order = ("one","four","four","one","four","one","one","four")
    need(len(commands)==8 and list(r["arm"] for r in commands)==list(order),"Launch order")
    end = 0
    for i,e in enumerate(commands):
        clocks,sent = e["clock_ns"],e["send_ns"]
        need(e["pair"]==1+i//2 and e["case"]=="eight" and e["stdout"]==commands[0]["stdout"] and
             len(clocks)==10 and len(sent)==8 and end<clocks[0] and clocks[-2]<clocks[-1] and
             all(clocks[j]<x<clocks[j+1] for j,x in enumerate(sent)),"Overlapping requests or commands")
        end = clocks[-1]
    need(set(doc["summary"])==set(METRICS),"Missing interval")
    for key,(_,a,b) in METRICS.items():
        one,four = ([e["clock_ns"][b]-e["clock_ns"][a] for e in commands if e["arm"]==arm] for arm in ARMS)
        ratios = [x/y for x,y in zip(one,four,strict=True)]
        stats = dict(one=median(one)/1e6,four=median(four)/1e6,ratios=ratios,paired=median(ratios),
                     wins=sum(t>1 for t in ratios),combined=sum(one)/sum(four),
                     one_first=median(ratios[::3]),four_first=median(ratios[1:3]))
        need(r.encode(stats)==r.encode(doc["summary"][key]),"Unmatched clocks or ratios")


def name(key,ext):
    return f"holds175-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,ext) for k in keys for ext in ("json","log")},"Unpaired report")
    records = {}
    for k in keys:
        model,phase = CASES[k]
        refs = []
        if phase=="time":
            for earlier in ("check","avx2"):
                require = model+"-"+earlier
                need(require in records,"Missing "+require)
                refs.append(raw[name(require,"json")])
        doc = r.validate(raw[name(k,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["key"]==model and
             r.console(doc)==raw[name(k,"log")],"Phase, model or transcript")
        (balance if phase=="time" else diagnostics)(doc)
        records[k] = dict(originals={name(k,ext):digest(raw[name(k,ext)]) for ext in ("json","log")},
                          summary=doc["summary"])
    return records


def report(records):
    lines = ["# Sequential questions across several documents","",
             "[Method](README.md) · [Build](build.json) · [Native checks](native.log) · "
             "[Answers and statistics](captures.json)","",
             "A keeps the previous prompt. B keeps four prompt histories. Both answer each question "
             "before the producer sends the next timed request. Both use three CPU workers.","",
             "Each check matched the prompt IDs, answer text, generated IDs and vocabulary score digests "
             "between A and B. The first queue has eight questions. The second fills four slots and "
             "then replaces older entries. Counts cover one setting. Reuse counts prompt tokens. "
             "Memory shows the largest server high-water mark sampled after an answer, in MiB.","",
             "| Model | Check | Log | Questions | Prompts | Output IDs | FP32 scores | A reuse | B reuse | A MiB | B MiB |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k,d in records.items():
        tag,phase = CASES[k]
        if phase=="time":
            continue
        isa = "AVX2" if phase=="avx2" else "AVX-512"
        for case,slots in SLOTS.items():
            s = d["summary"][case]
            a,b = (s[arm] for arm in ARMS)
            lines.append(f"| {MODELS[tag][0]} | [{isa}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | "
                         f"{len(slots)} | {s['prompt']:,} | {s['generated']:,} | {s['fp32']:,} | "
                         f"{a['total']:,} | {b['total']:,} | {a['peak_kib']/1024:,.1f} | {b['peak_kib']/1024:,.1f} |")
    for tag,(model,_) in MODELS.items():
        k = tag+"-time"
        if k not in records:
            continue
        lines += ["",f"## {model} with eight questions","",
                  f"[Command clocks](raw/{name(k,'json')}.gz) · [Log](raw/{name(k,'log')}.gz)","",
                  "Times start at launch except for the interval from the first reply to the last. "
                  "Reply clocks mark complete output lines. Times are medians in milliseconds. "
                  "The paired ratio is the median of the four A/B ratios. Above one favors B. "
                  "AB and BA split the pairs by launch order. Overall divides summed times.","",
                  "| Interval | A ms | B ms | Paired ratio | B wins | AB | BA | Overall |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key,(title,_,_) in METRICS.items():
            s = records[k]["summary"][key]
            lines.append(f"| {title} | {s['one']:,.2f} | {s['four']:,.2f} | {s['paired']:.4f}× | "
                         f"{s['wins']}/4 | {s['one_first']:.4f}× | {s['four_first']:.4f}× | {s['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
