"""Replay two-slot Qwen2.5 CLI launches, historical score checks and paired timings."""
import gzip
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"serve.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import cases
import native
import serve as r
from build import BASE,PARENT,digest,need

SOURCE = "f5c7f3a56db8be5b430eef55f6fabcee6600cffdf34238fef3ab2b3fa52135f9"
PATCH = "945b5a14cb9a67cc1a137d4c898cacc21d054040d20377bd9e252fed6b275c11"
CHECKS = ("check","avx2","vl")
TIMED = {"time":"check","a2time":"avx2","vltime":"vl"}
CASES = (*CHECKS,*TIMED)
QUEUES = ("balanced","mixed")
ARMS = ("solo","plain","tuned")
ORDER = ("ABC","ACB","BCA","BAC","CAB","CBA")
PAIRS = tuple(combinations(ARMS,2))
ISA = dict(check="AVX-512 VNNI",avx2="AVX2",vl="AVX-VNNI")
LABEL = ISA|dict(vl="256-bit VNNI")
METRICS = {"whole_ms":(-1,"Process exit"),"first_ms":(1,"First answer"),"last_ms":(-2,"Final answer")}

# Reuse the published measurement readers, six-round calculation and archive writer.
with patch.dict(sys.modules,{"pairs":r}):
    wide = build.pinned("results/desktop/avx512/q4-decode/two/streams/serve/collect.py",
                        "dfaa383129c3e25895a00622c48b25cea4a16ddce3aebf40abe1a5dacb983810")
    narrow = build.pinned("results/desktop/avx2/q4-shared/two/collect.py",
                          "531089aca31cfb7d063cc6b03b47fd8a86049c22c74aa434c6f9d7ce16b7472e")
archive = wide.archive
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"client"
archive.CASES = CASES
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","serve.py","test_serve.py",
                 "cases.py","test_cases.py","patch.py","native.py")


def selection():
    """Check the published two-request criteria against the original server clocks."""
    result = {}
    for key,study,trial,expected in (
            ("check",wide,"time","dca84d7f27cf85cadabea4bdad1e0a228a2f8ea0fe7310a82d7483ce8c8ccba7"),
            ("avx2",narrow,"time","a27624853deef76358ad2fefe6c19d82d732946acff98b961829135872ab5311"),
            ("vl",narrow,"vltime","a27624853deef76358ad2fefe6c19d82d732946acff98b961829135872ab5311")):
        index = (study.HERE/"captures.json").read_bytes()
        need(digest(index)==expected,"Changed prior comparisons")
        entry = json.loads(index)["captures"][trial]
        filename = study.name(trial,"json")
        raw = gzip.decompress((study.HERE/"raw"/(filename+".gz")).read_bytes())
        need(digest(raw)==entry["originals"][filename],"Changed prior timings")
        doc = json.loads(raw)
        study.independent(doc)
        study.verify_times(doc)
        metrics = doc["summary"]["metrics"]
        count = len(study.ORDER)
        for candidate in study.ARMS[1:]:
            wall,body = (metrics[f]["comparisons"]["plain/"+candidate] for f in ("wall_ms","body_ms"))
            need(wall["paired"]>=1.03 and 3*wall["wins"]>=2*count and
                 min(wall[k] for k in ("overall","left_first","right_first"))>1 and
                 body["paired"]>=1.05 and 4*body["wins"]>=3*count,"Prior selection rule")
        if key=="check":
            hint = metrics["wall_ms"]["comparisons"]["split/t0_2"]
            need(hint["paired"]<1/.98 or 2*hint["wins"]<=count,"Different prefetch decision")
        result[key] = dict(report=digest(raw),selected=study.ARMS[1])
    return result


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT and
         digest(meta["source.sha256"])==SOURCE,"Unexpected parent or source")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==360 and len(before)==3 and before==build.BEFORE and after.keys()==before.keys() and
         parent|after==code and all(parent[k]==before[k]!=after[k] for k in before),"Expected only client edits")
    drivers = {r.DRIVER:digest(Path(r.__file__).read_bytes()),r.CASE_DRIVER:digest(Path(cases.__file__).read_bytes())}
    need(files==code|drivers|{r.BINARY:files[r.BINARY]},"Changed deployment")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)==PATCH,"Different client patch")
    need(meta["native.log"]==native.expected(),"Changed native checks")
    build.check_build(meta["build.json"],files,SOURCE,PATCH)
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source.resolve(),SOURCE,PATCH)==meta["build.json"],"Changed CPU build")
    if history:
        wide.four.verify_history(BASE,parent,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=SOURCE,server=files[r.BINARY],drivers=drivers,
                manifest=digest(pins),patch=PATCH,native=digest(meta["native.log"]),
                build=digest(meta["build.json"]),selection=selection())


def name(key,ext):
    return f"serve230-{key}.{ext}"


def graph_scores(e):
    """Separate graph records and rebuild each slot's response at prompt boundaries."""
    rows = e["rows"]
    solo = e["arm"]=="solo"
    slots = 1 if solo else 2
    queues = [[i for i,row in enumerate(rows) if row["slot"]==s] for s in range(slots)]
    tokens = [[] for _ in rows]
    scores = [[] for _ in rows]
    active = {}
    graphs = []
    for line in e["trace"]:
        if line.startswith("llmcpu slots view "):
            graphs.append([])
        need(graphs,"No graph for output")
        graphs[-1].append(line)
    pairs = 0
    for graph in graphs:
        mode,n,slot,start,pp,width,prompt = map(int,graph[0].split()[3:])
        need(mode==(0 if solo else 2) and width in (1,2) and 0<=slot<=slots-width and
             pp in (0,1) and prompt==pp*n and (width==1 if pp else n==width) and
             len(graph)==3*width,"Graph shape or owner")
        if pp:
            need(queues[slot] and start==0,"Unexpected prompt")
            active[slot] = queues[slot].pop(0)
            need(n==len(rows[active[slot]]["ids"]),"Prompt length")
        if width==2:
            need(graph[1]=="llmcpu slots order 2 3","Missing two-slot order")
            pairs += 1
        for j in range(width):
            score = re.fullmatch(r"llmcpu slots scores ([01]) (\d+) ([01]) 151936 ([0-9a-f]{64})",graph[width+j])
            token = re.fullmatch(r"llmcpu delivered (\d+)",graph[2*width+j])
            owner = slot+j
            need(score and token and int(score[1])==owner and owner in active,"Unassigned prediction")
            idx = active[owner]
            pos = len(rows[idx]["ids"])-1+len(tokens[idx])
            need(int(score[2])==pos and int(score[3])==pp and (pp or j or start==pos),"Wrong score position")
            tokens[idx].append(int(token[1]))
            scores[idx].append(score[4])
    need(tokens==[row["tokens"] for row in rows] and not any(queues),"Changed or missing reply")
    return scores,len(graphs),pairs


CONTROL = dict(check={},avx2=dict(LLMCPU_AVX512="0",LLMCPU_VNNI="0"),vl=dict(LLMCPU_AVX512="256"))
REFERENCE = {key:cases.reference(key) for key in QUEUES}


def command(e,key,case,arm,pair):
    need((e["pair"],e["case"],e["arm"],e["exit"],e["env"])==(pair,case,arm,0,CONTROL[key]),"Command or CPU order")
    slots = 1 if arm=="solo" else 2
    cmd = (f"scripts/batch_prompts.py qwen2.5-1.5b --slots {slots} --ctx 256 "
           "--weights mapped --threads 3 --mask 0x15 --steps 64").split()
    need(e["argv"]==cmd+(["--tuned-ops"] if arm=="tuned" else []),"Changed queue settings")
    status = f"qwen2.5-1.5b Two-input Q4_K ran on {ISA[key]}.\n" if arm=="tuned" else ""
    need(e["stderr"]==status,"Missing or changed CLI report")


def history(gold,observations):
    # Historical agreement is reported separately from the mandatory
    # within-run equality. A changed token may change subsequent scores.
    differences = {}
    for ref,(row,scores) in zip(gold,observations,strict=True):
        comparisons = {"input IDs":cases.ids_hash(row["ids"])==ref["input_sha256"],
                       "output IDs":cases.ids_hash(row["tokens"])==ref["output_sha256"],
                       "text":digest(row["answer"]["response"].encode())==ref["text_sha256"],
                       "scores":scores==ref["scores_sha256"]}
        changed = [k for k,ok in comparisons.items() if not ok]
        if changed:
            differences[ref["case"]] = changed
    return differences


def diagnostic(doc):
    runs = doc["launches"]
    key = doc["phase"]
    need(len(runs)==6 and set(doc["summary"])==set(QUEUES),"Missing diagnostic launch")
    result = {}
    for q,case in enumerate(QUEUES):
        ref = REFERENCE[case]
        prompts = sum(x["prompt_n"] for x in ref)
        outputs = sum(x["output_n"] for x in ref)
        stats = dict(requests=len(ref),prompts=prompts,outputs=outputs,fp32=outputs*151936,
                     eos=sum(x["stop"]=="eos" for x in ref),markers={},pairs={},calls={})
        for i,arm in enumerate(ARMS):
            e = runs[3*q+i]
            command(e,key,case,arm,0)
            controls = e["launch"]["controls"]
            active = (controls.get("LLMCPU_Q4_TWO"),controls.get("LLMCPU_Q4_RAW_BATCH"))
            need(active==(("split","1") if arm=="tuned" else (None,None)),"Unexpected combination of operators")
            marker = ("llmcpu Q4_K two split AVX-512 VNNI" if key=="check"
                      else "llmcpu Q4_K raw rows "+ISA[key])
            events = [k for k in e["kernels"] if k.startswith(("llmcpu Q4_K two ","llmcpu Q4_K raw rows "))]
            need(events==([marker] if arm=="tuned" else []) and
                 e["kernels"].count("llmcpu independent rows 3")==int(arm!="solo"),"Unexpected dispatch")
            scores,calls,pairs = graph_scores(e)
            need((pairs==0 if arm=="solo" else 60<=pairs<=63 if case=="balanced" else pairs>0),
                 "Missing or unexpected grouped steps")
            stats["calls"][arm],stats["pairs"][arm],stats["markers"][arm] = calls,pairs,len(events)
            need(e["metrics"]==dict(prompt_tokens_total=prompts,prompt_tokens_cached_total=0,
                 tokens_predicted_total=outputs,n_decode_total=calls,spec_decode_num_draft_tokens_total=0),
                 "Different server work")
            lines = []
            trajectory = []
            for j,(row,old,trace) in enumerate(zip(e["rows"],ref,scores,strict=True),1):
                a = row["answer"]
                expected = dict(id=old["case"],response=a["response"],stop=old["stop"],
                                prompt_tokens=old["prompt_n"],generated_tokens=old["output_n"])
                need(row["line"]==j and a==expected and len(row["ids"])==old["prompt_n"] and
                     len(row["tokens"])==len(trace)==old["output_n"],"Output shape, stop, length or order")
                lines.append(json.dumps(expected,allow_nan=False)+"\n")
                trajectory.append((row["ids"],row["tokens"],trace))
            need(e["stdout"]=="".join(lines),"Different response bytes")
            if arm=="solo":
                first = trajectory,e["stdout"]
                result[case] = dict(stdout=digest(e["stdout"].encode()),trajectory=digest(r.encode(trajectory)),
                                    historical_changes=history(ref,zip(e["rows"],scores,strict=True)))
            need(first==(trajectory,e["stdout"]),"Concurrent answer, ID or pre-sampling score mismatch")
        need(stats==doc["summary"][case],"Inconsistent summary "+case)
    return result


def clocks(doc,proof):
    """Check all process clocks in actual launch order before pairing by round."""
    runs = doc["launches"]
    need(len(runs)==36 and set(doc["summary"])==set(QUEUES),"Expected 36 launches")
    pending = iter(runs)
    previous = 0
    groups = {case:[] for case in QUEUES}
    for pair,order in enumerate(ORDER,1):
        for case in (QUEUES if pair%2 else QUEUES[::-1]):
            times = {}
            for letter in order:
                arm = ARMS["ABC".index(letter)]
                e = next(pending)
                command(e,TIMED[doc["phase"]],case,arm,pair)
                need(digest(e["stdout"].encode())==proof[case]["stdout"],"Timed responses differ")
                t = e["clock_ns"]
                need(len(t)==len(REFERENCE[case])+2 and previous<t[0]<t[1] and t[-2]<t[-1] and
                     all(x<=y for x,y in zip(t,t[1:])),"Missing, reordered or overlapping clocks")
                previous = t[-1]
                times[arm] = {field:(t[j]-t[0])/1e6 for field,(j,_) in METRICS.items()}
            groups[case].append(times)
    for case,series in groups.items():
        calculated = {}
        for field in METRICS:
            rounds = [{a:times[field] for a,times in group.items()} for group in series]
            medians = {a:median(row[a] for row in rounds) for a in ARMS}
            comparisons = {a+"/"+b:wide.paired(rounds,a,b) for a,b in PAIRS}
            calculated[field] = dict(medians=medians,comparisons=comparisons)
        need(calculated==doc["summary"][case],"Mismatched clocks or ratios "+case)


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown file")
    records = {}
    for key in keys:
        refs = []
        if key in TIMED:
            need(all(k in records for k in CHECKS),"Three diagnostics required")
            refs = [raw[name(k,"json")] for k in CHECKS]
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Changed phase or transcript")
        item = records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                                   summary=doc["summary"])
        if key in TIMED:
            clocks(doc,records[TIMED[key]]["evidence"])
        else:
            item["evidence"] = diagnostic(doc)
    return records


def report(records):
    lines = ["# Qwen2.5 1.5B command times with two CPU slots","",
             "[Method and example](README.md) · [All measurements](captures.json) · [Workloads](cases.py) · "
             "[Build](build.json) · [Native checks](native.log)","",
             "A is one slot. B is the existing two-slot command. C adds `--tuned-ops` to B. "
             "All commands use three workers, mapped weights and 256 positions per slot."]
    timers = [key for key in TIMED if key in records]
    if timers:
        lines += ["","## Complete command","",
                  "Times are medians in milliseconds from launching Python through process exit. "
                  "The clock includes model startup, both prompts or the full mixed queue, writing the answers "
                  "and shutdown. The rate divides the queue’s generated tokens, including EOS, by C’s median "
                  "time. It measures the whole queue.","",
                  "Each ratio divides the left duration by the right duration within a round, then takes "
                  "the median across six rounds. Above one favors the right setting. The last column isolates "
                  "the effect of tuning with two slots.","",
                  "| CPU path | Queue | A ms | B ms | C ms | C tokens/s | A/B | A/C | B/C | C wins vs B |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key in timers:
            cpu = TIMED[key]
            for case in QUEUES:
                data = records[key]["summary"][case]["whole_ms"]
                a,b,c = (data["medians"][arm] for arm in ARMS)
                rate = 1000*records[cpu]["summary"][case]["outputs"]/c
                ab,ac,bc = (data["comparisons"][x+"/"+y] for x,y in PAIRS)
                lines.append(f"| [{LABEL[cpu]}](raw/{name(key,'json')}.gz) | {case} | {a:,.2f} | {b:,.2f} | "
                             f"{c:,.2f} | {rate:.2f} | {ab['paired']:.4f}× | {ac['paired']:.4f}× | "
                             f"{bc['paired']:.4f}× | {bc['wins']}/6 |")
    lines += ["","## Agreement with one slot","",
              "On each recorded CPU path, B and C matched A on prompt and generated IDs, text, stop reasons "
              "and every pre-sampling score digest. Each FP32 count covers one setting. Paired calls are "
              "generation steps that processed both slots in the same graph. The tuned kernel marker appeared "
              "in C only.","",
              "| Check | Log | Queue | Prompts | Input tokens | Outputs | EOS | FP32 scores | Paired calls B | Paired calls C |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    differences = []
    for key in CHECKS:
        if key not in records:
            continue
        for case in QUEUES:
            s = records[key]["summary"][case]
            lines.append(f"| [{LABEL[key]}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{case} | {s['requests']} | {s['prompts']} | {s['outputs']} | {s['eos']} | "
                         f"{s['fp32']:,} | {s['pairs']['plain']} | {s['pairs']['tuned']} |")
            changed = records[key]["evidence"][case]["historical_changes"]
            for task,fields in changed.items():
                differences.append(f"| {LABEL[key]} | {case} | `{task}` | {', '.join(fields)} |")
    if differences:
        lines += ["","### Differences from earlier runs","",
                  "The current one-slot reference differs from the archived reference on these requests. "
                  "A change in one generated token can affect all later scores.","",
                  "| CPU path | Queue | Request | Changed fields |","| --- | --- | --- | --- |",*differences]
    else:
        lines += ["","The one-slot controls also matched the earlier prompt and output IDs, text, stop "
                  "reasons and score hashes for both queues."]
    for key in timers:
        lines += ["",f"## {LABEL[TIMED[key]]} timing details","",
                  f"[Original runs](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  "Every timed command reproduced the one-slot output bytes. First and final answers are "
                  "complete JSON lines in input order. Each order column shows the median B/C ratio from "
                  "three rounds. Overall divides the sum of B times by the sum of C times.","",
                  "| Queue | Interval | A ms | B ms | C ms | B/C | C wins | B first | C first | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case in QUEUES:
            metrics = records[key]["summary"][case]
            for field in ("first_ms","last_ms","whole_ms"):
                a,b,c = (metrics[field]["medians"][arm] for arm in ARMS)
                s = metrics[field]["comparisons"]["plain/tuned"]
                lines.append(f"| {case} | {METRICS[field][1]} | {a:,.2f} | {b:,.2f} | {c:,.2f} | "
                             f"{s['paired']:.4f}× | {s['wins']}/6 | {s['left_first']:.4f}× | "
                             f"{s['right_first']:.4f}× | {s['overall']:.4f}× |")
        lines += ["","| Process exit B/C | "+" | ".join(ORDER)+" |","| --- |"+" ---: |"*6]
        for case in QUEUES:
            ratios = records[key]["summary"][case]["whole_ms"]["comparisons"]["plain/tuned"]["ratios"]
            lines.append(f"| {case} | "+" | ".join(f"{v:.4f}×" for v in ratios)+" |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    wide.main(argv,folder)


if __name__=="__main__":
    main()
