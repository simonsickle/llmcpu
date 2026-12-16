"""Check literal-label completions, shared vocabulary scores and paired queue clocks."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess as sp
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PUBLIC = (HERE/"labels.py").is_file()
if not PUBLIC:
    sys.path.insert(0,str(HERE.parent/"proof"))
import labels as q
from labels import need,digest,table,ledger

BASE = "22b83b53af34c50f4c867692b6775bc27a7ab6e5fecd58c2404b7c69edef901b"
PARENT = "e6a449b2d1e2c05eef9741f4ddc3fe9a63a8622351be12e47cc306d1befe8715"
WRITER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/WRITER).is_file())
BATCH = ROOT/"results/desktop/batching"
PRIOR = BATCH/"prefix-blocks/gpt-oss/extended"
NEW = ("scripts/label_prompts.py","tests/test_label_prompts.py")
CLIENT = HERE if PUBLIC else HERE.parent/"client"
BANK = (HERE if PUBLIC else HERE.parent)/"cases.py"
TAGS = {"granite":("granite-moe",49155),"q3":("qwen3-0.6b",151936),"q2":("qwen2.5-1.5b",151936)}
ARMS = ("full","bounded")
METRICS = {"first_ms":(1,"First reply"),"route_ms":(12,"Twelve routes"),"last_ms":(16,"All replies"),
           "whole_ms":(17,"Process exit")}
CASES = {f"{tag}-{phase}":(tag,phase) for phase in ("check","avx2","time") for tag in TAGS}

# Share the append-only writer. The patch adds two files to an otherwise
# unchanged source tree, so history mode starts with empty directories.
archive = ModuleType("label_archive")
archive.__file__ = str(ROOT/WRITER)
with patch.dict(sys.modules,{"partial":q}):
    helper = (ROOT/WRITER).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)
archive.CASES = CASES
archive.TOOLS = ("README.md","labels.py","test_labels.py","cases.py","collect.py","test_collect.py",
                 "patch.py","label_prompts.py","test_label_prompts.py")
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",link="base.txt")


def questions():
    need(digest(BANK.read_bytes())=="5e9895d7237ab395a51aba479acb8cbc80afc8cffc6eb7761a11681df8340e7d","Question bank")
    rows = list(runpy.run_path(str(BANK))["cases"]())
    pilot = (BATCH/"labels/pilot/demo.jsonl").read_bytes()
    need(digest(pilot)=="0593d43139e2f54985ab3a5391314c76a60d8b1d953201d62d87326e639ab4b9","Earlier cases")
    seen = {json.loads(line)["prompt"] for line in pilot.splitlines()}
    messages = {q["prompt"] for q,_ in rows}
    positions = [q["choices"].index(expected) for q,expected in rows[:12]]
    need(len(rows)==len(messages)==16 and not seen&messages and sorted(positions)==sorted(list(range(6))*2),
         "Overlap or changed label positions")
    return rows


QUESTIONS = questions()


def verify_history(parent,added,delta):
    raw = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(raw)) as tree:
        files = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
    need(parent==files,"Different source at measured revision")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        generated = work/"client.patch"
        sp.run([sys.executable,"-BS",CLIENT/"patch.py",work,generated],check=True)
        for label,body in (("archived",delta),("regenerated",generated.read_bytes())):
            dst = work/label
            dst.mkdir()
            sp.run(["git","apply","--no-index","--whitespace=error-all","-"],input=body,cwd=dst,check=True)
            files = {str(p.relative_to(dst)):digest(p.read_bytes()) for p in dst.rglob("*") if p.is_file()}
            need(files==added,"Different "+label+" client")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Changed parent")
    prior = (PRIOR/"launch.sha256").read_bytes()
    code = (PRIOR/"source.sha256").read_bytes()
    receipt = (PRIOR/"build.json").read_bytes()
    need(digest(prior)=="c325ff3c5bff06c6a9b5d0ef36b070e2b96a8965dbaf7f02914a9c328284956f" and
         digest(code)=="13cfd4143c797b5f88c86929d1ac7234efcbfa44a4545d90018fe9b527cfac93" and
         digest(receipt)=="fed32504651cec229e85032e93de6d4a1147a533082748eca7284af0c31219b0","Different CPU build")
    original = table(prior)
    server = original.pop(q.BINARY)
    original.pop("driver/rewind.py")
    info = json.loads(receipt)
    need(ledger(original)==code and server==info["server"] and digest(code)==info["source"],"Server or build sources")
    parent = table(meta["parent.sha256"])
    need(len(parent)==358 and parent.keys()==original.keys() and
         {k for k in parent if parent[k]!=original[k]}=={"scripts/batch_prompts.py","tests/test_prefix_blocks.py"},
         "Different native sources")
    added = {k:digest((CLIENT/Path(k).name).read_bytes()) for k in NEW}
    need(added[NEW[0]]==digest((BATCH/"labels/pilot/message_first.py").read_bytes()),"Changed pilot wording")
    need(not parent.keys()&added.keys() and meta["before.sha256"]==b"" and ledger(added)==meta["after.sha256"]
         and ledger(parent|added)==meta["source.sha256"],"Expected only two new Python files")
    pins = meta["launch.sha256"]
    q.identity(pins)
    need(table(pins)==parent|added|{q.BINARY:server,q.DRIVER:digest(Path(q.__file__).read_bytes())},
         "Source, driver or server changed")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)=="07b32a76faba22b6ee61369846d186765c03d5e9c4934994500b88d88f764856","Changed patch")
    if source:
        q.snapshot(source.resolve(),pins)
    if history:
        verify_history(parent,added,delta)
    return dict(base=BASE,parent=PARENT,previous=digest(prior),server=server,source=digest(meta["source.sha256"]),
                cases=digest(BANK.read_bytes()),manifest=digest(pins),patch=digest(delta))


def name(key,ext):
    return f"label199-{key}.{ext}"


def budget(choices):
    # A short label contributes its end at the first distinguishing
    # length. Compare the entire candidate set at every length.
    return next(n for n in range(1,max(map(len,choices))+2)
                if len({choice[:n] for choice in choices})==len(choices))


def grade(doc,width):
    """Count choices separately from agreement with full generation."""
    a,b = doc["launches"]
    need((a["arm"],b["arm"])==ARMS,"Wrong controls")
    for run in (a,b):
        rows = run["rows"]
        need(len(rows)==17 and rows[0]==rows[-1],"Missing or different reset")
    answers = []
    for (case,expected),full,short in zip(QUESTIONS,a["rows"][:-1],b["rows"][:-1],strict=True):
        choices,key = case["choices"],case["id"]
        grammar = "root ::= "+" | ".join(map(json.dumps,choices))
        need(full["grammar"]==short["grammar"]==grammar and full["template"]==short["template"]
             and full["ids"]==short["ids"] and full["steps"]==1+max(map(len,choices))
             and short["steps"]==budget(choices),"Changed input, grammar or budget")
        u,v = full["answer"],short["answer"]
        text = v["model_text"]
        option = u["model_text"]
        m,n = u["generated_tokens"],v["generated_tokens"]
        need(full["id"]==short["id"]==u["id"]==v["id"]==key and u["prompt_tokens"]==v["prompt_tokens"]==len(full["ids"])
             and u["stop"]=="eos" and u["label"]==v["label"]==option and option in choices and text
             and 0<n<=m<=full["steps"] and n<=short["steps"],"Unexpected answer or length")
        if v["stop"]=="limit":
            need([x for x in choices if x.startswith(text)]==[option] and n==short["steps"],"Ambiguous prefix")
        else:
            need(v["stop"]=="eos" and text==option and m==n,"Missing answer ending")
        need(len(full["trace"])==3*m and short["trace"]==full["trace"][:3*n],"Changed shared prefix")
        for i,(score,token) in enumerate(zip(full["trace"][1::3],full["trace"][2::3],strict=True)):
            pos = len(full["ids"])-1+i
            need(re.fullmatch(f"llmcpu slots scores 0 {pos} {int(i==0)} {width} [a-f0-9]{{64}}",score)
                 and re.fullmatch(r"llmcpu delivered \d+",token),"Incomplete vocabulary row")
        answers.append(dict(id=key,expected=expected,label=option,model_text=text,stop=v["stop"],
                            full=m,bounded=n,prompt=u["prompt_tokens"]))
    for name,rows in (("route",answers[:12]),("shared",answers[12:]),("total",answers)):
        count = sum(x["bounded"] for x in rows)
        stats = dict(rows=len(rows),correct=sum(x["expected"]==x["label"] for x in rows),
                     prompts=sum(x["prompt"] for x in rows),fp32=count*width,full=sum(x["full"] for x in rows),
                     bounded=count,full_eos=len(rows),bounded_eos=sum(x["stop"]=="eos" for x in rows))
        need(doc["summary"][name]==stats,"Different score, stop or answer count for "+name)
    return answers


def clocks(doc):
    """Reconstruct every ratio and ordering split from the line-delivery clocks."""
    launches = doc["launches"]
    need(len(launches)==8 and set(doc["summary"])==set(METRICS),"Missing launches or intervals")
    stamps = {arm:[] for arm in ARMS}
    previous = 0
    for i,e in enumerate(launches):
        arm = "full" if i in (0,3,5,6) else "bounded"
        t = e["clock_ns"]
        need(e["arm"]==arm and e["pair"]==1+i//2 and e["exit"]==0 and len(t)==18 and
             previous<t[0]<t[1] and all(x<=y for x,y in zip(t,t[1:])),"Changed timing order")
        stamps[arm].append([x-t[0] for x in t])
        previous = t[-1]
    for metric,(index,_) in METRICS.items():
        a,b = ([t[index] for t in stamps[arm]] for arm in ARMS)
        ratios = [x/y for x,y in zip(a,b,strict=True)]
        stats = dict(full=median(a)/1e6,bounded=median(b)/1e6,ratios=ratios,wins=sum(v>1 for v in ratios),
                     paired=median(ratios),combined=sum(a)/sum(b),full_first=median([ratios[0],ratios[3]]),
                     bounded_first=median(ratios[1:3]))
        need(doc["summary"][metric]==stats,"Different paired times "+metric)


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown raw files")
    records = {}
    for key in keys:
        tag,phase = CASES[key]
        model,width = TAGS[tag]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                proof = tag+"-"+mode
                need(proof in records,"Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = q.validate(raw[name(key,"json")],pins,*refs)
        cfg = doc["config"]
        need(doc["phase"]==phase and (cfg["key"],cfg["model"],cfg["width"])==(tag,model,width)
             and q.console(doc)==raw[name(key,"log")],"Different setup or transcript")
        entry = records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                                    summary=doc["summary"])
        if phase=="time":
            clocks(doc)
        else:
            entry["answers"] = grade(doc,width)
    return records


def report(records):
    lines = ["# Classifying 16 messages with literal labels","",
             "[Method](README.md) · [Questions and intended labels](cases.py) · [Answers and timing pairs](captures.json)","",
             "Full decoding and bounded decoding selected the same label on all 16 requests within each check. "
             "Correct counts agreement with the intended label. The reset repeats the first message and is excluded. "
             "Token columns count only generated tokens. Full decoding reached EOS for all 16 answers. "
             "The FP32 total counts vocabulary scores checked at decisions shared by both modes.","",
             "| Model | CPU path | Log | Group | Correct | Full tokens | Bounded tokens | Bounded EOS | Matched FP32 |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    mistakes = []
    for k,entry in records.items():
        tag,phase = CASES[k]
        if phase=="time":
            continue
        model = TAGS[tag][0]
        cpu = "AVX-512" if phase=="check" else "AVX2"
        for group,title in (("route","Routes"),("shared","Shared prefixes"),("total","All")):
            s = entry["summary"][group]
            lines.append(f"| {model} | [{cpu}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | "
                         f"{title} | {s['correct']}/{s['rows']} | {s['full']} | {s['bounded']} | "
                         f"{s['bounded_eos']}/{s['rows']} | {s['fp32']:,} |")
        for row in entry["answers"]:
            if row["label"]!=row["expected"]:
                mistakes.append(f"| {model} | {cpu} | {row['id']} | {row['expected']} | {row['label']} |")
    if mistakes:
        lines += ["","## Messages that missed the intended label","",
                  "Both modes made the same choice on each of these messages.","",
                  "| Model | CPU path | Message | Intended | Selected |","| --- | --- | --- | --- | --- |",*mistakes]
    lines += ["","The 16 hand-written examples cover six routes and four prefix cases. "
              "They are too few to estimate general classification accuracy."]
    timed = [k for k in records if k.endswith("-time")]
    if timed:
        lines += ["","## Fresh command timings","",
                  "Times are medians in milliseconds from launching Python. Replies are complete output lines. "
                  "Process exit includes shutdown. Each paired ratio divides full time by bounded time within "
                  "a round and takes the median across four rounds. Above one favors bounded decoding. "
                  "Order columns split the pairs by which mode ran first. Overall divides the summed times.","",
                  "| Model | Log | Interval | Full ms | Bounded ms | Paired | Bounded wins | Full first | Bounded first | Overall |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in timed:
            model = TAGS[CASES[k][0]][0]
            for metric,(_,label) in METRICS.items():
                s = records[k]["summary"][metric]
                lines.append(f"| [{model}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | {label} | "
                             f"{s['full']:,.2f} | {s['bounded']:,.2f} | {s['paired']:.3f}× | {s['wins']}/4 | "
                             f"{s['full_first']:.3f}× | {s['bounded_first']:.3f}× | {s['combined']:.3f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


if __name__=="__main__":
    archive.main(folder=HERE)
