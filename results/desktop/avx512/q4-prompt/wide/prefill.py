"""Compare the existing Q4_K tiled prompt kernel and its optional 16-row layout."""
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
from types import ModuleType

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(p/REL for p in HERE.parents if (p/REL/"gemv.py").is_file())


def source():
    # The shared server launcher and telemetry checks come from the earlier
    # singleton study. Its Q4 and Q6 opt-ins stay off in this comparison.
    entries = {k:h for h,k in (s.split("  ",1) for s in (FOUR/"SHA256SUMS").read_text().splitlines())}
    raw = (FOUR/"gemv.py").read_bytes()
    pins = (FOUR/"launch.sha256").read_bytes()
    if (sha256(raw).hexdigest()!=entries["gemv.py"] or sha256(pins).hexdigest()!=entries["launch.sha256"] or
            (entries["gemv.py"]+"  driver/gemv.py\n").encode() not in pins.splitlines(True)):
        raise ValueError("Different four-row controller or manifest")
    return raw


def controller():
    # Use a private namespace. Its original measurement protocol remains
    # available to check other archived runs in the same Python process.
    raw = source()
    module = ModuleType("prefill_transport")
    module.__file__ = __file__
    exec(compile(raw,str(FOUR/"gemv.py"),"exec"),module.__dict__)
    return module


g = controller()
need,same,digest,encode,ledger,table = g.need,g.same,g.digest,g.encode,g.ledger,g.table
MODELS,BINARY,DRIVER = g.MODELS,g.BINARY,"driver/prefill.py"
CHANGES = {"src/desktop/fold4.cpp","src/desktop/fold4_512.inc","tests/fold4.inc"}
ARMS = ("plain","w16")
FIRST = ("plain","w16","w16","plain","plain","w16")
MARKER = "llmcpu Q4_K dense 16x8 AVX-512 VNNI"
SHORT = ("8","16","24","32")
LONG = ("128","256","512","697")
TIMED = SHORT+LONG
CHECK = ("8","9","16","24","32","33","128","256","257","512","513","697")
REDUCED = ("8","33","128","513")
PROBES = ("8","16")
BULLETIN = "\n\n".join([g.QUESTIONS["brief"]]*4)+(
    "\n\nSummarize the schedule in several complete sentences in English. Explain how the changes affect readers.")
QUESTIONS = {"warm":g.QUESTIONS["warm"]} | dict.fromkeys(CHECK,BULLETIN)
CAPS = {"warm":16} | dict.fromkeys(CHECK,4)
CONFIG,REQUEST,CHECK_ROW,LAUNCH,CHECK_LAUNCH = g.config,g.request,g.checked_row,g.launch,g.verify_launch
identity,snapshot,schedule,contract,totals = g.identity,g.snapshot,g.schedule,g.contract,g.totals


def prepare(root,folder,server):
    parent,source_files,after = (table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after"))
    need(set(after)==CHANGES and parent.keys()==source_files.keys() and parent|after==source_files and
         all(parent[k]!=v for k,v in after.items()),"Expected three fold4 changes")
    pins = ledger({**source_files,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    return CONFIG(key,pins,phase) | dict(transport_sha256=digest(source()),arms=list(ARMS),
                                       prompt="suffix",timed_lengths=list(TIMED),probes=list(PROBES))


def tasks(m,pair):
    if "probe" in m:
        return [m["probe"]]
    if not pair:
        return ["warm",*(REDUCED if m["avx2"] else CHECK)]
    # Three rotations, each followed by its reverse. The two servers
    # in a pair get the same sequence of requests.
    start = (0,3,6)[(pair-1)//2]
    seq = TIMED[start:]+TIMED[:start]
    return ["warm",*(seq if pair%2 else seq[::-1])]


def switches(m,arm):
    need(arm in ARMS,"Unexpected tile")
    flags = {"LLMCPU_FOLD4_W16":"1"} if arm=="w16" else {}
    if m["avx2"]:
        flags.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    if not m["pairs"]:
        flags["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    return flags


def dispatch(m,arm,markers):
    need(type(markers) is list and all(type(s) is str and s.startswith("llmcpu ") and s.isascii() and
         s.isprintable() and not s.startswith((*g.TAGS,"llmcpu prefix ","llmcpu indexed ","llmcpu profile ",
         "llmcpu Q4_K dense x4","llmcpu Q6_K dense strip","llmcpu Q4_K GEMV ")) for s in markers) and
         markers==sorted(set(markers)) and "llmcpu greedy AVX2" in markers,"Invalid dispatch evidence")
    wide = not m["avx2"]
    isa = "AVX-512 VNNI" if wide else "AVX2"
    tiled = [s for s in markers if s.startswith("llmcpu Q4_K tiled ")]
    need(len(tiled)==1 and re.fullmatch("llmcpu Q4_K tiled "+isa+r" 128x256 (?:fma|separate) tail 2",tiled[0]),
         "Missing mapped tiled Q4_K prompt path")
    need("llmcpu Q4_K raw GEMV "+isa in markers,"Missing mapped singleton decoder")
    if not wide:
        need(not any("AVX-512" in s or "VNNI" in s for s in markers),"Unexpected wide instructions")
    seen = [s for s in markers if "Q4_K dense" in s]
    same(seen,[MARKER] if wide and arm=="w16" else [],"Wrong W16 dispatch")


def request(local,client,name,timed):
    if name=="warm":
        return REQUEST(local,client,name,timed)

    class Suffix:
        # Only /tokenize is intercepted. The existing driver sends exactly
        # these IDs to /completion and clocks that HTTP exchange.
        def json(self,route,body):
            reply = client.json(route,body)
            if route!="/tokenize":
                return reply
            self.source_ids = reply["tokens"]
            need(len(self.source_ids)>=int(CHECK[-1]),"Insufficient source tokens")
            return dict(tokens=self.source_ids[-int(name):])

        def __getattr__(self,key):
            return getattr(client,key)

    wrapper = Suffix()
    row = REQUEST(local,wrapper,name,timed)
    row["source_ids"] = wrapper.source_ids
    return row


def measurements(row):
    values = g.measurements(row)
    return dict(first=values["first"],prefill=row["prompt_ms"]/1000,wall=values["wall"])


def checked_row(r,name,m,timed):
    if name=="warm":
        return CHECK_ROW(r,name,m,timed)
    clock_fields = {"clock","predicted_ms","prompt_ms"} if timed else set()
    need(set(r)=={"name","prompt","ids","source_ids","tokens","text","text_sha256","stop","prompt_n",
                  "cache_n","cap","ignore_eos","predicted_n"}|clock_fields and r["name"]==name,"Request fields")
    source_ids,ids,tokens = r["source_ids"],r["ids"],r["tokens"]
    need(type(r["prompt"]) is str and r["prompt"].count(BULLETIN)==1 and r["prompt"]!=BULLETIN,
         "Different bulletin or missing template")
    need(all(type(seq) is list and all(type(t) is int and 0<=t<m["width"] for t in seq)
             for seq in (source_ids,ids,tokens)) and len(source_ids)>=int(CHECK[-1]) and
         ids==source_ids[-int(name):] and len(ids)==int(name) and len(tokens)==4,"Wrong input suffix or output IDs")
    need(type(r["text"]) is str and r["text"].strip() and digest(r["text"].encode())==r["text_sha256"],
         "Empty or changed answer")
    same([r[k] for k in ("prompt_n","cache_n","cap","ignore_eos","predicted_n","stop")],
         [int(name),0,4,True,4,"limit"],"Work, caching, cap or stop")
    if timed:
        measurements(r)
    return {k:v for k,v in r.items() if k not in clock_fields}


def probes(m,pair,arm):
    return not pair and not m["avx2"] and arm=="w16"


def launch(root,local,model,m,pair,arm,dry=False):
    entry = LAUNCH(root,local,model,m,pair,arm,dry)
    if not dry and probes(m,pair,arm):
        # A one-time server marker in a mixed run cannot establish which
        # length took that path. Isolate both smallest tile shapes.
        entry["probes"] = [LAUNCH(root,local,model,m|dict(probe=k),0,arm) for k in PROBES]
    return entry


def verify_launch(m,e,pair,arm,answers):
    extra = probes(m,pair,arm)
    record = dict(e)
    if extra:
        need(type(record.get("probes")) is list and len(record["probes"])==len(PROBES),"Missing isolated launches")
        isolated = record.pop("probes")
    CHECK_LAUNCH(m,record,pair,arm,answers)
    ids,text = record["rows"][1]["source_ids"],record["rows"][1]["prompt"]
    need(all(r["source_ids"]==ids and r["prompt"]==text for r in record["rows"][1:]),"Source changed by length")
    if extra:
        for name,probe in zip(PROBES,isolated,strict=True):
            CHECK_LAUNCH(m|dict(probe=name),probe,0,arm,answers)
            begin = 3*sum(len(r["tokens"]) for r in e["rows"][:tasks(m,0).index(name)])
            same(probe["trace"],e["trace"][begin:begin+3*CAPS[name]],"Isolated W16 score mismatch")


def record(a,b):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def order(arm):
        return median(r for r,k in zip(ratios,FIRST,strict=True) if k==arm)
    return dict(plain=median(a),w16=median(b),ratios=ratios,paired=median(ratios),wins=sum(y<x for x,y in zip(a,b)),
                plain_first=order("plain"),w16_first=order("w16"),overall=sum(a)/sum(b))


def summary(launches,timed):
    if not timed:
        a,b = launches
        same(b["trace"],a["trace"],"Scores, positions or deliveries changed")
        stats = a["metrics"]
        n = stats["tokens_predicted_total"]
        return dict(requests=len(a["rows"]),prompts=stats["prompt_tokens_total"],outputs=n,eos=1,fp32=151936*n,
                    markers={e["arm"]:e["kernels"].count(MARKER) for e in launches})
    data = {arm:[] for arm in ARMS}
    for e in launches:
        data[e["arm"]].append({r["name"]:measurements(r) for r in e["rows"][1:]})
    scopes = {k:(k,) for k in TIMED} | dict(short=SHORT,long=LONG,total=TIMED)
    result = {}
    for name,keys in scopes.items():
        tokens = sum(map(int,keys))
        rates = {}
        metrics = {}
        for metric in ("first","prefill","wall"):
            a,b = ([sum(rows[k][metric] for k in keys) for rows in data[arm]] for arm in ARMS)
            metrics[metric] = record(a,b)
            if metric=="prefill":
                rates = {arm:median(tokens/t for t in times) for arm,times in zip(ARMS,(a,b))}
        result[name] = dict(tokens=tokens,tps=rates,**metrics)
    return result


def line(e):
    counts = e["metrics"]
    parts = [str(e["pair"]),e["arm"],str(counts["prompt_tokens_total"]),"prompt",
             str(counts["tokens_predicted_total"]),"output","w16",str(e["kernels"].count(MARKER))]
    if e["pair"]:
        parts += [r["name"]+" %.6fs"%measurements(r)["prefill"] for r in e["rows"][1:]]
    if "probes" in e:
        parts.append("isolated 8 and 16")
    return " ".join(parts)


def console(doc):
    lines = [line(e) for e in doc["launches"]]
    result = doc["summary"]
    value = (f"paired prefill {result['total']['prefill']['paired']:.6f}" if doc["phase"]=="time"
             else f"{result['fp32']} FP32")
    lines.append(f"PASS {doc['config']['model']} {doc['phase']} {value} {digest(encode(doc))}")
    return ("\n".join(lines)+"\n").encode()


# Keep the original one-shot CPU launcher, source/affinity guards,
# measurements, counters, full FP32 traces, proof binding and CLI.
g.DRIVER,g.CHANGES,g.FIRST,g.ARMS = DRIVER,CHANGES,FIRST,ARMS
g.QUESTIONS,g.CAPS = QUESTIONS,CAPS
g.prepare,g.config,g.tasks,g.switches = prepare,config,tasks,switches
g.dispatch,g.request,g.checked_row = dispatch,request,checked_row
g.launch,g.verify_launch,g.summary,g.line,g.console = launch,verify_launch,summary,line,console
validate = g.validate


if __name__=="__main__":
    g.main()
