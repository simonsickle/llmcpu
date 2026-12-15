"""Audit the saved split-KV comparisons offline, using only the standard library.

With no arguments, check every bundled report, the frozen build identities and
the complete set of negative and positive controls. Paths can also be checked
individually for reproductions from fresh binaries.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
MODELS = {
    "smollm2-135m": (49152,"2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"),
    "smollm2-135m-q4-0": (49152,"bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"),
    "granite-moe": (49155,"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
    "qwen3-0.6b": (151936,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "qwen2.5-1.5b": (151936,"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen2.5-1.5b-q4-0": (151936,"dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb"),
}
SERVER = "e210afd4c529f41aca2103b4cffe1ea8b6654f730254b040a2da27bf6f3b7a71"
ORIGINAL = "4b9ed4290036b9f5eb575ae6b0516a16c1a626872f1cd03f2d43da86cd166275"
GRAPH = "7ef27f1acdc6114c107090d3cdfc63b596ea9f2b454c7be281f6a4a86b62c62a"
TUNER = "77e660364b2931f0b6bfaac2be50cf5ba68e7756719f6b73c5c3ebc3fde97f80"
PLANS = dict(os4=dict(threads=4,mask=None),os3=dict(threads=3,mask=None),
             mask3=dict(threads=3,mask="0x15"),mask4=dict(threads=4,mask="0x17"),
             split=dict(threads=3,mask="0x15",batch_threads=4,batch_mask="0x17",batch_min=128))
OLD = {"os4":"default","mask3":"one_pool","split":"split"}
ENVELOPE = {"kind","available_cpus","visible_order","cpu_max","mask_policy","settings","binary_sha256",
            "model","model_sha256","tuner_sha256","weights","ctx","steps"}
SHAPES = [[64,9,256],[64,9,512],[64,9,768],[128,12,512],[128,16,1024],
          [64,16,1536],[128,32,2048],[64,8,513],[128,8,1041]]


def require(ok,why):
    if not ok:
        raise ValueError(why)


def same(a,b,why):
    if type(b) is dict:
        require(type(a) is dict and a.keys()==b.keys(),why)
        for key in b:
            same(a[key],b[key],why+"."+key)
    elif type(b) is list:
        require(type(a) is list and len(a)==len(b),why)
        for x,y in zip(a,b):
            same(x,y,why)
    elif type(b) is float:
        require(type(a) in (int,float) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15),why)
    else:
        require(type(a) is type(b) and a==b,why)


def sha(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value)


def positive(value):
    return type(value) in (int,float) and math.isfinite(value) and value>0


def read(path):
    def object_pairs(items):
        obj = dict(items)
        require(len(items)==len(obj),"Duplicate JSON key")
        return obj
    def fail(text):
        raise ValueError("Nonfinite number")
    return json.loads(path.read_text(encoding="utf8"),object_pairs_hook=object_pairs,parse_constant=fail)


def batch(plan):
    return dict(threads=plan.get("batch_threads",plan["threads"]),mask=plan.get("batch_mask",plan["mask"]),
                strict=False,min_tokens=plan.get("batch_min",2),matrix_rows=0,expert_rows=0,expert_strip=0)


def envelope(d,extra,strict):
    require(set(d)==ENVELOPE|extra,"Report schema")
    alias = d["model"]
    same(d["model_sha256"],[MODELS[alias][1]],"Model identity")
    require(sha(d["binary_sha256"]) and sha(d["tuner_sha256"]),"Bad artifact hash")
    same(d["available_cpus"],list(range(5)),"CPU allowance")
    same(d["visible_order"],[0,2,4,1,3],"Cache domain order")
    same(d["settings"],{k:v for k,v in PLANS.items() if k!="split"},"Base settings")
    same(d["ctx"],1024,"Context")
    require(d["mask_policy"]=="nested" and d["weights"] in ("mapped","repack"),"Mask or layout")
    n,p = d["cpu_max"]
    require(type(n) is type(p) is int and p>0 and n==4*p,"CPU quota")
    if strict:
        require(d["tuner_sha256"]==TUNER and d["weights"]=="mapped","Wrong release settings")
        expected = ORIGINAL if d.get("parts",4) is None else SERVER
        require(d["binary_sha256"]==expected,"Wrong bundled CPU server")
    return MODELS[alias][0]


def graph(d,strict=False):
    require(set(d)=={"binary_sha256","cpus","avx2","shapes","rows"} and sha(d["binary_sha256"]),"Graph schema")
    require(type(d["avx2"]) is bool and d["cpus"] and sorted(set(d["cpus"]))==d["cpus"] and
            all(type(c) is int and c>=0 for c in d["cpus"]),"Graph placement")
    if strict:
        require(d["binary_sha256"]==GRAPH and d["cpus"]==[0,2,4],"Graph build or CPU set")
    same(d["shapes"],SHAPES,"Synthetic geometry")
    values = sum(4*h*w for w,h,_ in SHAPES)
    active = [(3,4),(4,3),(3,3),(4,4),(1,4),(2,4),(5,4),(3,5),(2,1),(5,2)]
    controls = ["","0","2x","-1","65","2147483647777777"]
    order = [(i,None,False) for i in range(1,6)]+[(a,b,False) for a,b in active]
    order += [(3,k,False) for k in controls]+[(3,4,True)]
    require(len(d["rows"])==len(order),"Synthetic coverage")
    roots, drift = {}, {}
    for row,(workers,parts,stock) in zip(d["rows"],order):
        enabled = type(parts) is int and not stock
        marker = [f"llmcpu KV parts {parts} workers {workers}"] if enabled else []
        if parts is None:
            require(sha(row["sha256"]),"Root FP32 digest")
            roots[workers] = row["sha256"]
        expected = dict(workers=workers,requested=parts,stock=stock,events=marker,
                        sha256=roots[parts if enabled else workers])
        if enabled:
            changed = row["changed_from_original"]
            require(type(changed) is int and 0<=changed<=values-4*64*9 and (changed>0)==(workers!=parts),
                    "Wrong negative control")
            pair = tuple(sorted((workers,parts)))
            require(drift.setdefault(pair,changed)==changed,"Different reverse mismatch count")
            expected.update(compared=values,changed_from_original=changed,incorrect=0)
        same(row,expected,f"Graph {workers} / {parts}")
    require(len(set(roots.values()))==5,"Original worker counts did not expose drift")
    return dict(avx2=d["avx2"],values_per_arm=values,active_pairs=len(active),
                unchanged_controls=len(controls)+1,baseline_3_vs_4=drift[3,4])


def compare(gold,observed,report,width):
    same(observed["input_sha256"],gold["input_sha256"],"Different inputs")
    diffs = [i for i,(x,y) in enumerate(zip(gold["scores_sha256"],observed["scores_sha256"],strict=True)) if x!=y]
    n,total = gold["prompt_n"],gold["output_n"]
    first = None
    if diffs:
        i=diffs[0]
        first=dict(index=i,position=n-1+i,expected=gold["scores_sha256"][i],observed=observed["scores_sha256"][i])
    # Token digests authenticate equality. The two recorded IDs and their first
    # differing location cannot be reconstructed from a sequence digest.
    changed = gold["output_sha256"]!=observed["output_sha256"]
    event, count = None,0
    shared=total
    if changed:
        event = report["first_token"]
        i = event["index"]
        count = report["different_tokens"]
        require(type(i) is int and i in diffs and type(count) is int and 1<=count<=total-i,
                "Inconsistent token change")
        a,b = event["expected"],event["observed"]
        require(type(a) is type(b) is int and 0<=a<width and 0<=b<width and a!=b,"Invalid changed token")
        event=dict(index=i,position=n-1+i,expected=a,observed=b)
        shared = i+1
    same(report,dict(first_token=event,first_fp32=first,different_tokens=count,identical_history_rows=shared,
                     different_fp32_same_history=[i for i in diffs if i<shared],different_fp32_all=len(diffs)),
         "Inconsistent FP32 comparison")
    return not changed and not diffs


def trace(d,strict=False):
    width = envelope(d,{"input_lengths","parts","original","exact_vs_cpu_os4","runs","comparisons"},strict)
    inputs = d["input_lengths"]
    require(type(inputs) is list and inputs and all(type(n) is int and 2<=n<=512 for n in inputs)
            and len(inputs)==len(set(inputs)),"Cases")
    steps = d["steps"]
    require(type(steps) is int and 4<=steps<=128,"Budget")
    if strict:
        require(steps==16,"Original budget")
    parts = d["parts"]
    require(parts is None or (type(parts) is int and parts==4),"Unknown split count")
    cases = {"warm":(32,4),**{str(n):(n,steps) for n in inputs},"reset":(32,4)}
    late = sum(int(n-1+i>=256) for n,m in cases.values() for i in range(1,m))
    require(not parts or late>0,"Empty late-context trial")
    plans = {f"{group}_{arm}":plan for group in ("cpu","stock","fixed") for arm,plan in PLANS.items()
             if group!="fixed" or (parts and plan["threads"]==3)}
    runs = d["runs"]
    require(list(runs)==list(plans),"Coverage or order")
    grouped, input_ids, verdict = {},{},{}
    for mode,plan in plans.items():
        run = runs[mode]
        stock, fixed = mode.startswith("stock_"),mode.startswith("fixed_")
        marker = ["llmcpu KV parts 4 workers 3"] if fixed else []
        expected=dict(options=plan,batch=batch(plan),parts=parts if fixed else None,stock=stock,
                      trace=dict(views=8+len(inputs)*steps,rows_ge256=late,kv=marker,
                                 greedy_fast_path=not stock,slot=0,width=width))
        same({k:v for k,v in run.items() if k!="requests"},expected,"Trace or worker mismatch")
        rows = run["requests"]
        require(list(rows)==list(cases),"Request sequence")
        for name,(n,m) in cases.items():
            r = rows[name]
            require(set(r)=={"slot","case","prompt_n","output_n","input_sha256","output_sha256","scores_sha256"},
                    "Unexpected request fields")
            same([r["slot"],r["case"],r["prompt_n"],r["output_n"]],[0,name,n,m],"Position or owner")
            seq = r["scores_sha256"]
            require(type(seq) is list and len(seq)==m and all(map(sha,seq)) and sha(r["output_sha256"]) and
                    sha(r["input_sha256"]) and input_ids.setdefault(n,r["input_sha256"])==r["input_sha256"],
                    "Score count or input changed")
            key = (4 if fixed else plan["threads"],n,m)
            state=(r["output_sha256"],seq)
            require(grouped.setdefault(key,state)==state,"Different scores or IDs at one split count")
            if key[0]==3:
                baseline=grouped[4,n,m][1]
                require(all(x==y for i,(x,y) in enumerate(zip(seq,baseline)) if i==0 or n-1+i<256),
                        "Changed score before split decoding")
        if mode=="cpu_os4":
            continue
        target = {"cpu_os4"}
        if stock or fixed:
            target.add("cpu_"+mode.split("_",1)[1])
        if stock and mode!="stock_os4":
            target.add("stock_os4")
        links = d["comparisons"][mode]
        require(set(links)==target,"Missing comparison")
        for reference,claims in links.items():
            require(list(claims)==list(cases),"Partial comparison")
            gold=runs[reference]["requests"]
            flags=[compare(gold[k],rows[k],claims[k],width) for k in cases]
            if reference=="cpu_os4":
                verdict[mode]=all(flags)
    require(len(set(input_ids.values()))==len(input_ids),"Distinct prompt lengths share an input digest")
    require(set(d["comparisons"])==set(verdict),"Unknown comparison")
    same(d["exact_vs_cpu_os4"],verdict,"Incorrect verdict")
    if d["original"] is not None:
        root=d["original"]["binary_sha256"]
        require(sha(root),"Missing previous binary")
        same(d["original"],dict(rounds=3,binary_sha256=root,same_binary=root==d["binary_sha256"],matched=list(OLD)),
             "Search metadata")
    old = d["comparisons"]["cpu_os3"]["cpu_os4"]
    for mode in ("cpu_mask3","cpu_split","stock_mask3","stock_os3","stock_split"):
        same(d["comparisons"][mode]["cpu_os4"],old,"Inconsistent negative controls")
    for mode in ("stock_mask3","stock_os3","stock_split"):
        same(d["comparisons"][mode]["stock_os4"],old,"Stock-only negative control")
    if parts:
        for mode in ("os3","mask3","split"):
            for name,row in old.items():
                inverse = d["comparisons"]["fixed_"+mode]["cpu_"+mode][name]
                if row["first_token"] is not None:
                    a,b = row["first_token"],inverse["first_token"]
                    same(b,dict(a,expected=a["observed"],observed=a["expected"]),"Reverse token comparison")
                    same(inverse["different_tokens"],row["different_tokens"],"Reverse changed token count")
    if strict and d["model"]=="smollm2-135m" and "248" in old:
        change = old["248"]
        same(change["first_token"],dict(index=14,position=261,expected=788,observed=49),"SmolLM2 ID control")
        same(change["different_fp32_same_history"],[11,12,13,14],"SmolLM2 row control")
        same(change["different_tokens"],2,"SmolLM2 changed ID count")
    return dict(model=d["model"],parts=parts,rows_per_run=8+len(inputs)*steps,late_rows_per_run=late,
                fixed_runs=sum(k.startswith("fixed") for k in runs),
                first_score={k:v["first_fp32"]["position"] for k,v in old.items() if v["first_fp32"]},
                first_token={k:v["first_token"]["position"] for k,v in old.items() if v["first_token"]})


def worker(d,strict=False):
    """Check the original reference hashes. The repository's separate tuner auditor checks speed decisions."""
    require(set(d)=={"steps","ctx","settings","selected","launcher","input_lengths","available_cpus","stats",
                     "rounds","model_sha256","binary_sha256"},"Original worker report fields")
    require(d["selected"]=="default" and d["launcher"]==["--weights","mapped"],"Search outcome")
    require(sha(d["binary_sha256"]) and (not strict or d["binary_sha256"]==ORIGINAL),"Search server")
    alias, = [k for k,(_,h) in MODELS.items() if [h]==d["model_sha256"]]
    same(d["settings"],{OLD[k]:PLANS[k] for k in OLD},"Search settings")
    same([d["steps"],d["ctx"],d["available_cpus"],d["input_lengths"]],
         [16,1024,list(range(5)),[32,248,509]],"Search configuration")
    expected = ["32","248","509"]
    modes = list(OLD.values())
    require(len(d["rounds"])==3,"Search rounds")
    prior, inputs = {},{}
    for i,trial in enumerate(d["rounds"]):
        require(list(trial)==modes[i:]+modes[:i],"Search mode rotation")
        for arm,run in trial.items():
            require(set(run)=={"batch","weights","setup_s","requests"} and positive(run["setup_s"]),"Search setup")
            same(run["batch"],batch(d["settings"][arm]),"Search prompt pool")
            require(run["weights"]=="mapped" and list(run["requests"])==
                    ["warm",*expected[i:],*expected[:i],"reset"],"Search order or layout")
            for name,row in run["requests"].items():
                probe = name in ("warm","reset")
                n,m=(32,4) if probe else (int(name),16)
                require(set(row)=={"case","timings","ttft_s","wall_s","input_sha256","output_sha256"} and
                        set(row["timings"])=={"prompt_ms","predicted_ms","predicted_n"} and
                        all(positive(row["timings"][k]) for k in ("prompt_ms","predicted_ms")) and
                        positive(row["ttft_s"]) and positive(row["wall_s"]) and row["ttft_s"]<=row["wall_s"],
                        "Search request")
                require(row["case"]==name and type(row["timings"]["predicted_n"]) is int and
                        row["timings"]["predicted_n"]==m,"Search token budget")
                for field,book,key in (("input_sha256",inputs,n),("output_sha256",prior,(arm,n,m))):
                    h=row[field]
                    require(sha(h) and book.setdefault(key,h)==h,"Search digest drift")
    changes = {}
    for arm in modes:
        require(prior[arm,32,4]==prior["default",32,4],"Search probe changed")
        changed = sorted(k for k in expected if prior[arm,int(k),16]!=prior["default",int(k),16])
        same(d["stats"][arm]["changed_ids"],changed,"Search changed IDs")
        if changed:
            same(d["stats"][arm]["qualified"],False,"Different outputs accepted")
        changes[arm]=changed
    return dict(model=alias,changed=changes)


def timing(d,strict=False):
    envelope(d,{"rounds","summary","cpu_counters","source_sha256"},strict)
    same(d["source_sha256"],dict(queries="954968a7a62d18e4516c3821765c9bcc619375287728fa4b31410695b9507177",
         edit="88525232124b0b7151fef8118802991270bd00e9b909065173ffa13e703638de"),"Prompt source")
    same(d["cpu_counters"],["usage_usec","nr_periods","nr_throttled","throttled_usec"],"Cgroup counters")
    rounds = d["rounds"]
    require(d["weights"]=="mapped" and type(d["steps"]) is int and d["steps"] in (32,64)
            and type(rounds) is list and len(rounds) in (4,8),"Timing coverage")
    names = ["os4","plain_split","fixed_split","fixed3"]
    order = [(0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)]
    opts = [PLANS[k] for k in ("os4","split","split","mask3")]
    inputs, outputs, times = {},{},{}
    for i,trial in enumerate(rounds):
        require(list(trial)==[names[k] for k in order[i%4]],"Unbalanced trial order")
        prompts=["edit","queries"] if i%2 else ["queries","edit"]
        for arm,key in enumerate(names):
            run = trial[key]
            require(set(run)=={"options","batch","markers","setup_s","requests"} and positive(run["setup_s"]),
                    "Timing launch")
            same(run["options"],opts[arm],"Timing options")
            same(run["batch"],batch(opts[arm]),"Timing prompt pool")
            same(run["markers"],["llmcpu KV parts 4 workers 3"] if arm>=2 else [],"Timing KV evidence")
            require(list(run["requests"])==["warm",*prompts,"reset"],"Timing prompt order")
            for name,r in run["requests"].items():
                probe = name in ("warm","reset")
                require(set(r)=={"case","prompt_n","input_sha256","output_sha256","wall_s","ttft_s",
                        "cpu_delta","timings"} and r["case"]==name,"Timing row schema")
                n = r["prompt_n"]
                require(type(n) is int and (n==32 if probe else 256<=n<=1022-d["steps"]),"Prompt range")
                case = "probe" if probe else name
                group = "negative" if arm==1 and not probe else "exact"
                identity = n,r["input_sha256"]
                require(sha(identity[1]) and inputs.setdefault(case,identity)==identity,"Timing input drift")
                h = r["output_sha256"]
                require(sha(h) and outputs.setdefault((group,case),h)==h,"Timing output drift")
                t = r["timings"]
                require(set(t)=={"prompt_ms","predicted_ms","predicted_n"},"Timing fields")
                same(t["predicted_n"],4 if probe else d["steps"],"Timing token budget")
                vector = (r["wall_s"],t["prompt_ms"],t["predicted_ms"])
                require(all(map(positive,vector)) and positive(r["ttft_s"]) and r["ttft_s"]<=vector[0],
                        "Invalid request time")
                c = r["cpu_delta"]
                require(type(c) is list and len(c)==4 and all(type(v) is int and v>=0 for v in c),"Counter deltas")
                if not probe:
                    times[i,arm,name]=vector
    require(len({v[1] for v in inputs.values()})==3,"Prompts have duplicate hashes")
    pairs = {"split_vs_default":(0,2),"single_vs_default":(0,3),"split_cost":(1,2),
             "split_vs_single":(3,2),"plain_vs_default":(0,1)}
    changed = [k for k in ("queries","edit") if outputs["negative",k]!=outputs["exact",k]]
    def stat(values):
        center = median(values)
        return dict(median=center,wins=sum(v>1 for v in values),mad=median(abs(x-center) for x in values))
    expected = {}
    for label,pair in pairs.items():
        expected[label] = {}
        for scope in ("queries","edit","both"):
            cases = ["queries","edit"] if scope=="both" else [scope]
            if 1 in pair and any(k in changed for k in cases):
                expected[label][scope]=None
                continue
            series=[[],[],[]]
            for i in range(len(rounds)):
                x,y = [list(map(sum,zip(*(times[i,arm,k] for k in cases)))) for arm in pair]
                for values,a,b in zip(series,x,y):
                    values.append(a/b)
            expected[label][scope] = dict(zip(("wall_s","prompt_ms","predicted_ms"),map(stat,series)))
    same(d["summary"],expected,"Timing ratios or eligibility")
    return dict(model=d["model"],rounds=len(rounds),steps=d["steps"],negative_changed=changed,
                wall={k:v["both"]["wall_s"]["median"] if v["both"] else None for k,v in expected.items()})


def cross_check(traces,roots,graphs,strict,complete):
    """Match controls against independent builds, repeated prompt runs and the old worker search."""
    if strict:
        require(len(graphs)==2 and {g["avx2"] for g in graphs}=={False,True},"Need both graph runs")
        require(set(roots)=={"smollm2-135m","qwen3-0.6b","granite-moe"},"Missing original searches")
        present = {(d["model"],d["parts"],tuple(d["input_lengths"])) for d in traces}
        required = {("smollm2-135m",None,(32,248,509)),("smollm2-135m",4,(248,)),
                    ("smollm2-135m",4,(32,248,509)),("granite-moe",4,(32,248,509)),
                    ("qwen3-0.6b",4,(32,248,509))}
        if complete:
            required |= {("smollm2-135m",4,(241,242,248,255,256,257,509))}
        require(required<=present,"Missing root, full, focused or boundary run")
        full = [d for d in traces if d["parts"]==4 and d["input_lengths"]==[32,248,509]]
        require(len(full)==3,"Repeated or missing full replay")
        controls = [d["comparisons"]["cpu_os3"]["cpu_os4"] for d in full]
        stats = [sum(d["runs"]["cpu_os3"]["trace"]["rows_ge256"] for d in full),
                 sum(r["different_fp32_all"] for c in controls for r in c.values()),
                 sum(len(r["different_fp32_same_history"]) for c in controls for r in c.values())]
        fixed_rows = [run["trace"] for d in full for name,run in d["runs"].items() if name.startswith("fixed_")]
        stats += [sum(r["views"] for r in fixed_rows),sum(r["width"]*r["views"] for r in fixed_rows)]
        same(stats,[66,47,42,504,42040824],"Combined controls and fixed coverage")
    if len(graphs)>1:
        for g in graphs[1:]:
            same(g["binary_sha256"],graphs[0]["binary_sha256"],"Different graph builds")
            same(g["rows"],graphs[0]["rows"],"Synthetic graph drift")
    existing = {}
    for d in traces:
        model=d["model"]
        full = d["input_lengths"]==[32,248,509]
        if strict:
            require((d["original"] is not None)==full,"Missing prior search metadata")
        if d["original"] is not None and model in roots:
            same(d["original"]["binary_sha256"],roots[model]["binary_sha256"],"Wrong search binary")
        for mode,run in d["runs"].items():
            arm = mode.split("_",1)[1]
            for case,r in run["requests"].items():
                key=(model,d["weights"],mode,r["prompt_n"],r["output_n"])
                state=(r["input_sha256"],r["output_sha256"],r["scores_sha256"])
                require(existing.setdefault(key,state)==state,"Cross-build FP32 or ID drift")
                if not mode.startswith("cpu_") or arm not in OLD or model not in roots or d["weights"]!="mapped":
                    continue
                for trial in roots[model]["rounds"]:
                    old = trial[OLD[arm]]["requests"].get(case)
                    if old is not None and r["output_n"]==old["timings"]["predicted_n"]:
                        same([r["input_sha256"],r["output_sha256"]],[old["input_sha256"],old["output_sha256"]],
                             "Control no longer reproduces original worker identities")


def audit(paths,strict=False,complete=False):
    traces, roots, graphs, result = [],{},[],{}
    measured = set()
    for path in paths:
        d=read(path)
        try:
            if d.get("kind")=="guest_single_slot_fp32":
                summary=trace(d,strict)
                traces.append(d)
            elif d.get("kind")=="fixed_kv_time":
                summary=timing(d,strict)
                if complete:
                    require(summary["model"] not in measured and summary["rounds"]==4 and
                            summary["steps"]==32,"Expected one four-round, 32-token timing per model")
                    measured.add(summary["model"])
            elif "shapes" in d:
                summary=graph(d,strict)
                graphs.append(d)
            elif "selected" in d:
                summary=worker(d,strict)
                require(summary["model"] not in roots,"Duplicate worker reference")
                roots[summary["model"]]=d
            else:
                raise ValueError("Unknown report type")
        except (KeyError,TypeError,ValueError,IndexError,ArithmeticError,AttributeError) as ex:
            raise ValueError(f"{path.name} ({ex})") from ex
        require(path.name not in result,"Duplicate file name")
        result[path.name]=summary
    cross_check(traces,roots,graphs,strict,complete)
    if complete:
        require(measured=={"granite-moe","qwen3-0.6b","smollm2-135m"},"Missing timing control")
    return result


def manifest(folder):
    pairs = [(line[:64],line[66:]) for line in (folder/"SHA256SUMS").read_text().splitlines()]
    names = sorted(p.name for p in folder.glob("*.json"))
    require([filename for _,filename in pairs]==names,"Archive file list")
    for digest,filename in pairs:
        require(sha(digest) and hashlib.sha256((folder/filename).read_bytes()).hexdigest()==digest,
                "Digest mismatch for "+filename)
    return [folder/name for name in names]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path,nargs="*",help="Pass files for standalone structural and numerical checks")
    p.add_argument("--json",action="store_true",help="Machine-readable audit results")
    p.add_argument("--complete",action="store_true",help="Require all three full replays, timings and the boundary sweep")
    a=p.parse_args()
    try:
        data=audit(a.records or manifest(ROOT/"records"),strict=not a.records or a.complete,complete=a.complete)
    except (OSError,KeyError,ValueError,TypeError,ArithmeticError,AttributeError,IndexError) as ex:
        p.error(str(ex))
    if a.json:
        print(json.dumps(data,indent=2,allow_nan=False))
    else:
        for label,summary in data.items():
            print("Verified",label,json.dumps(summary,allow_nan=False))


if __name__=="__main__":
    main()
