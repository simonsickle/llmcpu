"""Reconstruct credits, graphs, score ownership, output identity and dispatch offline."""
from collections import Counter,deque
import contract as c
from contract import eq,need,valid,Q,G,O,D


def controls(cfg,arm):
    n=c.slots(arm)
    value=dict(STOCK="0",TRACE="1",GREEDY="1",TEST_IDS="1",TEST_SLOT_LOGITS="1",
               MATRIX_ROWS="0",ROUTE_ROWS="0",ROUTE_SLAB="0",BATCH_MIN="2")
    if cfg["avx2"]:
        value.update(AVX512="0",VNNI="0")
    if cfg["weights"]=="mapped":
        value.update(DEMAND="1",INDEPENDENT="kv")
    elif cfg["model"]==Q:
        value.update(INDEPENDENT="kv")
    if cfg["case"]!="queue" and not c.direct(cfg,arm):
        value["PREFIX_BLOCKS"]="1"
        if cfg["model"]==O:
            value["PREFIX_OSS"]=O
        if arm=="partial":
            value["PREFIX_PARTIAL"]=Q
    if n>1:
        value["SLOT_POLICY"]="pool8" if n==8 else "exact"
        if cfg["model"]==D:
            value["SLOT_DENSE"]=D
    return {"LLMCPU_"+k:v for k,v in value.items()}


def flags(cfg,arm):
    n=c.slots(arm)
    total=n*cfg["ctx"]
    args=("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel "
          f"{n} -c {total} -t 3 -tb 3 --fit off --no-context-shift --reasoning off "
          f"--no-cache-prompt --ubatch-size 256 --batch-size {total}").split()
    if not c.direct(cfg,arm):
        args+=f"--cont-batching --no-kv-unified --threads-http {min(8, 2 * n)} --slots".split()
    args+="--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15".split()
    if cfg["weights"]=="mapped":
        args+="--load-mode mmap --no-repack".split()
    args.append("--no-warmup")
    if c.direct(cfg,arm):
        args+="--slots --no-kv-unified --cont-batching --threads-http 2".split()
    return args+"-lv 4 --no-log-prefix --no-log-timestamps".split()


def dispatch(run,cfg,arm):
    expected=controls(cfg,arm)
    changed=[k for k in sorted(expected.keys() | run["controls"].keys())
             if expected.get(k)!=run["controls"].get(k)]
    eq(run["controls"],expected,arm+" controls "+",".join(changed))
    expected=flags(cfg,arm)
    j=next((i for i,(a,b) in enumerate(zip(run["flags"],expected)) if a!=b),min(len(expected),len(run["flags"])))
    eq(run["flags"],expected,f"{arm} launch flags at {j}, expected "+str(expected[j:j+1]))
    eq(run["masks"],[c.CPUS],arm+" CPU placement")
    eq(run["slots"],c.slot_set(cfg,arm),arm+" slot capability")
    operators=run["operators"]
    eq(operators,sorted(set(operators)),arm+" operators")
    need("llmcpu greedy AVX2" in operators,arm+" missing greedy dispatch")
    if cfg["avx2"]:
        need(not any("VNNI" in x or "AVX-512" in x for x in operators),arm+" restricted dispatch")
    if cfg["weights"]=="mapped":
        need(run["mapped"] is True and run["repacked"] is False,arm+" not mapped")
        if cfg["model"] in (Q,G):
            q=cfg["model"]==Q
            isa=("AVX2-FMA" if q else "AVX2") if cfg["avx2"] else "AVX-512 VNNI"
            dot="llmcpu "+("Q8_0 GEMV " if q else "Q4_K raw GEMV ")+isa
            need(dot in operators,arm+" missing "+dot)
            if q:
                prompt="llmcpu Q8_0 "+("prompt AVX2-FMA" if cfg["avx2"] else "16-token prompt AVX-512 VNNI")
                need(prompt in operators,arm+" missing "+prompt)
        elif not cfg["avx2"]:
            need("llmcpu MXFP4 rows AVX-512 VNNI" in operators,arm+" missing MXFP4 dispatch")
    if c.slots(arm)>1:
        need("llmcpu independent rows 3" in operators,arm+" no ordered projections")


def graphs(run,cfg,arm):
    pending=[deque() for _ in range(c.slots(arm))]
    for row in run["rows"]:
        queue=pending[row["slot"]]
        for j in range(row["count"]):
            queue.append((row["i"],j))
    widths=Counter()
    for sid,n,prompt in run["views"]:
        need(all(type(t) is int for t in (sid,n,prompt)) and 0<=sid<len(pending) and
             1<=n<=len(pending)-sid and prompt in (0,1) and (n==1 or not prompt),arm+" graph shape")
        for j in range(n):
            need(pending[sid+j],arm+" extra score")
            _,pos=pending[sid+j].popleft()
            need(bool(prompt)==(pos==0),arm+" graph phase")
        widths[str(n)]+=1
    need(widths and not any(pending),arm+" missing graph")
    return dict(sorted(widths.items()))


def audit_run(cfg,arm,ids,run,requests):
    eq(run["arm"],arm,arm+" arm")
    eq(run["argv"],c.argv(cfg,arm),arm+" CLI options")
    dispatch(run,cfg,arm)
    direct=c.direct(cfg,arm)
    if not direct:
        need(valid(run["stdout"]),arm+" output digest")
        if arm!="prior":
            eq(run["smoke"],run["stdout"],arm+" unmodified command output")
        if cfg["case"]=="final":
            eq(run["status"],["complete","limit"],arm+" final statuses")
    else:
        need("smoke" not in run and "stdout" not in run and not run["emitted"],arm+" unexpected direct output")
    rows=run["rows"]
    eq(sorted(r["i"] for r in rows),list(range(len(ids))),arm+" input ownership")
    for row in rows:
        i=row["i"]
        label=f"{arm} input {i}"
        steps=requests[i].get("steps",cfg["steps"])
        count=row["count"]
        need(type(row["slot"]) is int and 0<=row["slot"]<c.slots(arm),label+" slot")
        need(row["tokens"]==len(ids[i]) and type(count) is int and 1<=count<=steps,label+" length")
        need(0<=row["cache"]<row["tokens"] and row["stop"] in ("limit","word","eos") and
             (row["stop"]!="limit" or count==steps),label+" stop or credit")
        need(valid(row["samples"]) and valid(row["response"]) and
             len(row["scores"])==count and all(map(valid,row["scores"])),label+" incomplete trace")
    outputs=sum(row["count"] for row in rows)
    eq(run["delivery_count"],outputs,arm+" delivery count")
    plan=c.schedule(cfg,arm,ids,rows)
    if plan:
        if not direct:
            eq(run["emitted"],plan["markers"],arm+" ordered output timing")
        eq(run["prefix"],plan["prefix"],arm+" common-prefix evidence")
    else:
        need(not run["prefix"] and all(not r["reuse"] and r["cache"]==0 for r in rows),arm+" queue cached")
        need(len(run["emitted"])==len(rows),arm+" queue reply count")
    return dict(evaluated=sum(r["tokens"]-r["cache"] for r in rows),credits=[r["cache"] for r in rows],
                order=[r["i"] for r in rows],widths=graphs(run,cfg,arm),outputs=outputs,
                fp32=outputs*c.MODELS[cfg["model"]][2])


def compare(cfg,reference,trial):
    arm=trial["arm"]
    by_input={r["i"]:r for r in reference["rows"]}
    for row in trial["rows"]:
        i=row["i"]
        first=by_input[i]
        label=f"{arm} input {i}"
        for j,(a,b) in enumerate(zip(first["scores"],row["scores"])):
            need(a==b,f"{label} FP32 mismatch prediction {j}, position {row['tokens']-1+j}")
        for key in ("count","samples","response","stop"):
            eq(first[key],row[key],label+" different "+key)
    if "stdout" in reference and "stdout" in trial:
        eq(reference["stdout"],trial["stdout"],arm+" different JSONL")


def audit(doc,stdin):
    cfg=doc["cfg"]
    eq(cfg,c.options(cfg["model"],cfg["case"],cfg["window"],cfg["avx2"]),"profile")
    eq(doc["input"],c.sha(stdin),"input JSONL")
    requests=[c.read(line) for line in stdin.splitlines()]
    ids=doc["ids"]
    need(len(ids)==len(requests)>0,"fixture length")
    for i,(tokens,q) in enumerate(zip(ids,requests,strict=True)):
        need(type(tokens) is list and 0<len(tokens)<=cfg["ctx"]-q.get("steps",cfg["steps"])-2 and
             all(type(t) is int and 0<=t<c.MODELS[cfg["model"]][2] for t in tokens),f"prompt IDs {i}")
    results={}
    for arm,run in zip(cfg["arms"],doc["runs"],strict=True):
        results[arm]=audit_run(cfg,arm,ids,run,requests)
        compare(cfg,doc["runs"][0],run)
        if arm not in ("prior","fresh") and c.direct(cfg,"prior"):
            compare(cfg,doc["runs"][1],run)
    if "partial" in results:
        need(results["partial"]["evaluated"]<=results["blocks"]["evaluated"],"reduced reuse")
        if cfg["case"] in ("smoke","raw","chat","fields"):
            need(results["partial"]["evaluated"]<results["blocks"]["evaluated"],"no extended cut")
    return results
