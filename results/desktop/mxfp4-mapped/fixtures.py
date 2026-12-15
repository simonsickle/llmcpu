"""Tiny synthetic checks for the experiment. No files, models, network or native processes."""
from unittest.mock import patch
from copy import deepcopy
import audit as a
import run

CPUS = [0,2,4]
META = dict(format=2,model=a.MODEL,bytes=a.SIZE,threads=3,cpus=CPUS,mask="0x15",gpu_layers=0,
            host=dict(cpu="fixture",page_bytes=4096,cpu_max="max",memory_max="max"),
            dispatch="LLMCPU_MX_MAPPED=1",sha256=dict(model=a.GGUF,server="1"*64,
                                                    checker="2"*64,reference="3"*64))


def reject(call,*args,**kwargs):
    try:
        call(*args,**kwargs)
    except ValueError:
        return
    raise AssertionError("Invalid fixture accepted")


def markers(arm,plan):
    raw = arm in ("mapped","upstream")
    rows = ["CPU_Mapped model buffer size = 1010.00 MiB"]
    if not raw:
        rows += ["CPU_REPACK model buffer size = 9682.03 MiB",a.PACK]
    if plan and raw:
        rows.append(a.ROW_MAJOR)
    if not plan:
        rows.extend((a.GREEDY,a.SKIP))
    if arm=="upstream":
        return [*rows,a.UPSTREAM]
    rows.append(a.Q8)
    if arm=="candidate":
        rows += list(a.WIDE)
        for i,width in enumerate(plan or []):
            for layer in range(24):
                n=1 if i==0 and layer==23 and width>1 else width
                rows += [a.X8+f"graph tokens={n} slots={slots}" for slots in (1,1,4)]
    elif arm=="packed":
        rows += list(a.PRIOR)
    else:
        rows.append(a.RAW)
    return rows


def score(case):
    plan = a.PLAN[case] if case!="history" else [32]+[1]*7
    ref = dict(case=case,plan=plan,meta=META,runs={})
    n = sum(plan) if case=="full" else len(plan)-1
    for mode in a.EXACT:
        inputs = list(range(456)) if case=="full" else list(range(32,32+n))
        top = [x+1 for x in inputs]
        ref["runs"][mode] = dict(scores=dict(width=a.WIDTH,positions=n,logits=n*a.WIDTH,
                    input_sha256=a.ids_hash(inputs),top_sha256=a.ids_hash(top),logits_sha256="b"*64),
                    elapsed_s=1.,prefix=[] if case=="full" else list(range(32)),inputs=inputs,winners=top,
                    rows=["a"*64]*n,trace=a.trace(markers(mode,plan),mode,plan))
    return ref


def timing():
    d=dict(case="time",meta=META,prompt=list(range(32)),rounds=[],
           settings=dict(repeats=1,steps=8,rounds=2,prompt_n=32,ctx=2048,page_bytes=4096,cache_prompt=False,startup_probe=False,warmup=False))
    snap = dict(major_faults=0,minor_faults=1,read_bytes=3,rss_kib=8,peak_kib=9,anon_kib=4,file_kib=4,swap_kib=0)
    ids = list(range(32,40))
    for i in range(2):
        g = {}
        d["rounds"].append(g)
        for arm in a.order(i):
            r = dict(weights="repack" if arm=="candidate" else "mapped",setup_s=1.,resident_pages=1,
                     requests=[],process_s=5.,trace=a.trace(markers(arm,None),arm))
            g[arm]=r
            for j in range(2):
                wall = .5 if arm=="candidate" else .75
                r["requests"].append(dict(index=j,start_s=2.+j,end_s=2.+j+wall,wall_s=wall,ttft_s=.25,
                     tail_s=wall-.25,ids=ids,delivered_sha256=a.ids_hash(ids),text_sha256="e"*64,before=snap,
                     after=snap,cache_n=0,draft_n=0,prompt_n=32,predicted_n=8,prompt_ms=200.,predicted_ms=300.))
    diag = deepcopy(d["rounds"][0]["candidate"])
    diag["requests"]=diag["requests"][:1]
    plan = [32]+[1]*7
    diag["trace"]=a.trace([*markers("candidate",plan),a.GREEDY,a.SKIP],"candidate",plan,server_graphs=True)
    d["diagnostic"]=diag
    d["summary"]=a.summary(d)
    return d


def main():
    step,full,hist,t = score("step"),score("full"),score("history"),timing()
    a.score_report(step)
    a.score_report(hist)
    a.trace(markers("packed",a.CHUNKS),"packed",a.CHUNKS)
    p = a.PLAN["step"]
    good = markers("candidate",p)
    for marker in [a.RAW,a.X8+"mapped fallback",a.X8+"mapped declined",*a.PRIOR,a.WIDE.copy().pop()]:
        reject(a.trace,good+[marker],"candidate",p)
    for marker in [a.PACK,*a.WIDE,good[-1]]:
        bad=good.copy()
        bad.remove(marker)
        reject(a.trace,bad,"candidate",p)
    reject(a.trace,good[:-1]+[a.X8+"graph tokens=1 slots=1"],"candidate",p)
    first=next(i for i,s in enumerate(good) if "graph tokens=" in s)
    for x,y in ((first,first+2),(first,first+69),(first+68,first+71)):
        altered=good.copy()
        altered[x],altered[y]=altered[y],altered[x]
        reject(a.trace,altered,"candidate",p)
    reject(a.trace,good[:first+69]+good[first:first+3]+good[first+72:],"candidate",p)
    reject(a.trace,good,"candidate")
    reject(a.trace,good,"mapped",p)
    for arm in a.COMPARE:
        lines=markers(arm,None)
        reject(a.trace,lines+[a.SKIP],arm)
        lines.remove(a.SKIP)
        reject(a.trace,lines,arm)
    boot=[a.X8+f"graph tokens={2 if layer<23 else 1} slots={s}" for layer in range(24) for s in (1,1,4)]
    reject(a.trace,boot+good+[a.GREEDY,a.SKIP],"candidate",p,server_graphs=True)
    for key,value in [("rows",["8"*64]*16),("prefix",[0]*32),("inputs",[42]*16)]:
        bad=deepcopy(step)
        bad["runs"]["candidate"][key]=value
        reject(a.score_report,bad)
    reject(a.score_report,full)
    template=full["runs"]["mapped"]["scores"]
    with (patch.object(a,"FULL_IDS",template["input_sha256"]),
          patch.dict(a.GOLD,mapped=(template["top_sha256"],template["logits_sha256"]))):
        a.history_report(hist,t,step,full)
        assert t["summary"]["warm_tail_s"]["paired"]==2.
        assert t["summary"]["warm_wall_s"]["wins"]==2
        bad = deepcopy(t)
        bad["rounds"][0]["candidate"]["requests"][1]["delivered_sha256"]="b"*64
        reject(a.timing_report,bad,step,full)
        bad = deepcopy(t)
        bad["summary"]["warm_wall_s"]["paired"]=2.
        reject(a.timing_report,bad,step,full)
        bad = deepcopy(t)
        bad["rounds"].reverse()
        reject(a.timing_report,bad,step,full)
        bad = deepcopy(hist)
        for arm in a.EXACT:
            row = bad["runs"][arm]
            row["winners"][0]=872
            row["scores"]["top_sha256"]=a.ids_hash(row["winners"])
        reject(a.history_report,bad,t,step,full)
    with patch.dict(run.os.environ,LLMCPU_MX_MAPPED="1",LLMCPU_NO_PAIRS="1",GGML_BACKEND_PATH="bad"):
        for arm in a.EXACT:
            for check in (False,True):
                env = run.environment(arm,check)
                assert ("LLMCPU_MX_MAPPED" in env)==(arm=="candidate")
                assert ("LLMCPU_TEST_MX_MAPPED" in env)==(check and arm=="candidate")
                assert ("LLMCPU_CHECK_ROW_MAJOR" in env)==(check and arm!="candidate")
                assert "GGML_BACKEND_PATH" not in env and "LLMCPU_NO_PAIRS" not in env
    print("Graph coverage, controls, score rows, delivery, timings, replay history and clean launch checks passed.")


if __name__=="__main__":
    main()
