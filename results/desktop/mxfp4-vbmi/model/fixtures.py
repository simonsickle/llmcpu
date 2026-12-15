"""Tiny synthetic checks for the experiment. No files, models, network or native processes."""
from unittest.mock import patch
from copy import deepcopy
import audit as a
import run

CPUS = [0,2,4]
META = dict(format=4,model=a.MODEL,bytes=a.SIZE,threads=3,cpus=CPUS,mask="0x15",gpu_layers=0,
            host=dict(cpu="fixture",page_bytes=4096,cpu_max="max",memory_max="max"),
            dispatch=a.DISPATCH,sha256=dict(model=a.GGUF,server="1"*64,
                                                    checker="2"*64,reference="3"*64))


def reject(call,*args,**kwargs):
    try:
        call(*args,**kwargs)
    except ValueError:
        return
    raise AssertionError("Invalid fixture accepted")


def markers(arm,plan,*,server=False):
    rows=["CPU_Mapped model buffer size = 11536.18 MiB"]
    if plan is not None and not server:
        rows.append(a.ROW_MAJOR)
    else:
        rows.extend((a.GREEDY,a.SKIP))
    if arm=="upstream":
        return [*rows,a.UPSTREAM]
    rows.extend((a.Q8,a.RAW,a.MX+" AVX-VNNI"))
    if arm=="candidate":
        rows.append(a.VBMI[1])
        if plan==a.CHUNKS:
            rows.append(a.VBMI[2])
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
            r = dict(weights="mapped",setup_s=1.,resident_pages=1,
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
    diag["trace"]=a.trace(markers("candidate",plan,server=True),"candidate",plan,server_graphs=True)
    d["diagnostic"]=diag
    d["summary"]=a.summary(d)
    return d


def main():
    step,full,hist,t = score("step"),score("full"),score("history"),timing()
    a.score_report(step)
    a.score_report(hist)
    p=a.PLAN["step"]
    good=markers("candidate",p)
    # Checker markers are never valid in a server diagnostic.
    reject(a.trace,good+[a.GREEDY,a.SKIP],"candidate",p,server_graphs=True)
    assert a.trace(good,"candidate",p)["vbmi_widths"]==[1]
    both=good+[a.VBMI[2]]
    assert a.trace(both,"candidate",p)["vbmi_widths"]==[1,2]
    for marker in (*a.VBMI.values(),a.RAW,a.MX+" routed"+a.AVX,a.MX+"_pack AVX2",
                   a.MX+" VBMI x3"+a.AVX,"CPU_REPACK model buffer size = 9682.03 MiB"):
        reject(a.trace,both+[marker],"candidate",p)
    for i in range(len(good)):
        reject(a.trace,good[:i]+good[i+1:],"candidate",p)
    reject(a.trace,good[:-1]+[a.VBMI[2]],"candidate",p)
    reject(a.trace,good,"candidate")
    reject(a.trace,good,"mapped",p)
    for arm in a.COMPARE:
        lines=markers(arm,None)
        reject(a.trace,lines+[a.SKIP],arm)
        reject(a.trace,lines+[a.ROW_MAJOR],arm)
        lines.remove(a.SKIP)
        reject(a.trace,lines,arm)
    for arm in ("upstream","mapped"):
        for mark in a.VBMI.values():
            reject(a.trace,markers(arm,p)+[mark],arm,p)
    for plan in (None,p):
        lines=markers("candidate",plan,server=True)
        for extra in ([],[a.VBMI[2]]):
            a.trace(lines+extra,"candidate",plan,server_graphs=plan is not None)
            reject(a.trace,lines[:-1]+extra,"candidate",plan,server_graphs=plan is not None)
    prefill=markers("candidate",a.CHUNKS)
    assert a.trace(prefill,"candidate",a.CHUNKS)["vbmi_widths"]==[1,2]
    reject(a.trace,prefill[:-2]+prefill[-1:],"candidate",a.CHUNKS)
    reject(a.trace,prefill[:-1],"candidate",a.CHUNKS)
    reject(a.trace,prefill+[prefill[-1]],"candidate",a.CHUNKS)
    bad=deepcopy(step)
    bad["runs"]["candidate"]["trace"]["vbmi_widths"]=[1,2]
    reject(a.score_report,bad)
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
    with patch.dict(run.os.environ,LLMCPU_MX_MAPPED="1",LLMCPU_NO_PAIRS="1",GGML_BACKEND_PATH="bad",
                    LLMCPU_MX_VBMI="0",LLMCPU_NO_MXFP4="1",LLMCPU_TEST_MX_PANEL="1"):
        for arm in a.EXACT:
            for check in (False,True):
                env = run.environment(arm,check)
                assert "LLMCPU_MX_MAPPED" not in env
                assert env.get("LLMCPU_MX_VBMI")==("1" if arm=="candidate" else None)
                assert "LLMCPU_TEST_MX_PANEL" not in env and "LLMCPU_NO_MXFP4" not in env
                assert ("LLMCPU_CHECK_ROW_MAJOR" in env)==check
                assert "GGML_BACKEND_PATH" not in env and "LLMCPU_NO_PAIRS" not in env
    print("VBMI widths, controls, score rows, delivery, timings, replay history and clean launch checks passed.")


if __name__=="__main__":
    main()
