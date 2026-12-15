"""In-memory rejection checks for the panel archive. No GGUF, compiler or server required."""
from copy import deepcopy
import shlex

import audit
import verify

def reject(fn,*args,**kwargs):
    try:
        fn(*args,**kwargs)
    except ValueError:
        return
    raise AssertionError("Accepted invalid panel evidence")


def wrapped():
    script=(verify.HERE/"native.sh").read_text()
    commands=[shlex.split(line) for line in script.splitlines() if line.strip().startswith('"${run[@]}"')]
    assert len(commands)==len(verify.CASES)
    for i,(cmd,extra) in enumerate(zip(commands,(
            "LLMCPU_MX_PANEL=1", "", "LLMCPU_MX_PANEL=0", "LLMCPU_MX_PANEL=1",
            "LLMCPU_MX_PANEL=1 LLMCPU_AVX512=0", "LLMCPU_MX_PANEL=1 LLMCPU_AVX512=256",
            "LLMCPU_MX_PANEL=1 LLMCPU_NO_MXFP4=1", "LLMCPU_MX_PANEL=1 LLMCPU_NO_PAIRS=1",
            "LLMCPU_MX_PANEL=1 LLMCPU_MX_STRIP=64"),strict=True)):
        assert cmd==["${run[@]}",f"LLMCPU_STOCK={int(i==3)}",*extra.split(),"$out/check",str(int(i==0))]
    for symbol in ("llmcpu_mx_panel_begin","llmcpu_mx_panel_64","llmcpu_mxprepare512"):
        assert "--wrap="+symbol in script
    text=(verify.HERE/"native.txt").read_text()
    groups=verify.native(text)
    assert len(groups)==9 and sum(r["values"] for r in groups)==1751040
    for old,new in (
        ("prepares=12 tickets=180","prepares=180 tickets=180"),
        ("prepares=180 tickets=0","prepares=0 tickets=0"),
        ("prepares=4 tickets=180","prepares=4 tickets=179"),
        ("prepared_tickets=5220","prepared_tickets=5219"),
        ("mixed=4","mixed=3"),
        ("graphs=72","graphs=71"),
        ("FP32=92160","FP32=92159"),
        ("slots=4 rows=64","slots=1 rows=64"),
        ("strip 64 rows","strip 128 rows"),
        ("MXFP4 stock","MXFP4 AVX-VNNI")):
        assert old in text
        reject(verify.native,text.replace(old,new,1))
    reject(verify.native,text+text)
    reject(verify.native,"\n".join(text.splitlines()[:-1]))
    reject(verify.native,text+"llmcpu MXFP4 AVX-VNNI\n")


def fixture():
    # The original diagnostic incorrectly emitted the checker's row-major
    # marker as well as the two server markers. The original error must
    # still occur without a model or a subprocess.
    plan=[32]+[1]*7
    lines=["CPU_Mapped model buffer size = 11536.18 MiB",audit.Q8,audit.RAW,
           audit.MX+" AVX-VNNI",*audit.PANELS,audit.GREEDY,audit.SKIP]
    lines.extend(audit.MX+f" raw activation slots={i}" for i in audit.expected_events(plan))
    audit.trace(lines,"candidate",plan,server_graphs=True)
    message=(verify.HERE/"rejected/traceback.txt").read_text().splitlines()[-1]
    try:
        audit.trace(lines+[audit.ROW_MAJOR],"candidate",plan,server_graphs=True)
    except ValueError as exc:
        assert "ValueError: "+str(exc)==message
    else:
        raise AssertionError("Checker marker in server diagnostic accepted")


def synthetic(doc,meta):
    verify.check_flow(doc,meta)
    for idx,value in ((0,11),(1,1),(2,0),(3,-1),(4,829439)):
        bad=deepcopy(doc)
        bad["trials"][0]["pairs"][0][idx]=value
        reject(verify.check_flow,bad,meta)
    for field in ("ratio","wins","aggregate","positive_pairs","positive_launches"):
        bad=deepcopy(doc)
        bad["summary"][field]=bad["summary"].get(field,0)+1
        reject(verify.check_flow,bad,meta)
    bad=deepcopy(doc)
    bad["trials"][0]["trace"].append(audit.PANELS[0])
    reject(verify.check_flow,bad,meta)
    reject(verify.check_flow,dict(doc,binary="f"*64),meta)


def models(documents,meta,hashes):
    if "step" not in documents:
        return
    def tamper(path,value):
        changed=dict(documents)
        job,*keys=path
        data=changed[job]=deepcopy(documents[job])
        for k in keys[:-1]:
            data=data[k]
        data[keys[-1]]=value
        reject(verify.check_models,changed,hashes,meta)
    tamper(("step","runs","candidate","trace","counts",0),3072)
    tamper(("step","runs","candidate","trace","activation_sha256"),"e"*64)
    tamper(("step","runs","candidate","rows",0),"e"*64)
    tamper(("step","meta","sha256","checker"),"7"*64)
    if "time" in documents:
        tamper(("time","proofs","step"),"1"*64)
        tamper(("time","rounds",0,"mapped","requests",0,"cache_n"),1)
        tamper(("time","rounds",0,"candidate","requests",1,"delivered_sha256"),"f"*64)
        tamper(("time","summary","warm_wall_s","wins"),-1)
    if "history" in documents:
        tamper(("history","timing"),"0"*64)


def main():
    meta=verify.build()
    wrapped()
    fixture()
    paths={k:verify.HERE/"raw"/n for k,n in verify.NAMES.items() if (verify.HERE/"raw"/n).is_file()}
    rows,docs=verify.reports(paths,meta)
    hashes={record["case"]:record["sha256"] for record in rows.values()}
    if "flow" in docs:
        synthetic(docs["flow"],meta)
    models(docs,meta,hashes)
    reject(verify.reports,{},meta,complete=True)
    print("Panel controls passed for native graphs, rejected fixture and",len(docs),"archived reports.")


if __name__=="__main__":
    main()
