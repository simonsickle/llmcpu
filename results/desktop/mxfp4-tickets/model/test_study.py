"""Synthetic checks for the replay parser, dispatch accounting and Williams order."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import os

import run
import study


def reject(call,*args):
    try:
        call(*args)
    except ValueError:
        return
    raise AssertionError("Expected rejection")


def fixture():
    cpus=[0,2,4]
    sha="0"*64
    masks=[["0000000f"]*24]*64
    truth=dict(rows=[[i,sha] for i in range(64)],scores_sha256=sha)
    capture=dict(steps=64,cpus=cpus,width=201088,model_sha256=sha,prefix_ids=list(range(32)),
                 history_sha256=sha,decode_ids=list(range(32,96)),masks=masks,
                 runs=dict(upstream=truth,observed=truth),overlap=dict(aligned=dict(union=3072)))
    paired=dict(runs=capture["runs"],occupied=masks[:32],shared=masks[:32])
    ref=dict(single=capture,first=[32,sha],capture_sha256=sha,audit_sha256=sha,
             stable=False,paired=paired,width=2,paired_sha256=sha,ordered_sha256=None)
    meta=dict(format=2,model_sha256=sha,capture_sha256=sha,audit_sha256=sha,history_sha256=sha,
              paired_sha256=sha,ordered_sha256=None,
              cpus=cpus,layout="mapped",gpu_layers=0,poll=0,strict=True,threads=3,swa="default",
              stable=False,width=2,archives=dict.fromkeys(study.ARCHIVES,sha),exe=sha,
              cpp=study.digest((study.ROOT/"replay.cpp").read_bytes()),
              host=dict(cpu="mock",cpu_max="4",memory_max="0",page_size=4096))
    setup=dict(kind="setup",history_sha256=sha,cpus=cpus,rounds=8,width=2,context=1024,batch=256,
               ubatch=256,buffer_bytes=64*201088*4,setup_ns=10,initial=[0]*6)
    records=[]
    for i,row in study.sequence("time"):
        for j,w in enumerate(row):
            work=100+(w==64)*10-(w==480)*20
            n=len(records)*80
            r=dict(kind="trial",round=i,index=j,strip=w,first=ref["first"],rows=truth["rows"],
                   scores_sha256=sha,peak_kib=5,prompt_ns=10,wall_ns=32*work,cpu_ns=32*work*3,
                   span_ns=32*work+32,workers=[[c,69,3,2304,2304 if w else 0] for c in cpus],
                   samples=[[work,3*work,[1]*6] for _ in range(32)],
                   counters=[[k]*6 for k in (n+1,n+2,n+40,n+42)],
                   events=2304 if i<0 else 0,active=9216 if i<0 else 0,
                   planned_strips=9216*(2880//w) if i<0 and w else 0)
            records.append(r)
    log=dict(phase="time",meta=meta,setup=setup,trials=records,
             complete=dict(kind="complete",peak_kib=8,final=[3000]*6),mapped_mib=11536.18,
             markers=["llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI"])
    return log,ref


def main():
    for block in (study.ORDERS[:4],study.ORDERS[4:]):
        assert all(set(col)==set(study.ARMS) for col in zip(*block))
        pairs=Counter((a,b) for row in block for a,b in zip(row,row[1:]))
        assert len(pairs)==12 and set(pairs.values())=={1}
    doc,ref=fixture()
    result=study.validate(doc,ref)
    assert result["arms"]["480"]["median_ratio"]==1.25
    assert result["arms"]["64"]["wins"]==0
    assert result["arms"]["480"]["wins"]==8
    assert result["counters"]["all"]==[3000]*6
    assert result["counters"]["timed_calls"]==[32*32]*6
    assert len(study.packet(ref).split())==96+2+2+128+64*24
    assert len(list(study.sequence("single")))==9
    assert len(list(study.sequence("single-proof")))==1
    ref["paired"]["observed"]=ref["paired"]["runs"]["observed"]
    ref["ordered_sha256"]=doc["meta"]["ordered_sha256"]="9"*64
    ref["stable"]=doc["meta"]["stable"]=True
    reject(study.validate,doc,ref)
    doc["markers"].append("llmcpu verification order 15")
    assert study.validate(doc,ref)==result
    ref["ordered_sha256"]=doc["meta"]["ordered_sha256"]=None
    ref["stable"]=doc["meta"]["stable"]=False
    reject(study.validate,doc,ref)
    doc["markers"].pop()
    for k,value in (("workers",[]),("round",3),("strip",160),("wall_ns",5),("rows",[]),
                    ("scores_sha256","bad"),("events",0),("active",0),("planned_strips",0)):
        row=doc["trials"][1]
        before=row[k]
        row[k]=value
        reject(study.validate,doc,ref)
        row[k]=before
    doc["trials"][4]["samples"][0][2][1]=1000
    reject(study.validate,doc,ref)
    with patch.dict(os.environ,LLMCPU_MX_STRIP="64",LLMCPU_STABLE="15",LLMCPU_NO_PAIRS="1",
                    LLMCPU_MX_VBMI="1",GGML_BACKEND_PATH="bad",LLAMA_ARG_MODEL="wrong"):
        env=run.environment([0,2,4])
        assert not {"LLMCPU_MX_STRIP","LLMCPU_STABLE","LLMCPU_MX_VBMI","LLMCPU_NO_PAIRS",
                    "GGML_BACKEND_PATH","LLAMA_ARG_MODEL"}.intersection(env)
        assert env["LLMCPU_REPLAY_MASK"]=="0x15" and env["LLMCPU_STOCK"]=="0"
    lines=doc["markers"]+["CPU_Mapped model buffer size = 11536.18 MiB"]
    assert run.markers(lines)==(doc["markers"],11536.18)
    reject(run.markers,lines+["CPU_REPACK model buffer size = 9682.03 MiB"])
    doc,ref=fixture()
    ref.update(width=1,paired_sha256=None)
    doc["meta"].update(width=1,paired_sha256=None)
    doc["setup"].update(rounds=0,width=1)
    row=doc["trials"][0]
    row.update(events=4608,active=18432,workers=[[c,69,4611,0,0] for c in [0,2,4]],
               samples=[[50,150,[0]*6] for _ in range(64)])
    doc.update(phase="single-proof",trials=[row])
    assert "arms" not in study.validate(doc,ref)
    row["workers"][0][2]-=1
    reject(study.validate,doc,ref)
    print("Balanced order, masks, hashes, strip decisions, counters and runtime controls passed.")


if __name__=="__main__":
    main()
