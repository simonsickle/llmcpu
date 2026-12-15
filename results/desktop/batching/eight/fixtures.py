"""Offline checks of the slot protocol using only generated rows in memory."""
from copy import deepcopy
from hashlib import sha256
import json
from protocol import (ARMS, CTX, LIMIT, MODE, MODELS, PROBES, PROBE_STEPS, SHIFTS, SLOTS, TASKS,
                      order, paired, parse_scores, rotation, summary, validate)


def digest(x):
    return sha256(x.encode()).hexdigest()


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Negative fixture unexpectedly passed")


def shape(arm,model="qwen3-0.6b",j=0):
    slots=SLOTS[arm]
    vocab=MODELS[model][0]
    lines=[]
    turns=[]
    tasks=rotation(TASKS[:16],j)
    def task(name,slot,n):
        result=dict(case=name,slot=slot,prompt_n=5+len(name),output_n=n,
                    input_sha256=digest("input"+name),output_sha256=digest("answer"+name),
                    different_ids=[],different_vectors=[])
        turns.append(result)
        return result
    def view(rows,index):
        t=rows[0]
        prompt=index==0
        n=t["prompt_n"] if prompt else len(rows)
        start=0 if prompt else t["prompt_n"]-1+index
        lines.append(f"llmcpu slots view {MODE[arm]} {n} {t['slot']} {start} {int(prompt)} "
                     f"{len(rows)} {n if prompt else 0}")
        if len(rows)>1:
            lines.append(f"llmcpu slots order {n} 3")
        for r in rows:
            pos=r["prompt_n"]-1+index
            token=digest(r["case"]+str(index))
            lines.append(f"llmcpu slots scores {r['slot']} {pos} {int(prompt)} {vocab} {token}")
    def probe(i):
        t=task("probe",i%slots,PROBE_STEPS)
        for step in range(PROBE_STEPS):
            view([t],step)
    for i in range(PROBES):
        probe(i)
    requests=[]
    # The first client of each wave ends later than its peers. A new
    # prompt starts in each available slot while the old client is active.
    def wave(start):
        batch=[]
        for i in range(slots):
            key=tasks[start+i]
            n=8+SHIFTS[TASKS.index(key)]
            t=task(key,i,n)
            batch.append(t)
            requests.append(t)
        return batch
    def emit(batch):
        for row in batch:
            view([row],0)
        for step in range(1,max(r["output_n"] for r in batch)):
            group=[]
            for row in batch:
                if row["output_n"]<=step:
                    continue
                if group and (len(group)==LIMIT[arm] or group[-1]["slot"]+1!=row["slot"]):
                    view(group,step)
                    group=[]
                group.append(row)
            if group:
                view(group,step)
    if slots==1:
        for i in range(16):
            emit(wave(i))
    else:
        # Hold the last continuation of one earlier slot until the next
        # prompt, then finish it before the first new group is evaluated.
        for i in range(0,16,slots):
            batch=wave(i)
            emit(batch)
            if i:
                # Move the first prompt of this wave immediately ahead of
                # the previous final continuation, choosing a different ID.
                first=next(k for k in range(len(lines)-1,-1,-1)
                           if lines[k].startswith("llmcpu slots view ") and lines[k].endswith(
                               f" {slots-1} 0 1 1 {batch[-1]['prompt_n']}"))-2*(slots-1)
                assert " slots scores " in lines[first-1]
                previous=int(lines[first-1].split()[3])
                other=(previous+1)%slots
                prompt=lines[first+other*2:first+other*2+2]
                del lines[first+other*2:first+other*2+2]
                lines[first-2:first-2]=prompt
    for i in reversed(range(PROBES)):
        probe(i)
    evidence=parse_scores(lines,turns,arm,vocab)
    calls=sum(evidence["widths"].values())
    total=sum(r["output_n"] for r in requests)
    result=dict(slots=slots,probe_sha256=digest("answerprobe"),rows=requests,
                output_ids=total,calls=calls,busy_per_call=total/calls,refills=evidence["active_refills"],
                changed_requests=0,different_ids=0,different_vectors=0,different_vectors_same_input=0,
                kernels=["llmcpu Q8_0 rows AVX-512 VNNI"],eight_graph=8 in evidence["widths"],**evidence)
    return lines,turns,result


def sample():
    model="qwen3-0.6b"
    group={arm:shape(arm,model)[-1] for arm in order(0)}
    result=dict(model=model,weights="repack",gguf_sha256=[MODELS[model][1]],server_sha256=digest("server"),
                cpus=[0,2,4],mask="0x15",slot_ctx=CTX,logit_audit=True,forced_avx2=False,
                steps_base=8,requests=16,scenario="queue",rounds=[group])
    result["summary"]=summary(result)
    validate(result)
    return json.loads(json.dumps(result))


def timing_fixture(source):
    timed=deepcopy(source)
    timed["logit_audit"]=False
    for name,run in timed["rounds"][0].items():
        for key in ("active_refills","widths","probe_views","different_vectors","different_vectors_same_input"):
            del run[key]
        n=len(run["rows"])
        team=run["slots"]
        wall={"solo":16,"exact":8,"cap4":10,"pool8":6}[name]
        duration=wall/(n//team)
        for i,row in enumerate(run["rows"]):
            del row["scores_sha256"],row["different_vectors"]
            row.update(ttft_s=.25,queue_s=(i//team)*duration,latency_s=duration,
                       completed_s=(i//team+1)*duration)
        run.update(wall_s=wall,ids_s=run["output_ids"]/wall,requests_s=n/wall)
    timed["summary"]=summary(timed)
    paired(source,timed)
    assert timed["summary"]["pool8"]["vs_exact"]==dict(paired_median=8/6,wins=1,pairs=1)
    return timed


def run():
    orders=[order(i) for i in range(4)]
    assert all(set(position)==set(ARMS) for position in zip(*orders))
    assert len({pair for row in orders for pair in zip(row,row[1:])})==12
    source=sample()
    timed=timing_fixture(source)
    for name in ARMS:
        lines,turns,result=shape(name)
        assert result["eight_graph"]==(name=="pool8") and max(result["widths"])==LIMIT[name]
        vocab=MODELS["qwen3-0.6b"][0]
        reject(lambda:parse_scores(lines[:-1],turns,name,vocab))
        reject(lambda:parse_scores(lines,turns,name,vocab-1))
        if name=="solo":
            continue
        op=lines.index(f"llmcpu slots order {LIMIT[name]} 3")
        for idx,text in ((op,"llmcpu slots order 4 1"),(op+1,"llmcpu slots scores 0 0 0 1 xxx")):
            wrong=lines.copy()
            wrong[idx]=text
            reject(lambda:parse_scores(wrong,turns,name,vocab))
        if name=="pool8":
            changed=[s.replace("slots view 8 ","slots view 9 ") for s in lines]
            reject(lambda:parse_scores(changed,turns,"cap4",vocab))
    for field,value in (("calls",1),("active_refills",0),("refills",0),("eight_graph",False),("widths",{"9":1})):
        bad=deepcopy(source)
        bad["rounds"][0]["pool8"][field]=value
        reject(lambda:validate(bad))
    for field in ("scores_sha256","input_sha256","output_sha256"):
        bad=deepcopy(source)
        row=bad["rounds"][0]["pool8"]["rows"][0]
        if field=="scores_sha256":
            row[field][0]=digest("bad")
        else:
            row[field]=digest("bad")
        reject(lambda:validate(bad))
    for field,value in (("server_sha256",digest("different")),("weights","mapped"),("requests",24)):
        bad=deepcopy(timed)
        bad[field]=value
        reject(lambda:paired(source,bad))
    for field in ("wall_s","ids_s","requests_s"):
        bad=deepcopy(timed)
        bad["rounds"][0]["exact"][field]+=1
        reject(lambda:validate(bad))
    print("Four policies, balanced order, shape, overlap, FP32, ID and timing checks passed")


if __name__=="__main__":
    run()
