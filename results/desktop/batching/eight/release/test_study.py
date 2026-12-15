"""In-memory references and malformed captures. Does not start a server or read a model."""
from copy import deepcopy
import json
import unittest

import guard as g


def document(kind="scores",scenario="queue"):
    return dict(format="eight60-1",model="qwen3-0.6b",weights="repack",
                gguf_sha256=g.MODELS["qwen3-0.6b"][1],server_sha256="1"*64,
                cpus=[0,2,4],mask="0x15",ctx=256,avx2=False,scenario=scenario,kind=kind,
                source={name:g.BASE_FILES.get(name,"2"*64) for name in g.FILES})


def simulated(arm,scenario,j=0,scores=True):
    slots=g.SLOTS[arm]
    mode=g.previous.MODE[arm]
    task_names=list(g.SETS[scenario])
    rotated=g.previous.rotation(task_names,j)
    lines=[]
    rows=[]
    widths={}
    calls=0
    tick=0
    def create(key,slot):
        i=0 if key=="probe" else task_names.index(key)+1
        cap=4 if key=="probe" else g.SETS[scenario][key]
        length=cap
        if scenario=="natural" and key!="probe" and i%2:
            length=3
        ids=list(range(i,i+length))
        row=dict(case=key,slot=slot,prompt_n=8+i,output_n=length,tokens=ids,
                 input_sha256=g.token_hash([i]),output_sha256=g.token_hash(ids),
                 stop="limit" if length==cap else "eos")
        if scenario=="natural" and key!="probe":
            row.update(cap=cap,text_sha256=g.token_hash(ids))
        if key!="probe":
            rows.append(row)
        return row
    def emit(cells):
        nonlocal calls,tick
        row,i=cells[0]
        prompt=int(i==0)
        n=row["prompt_n"] if prompt else len(cells)
        start=0 if prompt else row["prompt_n"]-1+i
        lines.append(f"llmcpu slots view {mode} {n} {row['slot']} {start} {prompt} {len(cells)} {n*prompt}")
        if len(cells)>1:
            lines.append(f"llmcpu slots order {n} 3")
        if row["case"]!="probe":
            calls+=1
            key=str(len(cells))
            widths[key]=widths.get(key,0)+1
        for r,index in cells:
            p=r["prompt_n"]-1+index
            h=g.digest(f"{r['case']}:{index}".encode())
            lines.append(f"llmcpu slots scores {r['slot']} {p} {prompt} 151936 {h}")
            if not scores and r["case"]!="probe":
                if not index:
                    r.update(start=float(tick),first=tick+.1)
                if index==r["output_n"]-1:
                    r.update(last=tick+.5,end=tick+.7)
        tick+=1
    def probe(slot):
        r=create("probe",slot)
        for i in range(4):
            emit([(r,i)])
        return r
    warm=[probe(i%slots) for i in range(8)]
    offset=0
    for wave in ((8,7,6,5) if scenario=="widths" else (16,)):
        pending=iter(rotated[offset:offset+wave])
        active={}
        offset+=wave
        while True:
            for i in range(slots):
                if i in active:
                    continue
                task=next(pending,None)
                if task is None:
                    break
                row=create(task,i)
                emit([(row,0)])
                active[i]=(row,1)
            if not active:
                break
            contiguous=[]
            for i in sorted(active):
                if contiguous and contiguous[-1][0]["slot"]+1!=i:
                    emit(contiguous)
                    contiguous=[]
                contiguous.append(active[i])
            if contiguous:
                emit(contiguous)
            active={i:(r,j+1) for i,(r,j) in active.items() if j+1<r["output_n"]}
    reset=[probe(i%slots) for i in reversed(range(8))]
    turns=warm+rows+reset
    run=dict(slots=slots,policy=None if arm=="solo" else arm,ordered=slots>1,
             kernels=["llmcpu Q8_0 GEMV AVX-512 VNNI"],calls=calls,eight_graph="8" in widths,
             delivered=[t for r in turns for t in r["tokens"]],submitted=rotated,warm=warm,reset=reset,rows=rows,
             output_ids=sum(r["output_n"] for r in rows),prompt_ids=sum(r["prompt_n"] for r in rows))
    if scores:
        parsed=g.previous.parse_scores(lines,turns,arm,151936)
        run.update(trace=lines,active_refills=parsed["active_refills"],widths=widths)
    else:
        overlaps=sum(any(p["slot"]==r["slot"] and p["end"]<=r["start"] for p in rows) and
                     any(p["slot"]!=r["slot"] and p["first"]<r["start"]<r["first"]<p["last"]
                         for p in rows) for r in rows)
        run.update(wall_s=max(r["end"] for r in rows),refills=overlaps)
    return run


def score(scenario="queue"):
    data=document(scenario=scenario)
    data["rounds"]=[{arm:simulated(arm,scenario) for arm in g.SLOTS}]
    data["summary"]=g.summary(data)
    return data


def timing(proof):
    data=document("time")
    data["proof_sha256"]=g.digest(proof)
    data["rounds"]=[{a:simulated(a,"queue",j,False) for a in order} for j,order in enumerate(g.ORDERS[:3])]
    data["summary"]=g.summary(data)
    return data


class Evidence(unittest.TestCase):
    def test_three_and_six_rotations(self):
        for n in (3,6):
            for position in zip(*g.ORDERS[:n]):
                self.assertEqual(g.Counter(position),{a:n//3 for a in g.SLOTS})
        self.assertEqual(len(set(g.ORDERS)),6)

    def test_queues(self):
        for scenario in ("queue","widths","natural"):
            data=score(scenario)
            out=g.validate(data)
            if scenario=="widths":
                self.assertEqual(out["widths"][-4:],[5,6,7,8])
            elif scenario=="natural":
                self.assertGreater(out["natural_eos"],0)
            else:
                self.assertEqual(out["fp32_per_arm"],184*151936)
                self.assertGreater(out["active_refills"]["pool8"],0)

    def test_trace(self):
        data=score()
        run=data["rounds"][0]["pool8"]
        required=run["trace"].index("llmcpu slots order 8 3")
        for offset,line in ((0,"llmcpu slots order 8 15"),(0,"llmcpu slots order 4 3"),
                            (1,"llmcpu slots scores 3 99 0 151936 "+"0"*64),
                            (2,"llmcpu slots scores 0 0 1 0 a")):
            existing=run["trace"][required+offset]
            run["trace"][required+offset]=line
            with self.assertRaises(ValueError):
                g.validate(data)
            run["trace"][required+offset]=existing

    def test_claims(self):
        data=score()
        run=data["rounds"][0]["pool8"]
        for key,bad in (("ordered",False),("active_refills",0),("calls",1),("prompt_ids",0),
                        ("policy","cap4"),("eight_graph",False),("submitted",[])):
            good=run[key]
            run[key]=bad
            with self.assertRaises(ValueError):
                g.validate(data)
            run[key]=good
        data["avx2"]=True
        with self.assertRaises(ValueError):
            g.validate(data)

    def test_live_refill_and_proof(self):
        proof=json.dumps(score(),separators=(",",":")).encode()
        data=timing(proof)
        self.assertEqual(len(g.validate(data,proof)["pool8"]["vs_exact"]["ratios"]),3)
        with self.assertRaises(ValueError):
            g.validate(data,proof+b" ")
        data["rounds"][1]["pool8"]["refills"]=0
        with self.assertRaises(ValueError):
            g.validate(data,proof)

    def test_cli(self):
        data=document("cli","cli")
        data["input_sha256"]=g.digest(g.payload())
        rows=[dict(id=req.get("id",i),prompt_tokens=5,generated_tokens=1,stop="eos",response="OK")
              for i,req in enumerate(g.CLI_INPUT,1)]
        out=g.digest("".join(json.dumps(r)+"\n" for r in rows).encode())
        data["commands"]=[dict(arm=a,slots=n,responses=deepcopy(rows),output_sha256=out) for a,n in g.SLOTS.items()]
        data["summary"]=g.summary(data)
        g.validate(data)
        data["commands"][-1]["responses"][0]["id"]=2
        with self.assertRaises(ValueError):
            g.validate(data)


if __name__=="__main__":
    unittest.main()
