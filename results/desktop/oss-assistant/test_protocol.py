"""Tiny deterministic fixture exercising acceptance and evidence guards, no models."""
import copy
import json

import capture
import integrated
import report
import screen

def refused(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Mutation accepted")


def test():
    data=screen.Path(screen.PILOT).read_bytes()
    row=screen.rows(data)[0]
    output=row["output"]
    steps=[]
    for i,id_ in enumerate(output[:-1]):
        roll=[dict(token=17,gap=3.5,us=11,proposal=[output[i+1] if i%3 else 17])]
        steps.append(dict(id=id_,old=int(i>0),keep=0,base=1,roll=roll,us=13))
    log=dict(control_sha256=screen.PILOT_SHA,target_sha256=capture.SHA,draft_sha256=screen.SMOL_SHA,
             workers=[0,2,4],setup_us=1,peak_kib=1,markers=["llmcpu Q4_0 raw rows AVX-512 VNNI"],
             runs=[dict(key="pilot",wall_us=1000,reset_us=1,steps=steps)])
    screen.validate(data,log)
    draft=json.dumps(log).encode()
    short=screen.summary(data,log,"dev","one-gap3")
    assert short["anchors"]==31 and 0<short["hits"]<short["offers"]
    assert screen.accepted([2,1,9],[2,3,9])==1
    assert screen.select(steps[1],1,"one-gap3")==[]
    for phase in ("proof","time"):
        proof=phase=="proof"
        def score(t):
            return [t,("%064x"%t) if proof else ""]
        sample=dict(phase=phase,policy="one-gap3",keys=["pilot"],workers=[0,2,4],
                    control=screen.PILOT_SHA,screen=screen.sha256(draft).hexdigest(),
                    exe="a"*64,target=capture.SHA,assistant=screen.SMOL_SHA,setup_us=2,
                    target_us=1,assistant_us=1,runs=[],markers=list(integrated.MARKERS),verified=[])
        if not proof:
            sample["proof"]=screen.sha256(prior).hexdigest()
        for ipass,key,mode in integrated.plan(["pilot"],phase):
            rec=dict(mode=mode,key=key,total_us=5000,ttft_us=100,draft_reset_us=0,
                     peak_kib=1,faults=[0,0],first=score(output[0]),groups=[])
            rec["pass"]=ipass
            # Synthetic branch rows include an intentionally distinct wrong-history score.
            i=0
            while i<len(output)-1:
                guess=[] if mode=="D" else screen.select(steps[i],len(output)-1-i,sample["policy"])
                n=screen.accepted(guess,output[i+1:])
                scores=[score(output[i+1])]
                if guess:
                    scores.append(score(output[i+2] if n else 999))
                    if proof and mode=="G":
                        sample["verified"].append(2)
                rec["groups"].append(dict(guess=guess,accept=n,rows=scores,target_us=100,draft_us=0))
                i+=n+1
            sample["runs"].append(rec)
        counts=integrated.audit(data,draft,sample,None if proof else prior)
        assert counts["hits"]==short["hits"] and counts["outputs"]==32
        if proof:
            assert "32 delivered IDs" in "\n".join(report.proof_tables(sample,counts))
            prior=json.dumps(sample).encode()
            for mutate in ("extra","digest","wrong","schedule"):
                bad=copy.deepcopy(sample)
                if mutate=="extra":
                    bad["verified"].append(2)
                elif mutate=="digest":
                    bad["runs"][2]["groups"][0]["rows"][1][1]="f"*64
                elif mutate=="wrong":
                    bad["runs"][2]["groups"][0]["accept"]=1
                else:
                    bad["runs"][1]["groups"][0]["guess"]=[123]
                refused(lambda:integrated.audit(data,draft,bad))
        else:
            assert "1.000×" in "\n".join(report.timed_tables(sample,counts))
            refused(lambda:integrated.audit(data,draft,sample,prior+b" "))
    print("Protocol fixtures passed")


if __name__=="__main__":
    test()
