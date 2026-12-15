"""Adversarial offline checks for the practical study and timing summaries."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import fields as f
import timing as t
from spec import need,eq
import spec as p


def synthetic():
    m=f.metadata("1"*64,False)
    cases=[]
    for i,q in enumerate(f.questions()):
        text=q["text"]
        body=f.PREFIX+text+f.SUFFIX
        # Synthetic byte groups deliberately have no model-token meaning.
        pieces=[text[j:j+4] for j in range(0,len(text),4)]
        ids=f.FRONT+[int(p.sha(x.encode())[:5],16)%140000 for x in pieces]+f.BACK
        pieces=[f.PREFIX,"",""]+pieces+[f.SUFFIX]+[""]*8
        cases.append(dict(name=q["name"],reset=i==0,rendered=body,ids=ids,
                          pieces=[dict(id=k,piece=v) for k,v in zip(ids,pieces,strict=True)]))
    result=dict(meta=m,inputs=cases,runs=[])
    for role in p.ROLES:
        run=dict(role=role,slots=[p.slot(role)],mapped=["CPU_Mapped model buffer size"],flags=p.original.FLAGS,
                 controls=p.controls(role,False),masks=[[0,2,4]],input_sha256=p.digest(cases),rows=[],trace=[])
        run["events"]=sorted(["llmcpu greedy AVX2","llmcpu qwen3 partial rollback, no probe",
                              "llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu Q8_0 16-token prompt AVX-512 VNNI"])
        prev=seen=[]
        for i,(case,q) in enumerate(zip(cases,f.questions(),strict=True)):
            req=p.payload(m,role,case)
            ids=case["ids"]
            n=len(ids)
            amount=0
            if req["cache_prompt"]:
                amount=p.original.proposal(prev,ids)
                if role=="blocks":
                    amount=amount//256*256
                run["trace"].append(f"llmcpu prefix blocks {p.original.common(seen,ids)} {len(prev)} {n} {amount}")
            text=q["expected"] if i<6 else " "+q["expected"] if i==6 else "unknown"
            answer=dict(tokens=[i,151645],index=0,id_slot=0,stop=True,stop_type="eos",stopping_word="",
                        truncated=False,tokens_cached=n+1,tokens_evaluated=n,tokens_predicted=2,content=text)
            row=dict(name=q["name"],answer=answer,payload_sha256=p.digest(req),scores=[],
                     counts=dict(prompt_n=n-amount,cache_n=amount,predicted_n=2),
                     settings=dict(temperature=0.,ignore_eos=False,seed=1,n_predict=12,n_probs=0,
                                   backend_sampling=False,stream=False))
            run["rows"].append(row)
            for j,k in enumerate(answer["tokens"]):
                score=p.digest([i,j])
                row["scores"].append(score)
                count=1 if j else n-amount
                view=n if j else amount
                run["trace"].extend([f"llmcpu slots view 0 {count} 0 {view} {1-j} 1 {count*(1-j)}",
                                     f"llmcpu slots scores 0 {n-1+j} {1-j} 151936 {score}",f"llmcpu delivered {k}"])
            prev,seen=ids,ids+[i]
        result["runs"].append(run)
    result["result"]=f.evaluate(result,"1"*64)
    return result


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Accepted invalid evidence")


def clock_fixture(scores,role):
    width=11000000 if role=="blocks" else 10000000
    return dict(run=t.expected(scores,role),setup_ns=10000,
                times=[dict(start_ns=i*width,end_ns=(i+1)*width,prompt_ms=2,predicted_ms=1) for i in range(8)])


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("test",choices=("fields","timing","reject"))
    args=parser.parse_args()
    doc=synthetic()
    if args.test=="fields":
        result=doc["result"]
        grade=result["grades"]["fresh"]
        need(result["passed"] and grade["exact"]==6 and grade["trimmed"]==7 and grade["eos"]==8,"Grades")
        bad=deepcopy(doc)
        bad["inputs"][0]["rendered"]+="x"
        reject(lambda:f.evaluate(bad,"1"*64))
        bad=deepcopy(doc)
        bad["runs"][2]["rows"][3]["answer"]["content"]="changed"
        need(not f.evaluate(bad,"1"*64)["passed"],"Missed output drift")
    elif args.test=="timing":
        runs=[clock_fixture(doc,r) for r in t.ORDER]
        result=t.evaluate(dict(protocol={},launches=runs),doc,{})
        wall=result["summary"]["wall"]
        need(wall["wins"]==4 and abs(wall["ratio"]-1.1)<1e-9,"Pairing")
    else:
        bad=clock_fixture(doc,"partial")
        bad["times"][0]["start_ns"]=1
        reject(lambda:t.check(bad,doc,"partial"))
        bad=clock_fixture(doc,"partial")
        bad["run"]["rows"][3]["counts"]["cache_n"]+=1
        reject(lambda:t.check(bad,doc,"partial"))
        bad=clock_fixture(doc,"partial")
        bad["run"]["rows"][0]["answer"]["content"]="different"
        reject(lambda:t.check(bad,doc,"partial"))
    print("PASS",args.test)


if __name__=="__main__":
    main()
