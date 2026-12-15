"""Synthetic controls for the Qwen-only native gate. No process or model is started."""
from argparse import ArgumentParser
from copy import deepcopy
import spec as p


def fixture(profile,avx2=False):
    m=p.metadata(profile,"1"*64,avx2)
    if profile in p.NATURAL:
        cases=[]
        for i,(name,text,ids) in enumerate(p.questions()):
            rendered=text
            if profile=="chat":
                rendered="<|im_start|>user\n"+text+"<|im_start|>assistant"
            # Synthetic renderer to exercise field validation only.
            pieces=[dict(id=t,piece=rendered if j==0 else "") for j,t in enumerate(ids)]
            cases.append(dict(name=name,rendered=rendered,pieces=pieces,ids=ids,reset=i==0))
    else:
        cases=p.static_cases(profile)
    doc=dict(meta=m,inputs=cases,runs=[])
    for role in p.ROLES:
        run=dict(role=role,slots=[p.slot(role)],mapped=["CPU_Mapped model buffer size"],flags=p.original.FLAGS,
                 controls=p.controls(role,avx2),masks=[[0,2,4]],input_sha256=p.digest(cases),rows=[],trace=[])
        kernels=["llmcpu greedy AVX2","llmcpu qwen3 partial rollback, no probe"]
        kernels+=(["llmcpu Q8_0 GEMV AVX2-FMA","llmcpu Q8_0 prompt AVX2-FMA"] if avx2 else
                  ["llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu Q8_0 16-token prompt AVX-512 VNNI"])
        run["events"]=sorted(kernels)
        prev=history=[]
        for i,case in enumerate(cases):
            use=role!="fresh" and not case["reset"]
            ids=case["ids"]
            size=len(ids)
            if use:
                k=p.original.proposal(prev,ids)
                if role=="blocks":
                    k=k//256*256
                run["trace"].append(f"llmcpu prefix blocks {p.original.common(history,ids)} {len(prev)} {size} {k}")
            else:
                k=0
            eos=profile in p.NATURAL and i%2==0
            n=2 if eos else m["steps"]
            tokens=[5+j for j in range(n)]
            scores=[p.digest([i,j]) for j in range(n)]
            ans=dict(index=0,id_slot=0,stop=True,stop_type="eos" if eos else "limit",stopping_word="",tokens=tokens,
                     truncated=False,tokens_cached=size+n-1,tokens_evaluated=size,tokens_predicted=n,content="test")
            row=dict(name=case["name"],answer=ans,counts=dict(cache_n=k,prompt_n=size-k,predicted_n=n),
                     settings=dict(temperature=0.,seed=1,n_predict=m["steps"],ignore_eos=m["ignore_eos"],
                                   n_probs=0,backend_sampling=False,stream=False),
                     payload_sha256=p.digest(p.payload(m,role,case)),scores=scores)
            run["rows"].append(row)
            for j,t in enumerate(tokens):
                pp=int(j==0)
                length=size-k if pp else 1
                pos=size-1+j
                run["trace"].extend([f"llmcpu slots view 0 {length} 0 {pos-length+1} {pp} 1 {pp*length}",
                                    f"llmcpu slots scores 0 {pos} {pp} 151936 {scores[j]}",
                                    f"llmcpu delivered {t}"])
            prev,history=ids,ids+tokens[:-1]
        doc["runs"].append(run)
    return doc


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=(*p.PROFILES,"invalid"))
    args=parser.parse_args()
    if args.case!="invalid":
        doc=fixture(args.case,args.case in ("directory","edges"))
        result=p.evaluate(doc,"1"*64)
        p.need(result["passed"] and (args.case!="raw" or result["additional"]==912),"Fixture mismatch")
        print("PASS",args.case,result["additional"],"extra IDs")
        return
    doc=fixture("quick")
    for field in ("selector","credit","score","marker","input","command"):
        bad=deepcopy(doc)
        run=bad["runs"][2]
        if field=="selector":
            run["slots"][0].pop("llmcpu_prefix_partial")
        elif field=="credit":
            run["rows"][1]["counts"]["cache_n"]=0
        elif field=="score":
            run["rows"][2]["scores"][0]="7"*64
        elif field=="marker":
            run["trace"].remove(next(t for t in run["trace"] if t.startswith("llmcpu prefix blocks ")))
        elif field=="input":
            bad["inputs"][0]["ids"][0]+=1
        else:
            run["controls"].pop("LLMCPU_PREFIX_PARTIAL")
        try:
            p.evaluate(bad,"1"*64)
        except ValueError:
            continue
        raise AssertionError("Accepted "+field)
    run=doc["runs"][2]
    old=run["rows"][1]["scores"][0]
    run["trace"]=[s.replace(old,"7"*64) for s in run["trace"]]
    run["rows"][1]["scores"][0]="7"*64
    p.need(not p.evaluate(doc,"1"*64)["passed"],"Score drift accepted")
    print("PASS six invalid reports and one well-formed mismatch")


if __name__=="__main__":
    main()
