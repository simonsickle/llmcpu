"""Synthetic traces and independent exact coverage checks for the no-build pilot."""
from argparse import ArgumentParser
from copy import deepcopy
import gate as g


def record(alias):
    m=g.metadata(alias,"quick",g.SERVER,False)
    cases=g.fixtures(alias,"quick")
    doc=dict(meta=m,cases=cases,runs=[])
    for role in g.ARMS:
        rows=[]
        trace=[]
        for i,case in enumerate(cases):
            n=len(case["ids"])
            hit=case["cut"] if role=="ordinary" else 0
            ids=[3,4,5]
            hashes=[g.digest((i,j)) for j in range(3)]
            if case["kind"]=="diagnostic" and hit:
                hashes[0]="a"*64
            rows.append(dict(name=case["name"],payload_sha256=g.digest(g.request(case,role,3)),
                             counts=dict(prompt_n=n-hit,cache_n=hit,predicted_n=3),
                             answer=dict(tokens=ids,content="ok",id_slot=0,index=0,stop=True,stop_type="limit",
                                         stopping_word="",truncated=False,tokens_cached=n+2,tokens_evaluated=n,
                                         tokens_predicted=3),
                             settings=dict(seed=1,temperature=0.,n_predict=3,ignore_eos=True,n_probs=0,
                                           stream=False,backend_sampling=False),scores=hashes))
            for j,(t,h) in enumerate(zip(ids,hashes)):
                count=1 if j else n-hit
                start=n+j-1 if j else hit
                trace.extend([f"llmcpu slots view 0 {count} 0 {start} {int(not j)} 1 {count if not j else 0}",
                              f"llmcpu slots scores 0 {n+j-1} {int(not j)} {m['gguf']['width']} {h}",
                              f"llmcpu delivered {t}"])
        doc["runs"].append(dict(arm=role,rows=rows,trace=trace,flags=g.FLAGS,slots=[g.SLOT],masks=[[0,2,4]],
                                controls=g.ENV,events=["llmcpu greedy AVX2","llmcpu Q8_0 GEMV AVX-512 VNNI",
                                      "llmcpu Q8_0 16-token prompt AVX-512 VNNI","llmcpu Q4_K raw GEMV AVX-512 VNNI"],
                                buffered=["CPU_Mapped model buffer size"]))
    return doc


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("alias",choices=g.REFERENCE)
    alias=parser.parse_args().alias
    for profile in g.PROFILES:
        cases=g.fixtures(alias,profile)
        for a,b in zip(cases,cases[1:]):
            p,q=len(a["ids"]),len(b["ids"])
            shared=g.common(a["ids"],b["ids"])
            base=max(k for k in range(0,min(p,q),256) if k<=shared)
            room=[k for k in range(base+16,min(p,q,shared+1),16)
                  if max(p,q)<=base+256 and
                  ((min(p,q)-k>=64) or (max(p,q)-base<64 and min(p,q)-k>=16))]
            allowed=max([base,*room])
            if b["kind"] not in ("diagnostic","seed"):
                g.need(b["cut"]==allowed,"Nonmaximal candidate in fixture")
            g.need(g.proposal(a["ids"],b["ids"])==allowed,"Proposal discrepancy")
        print(profile,len(cases),"cases")
    doc=record(alias)
    verdict=g.compare(doc,g.SERVER)
    g.need(verdict["passed"] and len(verdict["differences"])==1,"Diagnostic")
    y=deepcopy(doc)
    run=y["runs"][1]
    original=run["rows"][1]["scores"][0]
    run["rows"][1]["scores"][0]="c"*64
    run["trace"]=[s.replace(original,"c"*64) for s in run["trace"]]
    g.need(not g.compare(y,g.SERVER)["passed"],"Expected candidate rejection")
    for field,wrong in (("cache_n",1),("predicted_n",4),("prompt_n",999)):
        bad=deepcopy(doc)
        bad["runs"][1]["rows"][1]["counts"][field]=wrong
        try:
            g.compare(bad,g.SERVER)
        except ValueError:
            continue
        raise AssertionError(field)
    print("PASS",alias,"synthetic checks")


if __name__=="__main__":
    main()
