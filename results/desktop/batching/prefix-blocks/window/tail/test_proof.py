"""Build synthetic controls in memory from the published input IDs. No inference or clocks."""
import argparse
import protocol as p


def arm(alias, fixed, width):
    fresh, natural, parent, ids = p.reference(alias)
    # Both tokenizers have the same block memberships. These execution
    # orders and issue counts are explicit controls outside the planners.
    if width == 8:
        order, release = [0,3,6,2,5,1,4,7], [1,6,6,6,7,7,7,8]
        hits = [0,1024,1024,0,1024,0,1024,1024]
    else:
        order, release = [0,3,6,1,4,7,2,5], [1,4,7,7,7,8,8,8]
        hits = [0,1024,1024,256,1024,1024,0,1024]
    rows, trace = [], []
    answers = [None]*8
    prior = history = []
    for i,cache in zip(order,hits,strict=True):
        n = 8 if fixed else natural[i]["generated_tokens"]
        status = "limit" if fixed else natural[i]["stop"]
        text = fresh[i]["text"] if fixed else natural[i]["response"]
        samples = fresh[i]["tokens"][:n]
        if status == "eos":
            samples[-1] = 1  # fixture stand-in only, to exercise EOS masking
        args = dict(id_slot=0,prompt=ids[i],n_predict=8,cache_prompt=bool(prior),seed=1,temperature=0,
                    ignore_eos=fixed,return_tokens=True)
        size = len(ids[i])
        answers[i] = dict(id=fresh[i]["name"],response=text,stop=status,prompt_tokens=size,generated_tokens=n)
        rows.append(dict(original=i,payload_sha256=p.digest(args),samples=samples,
                         answer=dict(id_slot=0,index=0,stop=True,stop_type=status,stopping_word="",content=text,
                                     truncated=False,tokens_evaluated=size,tokens_predicted=n,tokens_cached=size+n-1),
                         settings=dict(temperature=0.0,seed=1,n_predict=8,ignore_eos=fixed,backend_sampling=False,
                                       n_probs=0,stream=False),
                         counts=dict(prompt_n=size-cache,cache_n=cache,predicted_n=n)))
        if prior:
            k=0
            while k < min(len(history),size) and history[k] == ids[i][k]:
                k+=1
            trace.append(f"llmcpu prefix blocks {k} {len(prior)} {size} {cache}")
        for j,t in enumerate(samples):
            tokens = size-cache if not j else 1
            pos = size+j-1
            trace.append(f"llmcpu slots view 0 {tokens} 0 {pos+1-tokens} {int(not j)} 1 {tokens if not j else 0}")
            trace.append(f"llmcpu slots scores 0 {pos} {int(not j)} {p.MODELS[alias]['width']} {fresh[i]['scores'][j]}")
            trace.append(f"llmcpu delivered {t}")
        prior,history = ids[i],ids[i]+samples[:-1]
    return dict(window=width,fixed=fixed,argv=p.argv(alias,width),slots=[p.SLOT],flags=p.FLAGS,controls=p.ENV,
                affinity=[[0,2,4]],events=parent["events"],trace=trace,rows=rows,stdout=p.cli.stdout(answers).decode(),
                reads=[[1,0,1]]+[[8,int(width>8),k] for k in release[1:]],tokenized=[p.digest(a) for a in ids])


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Unexpected acceptance")


def test_lengths(alias):
    doc=dict(meta=p.meta(alias,p.SERVER),runs=[arm(alias,fixed,w) for fixed,w in p.SCHEDULE])
    result=p.proof_result(doc,p.SERVER)
    assert result["outputs_per_arm"]==dict(fixed=64,natural=61 if alias=="granite-moe" else 64)
    assert result["schedules"]["9"]==result["schedules"]["16"]
    assert result["schedules"]["16"]["emitted_after"][1]==4
    assert result["schedules"]["8"]["emitted_after"][1]==6
    assert all(a<=b for a,b in zip(result["schedules"]["16"]["prefill_through"],
                                    result["schedules"]["8"]["prefill_through"]))
    print("PASS six synthetic arms",alias,result["outputs_per_arm"])


def test_invalid(alias):
    run=arm(alias,False,16)
    validate=lambda:p.inspect(run,alias,False,16)
    validate()
    changes=[(run,"stdout",""),(run["reads"][0],0,2),(run["reads"][1],1,0),
             (run["trace"],1,"llmcpu slots scores 0 bad"),(run["trace"],2,"llmcpu delivered -1"),
             (run["tokenized"],1,"0"*64),(run["rows"][1],"original",1),
             (run["rows"][1],"payload_sha256","f"*64),(run["rows"][1]["counts"],"cache_n",0),
             (run["rows"][1]["settings"],"ignore_eos",True),(run["rows"][0]["answer"],"tokens_cached",0)]
    for container,key,replacement in changes:
        save=container[key]
        container[key]=replacement
        rejects(validate)
        container[key]=save
    print("PASS",len(changes),"malformed reports",alias)


def test_times(alias):
    records=[]
    answers=p.reference(alias)[1]
    raw=p.cli.stdout(answers)
    pin="a"*64
    gate=(dict(meta=p.meta(alias,p.SERVER),result=dict(natural_stdout=p.sha(raw))),pin)
    for i,pair in enumerate(p.PAIRS,1):
        for w in pair:
            clocks=[j*(100 if w==8 else 80) for j in range(1,9)]
            records.append(p.time_record(alias,raw,i,w,clocks[-1]+40,clocks))
    doc=dict(meta=p.meta(alias,p.SERVER,pin),launches=records,answers=answers)
    validate=lambda:p.time_result(doc,p.SERVER,gate)
    assert validate()["cumulative"][1]["paired"]==1.25
    for container,key,replacement in ((records[0],"window",16),(records[0]["arrivals_ns"],1,30),
                                       (records[0],"stdout_sha256","0"*64),(doc["meta"],"proof_sha256","b"*64)):
        save=container[key]
        container[key]=replacement
        rejects(validate)
        container[key]=save
    print("PASS synthetic command pairs",alias)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias",choices=p.MODELS)
    parser.add_argument("case",choices=["proof","negative","time"])
    args=parser.parse_args()
    {"proof":test_lengths,"negative":test_invalid,"time":test_times}[args.case](args.alias)
