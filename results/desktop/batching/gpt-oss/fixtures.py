"""Model-free checks of telemetry, proof ownership and tamper rejection. No records are written."""
from copy import deepcopy
import json

import proof as p


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("A malformed record passed")


def event(selector, *nums):
    return "llmcpu oss probe "+selector+" "+" ".join(map(str, nums))


def synthetic(size, slots, first):
    samples = [*sorted(p.KERNELS),p.START,p.marker("exact",slots,3),f"llmcpu slots order {size} 3"]
    for _ in range(24):
        samples += [event("q8",size,r,k,3) for r,k in ((4096,2880),(512,2880),(512,2880),(2880,4096))]
        samples += [event("attn",size,256,3,1),event("gate",size,32,2880,3)]
        samples += [event("mx",size,s,4*size-1,4*size) for s in (1,1,4)]
    samples.append(event("q8",size,201088,2880,3))
    samples.extend(f"llmcpu slots scores {first+i} {p.SWA[first+i]} 0 {p.WIDTH} "+64*"a" for i in range(size))
    return samples


for width, slots, base in ((2,2,0),(2,4,2),(3,4,1),(4,4,0)):
    sample = synthetic(width,slots,base)
    args = ("exact",slots,3,True)
    t = p.telemetry(sample,*args)
    assert len(t["graphs"])==1
    assert t["graphs"][0]["paired"]=={str(4*width-1):48}
    assert t["graphs"][0]["distinct"]=={str(4*width-1):24}
    for i in (0,4,5,6,8,11,12,14,-1):
        rejects(p.telemetry,sample[:i]+sample[i+1:] if i!=-1 else sample[:-1],*args)
    for tag,values in (("mx",(4,2,4*width)), ("mx",(1,8,4*width-1)), ("attn",(256,3,0)),
                       ("attn",(512,3,1)), ("gate",(32,2880,4)), ("q8",(128,2880,3))):
        altered = sample.copy()
        i = next(i for i,s in enumerate(sample) if s.startswith("llmcpu oss probe "+tag+" "))
        altered[i] = event(tag,width,*values)
        rejects(p.telemetry,altered,*args)
    rejects(p.telemetry,sample,"exact",slots,3,False)
    rejects(p.telemetry,sample+["llmcpu MXFP4_pack AVX2"],*args)


def trial(n, solo):
    width=1 if solo else n
    values = [6+x for x in p.slots.SHIFTS]
    total=sum(values)
    size = 0 if solo else n
    count = total+8*n
    ops = (p.telemetry([*p.KERNELS,p.START],"solo",1,3,True) if solo else
           p.telemetry(synthetic(n,n,0),"exact",n,3,True))
    return dict(slots=width,output_ids=total,refills=int(not solo),probe_sha256="d"*64,peak_rss_kib=1,
                kernels=list(p.KERNELS),rows=[
        dict(case=k,slot=i%width,prompt_n=p.SWA[i],output_n=values[i],input_sha256="a"*64,
             output_sha256="b"*64,scores_sha256=["c"*64]*values[i],different_ids=[],different_vectors=[])
        for i,k in enumerate(p.slots.TASKS)],calls=total-(n-1 if not solo else 0),busy_per_call=width,
        singleton_ge256=0,rows_ge256=0,mixed_views=0,reused_while_active=int(not solo),
        output_widths={"1":count} if solo else {"1":count-size,str(n):1},
        different_ids=0,different_vectors=0,different_vectors_same_input=0,changed_requests=0,
        group_widths={} if solo else {str(n):1},views=count-(n-1 if not solo else 0),**ops)


def mock():
    return dict(logit_audit=True,exact_answer_ids={"solo":True,"exact":True},model=p.MODEL,
                server_sha256="e"*64,gguf_sha256=[p.GGUF],cpus=[0,2,4],mask="0x15",slot_ctx=256,
                weights="mapped",forced_avx2=False,proof_sha256=None,slots=4,controls=["exact"],
                scenario="swa",steps_base=6,rounds=[dict(solo=trial(4,True),exact=trial(4,False))],
                summary=dict(exact_fp32={"solo":True,"exact":True},width=p.WIDTH,
                             fp32_scores_per_arm=p.WIDTH*76))


doc=json.loads(json.dumps(mock()))
assert len(p.validate(doc))==8
for attr,val in (("steps_base",9),("slot_ctx",512),("forced_avx2",True),("weights","repack"),
                 ("gguf_sha256",["a"*64]), ("proof_sha256","f"*64)):
    rejects(p.validate,{**doc,attr:val})
for key,val in (("attention",23),("paired",{}),("q8",{}),("gates",1),("positions",[[0,254]]*4)):
    altered=deepcopy(doc)
    altered["rounds"][0]["exact"]["graphs"][0][key]=val
    rejects(p.validate,altered)
altered=deepcopy(doc)
altered["rounds"][0]["exact"]["rows"][0]["scores_sha256"][0]="8"*64
rejects(p.validate,altered)
print("Synthetic shape, 2/3/4-stream operators, FP32, ownership and tamper checks passed")
