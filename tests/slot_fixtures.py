"""Check score ownership and timing accounting with synthetic slot events."""
from copy import deepcopy

from slot_audit import audit, natural as audit_natural, MODELS, TASKS, SHIFTS
from slot_replay import compare, parse_scores, WIDTH, fetch_desktop

assert set(WIDTH)==set(MODELS)
for alias,(width,gguf) in MODELS.items():
    assert WIDTH[alias]==width and list(fetch_desktop.PACKAGES[alias][2].values())==[gguf]

a,b,c=("a"*64,"b"*64,"c"*64)
def task(name,slot,length,steps):
    return dict(case=name,slot=slot,prompt_n=length,output_n=steps,input_sha256=a,tokens=[3]*steps)
def marker(s):
    return "llmcpu slots "+s
traces=[marker(s) for s in [
    "view 2 6 0 0 1 1 6",f"scores 0 5 1 32 {a}",
    "view 2 255 1 0 1 1 255",f"scores 1 254 1 32 {b}",
    "view 2 2 0 6 0 2 0","order 2 3",f"scores 0 6 0 32 {a}",f"scores 1 255 0 32 {b}",
    "view 2 3 0 0 1 1 3",f"scores 0 2 1 32 {c}",
    "view 2 1 1 256 0 1 0",f"scores 1 256 0 32 {b}",
    "view 2 1 0 3 0 1 0",f"scores 0 3 0 32 {c}"]]
def valid(lines):
    rows=[task("left",0,6,2),task("right",1,255,3),task("refill",0,3,2)]
    observed=parse_scores(lines,rows,2,"exact",32,512)
    assert observed==dict(views=6,group_widths={2:1},output_widths={1:5,2:1},mixed_views=0,reused_while_active=1,singleton_ge256=1,rows_ge256=1)
    assert [r["scores_sha256"] for r in rows]==[[a,a],[b,b,b],[c,c]]
    return rows
def reject(func,*args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError("Missed malformed input")
reference={}
compare(valid(traces),reference,"solo",True)
compare(valid(traces),reference,"exact",True)
for i,replacement in ((0,"view 0 6 0 0 1 1 6"),(0,"view 2 5 0 0 1 1 5"),(3,f"scores 1 253 1 32 {b}"),
        (5,"order 2 1"),(6,f"scores 1 6 0 32 {a}"),(6,f"scores 0 6 0 31 {a}"),
        (8,"view 2 3 0 1 1 1 3"),(11,f"scores 1 256 0 32 123")):
    invalid=list(traces)
    invalid[i]=marker(replacement)
    reject(valid,invalid)
reject(valid,traces[:-1])
reject(valid,traces+traces[-1:])
wrong=valid(traces)
wrong[0]["scores_sha256"][0]=b
reject(compare,wrong,reference,"exact",True)
wrong=valid(traces)
wrong[1]["tokens"][-1]=17
reject(compare,wrong,reference,"exact",True)
# Probe the serial control and uninstrumented one-slot control.
for arm,policy in (("solo",0),("serial",1)):
    lines=[marker(f"view {policy} 7 0 0 1 1 7"),marker(f"scores 0 6 1 32 {a}"),
           marker(f"view {policy} 1 0 7 0 1 0"),marker(f"scores 0 7 0 32 {a}")]
    check=parse_scores(lines,[task("solo",0,7,2)],1 if arm=="solo" else 2,arm,32,256)
    assert check==dict(views=2,group_widths={},output_widths={1:2},mixed_views=0,reused_while_active=0,singleton_ge256=0,rows_ge256=0)
print("score ownership, policy, 256 fallback, gap, refill and negative checks passed")

# Native submission includes joint prompts, a nonconsecutive output pair
# and a mixed refill. It has no ordered projection or page-cutoff guarantee.
def native():
    rows=[task("left",0,6,2),task("right",1,255,3),task("refill",0,3,2)]
    lines=[marker(s) for s in [
        "view 0 261 0 0 1 2 261",f"scores 0 5 1 32 {a}",f"scores 1 254 1 32 {b}",
        "view 0 2 0 6 0 2 0",f"scores 0 6 0 32 {a}",f"scores 1 255 0 32 {b}",
        "view 0 4 1 256 0 2 3",f"scores 1 256 0 32 {b}",f"scores 0 2 1 32 {c}",
        "view 0 1 0 3 0 1 0",f"scores 0 3 0 32 {c}"]]
    observed=parse_scores(lines,rows,2,"native",32,512)
    assert observed==dict(views=4,group_widths={},output_widths={2:3,1:1},mixed_views=1,reused_while_active=0,
                          singleton_ge256=0,rows_ge256=1)
    reject(parse_scores,lines[:-1],rows,2,"native",32,512)
    parse_scores(lines,rows,2,"native",32,512)
    return rows
pairs=native()
assert not compare(pairs,reference,"native",True)["different_vectors"]
pairs[1]["tokens"][1]=6
reject(compare,pairs,reference,"native",True)
pairs[1]["scores_sha256"]=[c,a,a]
diff=compare(pairs,reference,"native",True)
assert diff==dict(changed_requests=1,different_ids=1,different_vectors=3,different_vectors_same_input=2)
reject(compare,pairs,reference,"exact",True)
print("native mixed-view and changed-prefix accounting passed")

# Independent report validation, including a genuine native-style drift
# example where subsequent scores reflect the new greedy input history.
width,pin=MODELS["granite-moe"]
counts=[n+6 for n in SHIFTS]
total=sum(counts)
def report_run(slots):
    solo=slots==1
    return dict(slots=slots,probe_sha256=a,rows=[
        dict(case=key,slot=i%slots,prompt_n=64+i,output_n=counts[i],input_sha256=a,
             output_sha256=b,scores_sha256=[c]*counts[i],different_ids=[],different_vectors=[])
        for i,key in enumerate(TASKS)],output_ids=total,calls=total-(0 if solo else 10),busy_per_call=slots,
        refills=int(not solo),singleton_ge256=0,rows_ge256=0,mixed_views=0,reused_while_active=int(not solo),
        output_widths={1:total+16} if solo else {1:total+16-20,2:10},
        different_ids=0,different_vectors=0,different_vectors_same_input=0,changed_requests=0,
        group_widths={} if solo else {2:10},views=total-(0 if solo else 10)+16)
test=dict(logit_audit=True,exact_answer_ids={"solo":True,"exact":True,"native":False},model="granite-moe",
          server_sha256=b,gguf_sha256=[pin],cpus=[0,2,4],mask="0x15",slot_ctx=256,scenario="short",steps_base=6,
          rounds=[dict(solo=report_run(1),exact=report_run(2),native=report_run(2))],
          summary=dict(exact_fp32={"solo":True,"exact":True,"native":False},width=width,
                       fp32_scores_per_arm=width*total))
drift=test["rounds"][0]["native"]
drift.update(group_widths={},mixed_views=1,different_ids=1,changed_requests=1,different_vectors=3,
             different_vectors_same_input=2)
drift["rows"][0].update(different_ids=[1],different_vectors=[0,1,2],output_sha256=c)
drift["rows"][0]["scores_sha256"][:3]=[a,b,b]
assert audit(test)[0]==2
for field in ("input_sha256","output_sha256","scores_sha256"):
    invalid=deepcopy(test)
    row=invalid["rounds"][0]["exact"]["rows"][0]
    row[field]=[a]*counts[0] if field=="scores_sha256" else c
    reject(audit,invalid)
for field,value in (("calls",total),("views",total),("group_widths",{}),("singleton_ge256",1)):
    invalid=deepcopy(test)
    invalid["rounds"][0]["exact"][field]=value
    reject(audit,invalid)
for field,value in (("different_ids",0),("different_vectors_same_input",3)):
    invalid=deepcopy(test)
    invalid["rounds"][0]["native"][field]=value
    reject(audit,invalid)
doc=dict(model=test["model"],gguf_sha256=[pin],server_sha256=a,cpus=test["cpus"],slot_ctx=256,
         width=width,fp32_scores_per_arm=width*total,runs=deepcopy({k:test["rounds"][0][k] for k in ("solo","exact")}))
for r in doc["runs"].values():
    r["views"]-=16
    r["output_widths"][1]-=16
    r["eos"]=8
    for row in r["rows"]:
        row.update(stop="eos",cap=22,text_sha256=b)
assert len(audit_natural(doc))==8
for field,value in (("text_sha256",a),("stop","limit"),("scores_sha256",[])):
    invalid=deepcopy(doc)
    invalid["runs"]["exact"]["rows"][0][field]=value
    reject(audit_natural,invalid)
print("independent report audit and tampered evidence checks passed")

restricted=deepcopy(test)
restricted["forced_avx2"]=True
for arm in restricted["rounds"][0].values():
    arm["kernels"]=["llmcpu Q4_K routed AVX2-FMA"]
assert audit(restricted)[0]==2
restricted["rounds"][0]["exact"]["kernels"].append("llmcpu Q4_K routed AVX-512 VNNI")
reject(audit,restricted)
print("AVX2 marker and unexpected VNNI rejection passed")
