"""Offline verification for mapped Granite rows versus the fused expert graph."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/repacked-q4/requests/run.py").is_file())
DESKTOP = ROOT/"results/desktop"
GRANITE = DESKTOP/"granite-routing"
BASE = GRANITE/"two/model"
sys.path.insert(0, str(BASE))
import study as s
from study import req, equal, need, is_sha

# The four-worker historical control used all five guest CPUs without strict
# pinning. It contributes score checks only, no clocks and no placement data.
HISTORY = {
    2: ("two/model/raw/rows257-scores-mapped.json", "f8eac748b65faf92faab10a67596e416797284069cd15e4a83d9a3f08d3afe2b"),
    4: ("four/model/raw/rows456-v2-scores-mapped.json", "2084732e8ea17b47e2316cc919b4c5444f529465964863380efe6f81c6e713ea")
}
CPUS = {2: [0,2], 4: [0,1,2,4]}
ARMS = ("default", "rows", "pipe")
FLAG = "LLMCPU_GRANITE_PIPE"
DETAIL = "LLMCPU_TEST_GRANITE_LAYERS"
MARK = s.PREFIX+"mapped pipeline AVX-512 VNNI "
ROW_MARKS = [s.PREFIX+q+" rows AVX-512 VNNI" for q in ("Q4_K","Q6_K")]
SOURCE = {
    "src/desktop/granite_pipe.inc":"e48521a83d772f1f1ef9f211fd1a5a758813e698145f443751f2d8a14aaa5ec1",
    "src/desktop/granite_rows.inc":"65b18db6a56307e9ff48fad97bed7b1d567385bc12991af6ca1fbdeeec411296",
    "src/desktop/dispatch.cpp":"9565db57c880840fbe98df12ceda800ce5e48fb5b1e76dccc5b6b7bb049adf75",
    "src/desktop/rows.h":"66c77c10a54a25ccd06ad454cb1648c48a7672d33661f11f3f92ae48d7b69539",
    "src/desktop/CMakeLists.txt":"119f992d1938abf5ba5c7b82a20190e613637afadf2d3ea311844f74b3ebbc6b",
    "src/desktop/slot_proof.hpp":"2f3f614c6654f654610b810a6b072dedac80e4a56a17371bfd0ff834d001017b",
    "src/desktop/slots.cmake":"088f5cc7bec92046c4491904bea8651242aad8af03354e6362948992966aade9",
    "tests/desktop_logits.cpp":"984dd7a9c6d24a654925cbc5788c2ee58e712fe6777448bbe2b35a05bfd7735e",
}
DRIVERS = ("protocol.py","serve.py")
PUBLIC = (*s.PUBLIC, "granite-routing/two/model/run.py","granite-routing/two/model/study.py",
          "granite-routing/two/model/sources.json")
EXES = ("server","checker","upstream")


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=req.unique), sha256(raw).hexdigest()


def history(n):
    name, pin = HISTORY[n]
    doc, actual = read(GRANITE/name)
    equal(actual, pin, "Changed release control")
    need(doc["kind"]=="scores" and doc["identity"]["settings"]["threads"]==n and
         doc["identity"]["settings"]["weights"]=="mapped","Historical proof")
    return doc


def manifest(repo, tools):
    return {**tools, **{key:repo/key for key in (*s.HELPERS,*SOURCE)},
            **{key:DESKTOP/key for key in PUBLIC}, **{key:HERE/key for key in DRIVERS}}


def identity(files, server_sha):
    need(set(files)=={*EXES,*s.HELPERS,*SOURCE,*PUBLIC,*DRIVERS} and
         all(is_sha(h) for h in files.values()) and len({files[k] for k in EXES})==3,"Server inputs")
    prior = history(2)["identity"]["files"]
    for k in (*s.HELPERS,*s.PUBLIC,"upstream","tests/desktop_logits.cpp"):
        equal(files[k], prior[k], "Changed control "+k)
    for k in ("run.py","study.py"):
        equal(files["granite-routing/two/model/"+k],prior[k],"Changed two-worker helper")
    for k in (*PUBLIC,*DRIVERS):
        equal(files[k],digest((HERE if k in DRIVERS else DESKTOP)/k),"Changed driver "+k)
    for k,h in SOURCE.items():
        equal(files[k],h,"Changed native input "+k)
    equal(files["server"],server_sha,"Unexpected server binary")


def config(n):
    cpus=CPUS[n]
    mask=hex(sum(1<<cpu for cpu in cpus))
    return dict(model=s.MODEL,gguf_bytes=s.SIZE,gguf_sha256=s.GGUF,width=s.WIDTH,
        threads=n,cpus=cpus,mask=mask,batch=dict(req.BATCH,threads=n,mask=mask,strict=True),
        weights="mapped",ctx=4096,ubatch=256,history_sha256=HISTORY[n][1],
        replay=dict(mask=mask,batch_mask=mask,strict_batch=True,strict_decode=False),
        request=dict(temperature=0,seed=1,ignore_eos=True,cache_prompt=False,return_tokens=True))


@contextmanager
def workload(cfg):
    with patch.multiple(s,THREADS=cfg["threads"],MASK=cfg["mask"],CPUS=cfg["cpus"],BATCH=cfg["batch"]), \
         s.workload(False):
        yield


def schedule(proof):
    if proof:
        _,_,cases=next(s.schedule(True,1))
        for arm in ARMS:
            yield 1,arm,cases
    else:
        # Reverse the process order when repeating each warm ordering.
        for index,arm,cases in s.schedule(False,8):
            yield index, "rows" if arm=="prior" else "pipe", cases


def controls(arm,proof,server=True):
    need(arm in ARMS,"Unexpected CPU setting")
    env=dict(LLMCPU_AVX512="1",LLMCPU_STOCK="0",LLMCPU_TRACE="1")
    if arm!="default":
        env.update({s.FLAG:"1",FLAG:"1" if arm=="pipe" else "0"})
    if proof:
        env[DETAIL]="1"
    if server:
        env.update(LLMCPU_TEST_IDS="1",LLMCPU_GREEDY="1",LLMCPU_DEMAND="1",
                   LLMCPU_INDEPENDENT="kv",LLMCPU_BATCH_MIN="2",LLMCPU_ROUTE_ROWS="0",
                   LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0")
        if proof:
            env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    return env


def flags(cfg):
    n, mask=cfg["threads"],cfg["mask"]
    return ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 4096 "
            f"-t {n} -tb {n} --fit off --no-context-shift --reasoning off --no-cache-prompt "
            "--ubatch-size 256 --batch-size 2048 --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none "
            f"--cpu-mask {mask} --cpu-mask-batch {mask} --cpu-strict-batch 1 --load-mode mmap --no-repack "
            "--no-warmup --cpu-strict 1 --no-log-prefix --no-log-timestamps").split()


def placement(cfg):
    return dict(leader=cfg["cpus"][-1:],singletons=cfg["cpus"])


def layer(n,i):
    # GGUF Q4_K_M, b13171's use_more_bits for expert down weights.
    bits=6 if i<3 or i>=21 or (i-3)%3==2 else 4
    return f"{MARK}{n} q{bits}_K blk.{i}.ffn_down_exps.weight"


def fixed_markers(n,arm):
    if arm=="default" or arm=="upstream":
        return []
    if arm=="rows":
        return ROW_MARKS
    # Every position requests an output in this checker. Only the initial
    # one-token chunk has a singleton feed-forward network.
    return [layer(n,i) for i in range(24)]


def timing_markers(n,arm):
    if arm=="rows":
        return ROW_MARKS
    # The prompt ends on the guarded fallback. Decode starts with
    # Q6_K at layer 0 and reaches its first Q4_K down at layer 3.
    return [*ROW_MARKS, f"{MARK}{n} q6_K", f"{MARK}{n} q4_K"]


def transcript(n,arm,requests,scores):
    """Exact interleaving across the server's graph, pre-sampling scores and SSE IDs."""
    events=[]
    for i,r in enumerate(requests):
        for j,(token,h) in enumerate(zip(r["stream_ids"],scores[r["case"]],strict=True)):
            p=r["prompt_n"]
            count,offset=(p,0) if j==0 else (1,p+j-1)
            events.append(f"llmcpu slots view 0 {count} 0 {offset} {int(j==0)} 1 {p if j==0 else 0}")
            if arm in ("rows", "pipe") and i == 0 and j == 0:
                # The last layer declines fusion at every singleton in the
                # server. The ordinary schedule emits its two markers once.
                events.extend(ROW_MARKS)
            if arm == "pipe" and j > 0:
                events.extend(layer(n, k) for k in range(23))
            events.extend((f"llmcpu slots scores 0 {p+j-1} {int(j==0)} {s.WIDTH} {h}",
                           f"llmcpu delivered {token}"))
    return events


def trace_receipt(lines):
    return dict(lines=len(lines),sha256=sha256(("\n".join(lines)+"\n").encode()).hexdigest(),
                granite=sum(x.startswith(s.PREFIX) for x in lines),
                q4=sum(x.startswith(MARK) and " q4_K" in x for x in lines),
                q6=sum(x.startswith(MARK) and " q6_K" in x for x in lines))


def require_trace(actual,expected):
    if actual!=expected:
        i=next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),min(len(actual),len(expected)))
        raise ValueError(f"Trace divergence at {i}, observed {len(actual)}, expected {len(expected)}. "
                         f"Actual {actual[max(0,i-1):i+2]}, expected {expected[max(0,i-1):i+2]}")
    return trace_receipt(actual)


def clocks(trials):
    def measures(row):
        values={case:req.metrics(row,case) for case in req.CASES}
        elapsed=sum(r["wall_ms"] for r in row["requests"])
        decode=sum(r["wall_ms"]-r["ttft_ms"] for r in row["requests"])
        last=row["requests"][-1]
        values["sequence"]=dict(wall_ms=elapsed,after_first_ms=decode,
            launch_to_end_ms=last["start_ms"]+last["wall_ms"])
        return values

    samples=[(t["arm"],measures(t)) for t in trials]
    def ratio(case,key):
        pairs=[dict(samples[i:i+2]) for i in range(0,len(samples),2)]
        a=[p["rows"][case][key] for p in pairs]
        b=[p["pipe"][case][key] for p in pairs]
        need(all(x>0 for x in b),"Timer resolution too low to report "+key)
        ratios=[x/y for x,y in zip(a,b,strict=True)]
        def order(arm):
            return median(v for i,v in enumerate(ratios) if samples[2*i][0]==arm)
        # The second half repeats the first four request orders, each with
        # reversed process order. Report the four combined ratios too.
        opposite=[(x+y)/(u+v) for x,y,u,v in zip(a[:4],a[4:],b[:4],b[4:],strict=True)]
        return dict(rows_ms=median(a),pipe_ms=median(b),paired=median(ratios),wins=sum(v>1 for v in ratios),
            pairs=len(ratios),rows_first=order("rows"),pipe_first=order("pipe"),ratios=ratios,
            combined=sum(a)/sum(b),opposite=opposite)
    return {case:{key:ratio(case,key) for key in row} for case,row in samples[0][1].items()}


def check_fixed(fixed,n,prior):
    equal(list(fixed),["upstream",*ARMS],"Fixed arms")
    ref=prior["fixed"]["upstream"]["values"]
    for arm,run in fixed.items():
        equal(run["values"],ref,"Fixed scores or input changed")
        equal(run["granite"],fixed_markers(n,arm),"Fixed single-token route")
        if arm=="upstream":
            equal(run["events"],[s.REFERENCE],"Independent upstream")
        else:
            s.products(run["events"],"mapped","prior")
    need(ref["positions"]==sum(s.CHUNKS) and ref["width"]==s.WIDTH and
         ref["logits"]==sum(s.CHUNKS)*s.WIDTH,"Missing fixed positions")


def check_launch(trial,plan,cfg,proof,answers,kernels):
    n=cfg["threads"]
    index,arm,cases=plan
    expected={"round","arm","setup_ms","kernels","requests","launch","trace"}
    equal(sorted(trial),sorted(expected|({"scores"} if proof else set())),"Launch fields")
    equal([trial["round"],trial["arm"]],[index,arm],"Process order")
    equal(trial["launch"],dict(args=flags(cfg),env=controls(arm,proof),placement=placement(cfg)),
          "Launch options or Linux affinity")
    events=s.products(trial["kernels"],"mapped","prior",True)
    equal(kernels.setdefault(arm,events),events,"Changed kernel selection")
    finish=trial["setup_ms"]
    need(req.number(finish) and finish>0,"Server startup")
    for r,case in zip(trial["requests"],cases,strict=True):
        req.check_request(r,case,answers)
        need(r["start_ms"]>=finish-1e-5 and max(r["prompt_ids"]+r["stream_ids"])<s.WIDTH,
             "Request overlap or vocabulary")
        finish=r["start_ms"]+r["wall_ms"]
    if proof:
        need(set(trial["scores"])==set(cases),"Score cases")
        for case,hashes in trial["scores"].items():
            need(len(hashes)==req.CASES[case][1] and all(is_sha(h) for h in hashes),"Score coverage")
        expected=transcript(n,arm,trial["requests"],trial["scores"])
        equal(trial["trace"],trace_receipt(expected),"Score or dispatch transcript")
    else:
        equal(trial["trace"],timing_markers(n,arm),"Timing dispatch")


def verify(doc,proof=None,proof_sha=None,server_sha=None):
    scoring=doc["kind"]=="proof"
    keys={"kind","files","config","trials"}|({"fixed","replay"} if scoring else {"proof_sha256","summary"})
    equal(sorted(doc),sorted(keys),"Report fields")
    cfg=doc["config"]
    n=cfg["threads"]
    equal(cfg,config(n),"Settings")
    identity(doc["files"],server_sha or doc["files"]["server"])
    if scoring:
        need(proof is None and proof_sha is None,"Unexpected prior proof")
        prior=history(n)
        check_fixed(doc["fixed"],n,prior)
    else:
        need(doc["kind"]=="time" and proof is not None and proof["kind"]=="proof" and
             doc["proof_sha256"]==proof_sha and is_sha(proof_sha),"Missing matching proof")
        verify(proof,server_sha=server_sha)
        equal(doc["files"],proof["files"],"Binary or helper changed since proof")
        equal(cfg,proof["config"],"Different proof settings")
    answers,kernels={},{}
    with workload(cfg):
        if scoring:
            # Prevent the same source edit silently moving the disabled arm too.
            released=next(t for t in prior["trials"] if t["arm"]=="prior")
            for r in released["requests"]:
                req.check_request(r,r["case"],answers)
        else:
            for t,plan in zip(proof["trials"],schedule(True),strict=True):
                check_launch(t,plan,cfg,True,answers,kernels)
        for t,plan in zip(doc["trials"],schedule(scoring),strict=True):
            check_launch(t,plan,cfg,scoring,answers,kernels)
            if scoring:
                equal(t["scores"],released["scores"],"Server scores differ from the release control")
        if scoring:
            longest={req.CASES[case][0]:hashes for case,hashes in released["scores"].items()
                     if case not in (req.COLD,req.A)}
            for case,hashes in released["scores"].items():
                equal(hashes,longest[req.CASES[case][0]][:len(hashes)],"Repeated prompt scores")
            s.check_replay(doc["replay"],doc["trials"],longest,answers)
        else:
            equal(doc["summary"],clocks(doc["trials"]),"Paired request clocks")


def show(doc):
    print("Granite mapped",doc["config"]["threads"],"workers",doc["kind"])
    if doc["kind"]=="proof":
        print("Fixed",sum(s.CHUNKS)*s.WIDTH,"FP32 per arm, 3 x",sum(
            r["predicted_n"] for r in doc["trials"][0]["requests"])*s.WIDTH,"HTTP scores")
        print("Upstream continuation",sum(r["values"]["logits"] for r in doc["replay"].values()),
              "FP32. Pipeline",doc["trials"][-1]["trace"]["granite"],"events")
    else:
        for case,table in doc["summary"].items():
            for k,v in table.items():
                if k in ("setup_ms","ttft_ms","after_first_ms","wall_ms","itl_p95_ms","launch_to_end_ms"):
                    print(f"{case} {k} {v['rows_ms']:.3f} → {v['pipe_ms']:.3f} ms, {v['paired']:.4f}x "
                          f"{v['wins']}/{v['pairs']} rows first {v['rows_first']:.4f}x "
                          f"pipe first {v['pipe_first']:.4f}x")

