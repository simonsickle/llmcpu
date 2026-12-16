"""Offline release contract. No models, launchers or server dependencies."""
from collections import Counter, deque
from hashlib import sha256
from itertools import pairwise, permutations
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
Q,G,O,D="qwen3-0.6b","granite-moe","gpt-oss-20b","qwen2.5-1.5b"
MODELS={
    Q:("Qwen3-0.6B-Q8_0.gguf",639446688,151936,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    G:("granite-3.0-1b-a400m-instruct-Q4_K_M.gguf",821845024,49155,"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
    O:("gpt-oss-20b-MXFP4.gguf",12109566624,201088,"27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"),
    D:("qwen2.5-1.5b-instruct-q4_k_m.gguf",1117320736,151936,"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
}
PRIOR="c8f7ab2832b6aa182d106ee19d8185ff9b6e853ecd97fe4c61dd479e3add9c1d"
SHARED={
    "cpu_cache":"8e6174a2281fa8db74a1c603a30014f1837f193cf65d0f8edfad22e7b66c81e2",
    "fetch_desktop":"92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034",
    "prefix_cache":"d89acbd3b9c8121a1fb27af67a48c93b0fa0f7c0651ab4783050b54d143de423",
    "prepare_dense":"341e9f8d2a5c1bdae0496e96bbbdcd0960bd8121b70d35b51e8cde56b19fd9ee",
    "prepare_palette":"6faed31ced6fcec6cc2953891a37f1f9b3d234ee6935f7dd259b84280b3a51ac",
    "prepare_projection":"da5f9ce843936682e76774821ceafdd3f2f1aa2b20781da1aebc90d26fbe661b",
    "prepare_screen":"8425d294d936715ab0f3d1813a86cfeb089ac7117efad5e978e0e2ec8241e770",
    "weight_cache":"7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6",
}
SCRIPTS={
    "prior":dict(SHARED,batch_prompts="640232b623dffd21e227b379975645f4283c82b4faeea154c78dd93168e30b56",
                 local="ffa6aaf842d2774392fdbf267393be9fa824583ea8a8e2f9375b466716fbd59a"),
    "bundle":dict(SHARED,batch_prompts="486ad30f3747ccf0a1766cd6ecd871d047f46e17b3bfb238a7998a8aebec2981",
                  local="80afc43765a4f777fb9489c6d0398cb26928763b9a5db77757da891b730579a5",
                  oss_answer="508bf722769ea0a5877e62edfc73680405aa458dd43a32d68a4e2a8ade4eeab3"),
}
TAIL_PATCH="fbad81115646244389ae18f48fcb334425eedcab41cd6be2a02635f2e8038578"
TAIL_TESTS={"tests/test_partial_prefix.py":"38e3bfb541641eeca26d9bc55bbc85dcf56bf81c007d5178c6edce97193ed658"}
CHAT_PATCH="83ba227d6bfc65dd8c9d25465a1324e8713e9cfb04638de9034a8190b729b71e"
CHAT_TESTS={
    "tests/test_oss_answer.py":"3a9872633f920df07eb74a0e1d898c2651fd4c9a1a08dc73f3c56b32032479cd",
    "tests/test_prefix_oss.py":"8295b8945636c75299d21a113a4da4b21a6595175cbda8545c9fe640589e134b",
}
CASES=("smoke","raw","chat","fields","window","queue","long4096","long8192","directory","final")
CPUS=[0,2,4]


class Invalid(Exception):
    """Only a diagnostic label and public position information may leave a run."""


def need(ok,message):
    if not ok:
        raise Invalid(message)


def sha(data):
    return sha256(data).hexdigest()


def encode(data):
    return json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def digest(data):
    return sha(encode(data))


def read(data):
    def pairs(items):
        d=dict(items)
        need(len(items)==len(d),"duplicate field")
        return d
    return json.loads(data,object_pairs_hook=pairs,parse_constant=lambda _:need(False,"nonfinite number"))


def valid(h):
    return type(h) is str and re.fullmatch("[a-f0-9]{64}",h)


def eq(a,b,label):
    need(encode(a)==encode(b),label)


def options(model,case,window,avx2):
    need(model in MODELS and case in CASES and type(avx2) is bool,"unsupported profile")
    need(type(window) is int and window in (1,4,8,9,16),"window must be 1, 4, 8, 9 or 16")
    if model==O:
        need(case in ("directory","final"),"GPT-OSS needs directory or final")
    else:
        need(case not in ("directory","final"),"use GPT-OSS")
    if model==D:
        need(case=="queue","dense model needs queue")
    if case=="long8192":
        need(model==Q,"8192 requires Qwen3")
    if window!=1:
        need(case in ("raw","chat","window","fields"),"window needs an eight-question profile")
    ctx={"long4096":4096,"long8192":8192,"queue":256}.get(case,2048)
    steps={"queue":12,"smoke":3,"fields":12}.get(case,8)
    arms=["prior","blocks"]
    if case=="queue":
        arms=["prior","single","four"]+([] if model==D else ["eight"])
    elif model==Q and ctx==2048:
        arms.append("partial")
    elif model==O or ctx>2048:
        arms.insert(1,"fresh")
    return dict(model=model,case=case,window=window,ctx=ctx,steps=steps,avx2=avx2,arms=arms,
                raw=case in ("smoke","raw","window","long4096","long8192","directory"),
                weights="repack" if case=="queue" else "mapped",cpus=CPUS)


def slots(arm):
    return {"four":4,"eight":8}.get(arm,1)


def direct(cfg,arm):
    return arm=="prior" and (cfg["model"]==O or cfg["ctx"]>2048)


def cached(arm):
    return arm in ("blocks","partial")


def argv(cfg,arm):
    if direct(cfg,arm):
        return []
    args=[cfg["model"],"--threads","3","--mask","0x15","--steps",str(cfg["steps"]),
          "--weights",cfg["weights"],"--ctx",str(cfg["ctx"]),"--slots",str(slots(arm))]
    if cfg["case"]!="queue":
        args.append("--reuse-prefix" if cached(arm) else "--recompute-prefix")
    if cfg["raw"]:
        args.append("--raw")
    if cfg["case"]=="final":
        args.append("--answer-only")
    if arm=="partial":
        args.append("--partial-prefix")
    if cfg["window"]>1 and cached(arm):
        args+=["--prefix-window",str(cfg["window"])]
    return args


def common(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def cut(a,b,partial):
    if not a or not b:
        return 0
    n=common(a,b)
    start=min(n,len(a)-1,len(b)-1)//256*256
    if not partial or max(len(a),len(b))>start+256:
        return start
    # Independently enumerate every permitted final cut. Reserve an aligned
    # tile in both short tails or at least 64 queries in both tiled tails.
    best=start
    for end in range(start+16,min(len(a),len(b),n+1),16):
        if min(len(a),len(b))-end>=64 or (
                max(len(a),len(b))<start+64 and min(len(a),len(b))-end>=16):
            best=end
    return best


def route(ids,arm,width):
    """Enumerate all fixed-endpoint plans and independently bound the protected tail."""
    default=list(range(len(ids)))
    if not cached(arm) or width==1:
        return default
    order=[]
    for k in range(0,len(ids),width):
        batch=ids[k:k+width]
        m=len(batch)
        need(1<=m<=8,"bounded order search")
        if m==1:
            order.append(k)
            continue
        credits=[[cut(x,y,arm=="partial") for y in batch] for x in batch]
        def score(path):
            return sum(credits[x][y] for x,y in pairwise(path))
        fixed=[(0,*mid,m-1) for mid in permutations(range(1,m-1))]
        best=max(map(score,fixed))
        original=tuple(range(m))
        pool=list(range(1,m-1))
        path=[0]
        while pool:
            j=max(pool,key=lambda j:credits[path[-1]][j]-credits[j][-1])
            pool.remove(j)
            path.append(j)
        path.append(m-1)
        need(score(path)==best,"nonoptimal fixed endpoints")
        if score(original)==best:
            path=original
        if m<width and arm in ("blocks","partial"):
            # The alternative must introduce no new predecessor of row one.
            # Optimize credits, then ordered delivery ranks, then input ordinals.
            allowed=set.intersection(*(set(p[:p.index(1)]) for p in fixed if score(p)==best))
            def cost(p):
                return (-score(p),tuple(max(p.index(j) for j in range(i+1)) for i in range(m)),p)
            plans=((0,*mid) for mid in permutations(range(1,m)))
            path=min((p for p in plans if set(p[:p.index(1)])<=allowed),key=cost)
        order.extend(k+j for j in path)
    return order


def schedule(cfg,arm,ids,rows):
    if cfg["case"]=="queue":
        return None
    width=cfg["window"] if cached(arm) else 1
    path=route(ids,arm,width)
    eq([row["i"] for row in rows],path,arm+" service order")
    credits=[]
    traces=[]
    markers=[]
    previous=history=[]
    for row in rows:
        i=row["i"]
        prompt=ids[i]
        hit=cut(previous,prompt,arm=="partial")
        if cfg["model"]==O and not 1<=len(history)-hit<=256:
            hit=0
        need(row["cache"]==hit and row["reuse"]==bool(previous),f"{arm} input {i} expected {hit} cached")
        credits.append(hit)
        if previous:
            traces.append([common(history,prompt),len(previous),len(prompt),hit])
        if cached(arm):
            previous=prompt
            # Only observed matching length is required. The guarded cut
            # never credits the answer. Preserve generated IDs in memory only.
            history=prompt+[None]*(row["count"]-1)
    for i in range(len(ids)):
        start=(i//width)*width
        limit=start+width
        emitted=max(path.index(j)+1 for j in range(i+1))
        read=i+1 if i==start else min(len(ids),limit)
        markers.append([read,int(i!=start and limit>len(ids)),emitted])
    return dict(cache=credits,markers=markers,prefix=traces)


def slot_set(cfg,arm):
    n=slots(arm)
    result=[]
    for j in range(n):
        row=dict(id=j,n_ctx=cfg["ctx"],speculative=False,is_processing=False)
        if n>1:
            row["llmcpu_slot_policy"]="pool8" if n==8 else "exact"
        if cfg["case"]!="queue" and not direct(cfg,arm):
            row["llmcpu_prefix_block"]=256
            if arm=="partial":
                row["llmcpu_prefix_partial"]=16
            if cfg["model"]==O:
                row["llmcpu_prefix_oss"]=O
        result.append(row)
    return result


def trace_events(lines,rows,cfg,arm):
    """Normalize all trace owners, positions and reductions in real dispatch order."""
    streams=[deque() for _ in range(slots(arm))]
    for row in rows:
        row["scores"]=[]
        for i in range(row["count"]):
            streams[row["slot"]].append((row,i))
    events=deque(s.split()[2:] for s in lines if s.startswith("llmcpu slots "))
    calls=[]
    mode={"four":2,"eight":8}.get(arm,0)
    while events:
        view=events.popleft()
        need(len(view)==8 and view[0]=="view",arm+" expected graph view")
        role,n,first,start,prompt,outputs,prompts=map(int,view[1:])
        need(role==mode and 0<=first<slots(arm) and prompt in (0,1),arm+" graph policy")
        if prompt:
            need(0<n<=cfg["ctx"] and n==prompts and outputs==1,arm+" segmented prompt")
        else:
            need(0<start<cfg["ctx"] and 1<=n<=slots(arm)-first and outputs==n and not prompts,arm+" decode shape")
            if n>1:
                need(events and events.popleft()==["order",str(n),"3"],arm+" missing projection order")
        for j in range(outputs):
            entry=events.popleft() if events else []
            need(len(entry)==6 and entry[0]=="scores" and valid(entry[-1]),arm+" missing score digest")
            owner,pos,is_prompt,w=map(int,entry[1:5])
            need(owner==first+j and w==MODELS[cfg["model"]][2] and streams[owner],arm+" wrong owner/width")
            row,index=streams[owner].popleft()
            label=f"{arm} input {row['i']} prediction {index}"
            need(is_prompt==prompt==int(index==0) and pos==row["tokens"]-1+index and pos<cfg["ctx"],
                 label+" wrong score position")
            if prompt:
                need(start==row["cache"] and n==row["tokens"]-row["cache"],label+" wrong prompt span")
            elif not j:
                need(start==pos,label+" wrong decode position")
            row["scores"].append(entry[-1])
        calls.append([first,outputs,prompt])
    need(calls and not any(streams),arm+" incomplete scores")
    return calls


def cleaned_credits(lines):
    return [list(map(int,s.split()[3:])) for s in lines if s.startswith("llmcpu prefix blocks ")]
