"""Verify mapped AVX-512 prompt padding comparisons without launching a server."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/repacked-q4/requests/audit.py").is_file())
DESKTOP = ROOT/"results/desktop"
REQUESTS = DESKTOP/"repacked-q4/requests"
PREFIX = DESKTOP/"batching/prefix-blocks"
sys.path.insert(0,str(REQUESTS))
import audit as req
from audit import need, equal, is_sha

BASE = "16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517"
TREE = "8dc3c2c0694f3b1153e13cfaf9aafc981748e9a6db19be63e45b2e0081c8994c"
PATCH = "5ed52abc5173e2c8df6bcfb4a860d5d740a9fcdb5d13ae0f1c2881d00dc43664"
MANIFEST = (HERE/"sources.sha256").read_bytes()
need(sha256(MANIFEST).hexdigest()=="b3b8499f0ef872c2510b5c2d465500ca0b9d472260427598fa330b71cc9e2c09",
     "Unexpected measured sources")
SOURCES = {p:h for h,p in (line.split() for line in MANIFEST.decode().splitlines())}
Q8 = "qwen3-0.6b"
Q4 = "qwen2.5-1.5b-q4-0"
MODELS = {Q8:(639446688,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
          Q4:(1066227232,"dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb")}
FLAGS = {Q8:"LLMCPU_Q8_TAIL",Q4:"LLMCPU_Q40_TAIL"}
WIDTH,STEPS = 151936,4
ACTIVE = ("28","29","30","31")
CONTROLS = ("15","32")
SIX = ("15",*ACTIVE,"32")
CASES = ("warm",*SIX,"natural")
ARMS = ("off","on")
PAIRS = {"scores":1,"pilot":1,"complete":12}
QUESTION = "What is the capital of France? Reply with the city name only."
TEXTS = tuple(prefix+QUESTION+"\nAnswer:" for prefix in (
    "A traveler is studying a map before a trip to Europe.\n",
    "A student asks a quick question about European geography.\n",
    "Please answer this short question about geography and European cities.\n",
    "You have been asked to help with a geography quiz for students.\n",
    "Here is a geography question for a student.\n",""))
TAIL = ("llmcpu Q8_0 partial","llmcpu Q4_0 padded")
PRODUCTS = ("llmcpu Q4_0 ","llmcpu Q8_0 ","llmcpu Q6_K ","llmcpu Q8_K ","llmcpu greedy ")


def settings(alias,mode):
    need(alias in MODELS and type(mode) is int and mode in ((1,) if alias==Q8 else (1,2,3)),"Model or mode")
    size,gguf = MODELS[alias]
    return dict(base=BASE,tree=TREE,patch_sha256=PATCH,model=alias,model_sha256=gguf,model_bytes=size,
                flag=FLAGS[alias],mode=mode,cpus=req.CPUS,threads=3,mask="0x15",batch=req.BATCH,
                weights="mapped",ctx=4096,ubatch=512,width=WIDTH,steps=STEPS,slots=1,gpu_layers=0,
                avx512="1",stock="0",warmup=False,checkpoints=False,draft=None,
                request=dict(temperature=0,seed=1,ignore_eos=True,return_tokens=True,cache_prompt=False))


def schedule(kind):
    for i in range(PAIRS[kind]):
        if kind=="scores":
            cases = (*CONTROLS,*ACTIVE)
            reverse = False
        elif kind=="pilot":
            cases = ("32","15",*reversed(ACTIVE))
            reverse = True
        else:
            # Six Williams rows, then the same rows with opposite launch order.
            cases = tuple(SIX[(i+j)%6] for j in (0,1,-1,2,-2,3))
            reverse = (i+i//6)%2 != 0
        for arm in (ARMS[::-1] if reverse else ARMS):
            yield i+1,arm,("warm",*cases,"natural")


@contextmanager
def workload(natural_n):
    lengths = {k:(int(k),STEPS) for k in SIX}
    lengths.update(warm=(4,STEPS),natural=(natural_n,STEPS))
    old = req.CASES,req.PREFIXES
    try:
        req.CASES,req.PREFIXES = lengths,PRODUCTS
        yield
    finally:
        req.CASES,req.PREFIXES = old


def expected_tails(alias,mode,arm):
    if arm=="off":
        return []
    if alias==Q8:
        return ["llmcpu Q8_0 partial prompt AVX-512 VNNI"]
    names = ["llmcpu Q4_0 padded prompt AVX-512 VNNI"] if mode&1 else []
    if mode&2:
        names.append("llmcpu Q4_0 padded x2 AVX-512 VNNI")
    return names


def products(cfg,trial,cases):
    alias = cfg["model"]
    events = trial["kernels"]
    need(events==sorted(events) and all(e.startswith(PRODUCTS) for e in events),"Unexpected product list")
    required = {"llmcpu greedy AVX2"}
    if alias==Q8:
        required.update(("llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI",
                         "llmcpu Q8_0 16-token prompt AVX-512 VNNI"))
    else:
        required.update(("llmcpu Q4_0 raw GEMV AVX-512 VNNI","llmcpu Q4_0 raw rows AVX-512 VNNI",
                         "llmcpu Q4_0 raw prompt AVX-512 VNNI","llmcpu Q4_0 split prompt x2 AVX-512 VNNI",
                         "llmcpu Q6_K dot AVX-512 VNNI","llmcpu Q8_K quantize AVX-512 VNNI"))
    need(required.issubset(events),f"Missing CPU dispatch {sorted(required-set(events))}")
    tails = expected_tails(alias,cfg["mode"],trial["arm"])
    seen = [k for k in events if k.startswith(TAIL)]
    equal(seen,tails,f"Expected padding {tails}, observed {seen}")
    # Each padding site traces once per process. It must fire before the
    # first generated token of the first eligible prompt.
    offset = min(cases.index(k) for k in ACTIVE)*STEPS
    equal(trial["first_use"],[[offset,k] for k in tails],
          f"Expected first eligible prefill after {offset} deliveries, observed {trial['first_use']}")


def check_trial(cfg,trial,plan,scores,answers,hashes):
    number,arm,cases = plan
    fields = {"round","arm","setup_ms","kernels","first_use","requests","natural"}
    need(set(trial)==fields|({"scores"} if scores else set()),"Wrong launch fields")
    equal([trial["round"],trial["arm"]],[number,arm],"Launch order")
    products(cfg,trial,cases)
    natural = trial["natural"]
    lengths = natural["lengths"]
    need(set(natural)=={"lengths","text"} and isinstance(natural["text"],str) and
         type(lengths) is list and 1<=len(lengths)<=len(TEXTS) and
         all(type(n) is int and 4<=n<=128 for n in lengths) and
         not any(28<=n<=31 for n in lengths[:-1]) and
         (28<=lengths[-1]<=31 or len(lengths)==len(TEXTS)),"Natural fixture selection")
    equal(natural,answers.setdefault("english",natural),"Natural response or tokenizer changed")
    end = trial["setup_ms"]
    need(req.number(end) and end>0,"Startup clock")
    if scores:
        need(set(trial["scores"])==set(cases),"Score coverage")
    with workload(lengths[-1]):
        for case,row in zip(cases,trial["requests"],strict=True):
            # Two different prompts may have the same token count.
            req.check_request(row,case,answers.setdefault(case,{}))
            need(max(row["prompt_ids"]+row["stream_ids"])<WIDTH and row["start_ms"]>=end-1e-5,
                 "Vocabulary or request overlap")
            end = row["start_ms"]+row["wall_ms"]
            if case=="natural":
                prompt = TEXTS[len(lengths)-1]
                need(row["prompt_sha256"]==sha256(prompt.encode()).hexdigest() and
                     row["text_sha256"]==sha256(natural["text"].encode()).hexdigest(),"Natural text digests")
            if scores:
                value = trial["scores"][case]
                need(type(value) is list and len(value)==STEPS and all(is_sha(h) for h in value),
                     "Incomplete score hashes")
                equal(value,hashes.setdefault(case,value),"Changed FP32 scores "+case)


def summary(trials):
    table = {}
    groups = {k:(k,) for k in (*SIX,"natural")}
    groups.update(active=ACTIVE,controls=CONTROLS)
    for name,cases in groups.items():
        pairs = []
        for trial in trials:
            values = [req.metrics(trial,k) for k in cases]
            sums = {metric:sum(x[metric] for x in values)
                    for metric in ("ttft_ms","wall_ms","prompt_ms","after_first_ms")}
            pairs.append(("prior" if trial["arm"]=="off" else "dual",sums))
        table[name] = {metric:{k.replace("prior","off").replace("dual","on"):v
                              for k,v in req.contrast(pairs,metric).items()} for metric in sums}
    return table


def verify(doc,proof=None,proof_sha=None):
    kind = doc["kind"]
    scores = kind=="scores"
    need(kind in PAIRS and set(doc)=={"kind","settings","files","trials","summary",
                                      "logits" if scores else "proof_sha256"},"Unexpected report")
    cfg = doc["settings"]
    equal(cfg,settings(cfg["model"],cfg["mode"]),"Changed configuration")
    files = doc["files"]
    need(set(files)=={"run.py","study.py","server","sources.sha256"} and
         all(is_sha(h) for h in files.values()),"File identity")
    for k in ("run.py","study.py","sources.sha256"):
        need(sha256((HERE/k).read_bytes()).hexdigest()==files[k],"Changed "+k)
    answers,hashes = {},{}
    if scores:
        link = doc["logits"]
        if link is not None:
            need(set(link)=={"checker_sha256","report_sha256","suite"} and
                 all(is_sha(link[k]) for k in ("checker_sha256","report_sha256")) and
                 link["suite"] in ("pilot","expanded"),"Unwrapped proof link")
    else:
        need(proof and proof["kind"]=="scores" and is_sha(proof_sha) and
             doc["proof_sha256"]==proof_sha and proof["settings"]==cfg and proof["files"]==files,
             "Need exact matching server score proof")
        verify(proof)
    for block in ([doc] if scores else [proof,doc]):
        for trial,expected in zip(block["trials"],schedule(block["kind"]),strict=True):
            check_trial(cfg,trial,expected,block["kind"]=="scores",answers,hashes)
    equal(doc["summary"],summary(doc["trials"]) if kind=="complete" else {},"Invalid timing summary")


def read(path):
    raw = path.read_bytes()
    return json.loads(raw,object_pairs_hook=req.unique),sha256(raw).hexdigest()


def show(doc):
    cfg = doc["settings"]
    print(doc["kind"],cfg["model"],cfg["flag"],cfg["mode"],len(doc["trials"]),"launches",
          "natural",doc["trials"][0]["natural"]["lengths"][-1],"tokens")
    if doc["kind"]=="scores":
        print(len(CASES)*STEPS*WIDTH,"FP32 values per server arm matched by SHA-256")
    for name,info in doc["summary"].items():
        print(name,*[f"{k} {r['paired']:.4f}x {r['wins']}/{r['pairs']}" for k,r in info.items()])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--proof",type=Path)
    a = p.parse_args()
    report,_ = read(a.report)
    verify(report,*(read(a.proof) if a.proof else ()))
    show(report)
