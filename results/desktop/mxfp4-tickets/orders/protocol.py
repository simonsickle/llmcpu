"""Six selective verification settings on the published GPT-OSS continuation."""
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
NAMES = {"f32":(2,False),"without-f32":(13,False),"quant":(1,False),
         "bf16":(4,False),"attention":(8,False),"f32-disabled":(2,True)}
PINNED = {
    "audit.py":"4e22247bc440003af31ffbb79f172cd2490eea30fe8ca8b70e2ff17870855724",
    "capture.py":"d124162ad93c94043b1f90ef6e0e87ae0c362c59bfccce4e94821fdcc0eabb9f",
    "pair_diff.py":"cef797e7f5501860699bdf4686cadda6756269d6e304b090ebcb440508b9c9c6",
    "verify.py":"e17a96d75a3be89718a4bcfa39ef0022913c2a89334f62eee5403a97e00d95c4",
    "database.json":"5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4",
    "paired-v2.json":"dca54f4b98ff685b10c555b68c97afc983f2265a117695392f764de60cf01c25",
    "paired-stable.json":"c1e8a46572499980e40a455704866f2fff2885915655a3137515a88834f86472",
}
F32 = "llmcpu F32 AVX2-FMA"


def need(test,label):
    if not test:
        raise ValueError(label)


def sha(raw):
    return sha256(raw).hexdigest()


def same(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def sources():
    return {f:sha((HERE/f).read_bytes()) for f in ("protocol.py","run.py")}


def get_modules(routes):
    paths = routes.resolve(strict=True)
    need(all(sha((paths/f).read_bytes())==digest for f,digest in PINNED.items()),"route archive pin")
    sys.path.insert(0,str(paths))
    try:
        result = [importlib.import_module(s) for s in ("audit","capture","pair_diff","verify")]
        need(all(Path(m.__file__).resolve().parent==paths for m in result),"route module path")
        return result[:3]
    finally:
        sys.path.pop(0)


def first_prefill(raw):
    lines = raw.splitlines()
    need(len(lines)==2376,"callback count")
    return [list(bytes.fromhex(lines[3*layer].split()[-1].decode())) for layer in range(24)]


def different(doc,reference,score):
    rows = list(zip(doc["rows"],score["rows"],strict=True))
    by_layer = [0]*24
    by_pair = [0]*32
    changes = []
    for g in range(32):
        for layer in range(24):
            if any(doc[k][g][layer]!=reference[k][g][layer] for k in ("occupied","shared")):
                changes.append([2*g,layer])
                by_layer[layer] += 1
                by_pair[g] += 1
    changed = [i for i,(a,b) in enumerate(rows) if a[1]!=b[1]]
    need((doc["scores_sha256"]==score["scores_sha256"])==(not changed),"aggregate and row hashes disagree")
    return dict(changed_rows=changed, changed_winners=[[i,b[0],a[0]] for i,(a,b) in enumerate(rows) if a[0]!=b[0]],
                changed_layers=len(changes),first_change=changes[0] if changes else None,
                by_pair=by_pair,by_layer=by_layer)


class Controls:
    def __init__(self,routes,repo):
        self.audit,self.capture,self.pairs = get_modules(routes)
        one,plain,stable = (routes/f for f in ("database.json","paired-v2.json","paired-stable.json"))
        self.pairs.verify_files(one,plain,repo,stable)
        self.single,self.plain,self.stable = map(self.audit.read,(one,plain,stable))
        self.binary = self.stable["observed"]["binary_sha256"]

    def metadata(self,key,executable,cpus):
        mask,disabled = NAMES[key]
        return dict(version=1,key=key,stable=mask,no_f32=disabled,cpus=cpus,binary_sha256=executable,
                    steps=64,verify_width=2,prefix=32,width=self.audit.WIDTH,model_sha256=self.audit.GGUF,
                    history_sha256=self.single["history_sha256"],sources=sources(),
                    controls={k:v for k,v in PINNED.items() if k.endswith(".json")})

    def analyze(self,doc):
        return dict(prefill_changes=[i for i,(a,b) in enumerate(zip(doc["prefill"],self.single["prefill"],strict=True))
                                     if a!=b],
                    singleton=different(doc,self.stable,self.single["runs"]["upstream"]),
                    ordinary=different(doc,self.plain,self.plain["runs"]["upstream"]))

    def check(self,key,doc,rebuilt=False):
        cpus = doc["cpus"]
        binary = doc["binary_sha256"]
        need(self.audit.digest(binary) and len(cpus)==3 and sorted(set(cpus))==cpus and
             all(type(c) is int and 0<=c<64 for c in cpus),"binary or affinity")
        if not rebuilt:
            need(cpus==self.single["cpus"] and binary==self.binary,"use the original checker and workers")
        meta = self.metadata(key,binary,cpus)
        evidence = {"markers","swa_tokens","rows","scores_sha256","hint_sha256","order","hints",
                    "prefill","occupied","shared","comparison"}
        need(set(doc)==set(meta)|evidence and same({k:doc[k] for k in meta},meta),"control metadata")
        need(type(doc["swa_tokens"]) is int and doc["swa_tokens"]==128,"sliding window metadata")
        lines = doc["markers"]
        self.audit.markers("observed",64,lines)
        modes = [s for s in lines if s.startswith("llmcpu verification order")]
        need(modes==[f"llmcpu verification order {doc['stable']}"],"verification trace")
        need(lines.count(F32)==int(not doc["no_f32"]),"FP32 dispatch control")
        need(len(doc["rows"])==64 and all(type(t) is int and 0<=t<self.audit.WIDTH and self.audit.digest(d)
                                         for t,d in doc["rows"]) and self.audit.digest(doc["scores_sha256"]),
             "score evidence")
        need(len(doc["prefill"])==24 and all(len(v)==32 and sum(v)==4*n and
              all(type(x) is int and 0<=x<=n for x in v) for v,n in zip(doc["prefill"],[32]*23+[1],strict=True)),
              "prefix fanout")
        base = dict(self.single,prefill=doc["prefill"])
        need(self.pairs.reconstruct(base,doc)==doc["hint_sha256"],"event stream")
        actual = self.analyze(doc)
        need(same(actual,doc["comparison"]),"comparison summary")
        return actual
