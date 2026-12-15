"""Validate the two release builds against the archived eight-request window proof."""
from functools import lru_cache
from gzip import decompress
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = next(p/"results/desktop/batching/prefix-blocks" for p in HERE.parents
             if (p/"results/desktop/batching/prefix-blocks/window/scores/proof.py").is_file())
SCORES = STUDY/"window/scores"
BASE = "e9752fa1eea2f9a743c59102a23937d5aaca10fefe72034ad3b9f7a3a3885c5e"
TREE = "a6b57ee70d148c1c404cbe330ff324a19937be417c0c1dbf3dd0848b06928373"
RUNTIME = "522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384"
SERVER = {False:"d624cd7295724518d7ed917243e8165568862817e616975470d6fddd86dc6d2c",
          True:"a8a210ad254e42c4d945c83c65973b5b56b8f748405d01573474ff860fd2728a"}
AVX2 = {"granite-moe":"1248cd6bd4183f9c719fbece7a9e816864335ff36910b916dad2108716196543",
        "qwen3-0.6b":"f9213ba88e72fd9c709aef0b06314fe3c6d13c090e2325ca1b02f34bcad6d2f1"}


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    if sha(raw)!=expected:
        raise ValueError("Changed reference " + path.name)
    return raw


manifest = json.loads(read(SCORES/"manifest.json","c168ea59ef8f2472279f24514737d837bd0de67a33467c73347e53a38337a9df"))
for helper in ("proof.py","questions.py","run.py","sources.json"):
    read(SCORES/helper, manifest["inputs"][helper])
sys.path.insert(0,str(SCORES))
import proof
from proof import need, audit, ARMS, MODELS, CLIENT
need(Path(proof.__file__).resolve()==SCORES/"proof.py", "Wrong reference module")
ALIASES = {"qwen3-0.6b":"q3","granite-moe":"granite"}
STEPS = 8
FLAGS = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
         "-c 2048 -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
         "--ubatch-size 256 --batch-size 2048 --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none "
         "--cpu-mask 0x15 --cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup "
         "--slots --no-kv-unified --no-log-prefix --no-log-timestamps").split()


def load_driver(repo):
    read(repo/"scripts/batch_prompts.py",CLIENT)
    spec = importlib.util.spec_from_file_location("window_capture", SCORES/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_driver(repo)


def same(a,b,label):
    def encode(v):
        return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)
    need(encode(a)==encode(b),label)


@lru_cache(maxsize=2)
def reference(alias):
    name = "window52-proof_"+alias
    index = manifest["reports"][name]
    raw = decompress(read(SCORES/"raw"/(name+".json.gz"), index["gzip_sha256"]))
    need(sha(raw)==index["sha256"] and len(raw)==index["bytes"],"Corrupt prior proof")
    old = audit.decode(raw)
    verified = proof.validate(old)
    need(verified["model"]==alias and verified["output_ids"]==64 and verified["optimum"]==5120 and
         verified["improvement"]==4352,"Unexpected prior proof")
    return old


@lru_cache(maxsize=2)
def reduced_markers(alias):
    path = STUDY/"release/rebuild/raw"/("reuse51-avx2_"+alias+".json.gz")
    other = audit.decode(decompress(read(path,AVX2[alias])))
    need(other["meta"]["model"]==alias and other["meta"]["avx2"],"Wrong restricted-ISA control")
    return other["rounds"][0]["fresh"]["events"]


def controls(arm,avx2):
    env = dict(LLMCPU_TEST_SLOT_LOGITS="1",LLMCPU_TEST_IDS="1",LLMCPU_STOCK="0",LLMCPU_DEMAND="1",
               LLMCPU_TRACE="1",LLMCPU_GREEDY="1",LLMCPU_BATCH_MIN="2",LLMCPU_MATRIX_ROWS="0",
               LLMCPU_ROUTE_ROWS="0",LLMCPU_ROUTE_SLAB="0",LLMCPU_INDEPENDENT="kv")
    if arm!="fresh":
        env["LLMCPU_PREFIX_BLOCKS"]="1"
    if avx2:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    return env


def launch_contract(arm,avx2):
    slot = dict(id=0,n_ctx=2048,is_processing=False,speculative=False)
    if arm!="fresh":
        slot["llmcpu_prefix_block"]=256
    return dict(flags=FLAGS,controls=controls(arm,avx2),slot=slot,affinity=[0,2,4],
                emitted=list(range(8)))


def metadata(alias,avx2,binary):
    need(alias in ALIASES and type(avx2) is bool,"Unsupported alias or ISA")
    item = proof.metadata(alias,binary,CLIENT)
    item.update(avx2=avx2,operator_base=BASE,operator_tree=TREE,runtime_source=RUNTIME,
                reference_sha256=manifest["reports"]["window52-proof_"+alias]["sha256"],
                controls_sha256=AVX2[alias] if avx2 else None)
    return item


def validate_arm(meta,arm,run):
    alias = meta["model"]
    expected = reference(alias)["runs"][arm]
    audit.keys(run,"order rows trace events launch","Arm")
    same(run["launch"],launch_contract(arm,meta["avx2"]),arm+" launch flags, environment, slot or order")
    audit.products(run["events"],meta)
    markers = reduced_markers(alias) if meta["avx2"] else expected["events"]
    same(run["events"],markers,arm+" unexpected ISA or kernel markers")
    same(run["order"],expected["order"],arm+" ownership order changed")
    need(type(run["rows"]) is list and len(run["rows"])==8,arm+" missing rows")
    for i,row,prior in zip(run["order"],run["rows"],expected["rows"],strict=True):
        proof.check_row(row,i,prior["name"],meta["width"])
        for field in ("ids","tokens","scores","text","text_sha256","cache_n","prompt_n"):
            if row[field]!=prior[field]:
                detail = ""
                if field in ("ids","tokens","scores"):
                    j = next((j for j,(x,y) in enumerate(zip(row[field],prior[field])) if x!=y),
                             min(len(row[field]),len(prior[field])))
                    detail = f" at index {j}"
                raise ValueError(f"{arm} {row['name']} differs from prior {field}{detail}")
    trace = proof.trace_for(run["rows"],meta["width"],arm!="fresh")
    need(run["trace"]==trace==expected["trace"],arm+" view, cache cut, FP32 or delivery mismatch")
    return sum(row["cache_n"] for row in run["rows"])


def validate(doc,binary=None):
    audit.keys(doc,"meta runs","Report")
    m = doc["meta"]
    alias, avx2 = m["model"],m["avx2"]
    same(m,metadata(alias,avx2,binary or SERVER[avx2]),"Wrong metadata or binary")
    need(type(doc["runs"]) is dict and tuple(doc["runs"])==ARMS,"Wrong policy order")
    credits = []
    baseline = {}
    for arm,run in doc["runs"].items():
        credits.append(validate_arm(m,arm,run))
        for r in run["rows"]:
            linked = (r["ids"],r["tokens"],r["scores"],r["text"])
            need(baseline.setdefault(r["original"],linked)==linked,arm+" differs from fresh")
    prompts = [baseline[i][0] for i in range(8)]
    order = doc["runs"]["window"]["order"]
    inputs = sum(map(len,prompts))
    natural = proof.bounds(prompts,list(range(8)))
    planned = proof.bounds(prompts,order)
    need(credits==[0,768,5120] and natural["actual"]==credits[1] and
         planned["actual"]==planned["maximum"]==credits[2],"Prefix bound mismatch")
    return dict(alias=alias,avx2=avx2,inputs=inputs,credits=credits,output_ids=64,
                fp32_per_arm=64*m["width"],order=order)


def peers(a,b):
    x,y = validate(a),validate(b)
    need(x["alias"]==y["alias"] and x["avx2"]!=y["avx2"],"Expected same-model CPU peers")
    for arm in ARMS:
        for field in ("order","trace","rows"):
            same(a["runs"][arm][field],b["runs"][arm][field],"Cross-ISA "+field+" mismatch")


def status(m,arm,run):
    hits = [r["cache_n"] for r in run["rows"]]
    return f"{m['model']} {arm} order {run['order']} cache {hits} total {sum(hits)}"


def result(summary):
    isa = "AVX2" if summary["avx2"] else "AVX-512 VNNI"
    return (f"PASS {summary['alias']} {isa} 8 requests, 64 IDs and {summary['fp32_per_arm']} FP32 "
            f"values per arm. Cache totals {summary['credits']}. Prior scores and texts match.")
