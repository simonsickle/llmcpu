"""Offline checks for the four-worker Granite singleton scheduling experiment."""
from hashlib import sha256
from contextlib import contextmanager
from unittest.mock import patch
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/repacked-q4/requests/run.py").is_file())
DESKTOP = ROOT/"results/desktop"
REQUESTS = DESKTOP/"repacked-q4/requests"
sys.path.insert(0, str(REQUESTS))
import audit as req
from audit import equal, need, is_sha

MODEL = "granite-moe"
WIDTH = 49155
GGUF = "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"
SIZE = 821845024
FLAG = "LLMCPU_GRANITE_ROWS"
ARMS = ("prior", "rows")
REFERENCE = "llmcpu checker upstream b13171"
CHUNKS = [1, 3, 4, 7, 8, 17, 32, 128, 256]
WRAPPERS = ("llmcpu Q6_K dot AVX-512 VNNI", "llmcpu Q8_K quantize AVX-512 VNNI")
MAPPED = "llmcpu Q4_K raw GEMV AVX-512 VNNI"
PREFIX = "llmcpu Granite "
CPUS = [0,1,2,3,4]
THREADS = 4
MASK = "0x1f"
LATE = "509x32"
BATCH = dict(req.BATCH,threads=THREADS,mask=MASK)
MANIFEST = (HERE/"sources.json").read_bytes()
need(sha256(MANIFEST).hexdigest()=="e8349c92b66450ef2383cb24d590c0fe6e6d21c2771d2dc81f8c187a6cdf2e7d",
     "Changed candidate manifest")
PINS = json.loads(MANIFEST)
BASE, PATCH = PINS["base"], PINS["patch_sha256"]
SOURCE = {name:pair["after"] for name,pair in PINS["files"].items()}
SOURCE["tests/desktop_logits.cpp"]="984dd7a9c6d24a654925cbc5788c2ee58e712fe6777448bbe2b35a05bfd7735e"
HELPERS = ("scripts/tune_workers.py","scripts/local.py","scripts/bench_avx512.py","scripts/check_desktop.py",
           "scripts/bench_desktop.py","scripts/weight_cache.py","scripts/fetch_desktop.py")
PUBLIC = ("repacked-q4/requests/run.py","repacked-q4/requests/audit.py",
          "batching/prefix-blocks/run.py","batching/prefix-blocks/scenarios.py")


@contextmanager
def workload(short):
    need(type(short) is bool, "Unexpected profile")
    with (patch.dict(req.CASES, {} if short else {LATE:(509,32)}),
          patch.multiple(req, BATCH=BATCH, CPUS=CPUS)):
        need((LATE in req.CASES) != short, "Wrong replay coverage")
        yield


def settings(layout, short):
    need(layout in ("mapped", "repack"),"Layout")
    return dict(base=BASE, patch_sha256=PATCH, model=MODEL, gguf_bytes=SIZE, gguf_sha256=GGUF,
                width=WIDTH, threads=THREADS, cpus=CPUS, mask=MASK, batch=BATCH, ctx=4096,
                short=short, ubatch=512 if short else 256, process_mask_check=True,
                gpu_layers=0, slots=1, weights=layout, checkpoints=False, warmup=False, draft=None,
                avx512="1", stock="0", overrides={FLAG:dict(prior=None,rows="1")},
                request=dict(temperature=0, seed=1, ignore_eos=True, cache_prompt=False, return_tokens=True))


def schedule(scores, rounds):
    for number, arm, cases in req.plan("smoke" if scores else "paired", rounds):
        if LATE in req.CASES:
            # Four consecutive rounds balance all positions and adjacent pairs.
            warm = (*req.WARM,LATE)
            i = number-1
            cases = (req.COLD, *(warm[(i+k)%4] for k in (0,1,-1,2)))
        yield number, ("rows" if arm=="dual" else arm), cases


def markers(layout, arm):
    q4 = "Q4_Kx8" if layout=="repack" else "Q4_K"
    return {PREFIX+k+" rows AVX-512 VNNI" for k in (q4,"Q6_K")} if arm=="rows" else set()


def products(events, layout, arm, server=False):
    need(arm in ARMS and events==sorted(set(events)), "Kernel order")
    seen = set(events)
    need({x for x in seen if x.startswith(PREFIX)} == markers(layout,arm), f"{arm} route evidence {events}")
    expected, other = (MAPPED, req.BASE) if layout=="mapped" else (req.BASE, MAPPED)
    need({expected, *WRAPPERS} <= seen and other not in seen and req.WIDE not in seen,
         f"{arm} weight layout or ISA {events}")
    if server:
        need("llmcpu greedy AVX2" in seen, "Greedy dispatch")
    return events


def fixed(runs, layout):
    need(list(runs)==["upstream",*ARMS],"Fixed controls")
    ref = runs["upstream"]["values"]
    need(runs["upstream"]["events"]==[REFERENCE] and ref["width"]==WIDTH and
         ref["positions"]==sum(CHUNKS) and ref["logits"]==WIDTH*sum(CHUNKS) and
         all(is_sha(ref[k]) for k in ("input_sha256","top_sha256","logits_sha256")), "Fixed reference")
    for arm in ARMS:
        products(runs[arm]["events"],layout,arm)
        equal(runs[arm]["values"],ref,"Changed fixed IDs or scores")


def sequence_ids(ids):
    return struct.pack("<"+"i"*len(ids), *ids)


def check_replay(replays, trials, scores_by_length, inputs):
    # PP15×64 includes the first 32 outputs of both PP15×32 repeats.
    need(set(replays)==set(req.CASES)-{req.A,req.COLD}, "Incomplete upstream histories")
    rows = {row["case"]:row for row in trials[0]["requests"]}
    for case, replay in replays.items():
        prefix, steps = req.CASES[case]
        ids = rows[case]["stream_ids"]
        values, top = replay["values"], replay["top"]
        need(replay["events"]==[REFERENCE, f"llmcpu replay {prefix} {steps-1}"] and
             len(top)==steps-1 and all(type(i) is int and 0<=i<WIDTH for i in top), "Replay control")
        need(replay["prefix_sha256"]==sha256(sequence_ids(inputs[prefix][0])).hexdigest() and
             values["input_sha256"]==sha256(sequence_ids(ids[:-1])).hexdigest() and
             values["top_sha256"]==sha256(sequence_ids(top)).hexdigest() and
             is_sha(values["logits_sha256"]) and values["width"]==WIDTH and
             values["positions"]==steps-1 and values["logits"]==WIDTH*(steps-1), "Replay input")
        equal(replay["scores"], scores_by_length[prefix][1:], f"Upstream FP32 mismatch on {case}")
        equal(replay["sampler_differences"], [i+1 for i,(a,b) in enumerate(zip(ids[1:],top,strict=True)) if a!=b],
              "Raw argmax vs sampled output")


def check_launch(row, expected, layout, scores, answers, kernels, by_length):
    number, arm, cases = expected
    need(set(row)=={"round","arm","setup_ms","kernels","requests"} | ({"scores"} if scores else set()),
         "Unexpected launch fields")
    equal([row["round"],row["arm"]], [number,arm], "Arm order")
    events = products(row["kernels"], layout, arm, True)
    equal(kernels.setdefault(arm, events), events, "Changed kernel selection")
    end = row["setup_ms"]
    need(req.number(end) and end>0, "Server setup")
    if scores:
        need(set(row["scores"])==set(cases),"Scores missing")
    for case, result in zip(cases,row["requests"],strict=True):
        req.check_request(result,case,answers)
        need(max(result["prompt_ids"]+result["stream_ids"])<WIDTH and result["start_ms"]>=end-1e-5,
             "Granite vocabulary or launch overlap")
        end = result["start_ms"] + result["wall_ms"]
        if scores:
            n, steps = req.CASES[case]
            hashes = row["scores"][case]
            need(len(hashes)==steps and all(is_sha(h) for h in hashes),"Score coverage")
            other = by_length.get(n, [])
            size = min(len(hashes),len(other))
            equal(other[:size],hashes[:size],"Changed prefix score row")
            if len(hashes)>len(other):
                by_length[n] = hashes


def summary(trials):
    # The shared clocks call their candidate "dual". Expose it here as "rows".
    samples = [dict(s,arm="dual" if s["arm"]=="rows" else s["arm"]) for s in trials]
    return {case:{key:{k.replace("dual","rows"):v for k,v in metric.items()}
                  for key,metric in row.items()} for case,row in req.summary(samples).items()}


def verify(doc, proof=None, proof_sha=None):
    scores = doc["kind"]=="scores"
    need(set(doc)=={"identity","kind","rounds","trials"} |
         ({"fixed","replay"} if scores else {"proof_sha256","summary"}),"Unexpected report")
    config = doc["identity"]
    layout = config["settings"]["weights"]
    equal(config["settings"],settings(layout,LATE not in req.CASES),"Configuration")
    need(set(config)=={"settings","files"} and set(config["files"])==
         {*SOURCE,*HELPERS,*PUBLIC,"server","checker","upstream","run.py","study.py"} and
         all(is_sha(h) for h in config["files"].values()) and
         all(config["files"][k]==v for k,v in SOURCE.items()) and
         config["files"]["checker"]!=config["files"]["upstream"],"Build or file identity")
    if scores:
        fixed(doc["fixed"],layout)
    else:
        need(doc["kind"]=="time" and proof is not None and proof["kind"]=="scores" and
             proof["identity"]==config and doc["proof_sha256"]==proof_sha and is_sha(proof_sha), "Proof link")
    answers, kernels, hashes = {}, {}, {}
    for block in ([doc] if scores else [proof, doc]):
        proof_run = block["kind"]=="scores"
        for request, expected in zip(block["trials"],schedule(proof_run, block["rounds"]),strict=True):
            check_launch(request,expected,layout,proof_run,answers,kernels,hashes)
    if scores:
        check_replay(doc["replay"],doc["trials"],hashes,answers)
    else:
        verify(proof)
        equal(doc["summary"],summary(doc["trials"]),"Timing arithmetic")


def read(path):
    raw = path.read_bytes()
    return json.loads(raw,object_pairs_hook=req.unique), sha256(raw).hexdigest()


def show(doc):
    print(doc["kind"], doc["identity"]["settings"]["weights"], len(doc["trials"]), "verified launches")
    if doc["kind"]=="scores":
        print("Fixed",sum(CHUNKS)*WIDTH,"values. Each server arm",sum(v[1] for v in req.CASES.values())*WIDTH,
              "values. Upstream continuation",sum(r["values"]["logits"] for r in doc["replay"].values()))
    else:
        for case, row in doc["summary"].items():
            print(case, " ".join(f"{key} {r['paired']:.4f}x {r['wins']}/{r['pairs']}"
                                 for key,r in row.items() if key in ("ttft_ms","after_first_ms","wall_ms","launch_wall_ms")))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--proof",type=Path)
    opts = parser.parse_args()
    item, _ = read(opts.report)
    with workload(item["identity"]["settings"]["short"]):
        verify(item,*(read(opts.proof) if opts.proof else ()))
        show(item)
