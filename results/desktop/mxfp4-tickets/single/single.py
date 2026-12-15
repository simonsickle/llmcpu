"""Model-free checks and fixed singleton input packet for the MXFP4 scheduling comparison."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "results/desktop/mxfp4-tickets/routes/database.json").is_file())
TICKETS = ROOT / "results/desktop/mxfp4-tickets"
ROUTES = TICKETS / "routes"
VERSION = "522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384"
BASE_TREE = "2bb1551212fa93f9959e9a9b0072ffed40c6003a2316b728c1800048d764d0c3"
STATIC = "a0a2bbc648b8f6dbf683add474dea9e671fd610fd2dd45d340ad70e57c4cc3b8"
SOURCE = "1d207f476c567b2d0e441894ceae94d8f8a4b00a146ebbaedebd68085399ebe4"
PIN = "88405c1afe4557e6e90e078650d94d61a3a568aa"
ROUNDS = ((0,480),(480,0),(480,0),(0,480),(480,0),(0,480),(0,480),(480,0))
CPUS = [0,2,4]
CALLS = 64 * 24 * 3
VECTORS = 64 * 201088
ARCHIVES = ("libllama.a","libggml.a","libggml-cpu.a","libggml-base.a")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(raw):
    def unique(items):
        d = dict(items)
        require(len(d) == len(items), "Duplicate field")
        return d
    def bad(value):
        raise ValueError("Nonfinite JSON number " + value)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad)


def same(a, b, why):
    def canonical(t):
        return json.dumps(t, sort_keys=True, separators=(",",":"), allow_nan=False)
    require(canonical(a) == canonical(b), why)


def layout(d, fields, why):
    require(type(d) is dict and set(d) == set(fields.split()), why)


def receipt(raw):
    data = {}
    for line in raw.decode().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(m and Path(m[2]).name not in data,"Invalid or duplicate build receipt")
        data[Path(m[2]).name] = m[1]
    return data


def archives():
    raw = (HERE / "archives.sha256").read_bytes()
    require(digest(raw) == STATIC and digest((HERE / "sources.sha256").read_bytes()) == SOURCE,
            "Different static or source digest list")
    data = receipt(raw)
    require(set(data) == set(ARCHIVES), "Expected four static libraries")
    return data


def reference():
    files = {
        ROUTES / "database.json": "5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4",
        ROUTES / "audit.py": "4e22247bc440003af31ffbb79f172cd2490eea30fe8ca8b70e2ff17870855724",
        TICKETS / "model/study.py": "7fa075a83b8793d85486035f1c12fb79629bc6c7ddb73fb701d0b88ee2c6b01e",
    }
    require(all(digest(f.read_bytes()) == h for f,h in files.items()), "Original replay dependency changed")
    sys.path.insert(0, str(TICKETS / "model"))
    import study
    require(Path(study.__file__).resolve() == TICKETS / "model/study.py", "Wrong replay helper")
    ref = study.reference(ROUTES, ROUTES / "database.json", ROOT)
    h = ref["single"]
    require(h["cpus"] == CPUS and len(h["prefix_ids"]) == 32 and h["steps"] == 64 and
            h["verify_width"] == ref["width"] == 1 and h["compared_f32"] == VECTORS,
            "Wrong reference width")
    ref["helper"] = study
    return ref


def packet(ref):
    h = ref["single"]
    extra = [str(n) for row in h["prefill"] for n in row] + h["order"]
    return ref["helper"].packet(ref) + (" ".join(extra)+"\n").encode("ascii")


def sequence(phase):
    require(phase in ("proof","time"), "Unknown phase")
    yield -1, (0,480)
    if phase == "time":
        yield from enumerate(ROUNDS)


def sources():
    return {name:digest((HERE / name).read_bytes()) for name in ("build.sh","replay.cpp","single.py","run.py")}


def policy(ref):
    h = ref["single"]
    return dict(format=1,revision=VERSION,build_tree=BASE_TREE,upstream=PIN,layout="mapped",
                threads=3,cpus=CPUS,strict=True,poll=0,stable=False,swa="default",gpu_layers=0,
                prefix=32,steps=64,width=1,model=h["model_sha256"],model_bytes=h["model_bytes"],
                history=h["history_sha256"],capture=ref["capture_sha256"],packet=digest(packet(ref)),
                archives=archives(),sources=sources())


def check_trial(record, ref, phase, r, index, mode):
    layout(record, "kind round index strip prompt_ns wall_ns cpu_ns span_ns peak_kib first "
           "scores_sha256 events active planned_strips observed_strips workers counters samples rows", "Trial fields")
    same([record[k] for k in ("kind","round","index","strip")], ["trial",r,index,mode], "Trial order or width")
    expected = [[c,69,3,CALLS,CALLS if mode else 0] for c in CPUS]
    same(record["workers"], expected, "Wrong prompt, crop, singleton or forced dispatch count")
    warm = r == -1
    visits = CALLS * 4
    planned = visits * 6 if mode else 0
    observed = visits * (6 if mode else 45) if phase == "proof" else 0
    expected = [CALLS + 72,visits,planned,observed] if warm else [0,0,0,0]
    same([record[k] for k in ("events","active","planned_strips","observed_strips")], expected,
         "Wrong route or ticket evidence")
    same(record["first"], ref["first"], "Prompt logits changed")
    truth = ref["single"]["runs"]["upstream"]
    same(record["rows"], truth["rows"], "Continuation score or winner changed")
    require(record["scores_sha256"] == truth["scores_sha256"], "Full FP32 stream changed")
    api = ref["helper"]
    require(all(api.positive(record[k]) for k in ("prompt_ns","wall_ns","cpu_ns","span_ns","peak_kib")),
            "Invalid measured interval")
    require(record["span_ns"] >= record["wall_ns"] and len(record["samples"]) == 64, "Wrong call count")
    wall = cpu = 0
    for w,c,events in record["samples"]:
        require(api.positive(w) and api.positive(c), "Nonpositive call measurement")
        api.counters(events)
        wall += w
        cpu += c
    require((wall,cpu) == (record["wall_ns"],record["cpu_ns"]), "Clock sums changed")
    start,pre,end,hashed = record["counters"]
    api.delta(pre,start)
    api.delta(api.delta(end,pre),api.clocked(record))
    api.delta(hashed,end)


def validate(doc, ref, proof=None):
    layout(doc, "phase policy executables host proof_sha256 setup trials complete mapped_mib markers", "Report fields")
    phase = doc["phase"]
    api = ref["helper"]
    same(doc["policy"], policy(ref), "Wrong host settings, sources or fixed history")
    layout(doc["executables"], "proof time", "Executable list")
    hashes = doc["executables"]
    require(all(api.hexdigest(x) for x in hashes.values()) and hashes["time"] != hashes["proof"],
            "Expected separate probe and timing binaries")
    h = doc["host"]
    layout(h, "cpu cpu_max memory_max page_size", "Host fields")
    require(h["cpu"] and api.positive(h["page_size"]), "Host metadata")
    if phase == "time":
        require(proof and doc["proof_sha256"] == digest(proof), "Pair with the exact score and ticket proof")
        earlier = load(proof)
        require(earlier["phase"] == "proof", "Wrong proof phase")
        validate(earlier,ref)
        for k in ("policy","executables","host","mapped_mib","markers"):
            same(doc[k], earlier[k], "Changed between proof and timing " + k)
    else:
        require(phase == "proof" and doc["proof_sha256"] is None and proof is None, "Proof phase mismatch")
    setup = doc["setup"]
    expected = dict(kind="setup",history_sha256=ref["single"]["history_sha256"],
                    rounds=8 if phase=="time" else 0,width=1,row_probe=phase=="proof",cpus=CPUS,
                    context=1024,batch=256,ubatch=256,buffer_bytes=VECTORS*4)
    same({k:v for k,v in setup.items() if k not in ("setup_ns","initial")}, expected, "Context or probe mode")
    require(api.positive(setup["setup_ns"]), "Invalid setup time")
    previous = api.counters(setup["initial"])
    trials = [(r,i,mode) for r,order in sequence(phase) for i,mode in enumerate(order)]
    require(len(doc["trials"]) == len(trials),"Unexpected trial count")
    peak = 0
    for rec, args in zip(doc["trials"], trials, strict=True):
        check_trial(rec,ref,phase,*args)
        api.delta(rec["counters"][0],previous)
        previous = rec["counters"][-1]
        require(rec["peak_kib"] >= peak,"RSS high water decreased")
        peak = rec["peak_kib"]
    end = doc["complete"]
    layout(end,"kind peak_kib final","Completion fields")
    require(end["kind"]=="complete" and api.positive(end["peak_kib"]) and end["peak_kib"]>=peak,
            "Missing completion")
    api.delta(end["final"],previous)
    require(doc["mapped_mib"]==11536.18,"Expected original GGUF mapping")
    api.traces(doc["markers"],False)
    require({"llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu Q8_0 GEMV queue grain 128"} <= set(doc["markers"]),
            "Changed Q8 singleton dispatch")
    result = dict(counters=api.fault_table(doc))
    if phase == "time":
        rows = {(r["round"],r["strip"]):r for r in doc["trials"] if r["round"]>=0}
        ratios = [rows[i,0]["wall_ns"]/rows[i,480]["wall_ns"] for i in range(8)]
        mid = median(ratios)
        result.update(ratios=ratios,paired_median=mid,mad=median(abs(x-mid) for x in ratios),
                      wins=sum(x>1 for x in ratios),
                      default_first=median(x for x,order in zip(ratios,ROUNDS) if not order[0]),
                      candidate_first=median(x for x,order in zip(ratios,ROUNDS) if order[0]))
        for mode in (0,480):
            trials = [rows[i,mode] for i in range(8)]
            result[str(mode)] = dict(
                median_ms_per_step=median(r["wall_ns"] for r in trials)/64e6,
                median_tokens_s=median(64e9/r["wall_ns"] for r in trials),
                median_cpu_ms=median(r["cpu_ns"] for r in trials)/1e6,
                median_prefill_ms=median(r["prompt_ns"] for r in trials)/1e6,
                median_gap_ms=median(r["span_ns"]-r["wall_ns"] for r in trials)/1e6,
                counters=api.total(api.clocked(r) for r in trials))
    return result
