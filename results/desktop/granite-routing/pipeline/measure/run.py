"""One fixed mapped Granite trajectory, full FP32 equality, and optional warm clocks."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess

HERE = Path(__file__).resolve().parent
MODEL = Path("models/granite-moe/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf")
GGUF = "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"
UPSTREAM = "c55f4edd203907fb8c3a310a4764e480faac8a2702c26674c517305adb9162c5"
ORDER = "011010010110"
WIDTH = 49155
MARK = "llmcpu Granite mapped pipeline AVX-512 VNNI "
ROW = "llmcpu Granite "
STOCK = "llmcpu checker upstream b13171"
LAYOUT = "llmcpu checker repack disabled"
EXE = "check-desktop-logits"
SOURCES = {
    "tests/desktop_logits.cpp": "984dd7a9c6d24a654925cbc5788c2ee58e712fe6777448bbe2b35a05bfd7735e",
    ".deps/llama.cpp/src/llama-graph.cpp": "1ab6c03bb5a9bcd3dca6a5ed258dddeba0e8443e626dc27e57fdb1e3e252406e",
    ".deps/llama.cpp/src/llama-quant.cpp": "da780254f8578bb7720ae28849270e0ad9015f59afa843924b71501bcd043d94",
    ".deps/llama.cpp/src/models/granite.cpp": "6a45e9793a16a5cc8002b06d7cbcc7e6250feea29bb611c686dd97dc99f70d9c",
    ".deps/llama.cpp/src/models/granite-moe.cpp": "f5ed1ce3fc6366d36004ac09c9d833575b0e0fb012ffb064f1642d9b3d243005",
    ".deps/llama.cpp/src/models/models.h": "8315adfcc3331219667a4a28728ec0c4aec7e1d3e1906558efe5df07e10c6175",
}


def need(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return sha256_file(file)


def sha256_file(file):
    h = sha256()
    for block in iter(lambda: file.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def ident(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def parse_layout(blob, n, steps):
    size = 4*n + 12 + steps*(8 + 4*WIDTH)
    need(len(blob) == size and struct.unpack_from("<iii", blob, n*4) ==
         (0x4c435055, WIDTH, steps), "Unexpected output width or size")
    ids = list(struct.unpack_from(f"<{n}i", blob))
    tops = []
    hashes = []
    for j in range(steps):
        start = 4*n + 12 + j*(8 + 4*WIDTH)
        token, top = struct.unpack_from("<ii", blob, start)
        ids.append(token)
        tops.append(top)
        hashes.append(sha256(blob[start+8:start+8+4*WIDTH]).hexdigest())
    need(all(0 <= i < WIDTH for i in ids + tops), "Invalid token metadata")
    return dict(ids=ids, tops=tops, rows=hashes, scores=WIDTH*steps,
                blob=sha256(blob).hexdigest())


def layers(n, steps, threads, group):
    # llm_graph_input_out_ids selects only the last requested output
    # in each prefix chunk. Granite takes that view before its final FFN.
    # The two-output continuation control keeps both rows in every FFN.
    need(n in (8, 15, 128, 509) and (group == 1 or (group == 2 and steps == 2)), "Chunk plan")
    order = [23]*((n+255)//256) + (list(range(24))*steps if group == 1 else [])
    # Q4_K_M, b13171 llama-quant.cpp use_more_bits for expert down weights.
    def name(i):
        bits = 6 if i < 3 or i >= 21 or (i-3)%3 == 2 else 4
        return f"{MARK}{threads} q{bits}_K blk.{i}.ffn_down_exps.weight"
    return [name(i) for i in order]


def check_markers(markers, n, steps, arm, threads, group):
    if arm:
        expected = layers(n, steps, threads, group)
    else:
        expected = [f"llmcpu Granite Q{bits}_K rows AVX-512 VNNI" for bits in (4,6)]
    if markers != expected:
        at = next((i for i,(a,b) in enumerate(zip(markers,expected)) if a!=b),
                  min(len(markers),len(expected)))
        raise ValueError(f"Layer marker mismatch at {at}, {len(markers)} observed vs {len(expected)} expected, "
                         f"{markers[at:at+2]} vs {expected[at:at+2]}")


def outputs(stdout, reference):
    need(stdout == reference, "Full token/score stream differs from upstream")


def invoke(exe, config, arm, tokens, timed, reference=None, group=1):
    n, steps, threads = (config[k] for k in ("prefix", "steps", "threads"))
    args = [str(exe), str(MODEL), str(threads), str(threads), str(group), str(n), str(steps)]
    env = dict(PATH=os.environ["PATH"], LLMCPU_CHECK_ROW_MAJOR="1")
    if tokens is not None:
        args.append("--replay")
        env.update(LLMCPU_REPLAY_BATCH_MASK=config["mask"], LLMCPU_REPLAY_MASK=config["mask"],
                   LLMCPU_REPLAY_STRICT="1")
    if arm is not None:
        env.update(LLMCPU_STOCK="0", LLMCPU_AVX512="1", LLMCPU_GRANITE_ROWS="1",
                   LLMCPU_GRANITE_PIPE=str(arm))
        if timed:
            env.update(LLMCPU_CHECK_TIME="1", LLMCPU_REPLAY_WARM="1")
        else:
            env.update(LLMCPU_TRACE="1")
    r = subprocess.run(args, input=tokens, capture_output=True, timeout=180, env=env)
    log = r.stderr.decode("utf-8", errors="replace")
    need(r.returncode == 0 and LAYOUT in log and (STOCK in log) == (arm is None),
         f"Checker failed, exit {r.returncode}\n{log[-1600:]}")
    if reference is not None:
        outputs(r.stdout, reference)
    if tokens is None:
        return r.stdout
    need(f"llmcpu replay {n} {steps}" in log, "Missing explicit upstream trajectory")
    if arm is None:
        return r.stdout
    markers = [line[line.index(ROW):].strip() for line in log.splitlines() if ROW in line]
    record = dict(arm=arm, blob=sha256(r.stdout).hexdigest())
    clocks = re.findall(r"llmcpu verification group (\d+) (\d+) ([.\d]+)", log)
    if timed:
        need(not markers and f"llmcpu replay warm {n} {steps}" in log and len(clocks) == steps,
             "Warm-up, timer or trace mismatch")
        need(all(int(p) == n+j and count == "1" for j, (p, count, _) in enumerate(clocks)),
             "Unexpected timed positions")
        record["us"] = [float(value) for _, _, value in clocks]
    else:
        need(not clocks and "llmcpu replay warm" not in log, "Clocks enabled during coverage")
        check_markers(markers, n, steps, arm, threads, group)
        record["markers"] = markers
    return record


def audit(doc):
    conf = doc["config"]
    n, steps, threads = (conf[k] for k in ("prefix", "steps", "threads"))
    need(doc["schema"] == 2 and conf["sources"] == SOURCES and conf["driver"] == digest(Path(__file__)) and
         re.fullmatch("[0-9a-f]{64}",conf["candidate"]) and conf["gguf"] == GGUF and conf["upstream"] == UPSTREAM and
         conf["threads"] in (2, 4) and n in (8,15,128,509) and 2 <= steps <= 64 and
         len(conf["cpus"]) == threads and conf["mask"] == hex(sum(1 << c for c in conf["cpus"])), "Config")
    need(conf["cpus"] == sorted(set(conf["cpus"])) and all(0 <= c < 64 for c in conf["cpus"]), "CPU IDs")
    control = doc["control"]
    need(control["group"] == 2 and control["steps"] == 2 and
         control["reference"]["ids"] == doc["reference"]["ids"][:n+2], "Independent prefix control")
    for group, length, capture in [(1,steps,doc), (2,2,control)]:
        ref = capture["reference"]
        need(len(ref["ids"]) == n+length and len(ref["tops"]) == length == len(ref["rows"]) and
             all(0 <= i < WIDTH for i in ref["ids"]+ref["tops"]) and ref["scores"] == WIDTH*length and
             all(re.fullmatch("[0-9a-f]{64}", s) for s in [ref["blob"], *ref["rows"]]), "Reference")
        need([r["arm"] for r in capture["trace"]] == [0,1], "Coverage order")
        for r in capture["trace"]:
            need(r["blob"] == ref["blob"], "Score mismatch")
            check_markers(r["markers"],n,length,r["arm"],threads,group)
    prefill = (n+255)//256
    need(control["trace"][1]["markers"] == doc["trace"][1]["markers"][:prefill], "Prefix proof")
    ref = doc["reference"]
    if "trials" not in doc:
        return (f"PASS trace {threads} workers {n}+{steps} steps, {steps*WIDTH} singleton FP32 per replay, "
                f"{prefill} independent prefix layers, {24*steps} decode layers, {2*WIDTH} two-output control FP32")
    trials = doc["trials"]
    need(len(trials) == 24 and re.fullmatch("[0-9a-f]{64}", doc["proof"]), "Pair count")
    ratios = []
    for i, order in enumerate(ORDER):
        pair = trials[2*i:2*i+2]
        need([r["arm"] for r in pair] == [int(order),int(order)^1], "Pair order")
        for r in pair:
            need(r["blob"] == ref["blob"] and len(r["us"]) == steps and
                 all(math.isfinite(t) and t > 0 for t in r["us"]), "Timed row")
        times = {r["arm"]:sum(r["us"]) for r in pair}
        ratios.append(times[0]/times[1])
    orders = [median(v for v,a in zip(ratios,ORDER) if a==key) for key in "01"]
    return (f"PASS 12 pairs, ratio {median(ratios):.5f}x, wins {sum(r>1 for r in ratios)}/12, "
            f"prior first {orders[0]:.5f}x, candidate first {orders[1]:.5f}x")


def run(a):
    for name, expected in SOURCES.items():
        need(digest(Path(name)) == expected, "Changed source " + name)
    cpus = sorted(os.sched_getaffinity(0))
    need(len(cpus) in (2,4) and max(cpus) < 64 and a.out.parent.is_dir() and not a.out.exists(), "Need 2/4 CPUs and fresh output")
    binary = a.bin_dir/EXE
    upstream = a.reference_dir/EXE
    files = [binary, upstream, MODEL]
    before = list(map(ident, files))
    need(MODEL.stat().st_size == 821845024 and digest(MODEL) == GGUF and digest(upstream) == UPSTREAM,
         "Misidentified model or upstream binary")
    config = dict(cpus=cpus, threads=len(cpus), mask=hex(sum(1 << c for c in cpus)),
                  prefix=a.prefix, steps=a.steps, candidate=digest(binary), upstream=UPSTREAM,
                  gguf=GGUF, driver=digest(Path(__file__)), sources=SOURCES)
    need((a.bin_dir/"checker.sha256").read_text().strip() == config["candidate"]+"  "+EXE, "Checker identity")
    if a.proof:
        doc = json.loads(a.proof.read_bytes())
        audit(doc)
        need(doc["config"] == config and "trials" not in doc and a.steps >= 16, "Mismatched timing proof")
        doc["proof"] = digest(a.proof)
    stream = invoke(upstream, config, None, None, False)
    ref = parse_layout(stream, a.prefix, a.steps)
    tokens = struct.pack(f"<{len(ref['ids'])}i", *ref["ids"])
    # The strict batch and normal decode pool must reproduce the seeded history.
    invoke(upstream, config, None, tokens, False, stream)
    if not a.proof:
        trace = [invoke(binary, config, arm, tokens, False, stream) for arm in (0,1)]
        # Independent isolation of prefill. Same IDs and prefix length,
        # two output positions in one continuation call and zero singleton calls.
        c = dict(config, steps=2)
        ids = tokens[:4*(a.prefix+2)]
        baseline = invoke(upstream,c,None,ids,False,group=2)
        control = dict(group=2, steps=2, reference=parse_layout(baseline,a.prefix,2),
                       trace=[invoke(binary,c,arm,ids,False,baseline,2) for arm in (0,1)])
        doc = dict(schema=2, config=config, reference=ref, trace=trace, control=control)
    else:
        need(ref == doc["reference"], "Upstream history changed")
        doc["trials"] = []
        for i, order in enumerate(ORDER):
            for pos in range(2):
                arm = int(order)^pos
                item = invoke(binary, config, arm, tokens, True, stream)
                doc["trials"].append(item)
                print(i, pos, arm, round(sum(item["us"])/1000, 3), "ms", flush=True)
    need(before == list(map(ident,files)), "Input changed")
    print(audit(doc))
    with a.out.open("x") as file:
        json.dump(doc,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path("build/fused65v3"))
    parser.add_argument("--reference-dir", type=Path, default=Path("build/upstream/bin"))
    parser.add_argument("--prefix", type=int, choices=(8,15,128,509), default=15)
    parser.add_argument("--steps", type=int, choices=range(2,65), default=32)
    parser.add_argument("--proof", type=Path, help="Matching untimed trace for timing")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit", type=Path)
    a = parser.parse_args()
    if a.audit:
        print(audit(json.loads(a.audit.read_bytes())))
    else:
        need(a.out, "Missing --out")
        run(a)
