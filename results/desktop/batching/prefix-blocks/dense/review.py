"""Read the original dense prefix proof and command records without a model."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
STUDY = next(p/"results/desktop/batching/prefix-blocks" for p in HERE.parents
             if (p/"results/desktop/batching/prefix-blocks/release/verify.py").is_file())
SOURCE = json.loads((HERE/"sources.json").read_bytes())
SERVER = SOURCE["server_sha256"]


def checksum(raw):
    return sha256(raw).hexdigest()


def check_files(root, pins):
    for name, wanted in pins.items():
        if checksum((root/name).read_bytes()) != wanted:
            raise ValueError("Wrong input " + name)


check_files(HERE, SOURCE["static"])
check_files(STUDY, SOURCE["shared"])
sys.path.insert(0, str(STUDY/"release"))
import verify as release
from verify import audit, need, report
sys.path.insert(0, str(HERE/"cli"))
import validate as transport
import denseproof

DELTA = audit.decode((HERE/"delta.json").read_bytes())
MODES = ("smoke", "raw", "chat")
MODELS = denseproof.DENSE
LABELS = {f"dense53-{tag}_{model}": (model,tag) for tag in release.KINDS for model in MODELS}
LABELS.update({f"dense53cli-{tag}_{model}": (model,tag) for tag in MODES for model in MODELS})


def sources(root=None):
    need(SOURCE["base"] == DELTA["base"] and SOURCE["reuse_tree"] == DELTA["reuse51_tree"],
         "Wrong patch base")
    for name in ("candidate","combined","staged"):
        raw = gzip.decompress((HERE/(name+".patch.gz")).read_bytes())
        expected = SOURCE["staged_sha256"] if name == "staged" else DELTA["patches"][name]
        need(checksum(raw) == expected, "Patch identity")
        if name == "candidate":
            chunks = [x for x in re.split(rb"(?m)(?=^--- a/)", raw) if x]
            need(len(chunks) == 6, "Dense delta size")
            for group, native in (("native",True),("cli",False)):
                filtered = b"".join(c for c in chunks if c.startswith(b"--- a/src/") == native)
                need(checksum(filtered) == DELTA["patches"][group], group + " delta")
    files = transport.sources("dense53")
    for flag in (True, False):
        transport.payload(release.scenarios.documents(), flag)
    for model in MODELS:
        need(audit.MODELS[model] == (151936, transport.MODELS[model][2]), "Model pin")
    if root is not None:
        check_files(root, {**DELTA["reuse51"], **DELTA["updated"]})
        check_files(root, files)


def command_console(doc, raw):
    cfg = doc["meta"]
    lines = []
    for i, pair in enumerate(transport.order(cfg["smoke"])):
        for j, arm in enumerate(pair):
            call = doc["launches"][2*i+j]
            text = "smoke" if cfg["smoke"] else f'{call["elapsed_ns"]/1e9:.3f}s'
            lines.append(f'{cfg["model"]} {i+1} {arm} {text} {len(doc["answers"])} answers {call["stdout_sha256"]}')
    lines.append(f'{checksum(raw)} {json.dumps(doc["summary"], allow_nan=False)}')
    return ("\n".join(lines)+"\n").encode()


def command_record(data, label, server):
    model, mode = LABELS[label]
    raw, log = data[label]
    doc = transport.decode(raw)
    # Clear any model-specific state from a previous incremental import.
    transport.RAW_CERTS.pop(model, None)
    transport.RAW_COUNTS.pop(model, None)
    if mode == "raw":
        key = "dense53-directory_" + model
        need(key in data, "Raw CLI needs its original score proof")
        denseproof.bind_bytes(transport, data[key][0], model, server)
    expected = transport.metadata(model, mode=="raw", mode=="smoke", server, "dense53")
    transport.same(doc["meta"], expected, "Wrong command profile or input")
    result = transport.verify(doc, server, "dense53")
    need(command_console(doc, raw) == log, "Changed command transcript")
    answers = transport.stdout(doc["answers"], expected)
    return dict(launches=len(doc["launches"]), stdout_sha256=checksum(answers),
                proof_sha256=expected["raw_proof_sha256"], **result)


def evaluate(data, server=SERVER, complete=False):
    need(data and data.keys() <= LABELS.keys(), "No reports or unknown label")
    if complete:
        need(data.keys() == LABELS.keys(), "Missing " + ", ".join(sorted(LABELS.keys() - data.keys())))
    server_inputs = [v[0] for k, v in data.items() if LABELS[k][1] not in MODES]
    records = audit.from_bytes(server_inputs, server=server) if server_inputs else {}
    by_task = {}
    commands = {}
    for label,(model,tag) in LABELS.items():
        if label not in data:
            continue
        if tag in MODES:
            commands.setdefault(model,{})[tag] = command_record(data, label, server)
            continue
        raw, log = data[label]
        key = checksum(raw)
        item = records[key]
        meta = item["meta"]
        need(meta["model"] == model and meta["weights"] == "mapped", "Model or layout")
        need(meta["avx2"] is (tag=="avx2") and item["scores"] is (tag!="time"), "Wrong ISA or mode")
        need((meta["scenario"],meta["steps"]) ==
             (("edges",3) if tag == "edges" else ("directory",8)), "Wrong fixture")
        need(len(item["rounds"]) == (4 if tag=="time" else 1), "Unexpected trial count")
        if tag == "edges":
            cuts = [r["cache_n"] for r in item["rounds"][0]["blocks"]["rows"]]
            need(cuts == release.BOUNDARIES, "Boundary decision changed")
        need(release.transcript(item) == log, "Changed server transcript")
        by_task[model,tag] = (key,item)
    scores = {}
    for model in MODELS:
        timing = by_task.get((model,"time"))
        if timing:
            need((model,"directory") in by_task and
                 timing[1]["proof_sha256"] == by_task[model,"directory"][0], "Timing needs its directory proof")
        for tag in ("directory","edges","avx2"):
            if (model,tag) not in by_task:
                continue
            key, proof = by_task[model,tag]
            paired = [timing] if timing and tag=="directory" else []
            entry = report.study(key, proof, paired)
            entry["totals"]["changed_same_prefix_scores"] = release.prefix_changes(proof["rounds"][0])
            scores.setdefault(model,{})[tag] = entry
    return dict(scores=scores, commands=commands)
