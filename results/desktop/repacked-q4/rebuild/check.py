"""Check both Q4 formats in one built CPU runtime against the earlier controls."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"tests/slot_audit.py").is_file())
DESKTOP = ROOT/"results/desktop"
Q4 = DESKTOP/"repacked-q4"
sys.path[:0] = [str(Q4), str(ROOT/"tests")]
import model
import slot_audit


def read(p):
    return json.loads(p.read_bytes(), object_pairs_hook=model.unique)


def rows(doc):
    slot_audit.require(slot_audit.audit(doc)[0]==4 and doc["logit_audit"] and doc["steps_base"]==6
                       and len(doc["rounds"])==1 and set(doc["rounds"][0])=={"solo","exact"}
                       and doc["weights"]=="repack" and not doc["forced_avx2"], "Wrong queue")
    return {arm:(run["probe_sha256"], {r["case"]:(r["input_sha256"], r["output_sha256"], r["scores_sha256"])
            for r in run["rows"]}) for arm,run in doc["rounds"][0].items()}


def check(path=HERE):
    require = slot_audit.require
    hashes = read(path/"sha256.json")
    expected = {k+".json" for k in model.MODELS} | {"cpu.json","q40.json","binaries.json"}
    require(set(hashes)==expected and set(p.name for p in path.glob("*.json"))==expected|{"sha256.json"},
            "Archive files")
    for name, value in hashes.items():
        require(hashlib.sha256((path/name).read_bytes()).hexdigest()==value,"Digest of "+name)
    builds = read(path/"binaries.json")
    cpu = {k:builds["build/linux/bin/"+v] for k,v in (("probe","check-kquants"),("bench","llama-bench"),
                                                       ("checker","check-desktop-logits"),("server","llama-server"))}
    require(all(slot_audit.sha(s) for s in builds.values()),"Executable fingerprints")
    for alias in model.MODELS:
        doc = read(path/(alias+".json"))
        prior = read(Q4/("scores-"+alias+".json"))
        model.audit_proof(doc, doc["identity"])
        for field in ("bench","checker","probe"):
            require(doc["identity"]["binaries"][field]==cpu[field],"Repacked binary")
            doc["identity"]["binaries"][field]=prior["identity"]["binaries"][field]
        require(doc==prior,"Repacked scores or execution evidence")
        print(alias,"71,713,792 Q4_K_M scores matched per arm")
    other = read(path/"q40.json")
    prior = read(DESKTOP/"q40-split/large42-proof.json")
    for field,name in (("probe","probe"),("current_checker","checker")):
        require(other["binaries_sha256"][field]==cpu[name],"Mapped binary")
        other["binaries_sha256"][field]=prior["binaries_sha256"][field]
    require(other==prior,"Mapped scores or execution evidence")
    print("Qwen2.5 1.5B Q4_0 matched the mapped 69,282,816-score control")
    doc = read(path/"cpu.json")
    prior = read(DESKTOP/"batching/qwen25/rebuilds/cpu.json")
    for key in ("gguf_sha256","mask","cpus","model","slot_ctx","scenario"):
        require(doc[key]==prior[key],"Changed queue setting "+key)
    require(doc["server_sha256"]==cpu["server"] and rows(doc)==rows(prior),"Server or queue rows")
    print("Qwen2.5 1.5B ordered and one-slot queues matched the 11,547,136-score control")


if __name__=="__main__":
    check()
