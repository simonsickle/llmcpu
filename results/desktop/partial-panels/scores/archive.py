"""Verify the score archive or add complete pairs of capture JSON and stdout."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import scores
import verify

HERE = Path(__file__).resolve().parent
FILES = ("README.md","scores.py","verify.py","archive.py","test_scores.py","test_verify.py","test_archive.py")
CASES = {(s,tag): (model,mode,s) for s in ("pilot","expanded")
         for tag,model,mode in (("q8",scores.Q8,1),("q4",scores.Q4,3),("q4-1",scores.Q4,1),("q4-2",scores.Q4,2))}
EXPECTED = {f"pad59-check-{s}-{tag}":key for (s,tag),key in CASES.items()}
PRIMARY = {stem for stem,(_,mode,_) in EXPECTED.items() if stem.endswith(("q4","q8"))}
need = scores.need


def read(path):
    need(path.is_file() and not path.is_symlink(),"Missing or linked file "+str(path))
    return path.read_bytes()


def read_pair(path):
    need(path.name==path.stem+".json" and path.stem in EXPECTED,"Unexpected receipt "+path.name)
    return read(path),read(path.with_suffix(".log"))


def existing():
    root = HERE/"raw"
    need(not root.is_symlink(),"Linked raw directory")
    if not root.exists():
        return {}
    records = {p.stem:read_pair(p) for p in root.glob("*.json")}
    names = {stem+ext for stem in records for ext in (".json",".log")}
    need(names=={p.name for p in root.iterdir()},"Unknown raw file or missing companion")
    return records


def transcript(doc):
    model,mode = doc["model"],doc["mode"]
    rows = doc["results"]
    lines = [f"{model} mode {mode} {r['kind']} N={r['n']} matched {r['logits']:,} scores per comparison" for r in rows]
    lines.append(f"PASS {model} mode {mode} {doc['suite']} {len(rows)} cases, {4*len(rows)} launches, "
                 f"{sum(r['logits'] for r in rows):,} FP32 values per arm")
    return ("\n".join(lines)+"\n").encode()


def audit_records(records):
    need(set(records)<=set(EXPECTED),"Unknown case")
    docs = {}
    for stem,key in EXPECTED.items():
        if stem not in records:
            continue
        raw,log = records[stem]
        doc = scores.validate(json.loads(raw,object_pairs_hook=scores.unique))
        need((doc["model"],doc["mode"],doc["suite"])==key,"Wrong case for "+stem)
        need(raw==(json.dumps(doc,indent=2,allow_nan=False)+"\n").encode(),"Changed capture formatting")
        need(log==transcript(doc),"Wrong console transcript for "+stem)
        docs[stem] = doc
    _,distinct = verify.validate_many(docs.values())
    return docs,distinct


def summary(docs,distinct):
    lines = ["# Unwrapped CPU score comparisons","",
        "[Protocol](README.md) · [Staged patch](../release.patch.gz) · [File hashes](SHA256SUMS) · [Capture driver](scores.py)","",
        "Every recorded input ID, winning ID and FP32 score matched the upstream checker byte for byte. "
        "Each case used four fresh processes with identical token IDs and mapped weights. "
        "The three comparisons cover the previous release, padding disabled and padding enabled.","",
        "| Receipt | Mode | Cases | Padded cases | Positions per arm | FP32 values per arm | Console |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    modes = {1:"ordinary",2:"split",3:"both"}
    for stem,doc in docs.items():
        model,mode = doc["model"],doc["mode"]
        label = f"{model} · {doc['suite']}"
        flag = "1" if model==scores.Q8 else f"{mode} ({modes[mode]})"
        rows = doc["results"]
        active = sum(bool(scores.expected(model,mode,row["n"],"on")) for row in rows)
        positions = sum(row["positions"] for row in rows)
        lines.append(f"| [{label}](raw/{stem}.json) | {flag} | {len(rows)} | {active} | "
                     f"{positions} | {positions*scores.WIDTH:,} | [log](raw/{stem}.log) |")
    lines.extend(["",f"The archive contains {distinct} distinct combinations of model, graph and input width. "
        "Modes and suites can repeat the same cases. Each position has 151,936 scores. "
        "A padded case requires the selected marker in the enabled process and its absence in the three other processes. "
        "These records check exactness and branch entry. They contain no throughput or latency measurements.",""])
    return "\n".join(lines).encode()


def generated(records):
    docs,distinct = audit_records(records)
    entries = {name:read(HERE/name) for name in FILES}
    for stem,(raw,log) in records.items():
        entries[f"raw/{stem}.json"] = raw
        entries[f"raw/{stem}.log"] = log
    entries["summary.md"] = summary(docs,distinct)
    sums = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name,data in sorted(entries.items()))
    return {"summary.md":entries["summary.md"],"SHA256SUMS":sums.encode()}


def compare_files(records):
    for name,data in generated(records).items():
        need(data==read(HERE/name),"Archive verification failed for "+name)


def import_records(paths,complete):
    previous = existing()
    if previous:
        compare_files(previous)
    fresh = dict(previous)
    for path in paths:
        pair = read_pair(path)
        need(fresh.setdefault(path.stem,pair)==pair,"A stored receipt differs from "+path.name)
    need(not complete or PRIMARY<=fresh.keys(),"Missing primary pilot or expanded run")
    outputs = generated(fresh)
    target = HERE/"raw"
    target.mkdir(exist_ok=True)
    for stem in sorted(fresh.keys()-previous.keys()):
        for suffix,data in zip((".json",".log"),fresh[stem]):
            with (target/(stem+suffix)).open("xb") as out:
                out.write(data)
    for name,data in outputs.items():
        dest = HERE/name
        if not dest.exists() or read(dest)!=data:
            temp = HERE/(name+".new")
            with temp.open("xb") as out:
                out.write(data)
            temp.replace(dest)


def check_patch(path):
    packed = read(path)
    need(sha256(packed).hexdigest()=="2192c52e47c567a34c8fb380eaa831a62fb091a3a665bc2207b9db44bafbe97f" and
         sha256(gzip.decompress(packed)).hexdigest()==scores.SOURCE["patch_sha256"],"Wrong staged patch")
    data = json.loads(read(path.with_name("source.json")),object_pairs_hook=scores.unique)
    need(all(data[k]==scores.SOURCE[v] for k,v in (("parent","base"),("tree","tree"),("llama_cpp","upstream"),
                                                    ("staged_patch_sha256","patch_sha256"))),"Wrong source manifest")
    need(len(data["files"])==8 and all(scores.SOURCE["files"].get(k)==v["after"]
                                     for k,v in data["files"].items()),"Wrong source postimages")
    need(data["binaries"]["build/paired59/check-desktop-logits"]==verify.CANDIDATE,"Wrong native checker")


def check_inputs(source,build):
    if source:
        for name,digest in scores.SOURCE["files"].items():
            need(scores.digest(source/name)==digest,"Source changed "+name)
    if build:
        for field in ("base","tree"):
            need(read(build/field)==(scores.SOURCE[field]+"\n").encode(),"Build "+field)
        need(sha256(read(build/"release.patch")).hexdigest()==scores.SOURCE["patch_sha256"],"Patch changed")
        hashes = [line.split()[0] for line in read(build/"binaries.sha256").decode().splitlines()
                  if line.endswith("/check-desktop-logits")]
        need(hashes==[verify.CANDIDATE],"Build does not match the captured checker")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--patch",type=Path,default=HERE.parent/"release.patch.gz")
    p.add_argument("--complete",action="store_true",help="Require both primary pilot and expanded suites")
    p.add_argument("--add",type=Path,nargs="+",help="Fresh JSON files with sibling .log transcripts")
    p.add_argument("--source",type=Path,help="Check the exact paired59 candidate source")
    p.add_argument("--build",type=Path,help="Cross-check the original build receipt directory")
    a = p.parse_args()
    check_patch(a.patch)
    check_inputs(a.source,a.build)
    if a.add:
        import_records(a.add,a.complete)
    records = existing()
    need(not a.complete or PRIMARY<=records.keys(),"Missing primary pilot or expanded run")
    compare_files(records)
    print(f"Verified {len(records)} score captures, transcripts, shared results and file hashes")


if __name__=="__main__":
    main()
