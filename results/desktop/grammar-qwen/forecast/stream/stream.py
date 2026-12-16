"""Measure an intermediate Qwen forecast width using the original server and transport."""
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = next(d/"results/desktop/grammar-qwen/forecast" for d in HERE.parents
            if (d/"results/desktop/grammar-qwen/forecast/fence/serve/launch.sha256").is_file())
ORIGINAL = ROOT/"serve"
FENCE = ROOT/"fence/serve"
HASHES = {
    "schema_protocol.py":"cb5e6c5289106350d3d33a515c17d4a471177cc4f94e5f3b6e6150b1000743b8",
    "run.py":"35bc4ae4dc15e28dab079124aa026de4db36c57eb5eac67a6e3921d997cc7f27",
    "schema111-q2-proof":"06ae43919f0eef4886a7af8eb836981aadb3fe454864a8c01a2e737b60c58132",
    "schema111-q2-avx2":"7a5c8a1ee6ecc507852a4f604d88d1e8137bbbb9cde2a528c18982083b1e1402",
    "schema111-q3-proof":"eebe0a510794a4320a3d7f1d2a958f09cda01132a77c4088fe6a61389ac031cb",
    "schema108-q3-proof":"f77efb36d251840f4c73f297486f33fe64f2cb200aa900075426029b8c184d3e",
    "schema108-q3-avx2":"ea544ba23e198c2f758fccb12ea2ccdb097946380f4eaee1efc38a6db38feffc",
    "schema111":"782abfa3c9d90f62bbde64daad72d1b5eaa151d4e146479dc0c2a207f2a9c9e5",
    "schema108":"e7c302007e2fc1fca650a98e9b0ffa794cd47b55e6ac8a288e2cf8ae14325dd3",
}


def pinned(path,key):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=HASHES[key]:
        raise ValueError("Changed reference "+str(path))
    return raw


def module(name,path):
    spec = spec_from_file_location(name,path)
    obj = module_from_spec(spec)
    exec(compile(pinned(path,path.name),str(path),"exec"),obj.__dict__)
    return obj


# The historical replay and the new comparison get private protocol instances.
# The runner's original manifest, launcher, audit and atomic writer stay in use.
prior = module("original_schema",ORIGINAL/"schema_protocol.py")
p = module("stream_schema",ORIGINAL/"schema_protocol.py")
with patch.dict(sys.modules,{"schema_protocol":p}):
    runner = module("stream_transport",ORIGINAL/"run.py")
need,digest,encode = p.need,p.digest,p.encode
MODELS,TIMED = p.MODELS,p.TIMED
BINARY = p.BINARY
ARMS = {("medium" if k=="wide" else k):((1,1,31) if k=="wide" else v) for k,v in prior.ARMS.items()}
ORDER = tuple(tuple("medium" if k=="wide" else k for k in row) for row in prior.ORDER)
original_manifest = runner.manifest
original_config = p.config
original_schedule = p.schedule
original_analyze = p.analyze


def extend(pins):
    rows = pins.decode().splitlines()
    rows.append(digest(Path(__file__).read_bytes())+"  driver/stream.py")
    return ("\n".join(sorted(rows,key=lambda s:s.split("  ",1)[1]))+"\n").encode()


def expected_pins():
    return extend(pinned(FENCE/"launch.sha256","schema111"))


def manifest(source):
    return extend(original_manifest(source))


def config(model,pins):
    need(pins==expected_pins(),"Different fenced server, source or stream adapter")
    return original_config(model,pins)


def schedule(phase):
    if phase=="avx2":
        return [(["direct","schema","medium","both"],["list","clipped","reverse"])]
    return original_schedule(phase)


def approved(summary):
    # Require both widths to actually reach their limits. A width includes
    # the target's extra decision after the proposed tokens.
    eligible = []
    for key in TIMED:
        arms = summary[key]["arms"]
        if (summary[key]["strict"] and all(arms[k]["selected"]["seed"]>0 for k in ("seed","medium","both"))
                and all(arms[k]["selected"]["wide"]>0 and max(arms[k]["widths"],default=0)==ARMS[k][2]+1
                        for k in ("medium","both"))):
            eligible.append(key)
    return eligible


def reference(model,phase):
    # Qwen3's restricted comparison preceded the Markdown change. Its direct
    # and ordinary schema controls are unaffected, its early forecasts can differ.
    tag = {"qwen2.5-1.5b":"q2","qwen3-0.6b":"q3"}[model]
    original = tag=="q3" and phase=="avx2"
    folder,stem = (ORIGINAL,"schema108") if original else (FENCE,"schema111")
    pins = pinned(folder/"launch.sha256",stem)

    def report(kind):
        key = f"{stem}-{tag}-{kind}"
        return gzip.decompress(pinned(folder/"raw"/(key+".json.gz"),key))

    doc = prior.parse(report(phase))
    need(doc["phase"]==phase and doc["config"]["model"]==model,"Wrong prior case")
    result,runs = prior.analyze(doc,pins,report("proof") if phase=="avx2" else None)
    need(result==doc["summary"],"Prior report summary")
    return {k:v for k,v in runs.items() if k!="wide" and not (original and k=="both")}


def compare(model,phase,runs):
    for arm,control in reference(model,phase).items():
        # Compare only the validated evidence, excluding clocks and process IDs.
        # This includes rejected proposal traces in the unchanged settings.
        need(encode(runs[arm])==encode(control),"Changed historical "+phase+" control "+arm)


def clocks(doc):
    for group in doc["rounds"]:
        for run in group["runs"].values():
            for row in run["rows"]:
                if row["case"] in TIMED:
                    ms = row["chunk_gap_max_ms"]
                    need(type(ms) in (float,int) and math.isfinite(ms) and ms>0,"Missing list stream gap")


def analyze(doc,pins,proof=None):
    summary,runs = original_analyze(doc,pins,proof)
    phase = doc["phase"]
    if phase=="time":
        clocks(doc)
    else:
        compare(doc["config"]["model"],phase,runs)
        if phase=="avx2":
            need(all(row["same_as_auto"] for row in summary.values()),"Changed fallback trajectory")
    return summary,runs


p.ARMS,p.ORDER = ARMS,ORDER
p.approved,p.schedule,p.analyze,p.config = approved,schedule,analyze,config
runner.manifest = manifest
validate,console = p.validate,p.console


if __name__=="__main__":
    runner.main()
