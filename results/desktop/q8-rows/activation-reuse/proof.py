"""Model-free validation of the frozen singleton drivers, build and captures."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import run

HERE = Path(__file__).resolve().parent
RAW = HERE/"raw"
JOBS = {f"q8single62-{model}-{phase}":(model,phase)
        for phase in ("trace","time") for model in (run.QWEN,run.OSS)}
RECEIPT = "141bb3d8bf931cca8991b9391651f9f69d8671793563e99ca7a02d357d63b680"
GUARDS = ["normal",*run.OFF]
need = run.need


def get(path):
    need(path.is_file() and not path.is_symlink(),"Missing or linked "+str(path))
    return path.read_bytes()


def digest(raw):
    return sha256(raw).hexdigest()


def parse(raw):
    def reject(x):
        raise ValueError("Invalid number "+x)
    return json.loads(raw,object_pairs_hook=run.unique,parse_constant=reject)


def exact(a,b):
    def key(x):
        return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))
    return key(a)==key(b)


def read_hashes(p):
    result={}
    for line in get(p).decode().splitlines():
        h,name=line.split("  ",1)
        need(run.valid(h) and name not in result,"Damaged hash list")
        result[name]=h
    return result


def check_native(source=None):
    data=get(HERE/"receipt.json")
    need(digest(data)==RECEIPT,"Build receipt changed")
    receipt=parse(data)
    for name,h in receipt["native"].items():
        need(digest(get(HERE/name))==h,"Native receipt changed "+name)
    native=HERE/"native"
    lists={key:read_hashes(native/(name+".sha256")) for key,name in
           (("archives","static"),("sources","driver"),("binaries","binaries"),("guards","guards"))}
    bound={k:{Path(n).name:h for n,h in v.items()} for k,v in lists.items()}
    run.check_build(bound)
    inputs=read_hashes(HERE/"source.sha256")
    if source:
        for name,h in inputs.items():
            need(run.digest(source/name)==h,"Input source changed "+name)
    ok=lambda names:"".join(f"{p}: OK\n" for p in names)
    before=ok(inputs)+ok(lists["archives"])+ok(lists["sources"])+ok(lists["binaries"])
    checks=[]
    for key in GUARDS:
        label=f"guards/{key}.log"
        raw=get(native/label)
        need(digest(raw)==lists["guards"][label],"Guard receipt "+key)
        checks.append(raw.decode())
    expected=before*2+"".join(checks)+ok(lists["binaries"])
    need(get(native/"build.log")==expected.encode(),"Guard console changed")
    return bound


class Trace:
    """Read-only view for the original driver's same-build trace check."""
    def __init__(self,data):
        self.data=data

    def open(self,mode):
        need(mode=="rb","Trace is read-only")
        return BytesIO(self.data)

    def read_text(self):
        return self.data.decode("utf-8")


def transcript(doc):
    cfg=doc["settings"]
    lines=[]
    if cfg["trace"]:
        for arm,name in enumerate(run.NAMES):
            lines.append(f"{name} tickets, packs, eight-row calls {run.geometry(cfg['model'],arm)}")
    for name,item in doc["summary"].items():
        lines.append(f"{name} wall {item['paired']:.4f}x wins {item['wins']}/{cfg['rounds']} "
                     f"cpu {item['cpu']:.4f}x prior-first {item['prior_first']:.4f}x "
                     f"candidate-first {item['candidate_first']:.4f}x")
    total=(len(doc["records"])-1)*(cfg["steps"]+1)*cfg["width"]
    lines.append(f"PASS {cfg['model']} comparisons {total} FP32 values")
    return ("\n".join(lines)+"\n").encode()


def validate_record(doc,model,phase,bound,proof=None):
    trace=phase=="trace"
    need(set(doc)==set("settings build input records proof_sha256 events summary".split()),"Unexpected fields")
    expected=run.settings(model,trace,2 if trace else 8,0 if trace else 4)
    need(exact(doc["settings"],expected) and doc["build"]==bound,"Wrong model, protocol or original build")
    need(set(doc["input"])=={"trace","width","prefix"} and type(doc["input"]["width"]) is int,"Header")
    need(isinstance(doc["events"],list) and all(isinstance(e,str) and e.startswith("llmcpu ")
                                              for e in doc["events"]),"Trace labels")
    for row in doc["records"]:
        need(set(row)==set("round arm workers top scores wall_ns cpu_ns trace".split()),"Record schema")
        need(type(row["round"]) is int and type(row["arm"]) is int and
             all(type(x) is int for x in row["workers"]),"Worker or order type")
        need(all(type(v) is int for step in row["trace"] for v in step),"Physical count type")
    run.validate(doc,proof)
    need(exact(doc["summary"],run.compare(doc["records"],expected["rounds"])),"Timing arithmetic")


def validate(records,bound):
    need(set(records)<=set(JOBS),"Unexpected model trial")
    data={}
    for name,(model,phase) in JOBS.items():
        if name not in records:
            continue
        raw,log=records[name]
        doc=parse(raw)
        proof=None
        if phase=="time":
            trace=f"q8single62-{model}-trace"
            need(trace in data,"A timing report needs the matching trace")
            proof=Trace(records[trace][0])
        validate_record(doc,model,phase,bound,proof)
        need(raw==(json.dumps(doc,indent=2,allow_nan=False)+"\n").encode(),"Changed report serialization")
        need(log==transcript(doc),"Console differs "+name)
        data[name]=doc
    return data
