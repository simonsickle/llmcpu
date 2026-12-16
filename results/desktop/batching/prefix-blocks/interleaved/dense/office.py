"""Replay the online prefix-slot study with the mapped dense Qwen clients."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
REL=Path("results/desktop/batching/prefix-blocks")
ROOT=next(p for p in HERE.parents if (p/REL/"interleaved/holds.py").is_file())
BASE=ROOT/REL
DRIVER="driver/office.py"
PARENT="d5cd26ceda6263c55627638f04131ec1db29e4392d204c8f5b3420e3c2188631"
EDITS={"scripts/local.py","scripts/batch_prompts.py","tests/test_prefix_blocks.py",
       "src/desktop/slot_context.inc","src/desktop/prefix_blocks.cmake"}
# Four streams of 2,048 positions, FP16 keys and values. Qwen2.5 has
# 28 layers and two KV heads, Qwen3 has 36 layers and eight KV heads.
PAGE_BYTES={k:4*2048*2*2*layers*heads*128 for k,layers,heads in (("q2",28,2),("q3",36,8))}
HISTORICAL={
    ("q2",False):"66b1a458bfb3e83c30ee659c0bd04f97c0f8afc5353c08cd278d8e69d37ae559",
    ("q2",True):"419017b682aee34dc9cd9ba960900a81c0482dd68bae91623027ffe73ee999ba",
    ("q3",False):"816ce843964d30e30b8d3225c9ff7b5a4f8321354298c62f9e0405f39216cf56",
    ("q3",True):"675ee17a1c674d3109eca46fb2bbfb75409511b5c7a8fb82bbe63c45360cf6d3",
}


def protocol():
    # Keep the exact online reader, CLI interception, ownership checks
    # and timing boundaries. The earlier verifier hard-coded KV sizes.
    src=BASE/"interleaved/holds.py"
    body=src.read_bytes()
    geometry=b'(896 if m["key"]=="q3" else 384)*1024**2'
    if (sha256(body).hexdigest()!="427d7546d1b3ded9fff2de9af8ad6fdbcf165f4200b8cd5c493ab88931cc58d4"
            or body.count(geometry)!=1):
        raise ValueError("Changed online protocol")
    mod=ModuleType("dense_office")
    mod.__file__=__file__  # Launch pins and the live inventory bind this driver.
    mod.PAGE_BYTES=PAGE_BYTES
    exec(compile(body.replace(geometry,b'PAGE_BYTES[m["key"]]'),str(src),"exec"),mod.__dict__)
    mod.DRIVER=DRIVER
    mod.MODELS=mod.g.MODELS
    mod.FILES={k:v[:2] for k,v in mod.g.FILES.items()}
    for key,alias in mod.MODELS.items():
        mod.same(mod.audit.MODELS[alias],(151936,mod.g.FILES[key][2]),"Dense model fingerprint")
    return mod


h=protocol()
need,same,digest=h.need,h.same,h.digest
_prepare,_contract,_inspect,_analyze=h.prepare,h.contract,h.inspect,h.analyze


def prepare(root,folder,server):
    need(digest((folder/"parent.sha256").read_bytes())==PARENT and
         set(h.table((folder/"after.sha256").read_bytes()))==EDITS,"Expected dense prefix patch")
    return _prepare(root,folder,server)


def contract(m,arm):
    launch=_contract(m,arm)
    launch["controls"]["LLMCPU_PREFIX_DENSE"]=m["model"]
    for slot in launch["slots"]:
        slot["llmcpu_prefix_dense"]=m["model"]
    return launch


def history(m):
    key,fallback=m["key"],m["avx2"]
    phase="avx2" if fallback else "check"
    compressed=(BASE/f"dense/window/raw/group156-{key}-{phase}.json.gz").read_bytes()
    need(digest(compressed)==HISTORICAL[key,fallback],"Changed historical check")
    record=json.loads(gzip.decompress(compressed))
    prior=record["config"]
    for k in ("model","filename","model_sha256","width","avx2","steps","weights","threads",
              "cpus","mask","questions_sha256","staff_sha256"):
        same(m[k],prior[k],"Different historical setting "+k)
    same([m["context"],m["stdin_sha256"]["eight"]],[prior["contexts"]["eight"],prior["stdin_sha256"]["eight"]],
         "Different historical workload")
    plain=record["launches"][0]
    need(plain["arm"]=="plain" and plain["case"]=="eight" and record["phase"]==phase,"Historical control")
    return plain


def inspect(e,m):
    stats,ordered=_inspect(e,m)
    if e["case"]=="eight":
        # Historical plain runs used slot zero. Compare logical prompts
        # and every score row after authenticating the new slot and
        # prefix credit independently. The four-slot graph widths differ.
        plain=history(m)
        same(e["stdout"],plain["stdout"],"Historical answer bytes")
        if e["arm"]=="one":
            same(e["prefix"],plain["prefix"],"Historical cache decisions")
        for row,expected in zip(ordered,plain["rows"],strict=True):
            tokens,scores=h.score_trace(dict(expected,slot=0),m["width"])
            same(row,dict(ids=expected["ids"],template=expected["template"],answer=expected["answer"],
                          tokens=tokens,scores=scores),"Historical scores or prompt for "+expected["answer"]["id"])
    return stats,ordered


def quality(case,answers):
    with h.STAFF.open(encoding="utf-8",newline="") as stream:
        staff={r["Name"]:r for r in csv.DictReader(stream,delimiter=";")}
    expected=[]
    for a,(_,name,field) in zip(answers,h.q.QUESTIONS):
        need(a["id"]==name,"Wrong directory lookup")
        expected.append(staff[name][field.title() if case=="eight" else "City"])
    exact=[a["response"]==value and a["stop"]=="eos" for a,value in zip(answers,expected,strict=True)]
    return dict(expected=expected,exact=exact,correct=sum(exact))


def analyze(doc,pins,proof=None,fallback=None):
    summary=_analyze(doc,pins,proof,fallback)
    if doc["phase"]!="time":
        m=doc["config"]
        for case in h.SLOTS:
            summary[case]["quality"]=quality(case,summary[case]["answers"])
        summary["eight"]["historical_sha256"]=HISTORICAL[m["key"],m["avx2"]]
    return summary


h.prepare,h.contract,h.inspect,h.analyze=prepare,contract,inspect,analyze


def __getattr__(name):
    return getattr(h,name)


if __name__=="__main__":
    h.main()
