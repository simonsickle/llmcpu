"""Recalculate paired warm-request results offline from the complete request record."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

ALIAS = "qwen2.5-1.5b-q4-0"
SHA = dict(model="dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb",
           server="69619ecc823e129e90a75a0c7af6745a2a7a4c7782b5da2d0a97c8dec0522163")
BATCH = dict(threads=3,mask="0x15",strict=False,min_tokens=2,expert_rows=0,expert_strip=0,matrix_rows=0)
META = dict(model=ALIAS,sha256=SHA,ctx=4096,threads=3,mask="0x15",batch=BATCH,weights="mapped",
            gpu_layers=0,checkpoints=False,cache_prompt=False,draft=None,temperature=0,seed=1,ignore_eos=True,
            record_ids=True,inputs=[15,128,256],steps=16,warmup=[4,4],schedule="ABBA/BAAB",avx512="1",
            large_flag={"off":"0","on":None},phase="one measured completion per warm server")
INPUT = {"4":"6512054ce50004936dd0c2b3f92d0991522a4768bb23af51453470b14e634b7f",
         "15":"1561f6a0bbeb314df11dd7e2fd8802ee64a13c552ad478faffddefa0539d0582",
         "128":"af7cae14f7864254da2d53214edd798317b9143f1de2a44f85bf011925ed89bf",
         "256":"8fca0b400a341aef82ea5fdd21ed67f0688c1ac4b681d2c022265f1f3ae94e84"}
# The 4- and 256-token controls match the prior mapped Qwen study.
# The 15- and 128-token digests come from the six-launch smoke check.
REFERENCE = {"4":("400c81a5ac5ae0dd19f5f6d05bc94913e614193e7d89416c2eec606832083093",
                  "418b9b7f7a234c6cbacfe01cbd3d30846e16f14df29df5fbb0078d815e19612b"),
             "15":("b6eebd52c9c2abf020ec743b860d03d20c5739bdc83e62be36fd72272eee9639",
                   "73fe2895401090a1b0dc426123b3fb3fa35f8a44a60847a3f53c6e8f0184e7e2"),
             "128":("6e9552d1a1e6d66adfb86bda008d11595ee0a15931cc7ae70004edefb8748941",
                    "da091c924e4df57ce9aeedeba553692995c8d0900f81fc251ddeded05701ce7f"),
             "256":("6e9552d1a1e6d66adfb86bda008d11595ee0a15931cc7ae70004edefb8748941",
                    "da091c924e4df57ce9aeedeba553692995c8d0900f81fc251ddeded05701ce7f")}
PROMPT = "llmcpu Q4_0 raw prompt AVX-512 VNNI"
SPLIT = "llmcpu Q4_0 split prompt x2 AVX-512 VNNI"
BASE = {"llmcpu Q4_0 raw GEMV AVX-512 VNNI","llmcpu Q4_0 raw rows AVX-512 VNNI",
        "llmcpu Q6_K dot AVX-512 VNNI","llmcpu Q8_K quantize AVX-512 VNNI"}
PHASES = ("prompt_ms","ttft_ms","predicted_ms","tail_ms","wall_ms","setup_ms")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def equal(a,b,reason):
    need(json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False),reason)


def metadata(server_sha):
    """An explicitly selected rebuilt server may differ. All other inputs stay fixed."""
    need(isinstance(server_sha,str) and re.fullmatch("[0-9a-f]{64}",server_sha),"Bad executable SHA-256")
    return dict(META,sha256=dict(SHA,server=server_sha))


def schedule(pairs):
    need(type(pairs) is int and pairs in (1,12,24,36,48),"Use 12, 24, 36 or 48 pairs, or a smoke check")
    for block in range(max(1,pairs//2)):
        i = (block//2)%3
        cases = META["inputs"][i:]+META["inputs"][:i]
        if block%2:
            cases.reverse()
        for n in cases:
            for mode in ("AB" if pairs==1 else ("ABBA","BAAB")[block%2]):
                yield n,"on" if mode=="B" else "off"


def events(n,arm):
    rows = set(BASE)
    if n>=16:
        rows.add(PROMPT)
        if arm=="on":
            rows.add(SPLIT)
    return sorted(rows)


def check_answer(case,a):
    need(set(a)==set("inputs outputs input_sha256 output_sha256 text_sha256".split()),"Answer fields")
    need(type(a["inputs"]) is int and type(a["outputs"]) is int and
         a["inputs"]==int(case) and a["outputs"]==(4 if case=="4" else 16) and
         a["input_sha256"]==INPUT[case],"Token count or input mismatch "+case)
    digest = a["output_sha256"],a["text_sha256"]
    need(digest==REFERENCE[case],"Changed mapped answer "+case)


def check_sample(n,arm,s,answers):
    keys = set("input arm delivered_sha256 first_id evidence cache_n prompt_n predicted_n draft_n "
               "draft_n_accepted predicted_tps".split())|set(PHASES)
    need(set(s)==keys and type(s["input"]) is int and (s["input"],s["arm"])==(n,arm),"Missing or reordered launch")
    equal(s["evidence"],events(n,arm),"Unexpected products")
    equal([s[k] for k in ("cache_n","prompt_n","predicted_n","draft_n","draft_n_accepted")],
          [0,n,16,0,0],"Cached, speculative or incomplete request")
    need(s["delivered_sha256"]==answers[str(n)]["output_sha256"],"Delivered IDs differ")
    need(type(s["first_id"]) is int and s["first_id"]==311,"Changed first output vs smoke")
    for key in (*PHASES,"predicted_tps"):
        need(type(s[key]) in (float,int) and math.isfinite(s[key]) and s[key]>0,"Bad "+key)
    need(s["tail_ms"]==s["wall_ms"]-s["ttft_ms"] and s["prompt_ms"]<=s["ttft_ms"]+2 and
         s["prompt_ms"]+s["predicted_ms"]<=s["wall_ms"]+2,"Clock mismatch")
    need(math.isclose(s["predicted_tps"],15000/s["predicted_ms"],rel_tol=1e-8),"Wrong decode step count")


def contrast(rows,key):
    def ratio(group):
        return sum(s[key] for s in group if s["arm"]=="off")/sum(s[key] for s in group if s["arm"]=="on")
    pairs = [rows[i:i+2] for i in range(0,len(rows),2)]
    r = [ratio(q) for q in pairs]
    blocks = [ratio(rows[i:i+4]) for i in range(0,len(rows),4)]
    return dict(medians={a:median(s[key] for s in rows if s["arm"]==a) for a in ("off","on")},
                paired=median(r),wins=sum(x>1 for x in r),pairs=len(r),
                off_first=median(ratio(q) for q in pairs if q[0]["arm"]=="off"),
                on_first=median(ratio(q) for q in pairs if q[0]["arm"]=="on"),
                block_median=median(blocks),block_wins=sum(x>1 for x in blocks),blocks=len(blocks))


def summary(rows):
    return {str(n):{k:contrast([s for s in rows if s["input"]==n],k) for k in PHASES} for n in META["inputs"]}


def verify(data,pairs,server_sha=SHA["server"]):
    need(set(data)==set(META)|{"answers","trials","summary","pairs","smoke"},"Unexpected report fields")
    equal({k:v for k,v in data.items() if k not in ("answers","trials","summary")},
          dict(**metadata(server_sha),pairs=pairs,smoke=pairs==1),"Launch settings or hashes")
    answers,rows = data["answers"],data["trials"]
    need(set(answers)==set(INPUT) and len(rows)==6*pairs,"Missing inputs or launches")
    for case,answer in answers.items():
        check_answer(case,answer)
    for (n,arm),row in zip(schedule(pairs),rows,strict=True):
        check_sample(n,arm,row,answers)
    for n in META["inputs"]:
        need(len({s["first_id"] for s in rows if s["input"]==n})==1,"First token changed")
    equal(data["summary"],{} if pairs==1 else summary(rows),"Wrong paired arithmetic")


def show(data):
    if data["smoke"]:
        print("Six launches verified. Smoke only.")
    for n,m in data["summary"].items():
        for k,x in m.items():
            print(f"pp{n} {k:12} {x['medians']['off']:8.2f} / {x['medians']['on']:8.2f} ms  "
                  f"{x['paired']:.4f}x {x['wins']}/{x['pairs']}  off/on first {x['off_first']:.4f}/{x['on_first']:.4f}  "
                  f"blocks {x['block_median']:.4f}x {x['block_wins']}/{x['blocks']}")


def unique(items):
    need(len(items)==len(dict(items)),"Duplicate JSON key")
    return dict(items)


def reject_nonfinite(token):
    raise ValueError("Invalid JSON number "+token)


def load(path):
    return json.loads(path.read_text(encoding="utf8"),object_pairs_hook=unique,parse_constant=reject_nonfinite)


def options(p):
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--smoke",dest="pairs",action="store_const",const=1)
    mode.add_argument("--pairs",type=int,choices=(12,24,36,48))
    p.add_argument("--server-sha",default=SHA["server"],help="SHA-256 of the expected executable for a local replay")
    p.set_defaults(pairs=24)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    options(p)
    a=p.parse_args()
    data=load(a.report)
    verify(data,a.pairs,a.server_sha)
    show(data)
