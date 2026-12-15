"""Capture independent, fixed-length mapped GPT-OSS completions. Never start a draft here."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

TARGET = "gpt-oss-20b"
SHA = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
SIZE = 12_109_566_624
TASKS = (
    ("database","dev",32,64,"994a95a6900ea2d6fdd09146b3e9ef782a6ccc84bb1bec5798aca686b8929ddb"),
    ("merge","dev","code",96,"1fa7a0b8c22ca539de827443c65f479c4ade23744ace1db3a4aacf2fa5c18a88"),
    ("bread","prose","Q: Why does bread rise? Give a short explanation in everyday language.\nA:",64,None),
    ("weather","prose","The difference between weather and climate is that weather describes",64,None),
    ("parity","code",'def is_palindrome(text):\n    """Ignore spaces, punctuation and case when comparing characters."""\n    ',64,None),
    ("words","code",'def count_words(text):\n    """Return a dictionary mapping each lowercase word to its frequency."""\n    ',64,None),
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def signature(ids):
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def verify(doc):
    require(doc["model_sha256"]==SHA and doc["workers"]==[0,2,4] and doc["layout"]=="mapped",
            "Control model or environment")
    require(len(doc["requests"])==len(TASKS),"Missing fixed prompt")
    for (key,role,case,n,expected),row in zip(TASKS,doc["requests"],strict=True):
        require(row["key"]==key and row["role"]==role and len(row["output"])==n,"Order or generation length")
        require(1<len(row["prompt"])<=32 and len(row["prompt"])+n<=128 and
                all(type(t) is int and 0<=t<201088 for t in row["prompt"]+row["output"]),"Unexpected IDs")
        require((key!="database" or len(row["prompt"])==32) and
                (key!="merge" or len(row["prompt"])==19),"Public workload shape changed")
        require(isinstance(row["text"],str) and (role=="dev" or row["text"]==case),"Wrong prompt text")
        require(row["input_sha256"]==signature(row["prompt"]) and
                row["output_sha256"]==signature(row["output"]),"Corrupt control")
        require(row["timing"]["wall_s"]>row["timing"]["ttft_s"]>0,"Missing timings")
        require(expected is None or row["output_sha256"]==expected,"Different answer from published CPU reference")
    require({"llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI",
             "llmcpu gpt-oss partial rollback, no probe","llmcpu greedy AVX2"}<=set(doc["markers"]),
            "Missing CPU projection, cache or sampler evidence")


def capture(a):
    sys.path.insert(0,str(a.repo.resolve()/"scripts"))
    import bench_desktop as b
    import local
    import weight_cache
    m=local.resolve_model(TARGET)
    exe=(a.bin_dir/"llama-server").resolve(strict=True)
    before=[weight_cache.identity(p) for p in (m,exe)]
    require(before[0]["bytes"]==SIZE and weight_cache.sha256(m)==SHA,"Expected pinned GPT-OSS model")
    require(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
    report=dict(model_sha256=SHA,server_sha256=weight_cache.sha256(exe),workers=[0,2,4],
                layout="mapped",requests=[])
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    env.update(LLMCPU_STOCK="0",LLMCPU_STARTUP_PROBE="0",LLMCPU_AVX512="1")
    with (patch.dict(os.environ,env,clear=True), patch.object(local,"runtime",return_value=exe),
          local.running(m,"cpu",3,4096,mask="0x15",batch_threads=3,batch_mask="0x15",bench=True,
                        weights="mapped",record_ids=True,extra=("-lv","4")) as c):
        require(c.binary==exe and c.checkpoints_disabled and c.weights=="mapped" and
                c.batch["threads"]==3 and c.batch["mask"]=="0x15","Unexpected backend")
        report["setup_s"]=c.setup
        for key,role,case,n,_ in TASKS:
            if role=="dev":
                text,prompt=b.workload(c,case)
            else:
                text=case
                prompt=c.json("/tokenize",dict(content=text,add_special=True))["tokens"]
            require(1<len(prompt) and len(prompt)+n<=128,"Prompt exceeds pilot bounds")
            result=local.measure(c,text,n,expected=len(prompt))
            t=result["timings"]
            require(not t.get("cache_n",0) and not t.get("draft_n",0) and t["predicted_n"]==n,
                    "Unexpected reuse or proposals")
            tokens=result["tokens"]
            report["requests"].append(dict(key=key,role=role,text=text,prompt=prompt,output=tokens,
                input_sha256=signature(prompt),output_sha256=signature(tokens),
                timing=dict(wall_s=result["wall_s"],ttft_s=result["ttft_s"],predicted_ms=t["predicted_ms"])))
            print(key,len(prompt),n,signature(tokens),flush=True)
    require(before==[weight_cache.identity(p) for p in (m,exe)],"Changed model or executable")
    deliveries=[int(s.split()[-1]) for s in c.evidence if s.startswith("llmcpu delivered ")]
    require(deliveries==[t for r in report["requests"] for t in r["output"]],"Trace/response drift")
    require(not any("CPU_REPACK" in s or "MXFP4 x8" in s or "verified batch" in s
                    for s in c.evidence),"Unexpected layout or proposal path")
    report["markers"]=sorted(set(s for s in c.evidence if s.startswith(
        ("llmcpu Q8_0 ","llmcpu MXFP4 ","llmcpu greedy ","llmcpu gpt-oss "))))
    verify(report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--bin-dir",type=Path,default=Path("build/linux/bin"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists() and a.out.parent.is_dir(),"Provide a fresh output path")
    doc=capture(a)
    with a.out.open("x") as f:
        json.dump(doc,f,allow_nan=False,indent=2)
        f.write("\n")
