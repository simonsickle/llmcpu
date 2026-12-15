"""Check the stored CPU_REPACK trials. All checks use standard-library Python only."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median

import audit
import model
from model import need

HERE=Path(__file__).resolve().parent
RUNS={"pilot":(12,24),"confirm":(24,48)}
IDENTITY={"q4gemv.S":"b1b4e3db73fa8e58877361f18c8dca717301386ac340b05fcf86662e8e0ebbd5",
          "bench.cpp":"a2939ab726239f10bc187fbffda2c0c164b5d8fd5a48eeb2cf99107aafc97979",
          "bench":"3b24678d3961e0a0a88e0b4c1143c2a3caa0a5bc73d0b7bca60ba45fcf80ee89"}

class Defaults:
    CONTEXT=dict(n_batch=2048,n_ubatch=512,type_k="f16",type_v="f16",flash_attn=-1,poll=50,
                 embeddings=False,n_cpu_moe=0,main_gpu=0,split_mode="layer",tensor_buft_overrides="none",
                 fit_target=0,fit_min_ctx=0,no_kv_offload=False,no_op_offload=0,no_host=False,
                 load_mode="auto",lazy_mode="auto",repack=True)

def load(path):
    return json.loads(path.read_bytes(),object_pairs_hook=model.unique)

def check_graphs(root):
    report=["# CPU_REPACK graph measurements","",
        "Values are median paired time ratios for the prior and two-stream kernels. Above one favors two streams. "
        "The columns with milliseconds show separate medians. Each pair uses the same matrix dimensions and the same bank count. "
        "MAD is the median absolute deviation of the paired ratios. The text files also give the single-stream results.",""]
    for run,(n,reps) in RUNS.items():
        source=root/run
        need((source/"inputs.sha256").read_text()=="".join(f"{digest}  {file}\n" for file,digest in IDENTITY.items()),"Pilot identity")
        need(all(sha256((root/f).read_bytes()).hexdigest()==IDENTITY[f] for f in ("bench.cpp","q4gemv.S")),"Pilot source changed")
        output=io.StringIO()
        with redirect_stdout(output):
            audit.audit(source,n,reps)
        need(output.getvalue()==(source/"summary.txt").read_text(),"Summary mismatch")
        rows=[json.loads(s,object_pairs_hook=model.unique) for s in (source/"raw.jsonl").read_text().splitlines()]
        report.extend(["## "+run.capitalize(),"",f"[Raw records]({run}/raw.jsonl), [all comparisons]({run}/summary.txt), "
                       f"[guard]({run}/guard.log), [operator trace]({run}/trace.log), [source and executable hashes]({run}/inputs.sha256). "
                       f"Each of {n} rounds used {reps} timed graph calls per arm, plus two warm passes over each bank. "
                       f"The three arms checked {sum(x['checked_fp32'] for x in rows):,} values including warmups.","",
            "| K × rows | Banks | Prior ms | Two streams ms | Paired | Wins | MAD |",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for k,m,b in dict.fromkeys((x["width"],x["rows"],x["banks"]) for x in rows):
            values={arm:[median(x["ms"]) for x in rows if (x["width"],x["rows"],x["banks"],x["arm"])==(k,m,b,arm)]
                    for arm in ("prior","dual")}
            p,d=values.values()
            gains=[a/c for a,c in zip(p,d,strict=True)]
            med=median(gains)
            mad=median(abs(x-med) for x in gains)
            report.append(f"| {k:,} × {m:,} | {b} | {median(p):.5f} | {median(d):.5f} | "
                          f"{med:.4f}× | {sum(t>1 for t in gains)}/{n} | {mad:.4f} |")
        report.append("")
    return "\n".join(report)

def check_proof(doc,alias):
    cfg=doc["identity"]
    need(cfg["model"]==alias and (cfg["bytes"],cfg["gguf_sha256"])==model.MODELS[alias],"GGUF")
    need(cfg["cpus"]==model.CPUS and cfg["weights"]=="repack" and cfg["features"]["VNNI_512"]==1,"CPU and layout")
    tools=cfg["binaries"]
    need(set(tools)=={"probe","bench","checker","upstream"} and all(model.sha(t) for t in tools.values()) and
         len(set(tools.values()))==4,"Executable hashes")
    model.audit_proof(doc,cfg)
    return tools

def check_native(root):
    doc=load(root/"native.json")
    need(doc["base"]=="800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da" and
         model.sha(doc["source_tree"]) and doc["cpu"]["VNNI_512"]==1,"Integration identity")
    logs=doc["logs"]
    def lines(name):
        row=logs[name+".log"]
        need(model.sha(row["sha256"]) and 0<len(row["recorded"])<=row["total_lines"],"Native record")
        return row["recorded"]
    need(model.WIDE in lines("opt") and model.WIDE not in lines("avx2") and
         model.WIDE not in lines("stock"),"ISA controls")
    need(lines("guard")==["PASS guarded comparisons=4563 FP32=424008"] and
         lines("relink")[0]==lines("guard")[0] and model.WIDE in lines("dispatch"),"Integrated guard")
    need(doc["coff"]==["kquants.obj","kquants_vl.obj"] and
         lines("cross")==[f+".cpp 0" for f in ("dispatch","matrix","weights","kquants")],"Windows objects")
    abi=lines("abi")
    need(abi[0]=="Detected the deliberate XMM6 clobber" and abi.count(model.WIDE)==1 and
         abi.index(model.WIDE)<abi.index("Checking Win64 calls with 256-bit dispatch") and
         [line for line in abi if line.startswith("Entered ")]==
         [f"Entered {n} of 476 Win64 assembly wrappers" for n in (271,198,88,21)],"Win64 controls")
    return {k:doc["binary_sha256"][f] for k,f in (("bench","llama-bench"),("probe","check-kquants"),
                                              ("checker","check-desktop-logits"))}

def check_models(root,models=False,timings=False):
    reports={}
    native=check_native(root)
    for alias in model.MODELS:
        path=root/f"scores-{alias}.json"
        timed=root/f"timing-{alias}.json"
        need(not (models or timings or timed.exists()) or path.exists(),"Missing "+path.name)
        need(not timings or timed.exists(),"Missing "+timed.name)
        if not path.exists():
            continue
        data=load(path)
        tools=check_proof(data,alias)
        need(all(tools[k]==v for k,v in native.items()),"Different integrated checker or benchmark")
        result=dict(tools=tools,scores={name:d["dual"]["values"]["logits"] for name,d in data.items() if name in ("fixed","decode")})
        if timed.exists():
            trial=load(timed)
            model.audit_times(trial,data,model.digest(path),Defaults)
            result.update(steps=trial["steps"],rounds=len(trial["rounds"]),summary=trial["summary"])
        reports[alias]=result
    return reports

def manifest(root):
    entries=["README.md","tables.md","q4gemv.S","bench.cpp","build.sh","run.sh","audit.py","model.py",
             "candidate.patch","bridge.cpp","relink.sh","validate.py","test_validate.py","native.json"]
    entries+=[f"{d}/{k}" for d in RUNS for k in ("inputs.sha256","guard.log","raw.jsonl","summary.txt","trace.log")]
    entries+=sorted(p.name for prefix in ("scores","timing") for p in root.glob(prefix+"-*.json"))
    allowed={"native.json"}|{f"{prefix}-{alias}.json" for prefix in ("scores","timing") for alias in model.MODELS}
    need(all(file in allowed for file in entries if file.endswith(".json")),"Unknown report")
    return {file:dict(bytes=(root/file).stat().st_size,sha256=model.digest(root/file)) for file in entries}

def check(root,models=False,timings=False):
    need(load(root/"manifest.json")==manifest(root),"File list or digest changed")
    need(check_graphs(root)==(root/"tables.md").read_text(),"Graph table changed")
    return check_models(root,models,timings)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",action="store_true",help="Require both real-model score reports")
    p.add_argument("--timings",action="store_true",help="Also require both real-model timing reports")
    args=p.parse_args()
    reports=check(HERE,args.models,args.timings)
    print("Both graph studies and all source digests verified")
    for alias,result in reports.items():
        print(alias,result["scores"],result.get("summary","timing pending"))
