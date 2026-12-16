"""Check down-plane demand coverage and measure synchronous submission overhead.

This is a diagnostic, not a throughput benchmark. Use taskset -c 0,2,4.
Cold runs require an exclusive owned GGUF following bench_gguf_reads.
"""
import argparse
from hashlib import sha256,file_digest
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
PATCH=json.loads((HERE/"candidate.json").read_bytes())
SOURCES=json.loads((HERE/"sources.json").read_bytes())
FIELDS="clocks eligible cold deferred finished errors down_bytes down_hints first_ns down_ns".split()
MODES={"baseline":["observe"],"compare":["layer","observe","split"],
       "full":["layer","observe","split"],"decode":["layer","observe","split"]}
CPUS=[0,2,4]
MODEL_HASH="27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
STRIDE=4406400
MASK="0x15"


def need(ok,msg):
    if not ok:raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def files(repo,live):
    pins=SOURCES|PATCH["after"] if live else SOURCES
    for path,h in pins.items():
        need(digest(repo/path)==h,"Input changed "+path)
    need(digest(HERE/"candidate.patch")==PATCH["patch"],"Overlay changed")
    return {name:digest(HERE/name) for name in ("sources.json","candidate.json","diagnose.py")}


def sample(repo,name):
    key=f"results/desktop/read-ahead/{name}.json"
    raw=(repo/key).read_bytes()
    need(sha256(raw).hexdigest()==SOURCES[key],"Reference changed")
    d=json.loads(raw)
    need(d["model_sha256"]==MODEL_HASH,"Wrong reference model")
    return d


def events(lines):
    return [s for s in lines if s.startswith(("llmcpu raw down ","llmcpu raw GGUF demand ",
        "llmcpu next ","llmcpu route metadata","llmcpu checker repack disabled",
        "llmcpu Q8_0 rows ","llmcpu MXFP4 rows ","llmcpu enabled GGUF expert streaming",
        "llmcpu GGUF expert read-ahead","llmcpu prefetched dense GGUF tensors"))]


def profile(b,lines,mode,spec,request):
    phase,drop=spec["phase"],spec["drop_gguf"]
    scores=phase in ("full","decode")
    steps=None if phase=="full" else 16 if scores else 8
    metrics=b.proof(lines,"layer",steps,checks=scores,cold=drop)
    if scores:need("llmcpu checker repack disabled" in lines,"Wrong checker layout")
    tags=[s for s in lines if s.startswith(("llmcpu raw down","llmcpu raw GGUF demand"))]
    count=len(metrics["layer_selected_bytes"])
    if mode=="layer":
        need(not any("raw down" in s for s in tags),"Unexpected enabled control")
        return metrics
    need(len(tags)==2*count,"Missing operator timing marker")
    stats=[]
    for i in range(count):
        row=b.counters(tags[2*i],"llmcpu raw down "+mode,FIELDS)
        need(b.EVENT.fullmatch(tags[2*i+1]),"Demand event order")
        n=row["eligible"]
        need(row["clocks"]==1 and n<=24 and row["cold"]<=n and row["errors"]==0,"Invalid diagnostic counts")
        need(row["finished"]==row["deferred"]==(row["cold"] if mode=="split" else 0),
             "Deferred plane was missed")
        need(row["down_bytes"]%STRIDE==0 and n*16*STRIDE<=row["down_bytes"]<=n*32*STRIDE and
             row["down_bytes"]*3<=metrics["layer_selected_bytes"][i],"Invalid down coverage")
        need(row["down_hints"]<=min(row["down_bytes"],metrics["layer_hint_bytes"][i]),"Hint count")
        need((row["first_ns"]>0)==(n>0) and (row["down_ns"]>0)==(n>0),"Missing clocks")
        if phase=="decode" or (phase=="full" and not 4<=b.CHUNKS[i]<=64) or (
                not scores and (i%8 or spec["prompt"]=="tiny")):
            need(n==0,"Unexpected eligibility")
        stats.append(row)
    if phase=="full" or (not scores and spec["prompt"]!="tiny"):
        need(any(x["eligible"] for x in stats),"No qualifying multi-input projection")
    summary=dict(groups=stats)
    if not scores:
        need(stats[0]["eligible"]==stats[8]["eligible"] and stats[0]["down_bytes"]==stats[8]["down_bytes"],
             "Repeated prompt eligibility changed")
        active=stats[0]
        # The ratio is time on worker zero divided by observed first-request
        # TTFT. It is neither completely hidden nor a predicted latency win.
        summary.update(first_down_ms=active["down_ns"]/1e6,first_pair_ms=active["first_ns"]/1e6,
                       first_down_fraction=active["down_ns"]/1e9/request["first"]["ttft_s"])
        if mode=="split" and drop and spec["prompt"]!="tiny":
            need(active["finished"]>0,"Cold candidate did no post-barrier work")
    return metrics|summary


def check(b,repo,doc):
    spec=doc["config"]
    phase=spec["phase"]
    scores=phase in ("full","decode")
    need(spec["cpus"]==CPUS and spec["threads"]==3 and spec["mask"]==(None if scores else MASK) and
         spec["model_sha256"]==MODEL_HASH and spec["patch_sha256"]==PATCH["patch"] and
         spec["steps"]==(None if phase=="full" else 16 if scores else 8) and
         re.fullmatch("[0-9a-f]{64}",spec["binary_sha256"]) and
         spec["drivers"]==files(repo,False),"Run identity")
    need(list(doc["arms"])==MODES[phase],"Run order or missing arms")
    if scores:
        expected=sample(repo,"oss-full" if phase=="full" else "oss-active")["modes"]["mapped"]["scores"]
    else:
        reference=sample(repo,"oss-repeat-"+spec["prompt"])
        need(reference["prompt"]==b.PROMPTS[spec["prompt"]],"Question drift")
        expected=reference["rounds"][0]["layer"]
    common=None
    for mode,row in doc["arms"].items():
        need(not spec["drop_gguf"] or row["resident"]==0,"GGUF was warm")
        need(row["environment"]==controls(mode),"Unexpected control settings")
        if scores:
            need(row["scores"]==expected,"Score, token or input drift")
        else:
            need(row["input_sha256"]==expected["input_sha256"],"Input IDs")
            for k in ("first","repeat"):
                need(row[k]["output_sha256"]==expected[k]["output_sha256"],"Output IDs")
                need(0<row[k]["ttft_s"]<=row[k]["wall_s"] and
                     min(row[k][h] for h in ("major_faults","minor_faults","read_bytes"))>=0,"Request metrics")
        need(events(row["events"])==row["events"],"Diagnostic event drift")
        stats=profile(b,row["events"],mode,spec,row)
        need(row["summary"]==stats,"Stale summary")
        if not scores:need(stats["layer_selected_bytes"]==expected["layer_selected_bytes"],"Changed route sizes")
        if common is None:common=stats["layer_selected_bytes"]
        need(stats["layer_selected_bytes"]==common,"Selected bytes changed")
    if "observe" in doc["arms"] and "split" in doc["arms"]:
        def logical(mode):
            return [(e["eligible"],e["down_bytes"]) for e in doc["arms"][mode]["summary"]["groups"]]
        need(logical("observe")==logical("split"),"Different eligible selections")


def controls(mode):
    env={"LLMCPU_RAW_DEMAND":"1"}
    if mode!="layer":env.update(LLMCPU_RAW_DOWN=mode,LLMCPU_RAW_DOWN_TIME="1")
    return env


def run(b,repo,a):
    live=files(repo,True)
    need(sorted(os.sched_getaffinity(0))==CPUS and os.sysconf("SC_PAGE_SIZE")==4096,"Expected CPUs 0,2,4 and 4 KiB pages")
    scores=a.phase in ("full","decode")
    model=b.local.resolve_model(b.MODEL)
    need(model.resolve()==(repo/"models"/b.MODEL/model.name).resolve(),"GGUF location")
    need(b.fetch_desktop.PACKAGES[b.MODEL][2][model.name]==MODEL_HASH,"Wrong model")
    server=b.local.runtime("cpu",None,{})
    binary=server.with_name("check-desktop-logits") if scores else server
    need(digest(binary)==a.binary_sha,"Executable identity")
    spec=dict(phase=a.phase,cpus=CPUS,threads=3,mask=None if scores else MASK,
              steps=None if a.phase=="full" else 16 if scores else 8,
              prompt=None if scores else a.prompt,drop_gguf=a.drop_gguf,
              model_sha256=MODEL_HASH,binary_sha256=a.binary_sha,drivers=live,patch_sha256=PATCH["patch"])
    doc=dict(config=spec,arms={})
    with b.owned_gguf(model,MODEL_HASH,b.fetch_desktop.SINGLE_FILE_BYTES[b.MODEL],a.drop_gguf) as prepare:
        for mode in MODES[a.phase]:
            env=b.environment("layer")
            env.update(controls(mode))
            row=dict(environment=controls(mode))
            if scores:
                b.weight_cache.options(model,"cpu","stream-gguf",env)
                env.update(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_CHECK_ROW_MAJOR="1")
                row["resident"]=prepare()
                row["scores"],lines=b.probe(binary,model,3,spec["steps"],env,mode)
            else:
                row["resident"]=prepare()
                with patch.dict(os.environ,env,clear=True), b.local.running(
                      model,"cpu",3,b.CTX,mask=MASK,batch_threads=3,batch_mask=MASK,
                      weights="stream-gguf",bench=True) as client:
                    need(client.checkpoints_disabled and client.weights=="stream-gguf","Caching or wrong layout")
                    row.update(b.measure_pair(client,b.PROMPTS[a.prompt],8))
                lines=client.evidence
            row["events"]=events(lines)
            row["summary"]=profile(b,row["events"],mode,spec,row)
            doc["arms"][mode]=row
    need(digest(binary)==a.binary_sha and files(repo,True)==live and sorted(os.sched_getaffinity(0))==CPUS,"Input drift")
    return doc


def show(doc):
    for mode,row in doc["arms"].items():
        s=row["summary"]
        if "scores" in row:print(mode,row["scores"]["logits"],"FP32")
        if "groups" in s:
            print(mode,"eligible",sum(x["eligible"] for x in s["groups"]),
                  "cold",sum(x["cold"] for x in s["groups"]),"deferred",sum(x["finished"] for x in s["groups"]))
        if "first_down_ms" in s:
            print(mode,"first pair %.3f ms down %.3f ms, %.3f%% of request TTFT"%
                  (s["first_pair_ms"],s["first_down_ms"],100*s["first_down_fraction"]))
    print("PASS",doc["config"]["phase"],doc["config"]["prompt"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=(*MODES,"audit"))
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--binary-sha")
    p.add_argument("--prompt",choices=("tiny","short","code"),default="code")
    p.add_argument("--drop-gguf",action="store_true")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    repo=a.repo.resolve()
    live=a.phase!="audit"
    if live:need(not a.out.exists() and a.binary_sha,"Specify a new path and binary hash")
    files(repo,live)
    sys.path.insert(0,str(repo/"scripts"))
    import bench_gguf_reads as b
    if live:doc=run(b,repo,a)
    else:doc=json.loads(a.out.read_bytes())
    check(b,repo,doc)
    if live:
        with a.out.open("x",encoding="utf-8") as f:json.dump(doc,f,indent=2,allow_nan=False);f.write("\n")
    show(doc)


if __name__=="__main__":main()
