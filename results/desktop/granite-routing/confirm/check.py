"""Independently verify the Granite confirmation reports, launch order and console logs."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"scripts/audit_tune_workers.py").is_file())
RAW = HERE/"raw"
sys.path.insert(0,str(ROOT/"scripts"))
import audit_tune_workers as audit
from audit_tune_workers import require, same

BINARY = "d624cd7295724518d7ed917243e8165568862817e616975470d6fddd86dc6d2c"
GGUF = "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"
CPUS = {2:[0,2], 3:[0,2,4], 4:[0,1,2,3,4]}
PROMPTS = {32:"e93e218ee46b8aa337528617a0f6160da59f2fba586e9e3417bf7acc8b7f917e",
           128:"9ee08fec3cc497979898c3767335ae629551a946cf3602f2a1aacf02cf5db33e",
           509:"3714338a448cc05e85b17bb5d944343aad423da65deae0518244f54bb2dbf489"}
ARMS = ("usual","rows")
INPUTS = (32,128,509)
SMOKE = ((2,"mapped"),(3,"repack"),(4,"mapped"))
LABELS = {f"confirm58-{kind}-{n}-{w}":(kind,n,w)
          for kind in ("smoke","pairs") for n in CPUS for w in ("mapped","repack")
          if kind=="pairs" or (n,w) in SMOKE}


def digest(data):
    return sha256(data).hexdigest()


def unique(items):
    obj = dict(items)
    require(len(obj)==len(items),"Duplicate field")
    return obj


def markers(arm,layout):
    mapped = layout=="mapped"
    q4 = "Q4_K" if mapped else "Q4_Kx8"
    base = ["llmcpu Q4_K "+("raw " if mapped else "")+"GEMV AVX-512 VNNI",
            "llmcpu Q6_K dot AVX-512 VNNI","llmcpu Q8_K quantize AVX-512 VNNI"]
    if arm=="rows":
        base.extend(f"llmcpu Granite {name} rows AVX-512 VNNI" for name in (q4,"Q6_K"))
    return base


def check_launch(sample, arm, batch, layout, lengths, steps, signatures):
    same(sample["markers"],markers(arm,layout),"Wrong AVX-512 dispatch or weight layout")
    plain = dict(sample)
    del plain["markers"]
    plain["requests"] = {k:{field:v for field,v in r.items() if field!="text_sha256"}
                         for k,r in sample["requests"].items()}
    checked = audit.inspect_sample(plain,batch,layout,lengths,steps,False)
    clocks = tuple((k,r["wall_s"],r["ttft_s"]) for k,r in sorted(checked.items()))
    require(clocks not in signatures,"Reused launch clocks")
    signatures[clocks] = True
    for case,r in checked.items():
        text = sample["requests"][case]["text_sha256"]
        require(audit.digest(text),"Missing text hash")
        n = 32 if case in ("warm","reset") else int(case)
        t = r["timings"]
        require(r["wall_s"]>r["ttft_s"] and t["prompt_ms"]<=1000*r["ttft_s"]+2 and
                t["prompt_ms"]+t["predicted_ms"]<=1000*r["wall_s"]+2,"Inconsistent clocks")
        # Inputs are token IDs from the same tokenizer. Answers are compared
        # only at fixed worker count, weight layout and output length.
        answer = batch["threads"],layout,n,t["predicted_n"]
        for key,value in ((n,r["input_sha256"]),(answer,(r["output_sha256"],text))):
            require(signatures.setdefault(key,value)==value,"Input IDs, output IDs or text changed")


def totals(sample):
    # Sum the same three requests in fixed order. The warm and reset probes
    # count toward answer checks only.
    rows = [sample["requests"][str(n)] for n in INPUTS]
    wall, first = [[r[k] for r in rows] for k in ("wall_s","ttft_s")]
    after = [t-f for t,f in zip(wall,first,strict=True)]
    def total(values):
        a,b,c = values
        return a+b+c
    metrics = dict(wall=total(wall), after_first=total(after),
                   prompt=total(r["timings"]["prompt_ms"] for r in rows),
                   generation=total(r["timings"]["predicted_ms"] for r in rows),
                   first_token=total(first))
    for n,t,d in zip(INPUTS,wall,after,strict=True):
        metrics[f"{n}_wall"],metrics[f"{n}_after_first"] = t,d
    return metrics


def decision(rounds):
    ratios = []
    for pair in rounds:
        off,on = (totals(pair[arm]) for arm in ARMS)
        ratios.append({m:off[m]/on[m] for m in off})
    speeds = {m:median(r[m] for r in ratios) for m in ratios[0]}
    wins,spread,enough = audit.margin([r["wall"] for r in ratios])
    first = {}
    for arm in ARMS:
        group = [r for r,pair in zip(ratios,rounds,strict=True) if next(iter(pair))==arm]
        if group:
            first[arm] = {m:median(r[m] for r in group) for m in ("wall","after_first")}
    reasons = []
    if len(rounds)!=6:
        reasons.append("incomplete rotation (use 6 or 12 rounds)")
    if not enough:
        reasons.append("wall time gain too small or inconsistent")
    if min(v for group in first.values() for v in group.values())<=1:
        reasons.append("both launch orders must improve wall time and time after first token")
    losses = [m for m,v in speeds.items() if v<1/1.03]
    if losses:
        reasons.append("over 3% slower for "+", ".join(losses))
    return dict(paired_median=speeds,wins=wins,paired_mad=spread,first=first,
                qualified=not reasons,reasons=reasons)


def verify(name,doc,signatures):
    kind,n,w = LABELS[name]
    steps,count = (12,1) if kind=="smoke" else (32,6)
    identity = {k:v for k,v in doc.items() if k not in ("rounds","stats")}
    same(identity,dict(model="granite-moe",threads=n,weights=w,ctx=1024,steps=steps,
                       available_cpus=CPUS[n],binary_sha256=BINARY,model_sha256=GGUF),"Report identity")
    batch = dict(threads=n,mask=None,min_tokens=2,strict=False,expert_rows=0,expert_strip=0,matrix_rows=0)
    rounds = doc["rounds"]
    require(type(rounds) is list and len(rounds)==count,"Wrong number of server pairs")
    for i,pair in enumerate(rounds):
        require(tuple(pair)==audit.sequence(ARMS,i),"Wrong launch order")
        for arm,sample in pair.items():
            check_launch(sample,arm,batch,w,audit.sequence(INPUTS,i),steps,signatures)
    require(len({signatures[k] for k in INPUTS})==3,"Repeated inputs")
    same(doc["stats"],decision(rounds),"Paired statistics or decision")


def transcript(doc):
    rounds,stats = doc["rounds"],doc["stats"]
    n,w = doc["threads"],doc["weights"]
    rates = stats["paired_median"]
    lines = [f"Round {i+1}/{len(rounds)} "+" ".join(pair) for i,pair in enumerate(rounds)]
    lines += [f"All tested IDs and text matched. Usual time / rows time for {w} weights",
              f"Wall {rates['wall']:.3f}x ({stats['wins']}/{len(rounds)} wins), "
              f"after first token {rates['after_first']:.3f}x"]
    lines.extend(f"{k} input tokens, wall {rates[str(k)+'_wall']:.3f}x" for k in INPUTS)
    if stats["qualified"]:
        flags = f"--threads {n} --weights {w} --ctx 1024 --steps 32"
        lines += ["Try the same CPU allowance in a clean shell with your own prompts.",
                  f"Linux     LLMCPU_GRANITE_ROWS=1 python3 scripts/local.py granite-moe {flags}",
                  f'Windows   cmd.exe /d /c "set LLMCPU_GRANITE_ROWS=1&&python scripts/local.py granite-moe {flags}"']
    else:
        lines.append("Leave LLMCPU_GRANITE_ROWS unset. "+". ".join(stats["reasons"]))
    return ("\n".join(lines)+"\n").encode()


def validate(records,complete=False):
    require(set(records)<=set(LABELS) and (not complete or set(records)==set(LABELS)),"Missing or extra run")
    docs,signatures = {},dict(PROMPTS)
    for name in LABELS:
        if name in records:
            raw,log = records[name]
            doc = json.loads(raw,object_pairs_hook=unique)
            verify(name,doc,signatures)
            require(transcript(doc)==log,"Console changed for "+name)
            docs[name] = doc
    return docs


def render(docs):
    lines = ["# Granite row recommendations on one Linux VM","",
             "[How to repeat and interpret the check](README.md)",""]
    smoke = [f"[{n} workers, {w}](raw/{name}.json)" for name,(kind,n,w) in LABELS.items()
             if kind=="smoke" and name in docs]
    if smoke:
        lines += ["Compatibility checks passed for "+", ".join(smoke)+". "
                  "Their single-pair timings are excluded.",""]
    runs = {k:v for k,v in docs.items() if LABELS[k][0]=="pairs"}
    if not runs:
        lines += ["No six-pair reports have been imported."]
        return ("\n".join(lines)+"\n").encode()
    lines += ["Each row uses six matched pairs. Wall and after-first ratios divide usual time by "
              "rows time inside each pair. Values above one favor rows.","",
              "| Workers | Layout | Usual ms | Rows ms | Wall | Wins | After first | Usual first¹ | "
              "Rows first¹ | Recommendation |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    detail, decisions = [],[]
    for name,doc in runs.items():
        _,n,w = LABELS[name]
        stats = doc["stats"]
        v = stats["paired_median"]
        wall = [1000*median(totals(pair[arm])["wall"] for pair in doc["rounds"]) for arm in ARMS]
        def order(arm):
            x = stats["first"][arm]
            return f"{x['wall']:.4f} / {x['after_first']:.4f}"
        choice = "Try rows" if stats["qualified"] else "Keep usual"
        lines.append(f"| {n} | [{w}](raw/{name}.json) | {wall[0]:.1f} | {wall[1]:.1f} | "
                     f"{v['wall']:.4f} | {stats['wins']}/6 | {v['after_first']:.4f} | "
                     f"{order('usual')} | {order('rows')} | [{choice}](raw/{name}.log) |")
        cells = [f"{v[str(k)+'_wall']:.4f} / {v[str(k)+'_after_first']:.4f}" for k in INPUTS]
        detail.append(f"| {n} | {w} | "+" | ".join(cells)+f" | {v['first_token']:.4f} | "
                      f"{v['prompt']:.4f} | {v['generation']:.4f} | {stats['paired_mad']:.4f} |")
        if not stats["qualified"]:
            decisions.append(f"- {n} workers, {w} — "+". ".join(stats["reasons"])+".")
    lines += ["","¹ Each launch-order column shows wall / after-first ratios across three pairs. "
              "Milliseconds are separate medians of the summed request times for each arm. "
              "Ratios use paired medians.","",
              "## Breakdown by input length","",
              "Each prompt column shows wall / after-first ratios. First token uses the client clock. "
              "Prompt and generation use the server clocks. MAD is the median absolute deviation of "
              "the six wall ratios.","",
              "| Workers | Layout | 32 tokens | 128 tokens | 509 tokens | First token | Prompt | Generation | MAD |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",*detail]
    if decisions:
        lines += ["","## Reasons to keep the usual schedule","",*decisions]
    return ("\n".join(lines)+"\n").encode()


def read(paths):
    records = {}
    for path in paths:
        key = path.stem
        require(path.suffix==".json" and key in LABELS and key not in records,"Unexpected report "+path.name)
        records[key] = path.read_bytes(),path.with_suffix(".log").read_bytes()
    return records


def files(records):
    return {name+ext:data for name,record in records.items()
            for ext,data in zip((".json",".log"),record,strict=True)}


def output(records,complete):
    summary = render(validate(records,complete))
    blobs = {k:(HERE/k).read_bytes() for k in ("check.py","test_check.py","sources.sha256")}
    blobs.update({"raw/"+k:v for k,v in files(records).items()})
    blobs["summary.md"] = summary
    checks = "".join(f"{digest(blobs[k])}  {k}\n" for k in sorted(blobs))
    return {"summary.md":summary,"SHA256SUMS":checks.encode()}


def inputs(source,server):
    manifest = (ROOT/"results/desktop/granite-routing/two/model/rebuild/manifest.json").read_bytes()
    require(digest(manifest)=="691637fa22ef4441889c934430dbff1276966789e963d919d544e5ab739b71dd" and
            json.loads(manifest)["binaries"]["server"]==BINARY,"Different server rebuild")
    hashes = (HERE/"sources.sha256").read_bytes()
    require(digest(hashes)=="084b03ed9b10815e44630f96520907bb7db3d2c519e5a267c737a8b8dc8aa48b",
            "Source manifest changed")
    for line in hashes.decode().splitlines():
        expected,path = line.split("  ")
        if path=="scripts/audit_tune_workers.py":
            require(digest(Path(audit.__file__).read_bytes())==expected,"Different audit helper")
        if source is not None:
            require(digest((source/path).read_bytes())==expected,"Different source "+path)
    if server is not None:
        with server.open("rb") as f:
            require(file_digest(f,"sha256").hexdigest()==BINARY,"Different server executable")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--add",type=Path,nargs="+",help="Append original JSON files with adjacent console logs")
    p.add_argument("--complete",action="store_true",help="Require all three smoke and six full reports")
    p.add_argument("--source",type=Path,help="Compare measured scripts in a source tree")
    p.add_argument("--server",type=Path,help="Check the original Linux executable")
    a = p.parse_args()
    inputs(a.source,a.server)
    records = read(RAW.glob("*.json"))
    require({f.name for f in RAW.iterdir()}==set(files(records)),"Unexpected raw file set")
    def intact(result):
        require(all((HERE/k).read_bytes()==v for k,v in result.items()),"Summary or checksums changed")
    if records or any((HERE/f).exists() for f in ("SHA256SUMS","summary.md")):
        intact(output(records,a.complete and not a.add))
    if a.add:
        more = read(a.add)
        require(all(records.get(k,r)==r for k,r in more.items()),"Refusing to replace a captured run")
        merged = {**records,**more}
        result = output(merged,a.complete)
        for filename,data in files({k:r for k,r in more.items() if k not in records}).items():
            with (RAW/filename).open("xb") as out:
                out.write(data)
        for k,data in result.items():
            (HERE/k).write_bytes(data)
        records = read(RAW.glob("*.json"))
        require(records==merged,"Import round trip")
        intact(result)
    require(records,"No reports")
    print("Verified",len(records),"Granite confirmation reports and their console logs.")


if __name__=="__main__":
    main()
