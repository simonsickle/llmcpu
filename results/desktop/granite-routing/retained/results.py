"""Verify and import the four original retained-input runs and transcripts without a model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import coff
import study
from study import HERE,need,digest

RAW=HERE/"raw"
REFERENCES=study.PARENT.parent/"granite-routing/raw"
BUILD=study.load(HERE/"build.json")
# Map the measured bytes to the independently linked scheduler study's original controls.
CASES={
    "retained54-smoke-mapped":("fa9088bbcb2f091f23855da2a89176ad9e751c153fa94ae1f7a8fa37cbdba7bc",
                               "2059380c385b1994d9a72f9bf8ed7c0bbec9039936ba0648767d6c3464f71035"),
    "retained54-smoke-repack":("a4296df3c885d15f47ea4fdd5012b4bff5e08d1f6f2e92773a298a5b27451154",
                               "566dfd8589fdef2bf4441ef74d95f96e5c7745575aa5c011e950f90987c7a135"),
    "retained54-mapped":("73fada549d2befb85a927aa6fed7b10b7553c0cccc6cf69f69466fb989a1e7ac",
                         "dce4dc92dd4e9982dfe02102826ac88011259e898c413e81608b2264b4fc5c87"),
    "retained54-repack":("e128874adaf006508cfe07d690b3b13b34027c473f4c726216f25c1efd903684",
                         "5c57f82dc51ee6cd80444ef391d0feeb711b1371f23785bd4ce23b6be1291a21"),
}
# Guard against accidental replacement of a binary receipt even after a new run.
FIXED={"build.json":"4bc3ed25ee3792b1d4286c94122d767efbbf07e23272061ff5a9ed5364b00d94",
       "coff.json":"fa55792061087fe4bd9eddf44033d267a1ca2586d8d90754db3d74dd9311c5ed",
       "guard.log":"39ba215a47b1525a1451b3634fc3bd81df02ad512ad91b311ddb371268c2868e"}
FILES=(*BUILD["sources"]["files"],*FIXED,"coff.py","results.py","test_results.py","test_retained.py","README.md")


def same(x,y):
    return json.dumps(x,sort_keys=True,allow_nan=False)==json.dumps(y,sort_keys=True,allow_nan=False)


def guard_lines(info):
    rows=sum((4,5,6,7,8,12,16,64,160,176,336,342,352,512,672,688,1024,1027))
    first=["Verified link symbols, input files, archives and generated sources build/retained54",
           "Detected deliberate XMM6 clobber"]
    for name in ("guard","guard-win"):
        first.append(f"{name} {{}} retained Q6_K 864 guarded strips, {rows*4*2*6} exact scores against both references")
    declined="retained Q6_K declined with output untouched"
    first.append("guard-avx2 {} "+declined)
    for option in ("STOCK=1","AVX512=0","AVX512=256","VNNI=0","NO_PAIRS=1",
                   "NO_Q6_PAIR=1","Q6_RETAIN=0","Q6_RETAIN=01","Q6_RETAIN=1x","Q6_RETAIN="):
        key,value=option.split("=")
        first.append(f"guard {{'LLMCPU_{key}': '{value}'}} "+declined)
    first.append(f"build/retained54/fixed.obj: x86-64 COFF object file, not stripped, "
                 f"{len(info['sections'])} sections, symbol offset={hex(info['symbol_table'])}, "
                 f"{info['symbol_count']} symbols, 1st section name \".text\", 2nd section name \".data\"")
    return ("\n".join(first)+"\n").encode()


def check_native(obj=None):
    for name,h in {**FIXED,**BUILD["sources"]["files"]}.items():
        need(digest(HERE/name)==h,"Changed input "+name)
    for name in ("profile.cpp","experiment.py"):
        need(digest(study.PARENT/name)==study.PINS["results/desktop/q40-split/"+name],"Shared profiler")
    need(BUILD["sources"]["inputs"]==study.PINS and BUILD["model"]==study.MODEL,"Build provenance")
    c=study.load(HERE/"coff.json")
    codes=coff.unwind(bytes.fromhex(c["xdata"]),bytes.fromhex(c["pdata"]),c["sections"][".text"]["bytes"])
    need(codes==c["unwind"] and c["public"]==[study.NAME] and c["machine"]=="AMD64","COFF data")
    if obj is not None:
        need(same(coff.inspect(obj.read_bytes()),c),"Different COFF object")
    need(guard_lines(c)==(HERE/"guard.log").read_bytes(),"Guard transcript")


def console(doc):
    x,s=doc["run"],doc["summary"]
    return (f"{x['steps']} steps, repack {x['repack']} logits {x['logits_sha256']}\n"
            f"tokens/s {s['off']['tokens_s']} -> {s['on']['tokens_s']}\n"
            f"wall_ns {s['wall_ns']}\ncpu_ns {s['cpu_ns']}\n").encode()


def reference(name):
    p=REFERENCES/(name.replace("retained54-","decode54-")+".json")
    need(digest(p)==CASES[name][1],"Changed reference "+str(p))
    return study.load(p)


def check_report(name,doc,ref):
    short="-smoke-" in name
    n,p=(4,2) if short else (16,12)
    packed=name.endswith("-repack")
    need(set(doc)=={"meta","sha256","events","run","summary"} and
         same(doc["meta"],study.META) and same(doc["sha256"],BUILD),"Metadata or build")
    need(all(BUILD[key]==ref["sha256"][key] for key in ("archives","model")) and
         doc["events"]==ref["events"] and study.events(packed)<=set(doc["events"]),"Layout, ISA or libraries")
    x=doc["run"]
    need(set(x)==set("prompt greedy steps pairs poll repack context batch ubatch width "
                     "prompt_sha256 prefill_sha256 logits_sha256 samples".split()),"Run fields")
    need(same([x[z] for z in ("steps","pairs","poll","repack","context","batch","ubatch","width")],
              [n,p,50,packed,256,128,128,49155]),"Replay settings")
    for key in ("steps","repack","prompt","greedy","prefill_sha256","prompt_sha256","logits_sha256"):
        need(same(x[key],ref["run"][key]),"Cross-build mismatch in "+key)
    samples=x["samples"]
    need(len(samples)==2*p,"Pairs")
    for i,row in enumerate(samples):
        on=("ABBA","BAAB")[(i//4)%2][i%4]=="B"
        need(row["on"] is on and same([row[z] for z in ("worker_products","gates","taken")],
             [3*12*n,12*8*16*n,12*8*16*n if on else 0]),"Strip coverage or order")
        fields=("wall_ns","cpu_ns","runqueue_ns","voluntary","involuntary","minor","major")
        need(set(row)==set(fields)|{"on","worker_products","gates","taken"},"Sample keys")
        for key in fields:
            v=row[key]
            if key=="runqueue_ns" and v is None: continue
            need(type(v) is int and v>=int(key in ("cpu_ns","wall_ns")),"Invalid "+key)
    need(same(doc["summary"],study.old.summarize(samples,n)),"Recomputed statistics")


def verify(pairs,complete):
    need(pairs and set(pairs)<=set(CASES),"Missing or unknown label")
    if complete: need(set(pairs)==set(CASES),"Missing "+str(sorted(set(CASES)-set(pairs))))
    result={}
    for name,(expected,_) in CASES.items():
        if name not in pairs: continue
        raw,log=pairs[name]
        need(sha256(raw).hexdigest()==expected,"Changed report "+name)
        d=json.loads(raw,object_pairs_hook=study.old.unique)
        check_report(name,d,reference(name))
        need(log==console(d),"Changed console "+name)
        result[name]=d
    return result


def table(docs):
    lines=["# K=512 Granite comparisons","","A uses individual Q6_K dots. B keeps one activation in "
           "registers over 64 adjacent output rows in the same GGML task. The [method](README.md) "
           "describes the input history, counters, timings and independent references.",
           "","| Layout | Steps | A steps/s | B steps/s | Wall (wins) | CPU (wins) | A first | B first | "
           "Four calls (wins) | Paired MAD |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    checked=0
    for name,d in docs.items():
        x,s=d["run"],d["summary"]
        n,p=x["steps"],x["pairs"]
        checked+=(2*p+1)*n*x["width"]
        if n==4: continue
        w,c=s["wall_ns"],s["cpu_ns"]
        layout=name.split("-")[-1]
        lines.append(f"| [{layout}](raw/{name}.json) | {n} | {s['off']['tokens_s']:.2f} | "
                     f"{s['on']['tokens_s']:.2f} | {w['paired']:.4f}× ({w['wins']}/{p}) | "
                     f"{c['paired']:.4f}× ({c['wins']}/{p}) | {w['off_first']:.4f}× | "
                     f"{w['on_first']:.4f}× | {w['block_median']:.4f}× ({w['block_wins']}/{p//2}) | "
                     f"{w['paired_mad']:.4f} |")
    lines.extend(["","Each ratio is the median of A time divided by B time. Rates are separate medians. "
                  "A larger ratio favors B. MAD is the median absolute deviation of the paired wall ratios.",
                  "",f"Checked {checked:,} continuation scores in {len(docs)} reports against each first A pass. "
                  "This counts repeated comparisons in the B warm-up and both timed arms. The two four-step "
                  "checks contribute only to coverage.","",
                  "| Capture | Q6_K strip gates per trial | Rows in each B trial | Full continuation hash (prefix) "
                  "| Independent control |",
                  "|---|---:|---:|---|---|"])
    for name,d in docs.items():
        x=d["run"]
        count=1536*x["steps"]
        other=name.replace("retained54-","decode54-")
        lines.append(f"| [{name}](raw/{name}.json) | {count:,} | {count*64:,} | "
                     f"\x60{x['logits_sha256'][:16]}\x60 | [{other}](../raw/{other}.json) |")
    return ("\n".join(lines)+"\n").encode()


def outputs(pairs,complete=False):
    doc=table(verify(pairs,complete))
    sums={k:digest(HERE/k) for k in FILES}
    sums["table.md"]=sha256(doc).hexdigest()
    for name,pair in pairs.items():
        for suffix,content in zip((".json",".log"),pair,strict=True):
            sums[f"raw/{name}{suffix}"]=sha256(content).hexdigest()
    return {"table.md":doc,"SHA256SUMS":"".join(f"{sums[k]}  {k}\n" for k in sorted(sums)).encode()}


def pair(path):
    need(path.suffix==".json" and path.stem in CASES,"Unexpected record "+path.name)
    return path.read_bytes(),path.with_suffix(".log").read_bytes()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complete",action="store_true",help="Require all four original captures")
    p.add_argument("--add",type=Path,nargs="+",help="Add recorded JSON files with matching transcripts")
    p.add_argument("--coff",type=Path,help="Also compare the locally assembled Windows object")
    a=p.parse_args()
    check_native(a.coff)
    saved={path.stem:pair(path) for path in RAW.glob("*.json")}
    if RAW.exists(): need(len(list(RAW.iterdir()))==len(saved)*2,"Unexpected raw file")
    if saved or (HERE/"SHA256SUMS").exists():
        for name,data in outputs(saved).items():
            need((HERE/name).read_bytes()==data,"Changed archive "+name)
    updated=dict(saved)
    for path in a.add or ():
        content=pair(path)
        need(updated.setdefault(path.stem,content)==content,"Cannot replace "+path.name)
    artifacts=outputs(updated,a.complete)
    if a.add:
        RAW.mkdir(exist_ok=True)
        for name in updated.keys()-saved.keys():
            for suffix,content in zip((".json",".log"),updated[name],strict=True):
                with (RAW/(name+suffix)).open("xb") as out: out.write(content)
        for name,data in artifacts.items(): (HERE/name).write_bytes(data)
    for name,data in artifacts.items():
        need((HERE/name).read_bytes()==data,"Derived data "+name)
    print(f"Verified {len(updated)}/4 reports, transcripts, independent controls, ABI and COFF evidence")


if __name__=="__main__":
    main()
