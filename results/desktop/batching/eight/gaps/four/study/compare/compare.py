"""Compare one-slot reference outputs and same-history logit hashes across profiles."""
from argparse import ArgumentParser
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
STUDY=next(p for p in (HERE.parent,HERE.parent/"release") if (p/"captures.json").is_file())
sys.path.insert(0,str(STUDY))
import archive as ar
import audit
import work as w
from work import equal,need


def records(key,index,native):
    body,log=ar.contents(key)
    equal(ar.verify(key,body,log,native,ar.contents),index[key],"Changed capture "+key)
    doc=w.read(body)
    m=doc["meta"]
    ids=w.inputs(m,doc["inputs"])
    entry=next(e for e in doc["launches"] if e["arm"]=="solo" and e["ctx"]==512)
    _,all_rows=audit.scores(entry,m,"solo",512,ids)
    # The full proof already checks the eight probes and the shorter context.
    keep={}
    for phase,jobs in w.waves(512).items():
        for name,s,n,cap in jobs:
            if phase in ("warm","reset") and name!="warm-0": continue
            group=("probe" if phase=="warm" else "mask" if phase in w.MASKS else
                   "chat" if phase=="natural" else "boundary")
            row,vectors=all_rows[name]
            keep[name]=group,ids[name],row,vectors
    need(len(keep)==49 and len({tuple(x[1]) for x in keep.values()})==49,"Non-unique requests")
    return keep


def request(a,b):
    group,prompt,old,base=a
    other,next_prompt,new,alt=b
    equal([group,prompt],[other,next_prompt],"Different prompt history")
    x,y=old["tokens"],new["tokens"]
    need(len(x)==len(base) and len(y)==len(alt),"Missing score row")
    first=next((i for i,(p,q) in enumerate(zip(x,y)) if p!=q),None)
    if first is None and len(x)!=len(y): first=min(len(x),len(y))
    # The score for the first changed token still has exactly the same history.
    n=min(len(x),len(y),first+1 if first is not None else len(x))
    offset=len(prompt)-1
    changed=[i for i in range(n) if base[i]!=alt[i]]
    positions=[offset+i for i in changed]
    answer=first is not None or old.get("stop")!=new.get("stop") or old.get("text_sha256")!=new.get("text_sha256")
    result=dict(group=group,changed=answer,rows=n,changed_positions=positions,
                late=sum(offset+i>=256 for i in range(n)),late_changed=sum(p>=256 for p in positions))
    if answer:
        result["lengths"]=[len(x),len(y)]
        result["stops"]=[old.get("stop"),new.get("stop")]
        result["first_id_step"]=first
        result["ids"]=[t[first] if first is not None and first<len(t) else None for t in (x,y)]
        result["first_score_hashes"]=[base[changed[0]],alt[changed[0]]] if changed else []
        result["decision_hashes"]=[base[first],alt[first]] if first is not None and first<n else []
    return result


def compare(left,right):
    need(left.keys()==right.keys(),"Different workload")
    cases={k:request(a,right[k]) for k,a in left.items()}
    values=cases.values()
    return dict(rows=sum(r["rows"] for r in values),changed_rows=sum(len(r["changed_positions"]) for r in values),
                late=sum(r["late"] for r in values),late_changed=sum(r["late_changed"] for r in values),
                responses=sum(r["changed"] for r in values),cases=cases)


def pairs(index,native,model):
    results=[]
    for alias in w.MODELS:
        if model and alias!=model: continue
        data={(entry["weights"],entry["isa"]):k for k,entry in index.items()
              if entry["alias"]==alias and entry["kind"]=="scores"}
        tests=[(("repack",i),("mapped",i)) for i in w.ISAS]+[((a,"auto"),(a,"avx2")) for a in w.WEIGHTS]
        samples={}
        for a,b in tests:
            if a not in data or b not in data: continue
            for key in (a,b):
                if key not in samples: samples[key]=records(data[key],index,native)
            name=(f"{a[1]} · repack → mapped" if a[1]==b[1] else f"{a[0]} · auto → AVX2")
            results.append(dict(alias=alias,label=name,proofs=[data[a],data[b]],**compare(samples[a],samples[b])))
    need(results,"No matched profiles yet")
    return results


def render(results):
    lines=["# Where do the serial CPU references differ?","",
           "Within every included profile the [four-slot study](../summary.md) matched its one-slot "
           "reference on all output IDs and complete score-row digests. Here both sides use one slot. "
           "Each comparison changes only the weight layout or the selected CPU instruction set.","",
           "The 49 distinct inputs comprise one probe, 32 fixed requests on occupancy masks, eight "
           "boundary requests and eight natural chats. The 512-cell reference contains them all. "
           "The shorter context and repeated probes were verified separately and count only once here.","",
           "| Model | Profile change | Changed replies | Probe | Masks | Boundary | Chats | Changed FP32 rows / compared | At position 256+ |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        counts=[sum(c["changed"] for c in r["cases"].values() if c["group"]==g)
                for g in ("probe","mask","boundary","chat")]
        lines.append(f'| {r["alias"]} | {r["label"]} | {r["responses"]}/49 | {counts[0]}/1 | {counts[1]}/32 | '
                     f'{counts[2]}/8 | {counts[3]}/8 | {r["changed_rows"]}/{r["rows"]} | {r["late_changed"]}/{r["late"]} |')
    lines.extend(["","A changed FP32 row means the SHA-256 of the full vocabulary vector differs. "
                  "That tells us nothing about the size of the numerical change. Only rows with "
                  "identical prior token histories are compared, including the decision for the "
                  "first different ID. Later rows are excluded. The last column restricts that "
                  "comparison to zero-based context positions of 256 or more.","",
                  "## First different outputs","",
                  "The output step is zero-based within the reply. The score position counts from "
                  "the first prompt token. Arrows follow the profile order above. Fixed-length "
                  "requests ignore EOS. Chat lengths include the sampled EOS where present.",""])
    for r in results:
        if not r["responses"]: continue
        a,b=r["proofs"]
        lines.extend([f'### {r["alias"]} · {r["label"]}',"",
                      f"[First capture](../raw/{a}.json.gz) · [Second capture](../raw/{b}.json.gz)","",
                      "| Request | First changed score position | First changed ID step | IDs | Lengths | Stops |",
                      "|---|---:|---:|---|---|---|"])
        def val(x):
            return "–" if x is None else str(x)
        def arrow(pair):
            return " → ".join(val(x) for x in pair)
        for k,d in r["cases"].items():
            if not d["changed"]: continue
            pos=d["changed_positions"]
            first=pos[0] if pos else None
            stops=arrow(d["stops"]) if any(d["stops"]) else "fixed"
            lines.append(f'| {k} | {val(first)} | {val(d["first_id_step"])} | {arrow(d["ids"])} | '
                         f'{arrow(d["lengths"])} | {stops} |')
        lines.append("")
    if not any(r["responses"] for r in results):
        lines.extend(["All compared responses matched.",""])
    lines.extend(["A reply difference includes any changed generated ID. For chats it also includes "
                  "a different text digest or stop reason. This comparison does not rank answer quality.","",
                  "Run the following from the repository root with Python 3.11+. The JSON output "
                  "includes per-request changed positions and the first differing score hashes for changed answers.","",
                  "~~~sh","d=results/desktop/batching/eight/gaps/four/study/compare",
                  'python3 -BS "$d/test_compare.py"','python3 -BS "$d/compare.py" --check',
                  'python3 -BS "$d/compare.py" --json',"~~~"])
    return ("\n".join(lines)+"\n").encode()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,default=STUDY.parent)
    p.add_argument("--complete",action="store_true",help="Require all eight score profiles")
    p.add_argument("--model",choices=w.MODELS)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--check",action="store_true")
    g.add_argument("--json",action="store_true")
    args=p.parse_args()
    need(not (args.model and args.check),"Check the complete table")
    native=ar.native(args.native)
    index=w.read(ar.read(STUDY/"captures.json"))
    ar.verify_index(index)
    ar.coverage(index,args.complete,False)
    results=pairs(index,native,args.model)
    if args.check:
        need(render(results)==ar.read(HERE/"README.md"),"Changed comparison table")
        print("Verified",len(results),"matched profile comparisons")
    else:
        sys.stdout.buffer.write(w.encode(results)+b"\n" if args.json else render(results))


if __name__=="__main__":
    main()
