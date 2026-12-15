"""Offline verification of the synthetic staff-directory reports. Standard library only."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parent
MODELS = {"qwen3-0.6b":"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
          "qwen2.5-1.5b":"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"}
BUILDS = {"85df369757636bb1d66ec938396324f6f347bb1eed3a9604d8a5eefa2c817ecd":"ids",
          "4b9ed4290036b9f5eb575ae6b0516a16c1a626872f1cd03f2d43da86cd166275":"native-batch-view",
          "66773c18ee2e078b578e8d738472ea07b2d67d420460491b41c6b8fff32ca735":"both"}
FIELDS = ("Name","City","Team","Desk")
ARMS = ("direct","cache","schema","combined")
BASE_KEYS = ("field","input_sha256","inputs","capacity","output_sha256","text_sha256","generated","finish","answer_ok")
LAYOUT = dict(threads=3,mask="0x15",strict=False,min_tokens=2,expert_rows=0,expert_strip=0,matrix_rows=0)
Q3_INPUTS = ("b749662c348c3fd783a0e09a6fe2c0fac7067f134341ee43f4efcd155a3f7192",
             "1675fc5531b2805bdb564343118b5bf8f907d910371555aba41bfa0927432e05",
             "4274a44d5a472a813080bdb445e2d32df88c82c577d8b94ff0384a373951fb1b",
             "9c49aa587bd631238f50cdaa0e49b511bdf6f01629378df51c02fadc8ca98bde")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj)==len(pairs), "Duplicate JSON key")
    return obj


def load(path):
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(items):
    return sha(json.dumps(items,separators=(",",":")).encode())


def valid(s):
    return isinstance(s,str) and re.fullmatch("[0-9a-f]{64}",s)


def score_trace(x,source,archive):
    """Recover decisions from the actual output positions, ignoring rejected continuations."""
    s=x["scores"]
    require(s["source"]==source and s["vocab"]==151936, "Score probe or vocabulary")
    views=s["native_views"] if source=="both" else s["graphs"]
    setup=x["preparation_ids"]
    all_rows, used, ids, widths = [],[],[],[]
    accepted=0
    for i,g in enumerate(views):
        initial=i==0 and setup==1
        prompt=i<=setup
        n= x["cut"] if initial else x["prompt_n"] if prompt else g["n"]
        first=0 if initial else x["cache_n"] if prompt else x["inputs"]+len(ids)-1
        out=1 if prompt else n
        require((g["start"],g["n"],g["outputs"],g["prompt"])==(first,n,out,prompt) and
                0<n<2048 and (prompt or n<=16), "View shape, prompt or rollback")
        sent=g["delivered"]
        require(len(g["rows"])==out and 1<=len(sent)<=out, "Missing outputs")
        if "unused_columns" in g:
            require(g["unused_columns"]==list(range(len(sent),out)), "Unconsumed branch")
        if not prompt and n>1:
            widths.append(n)
            accepted+=len(sent)-1
        for j,r in enumerate(g["rows"]):
            pos=first+n-out+j
            require(pos==r["position"] and valid(r["sha256"]), "Position or score digest")
            all_rows.append((pos,r["sha256"]))
            if not initial and j<len(sent):
                require(pos+1==x["inputs"]+len(ids), "Decision on the wrong history")
                used.append(r["sha256"])
                ids.append(sent[j])
    require(ids==x["ids"] and widths==x["verified_batches"] and accepted==x["accepted"], "Target decisions")
    total=len(all_rows)-setup
    require(total-len(ids)==x["offered"]-accepted, "Rejected columns")
    if archive:
        require((s["observed_accepts"],s["input_rows_scored"],s["unconsumed"])==
                (accepted,total,total-len(ids)), "Score totals")
        logical=[x["prompt_n"]]
        pre=[x["cut"]] if setup else []
        if source=="native-batch-view":
            require((s["prompt_groups"],s["prefix_groups"])==(logical,pre),"Logical grouping")
        else:
            require(sum(s["prompt_groups"])==x["prompt_n"] and sum(s["prefix_groups"])==sum(pre),
                    "Actual microbatch coverage")
    graphs=s["graphs"]
    if source=="both":
        # Only the context probe sees the optional two-zero-token startup probe.
        extra=int(not graphs[0]["delivered"] and graphs[0]["n"]==2 and graphs[0]["outputs"]==1)
        if extra:
            require(graphs[0]["start"]==0 and graphs[0]["input_sha256"]==sha(bytes(8)), "Startup graph")
        context=[]
        batches=[]
        for g in graphs[extra:]:
            require(valid(g["input_sha256"]) and g["outputs"]==len(g["rows"]), "Context digest")
            if g["outputs"]==g["n"]:
                raw_tokens=[r["token"] for r in g["rows"]]
                require(sha(struct.pack("<"+"i"*len(raw_tokens),*raw_tokens))==g["input_sha256"],
                        "Speculative input token digest")
            for j,r in enumerate(g["rows"]):
                require(r["position"]==g["start"]+g["n"]-g["outputs"]+j and
                        all(type(r[k]) is int and 0<=r[k]<s["vocab"] for k in ("token","raw_top","raw_second"))
                        and r["raw_top"]!=r["raw_second"] and math.isfinite(r["top_score"]) and
                        math.isfinite(r["second_score"]) and r["top_score"]>=r["second_score"],"Raw top scores")
                context.append((r["position"],r["sha256"]))
            if g["delivered"]:
                batches.append(g["delivered"])
        require(context==all_rows and batches==[g["delivered"] for g in views], "Score hooks disagree")
    if archive:
        events=[dict(graph=i,column=j,sha256=g["rows"][j]["sha256"])
                for i,g in enumerate(graphs) for j in range(len(g["delivered"]))][setup:]
        require(events==s["decisions"] and [r["sha256"] for r in events]==used,"Decision attribution")
    return used


def verify_draft(x,model):
    draft=x["arm"] in ("combined","schema")
    events=x["verification"]
    head="llmcpu checked grammar head "+model
    order="llmcpu verification order 15"
    require(events.count(head)==int(draft) and (not x["offered"] or order in events) and
            (draft or not x["offered"]),"Checked head or stable order")
    it=iter(e for e in events if e not in (head,order))
    sources=0
    for width in x["verified_batches"]:
        e=next(it,"")
        if e.startswith("llmcpu schema source "):
            sources+=1
            before=e
            e=next(it,"")
            require(before.replace("source","draft")==e, "Source and draft disagree")
        m=re.fullmatch("llmcpu schema draft ([1-9]|1[0-5])",e)
        require(m and 2<=width<=1+int(m[1]) and next(it,"")==f"llmcpu verified batch {width}",
                "Missing or wrong verification width")
    require(next(it,None) is None and sources==x["source_extensions"] and
            sum(w-1 for w in x["verified_batches"])==x["offered"] and
            0<=x["accepted"]<=min(x["offered"],x["generated"]), "Proposal accounting")


def check_row(r,x,label,i,expected,source,archive):
    arm=label if label in ARMS else "direct" if label in ("u256-direct","reference") else "cache"
    require(x["complete"] is True and x["label"]==label and x["arm"]==arm and x["field"]==FIELDS[i],"Arm")
    require(x["capacity"]==2048 and 0<x["prompt_n"] and x["inputs"]==x["prompt_n"]+x["cache_n"] and
            x["inputs"]+x["generated"]<=2048 and 0<x["generated"]==len(x["ids"])<=256 and
            all(type(v) is int and 0<=v<151936 for v in x["ids"]), "Slot or output length")
    require(valid(x["input_sha256"]) and valid(x["text_sha256"]) and digest(x["ids"])==x["output_sha256"] and
            x["finish"] in ("stop","length"),"Answer digest")
    if r["model"]=="qwen3-0.6b" and r["rows"]==12 and i<2:
        require(x["input_sha256"]==("e4cf155f747f31b96716bdec5475fda9e193f4cf43a98a5b9e3268fe3fc40ad5",
                                     "a45054e3c8be25972b72430f8edf4f7c22ade554abc16f0818e351ca950b0700")[i],
                "Changed short prompt")
    if r["model"]=="qwen3-0.6b" and r["rows"]==24:
        require(x["input_sha256"]==Q3_INPUTS[i],"Changed synthetic prompt")
    ok=x["finish"]=="stop" and x["answer_sha256"]==digest(expected)
    require(x["expected_sha256"]==digest(expected) and x["answer_ok"] is ok and
            (x["answer_sha256"] is None or valid(x["answer_sha256"])), "Incorrect grade")
    require(x["kernels"] and all(re.fullmatch(r"llmcpu [A-Za-z0-9_ -]+ (stock|AVX2-FMA|AVX-VNNI|AVX-512 VNNI)",k)
                                 for k in x["kernels"]), "Kernel evidence")
    if archive:
        require(x["faults"]==([] if ok else ["wrong ordered values or non-stop"]),
                "Additional failed check")
    cp=x["checkpoint"]
    setup=x["preparation_ids"]
    if arm not in ("cache","combined") or label=="empty":
        require(not setup and cp is None and not x["cache_n"] and x["prefix_sha256"] is None, "Fresh control")
    else:
        align=x["alignment"]
        require(align in (1,32,64,128,256) and x["cut"]==x["common"]//align*align and
                0<x["cut"]<=x["common"]<x["inputs"] and valid(x["prefix_sha256"]) and
                x["cache_n"]==(0 if label=="reset" else x["cut"]),"Cache boundary")
        if label=="ram":
            require(cp is None and setup==1,"RAM probe")
        else:
            restore=i>0 or label=="restored"
            require(cp["restored"] is restore and cp["bytes"]>0 and cp["tokens"]==x["cut"] and
                    setup==int(not restore), "Save or restore")
    verify_draft(x,r["model"])
    require(("scores" in x)==(source!="ids"),"Missing or unexpected score trace")
    return score_trace(x,source,archive) if source!="ids" else None


def compare(a,b,x,y):
    end=min(len(a["ids"]),len(b["ids"]))
    diff=next((i for i in range(end) if a["ids"][i]!=b["ids"][i]),
              end if a["generated"]!=b["generated"] else None)
    faults=[k for k in BASE_KEYS if a[k]!=b[k]]
    result=dict(exact=not faults and diff is None,differences=faults,first_different_id=diff)
    if diff is not None:
        result["id_pair"]=[z["ids"][diff] if diff<len(z["ids"]) else None for z in (a,b)]
    if x is not None:
        # The first different decision still has a shared causal past.
        limit=end if diff is None else min(end,diff+1)
        bad=[i for i in range(limit) if x[i]!=y[i]]
        result.update(score_positions=limit,score_columns=limit*151936,different_score_rows=len(bad),
                      first_different_score=bad[0] if bad else None)
        result["exact"] &= not bad
    return result


def audit(r):
    archive="format" not in r
    require(archive or r["format"]=="staff-native-1","Unknown report format")
    model=r["model"]
    require(model in MODELS and MODELS[model]==r["model_sha256"] and valid(r["server_sha256"]),
            "Unidentified model or executable")
    first_row=next(iter(r["groups"][0]["arms"].values()))
    source=BUILDS[r["server_sha256"]] if archive else first_row["scores"]["source"]
    require(source in ("ids","native-batch-view","both") and r["scores_requested"] is (source!="ids") and
            (archive or source!="ids"),"Missing score evidence")
    require((r["ctx"],r["steps"],r["weights"],r["threads"],r["mask"],r["batch"])==
            (2048,256,"mapped",3,"0x15",LAYOUT),"Inference settings")
    study,size=r["study"],r["rows"]
    require(study in ("aligned","original","cuts","slots") and size in (12,24) and
            tuple(r["fields"]) in (FIELDS,("Name",)) and
            [g["field"] for g in r["groups"]]==r["fields"],"Workload")
    directory=[r.split(";") for r in (ROOT/"staff.csv").read_text(encoding="utf-8").splitlines()]
    require(tuple(directory[0])==FIELDS and len(directory)==25 and all(len(row)==4 for row in directory),"Fixture")
    summary=[]
    faults=[]
    shapes={}
    for i,g in enumerate(r["groups"]):
        field=g["field"]
        expected=[x[i] for x in directory[1:size+1]]
        arms=g["arms"]
        order=[ARMS[int(j)] for j in ("0132","1203","2310","3021")[i]]
        if study=="slots":
            order=["direct","empty","ram","cache","restored","reset"]
        elif study=="cuts":
            order=["direct","cache","cut32","cut64","cut128","cut256","u256-direct","u256-cache","u256-cut256"]
            if archive:
                require(g["same_cut"]=={"cut256":"cut128"},"Unexplained skipped cut")
                order.remove("cut256")
        elif "reference" in arms:
            order.insert(0,"reference")
        require(list(arms)==order,"Launch order or missing arm")
        rows={}
        by_id={}
        for label,x in arms.items():
            if study in ("aligned","original") and label!="reference":
                require(x["alignment"]==(128 if study=="aligned" else 1),"Unexpected alignment")
            if label.startswith("cut"):
                require(x["alignment"]==int(label[3:]),"Mislabeled cut")
            require(x["ubatch_size"]==(256 if label.startswith("u256") or
                    ("reference" in arms and label!="reference") else None),"Wrong microbatch")
            rows[label]=check_row(r,x,label,i,expected,source,archive)
            by_id.setdefault(x["output_sha256"],[]).append(label)
            if x["checkpoint"]:
                state=x["cut"],x["prefix_sha256"],x["checkpoint"]["bytes"]
                key="cache" if label=="restored" else label
                require(shapes.setdefault(key,state)==state,"Changed saved shape across queries")
        require(len({(x["input_sha256"],x["inputs"]) for x in arms.values()})==1,"Prompt changed across arms")
        if "combined" in arms:
            require(arms["combined"]["prefix_sha256"]==arms["cache"]["prefix_sha256"],"Different stored prompts")
        comparisons={a+" / "+b:compare(arms[a],arms[b],rows[a],rows[b]) for a,b in combinations(arms,2)}
        if archive:
            require(comparisons==g["comparisons"] and list(by_id.values())==g["output_groups"],
                    "Recorded conclusions disagree with rows")
        correct=sum(x["answer_ok"] for x in arms.values())
        ids=len(by_id)==1
        text=len({(x["finish"],x["text_sha256"]) for x in arms.values()})==1
        raw=None if source=="ids" else len({tuple(z) for z in rows.values()})==1
        passed=correct==len(arms) and ids and text and raw is not False
        if not passed:
            faults.append(field+": exact gate failed")
        status="unmeasured" if raw is None else ("equal" if raw else "different")
        summary.append(dict(field=field,scores=status,ids=ids,text=text,correct=correct,arms=len(arms),
                            strict=passed,columns=len(arms["direct"]["ids"])*151936 if raw else None))
    require(r["strict_pass"] is (not faults) and (not archive or r["faults"]==faults),
            "Incorrect overall pass or fault list")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",type=Path,nargs="*",help="Individual reports exit nonzero on any strict failure")
    args=parser.parse_args()
    all_passed=True
    if not args.reports:
        manifest=load(ROOT/"manifest.json")
        require(sha((ROOT/"staff.csv").read_bytes())==manifest["fixture_sha256"],"Changed public fixture")
        files=sorted((ROOT/"runs").glob("*.json"))
        require(files and [p.name for p in files]==sorted(manifest["records"]),"Archive file set")
    for path in args.reports or files:
        r=load(path)
        if not args.reports:
            entry=manifest["records"][path.name]
            require(sha(path.read_bytes())==entry["sha256"] and entry["strict_pass"] is r["strict_pass"],
                    "Archive digest or expected result changed")
        outcomes=audit(r)
        for g in outcomes:
            print(path.name,g["field"],"scores",g["scores"],"IDs",g["ids"],"text",g["text"],
                  "answers",f"{g['correct']}/{g['arms']}","PASS" if g["strict"] else "FAIL")
        all_passed &= r["strict_pass"]
    if not args.reports:
        print("Archive integrity verified, including recorded failures.")
        return 0
    return 0 if all_passed else 1


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration, struct.error) as exc:
        print("Evidence validation failed", exc, file=sys.stderr)
        raise SystemExit(2)
