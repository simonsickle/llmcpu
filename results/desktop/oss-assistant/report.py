"""Audit the six-prompt control and regenerate the research tables offline."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import capture
from capture import require
import integrated
import screen

PUBLIC={
    "database":"2e0adadd1e122aa3041e7c766383e3786230f81ce1136b75581e740cb6320651",
    "merge":"cd048e6982575c8e8382682e3e92773e7860f03bb96c182251c112ed62328910",
}


def controls(data,assistant):
    doc=json.loads(data)
    capture.verify(doc)
    for r in doc["requests"]:
        if r["key"] in PUBLIC:
            require(r["input_sha256"]==PUBLIC[r["key"]],"Public prompt changed")
    log=json.loads(assistant)
    screen.validate(data,log)
    return doc,log


def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in
                     [head,["---"]+["---:"]*(len(head)-1),*rows])


def screen_tables(data,log,doc):
    rows=[]
    abstentions=[]
    for r,record in zip(doc["requests"],log["runs"],strict=True):
        y=r["output"]
        steps=record["steps"]
        events=screen.score(y,steps,"one-gap3")
        offers=sum(len(e["proposal"]) for e in events)
        hits=sum(e["match"] for e in events)
        active=[s for s in steps if s["roll"]]
        compatible=[s for s in active if s["roll"][0]["proposal"]]
        missing=[s for s in steps if not s["roll"]]
        if missing:
            require(steps[len(active):]==missing and all(not s["base"] for s in missing),
                    "Unexpected decline pattern")
            abstentions.append(f"{r['key']} from ID {missing[0]['id']} ({len(missing)} positions)")
        rows.append([r["key"],r["role"],len(r["prompt"]),len(y),len(active),len(compatible),offers,
                     hits,len(events),r["output_sha256"][:12]])
    out=["## Assistant screening",table(
        ["Prompt","Set","Input","Output","Drafted","Bridged","Offered","Matched","Target calls","ID hash"],rows),
        "Drafted and bridged count the first prediction at every teacher-forced position, including positions "
        "the live policy would skip. Offered through target calls use the primary one-gap3 policy and advance "
        "past matched tokens. Output hashes cover all delivered IDs. The first output comes from the prompt.",
        f"Loading the assistant plus the target vocabulary took {log['setup_us']/1e6:.3f} s in this process. "
        f"Peak RSS was {log['peak_kib']/1024:.1f} MiB. Across the six requests, recording up to three steps and "
        f"exchanging the replies took {sum(r['wall_us'] for r in log['runs'])/1e6:.3f} s."]
    if abstentions:
        out.append("The ASCII bridge stopped proposing early for "+" and ".join(abstentions)+
                   ". Those positions stay in the totals. A high acceptance rate on the remaining "
                   "offers can coexist with low coverage.")
    prediction=sum(r["timing"]["predicted_ms"] for r in doc["requests"])
    out.append(f"The standalone HTTP control took {doc['setup_s']:.3f} s to become ready. "
               f"Across six requests, its own prediction timer recorded {prediction/1000:.3f} s. "
               "These control timings include a first encounter with the weights. The separate live "
               "comparison uses warmed contexts and pretokenized IDs.")
    out.append(table(["Control","First ID s","Reply s","Server decode s","First draft ms"],
                     [[r["key"],f"{r['timing']['ttft_s']:.3f}",f"{r['timing']['wall_s']:.3f}",
                       f"{r['timing']['predicted_ms']/1000:.3f}",
                       f"{s['steps'][0]['roll'][0]['us']/1000:.1f}" if s["steps"][0]["roll"] else "—"]
                      for r,s in zip(doc["requests"],log["runs"],strict=True)]))
    out.append("First draft includes assistant prefill through the first proposal decision. "
               "The independent control used no assistant. The two sets of times were collected "
               "in separate processes.")
    lines=[]
    for role in ("dev","prose","code","all"):
        for policy in screen.POLICIES:
            r=screen.summary(data,log,role,policy)
            h,o,n=r["hits"],r["offers"],r["anchors"]
            calls=sum(r["batches"].values())
            pct=100*h/o if o else None
            limit=r["break_even_extra_per_offer"]
            lines.append([role,policy,n,f"{h}/{o}",f"{pct:.1f}%" if o else "—",
                          "/".join(str(r["batches"].get(i,0)) for i in range(1,5)),
                          f"{r['assistant_us']/1000:.1f}",f"{n/calls:.3f}×",
                          f"{100*limit:.1f}%" if limit is not None else "—"])
    out.extend([table(["Set","Policy","Steps","Hits / offers","Hit rate","Calls 1/2/3/4","Draft ms",
                       "Calls ratio","Extra cost limit"],lines),
                "The call ratio divides baseline singleton calls by simulated target calls. "
                "Different widths have different costs. The last column estimates how much extra work "
                "the target can afford per proposal, as a share of a singleton, before losing time. "
                "It uses the control server prediction time and a teacher-forced estimate of assistant work, "
                "including positions a live controller could skip. The [protocol](protocol.md) gives the formula. "
                "Neither column measures speedup."])
    return out


def proof_tables(proof,counts):
    rows=[]
    for r in proof["runs"]:
        if r["mode"]!="G":
            continue
        groups=r["groups"]
        hits=sum(g["accept"] for g in groups)
        offered=sum(len(g["guess"]) for g in groups)
        scored=1+sum(len(g["rows"]) for g in groups)
        rows.append([r["key"],len(groups)+1+hits,scored,offered,hits,offered-hits,
                     sum(g["accept"]<len(g["guess"]) for g in groups)])
    return ["## Live verification",
            f"Policy {proof['policy']} preserved all **{counts['outputs']:,} delivered IDs**. "
            f"The singleton and grouped branches agreed on {counts['rows']:,} FP32 score vectors "
            f"({counts['rows']*201088:,} values per branch), including rejected histories. "
            f"The direct control matched every committed score vector. "
            f"The runtime confirmed {counts['groups']:,} grouped calls in execution order.",
            table(["Prompt","Delivered","Scored","Offered","Accepted","Discarded","Rollbacks"],rows),
            "The child generated from prompt IDs and output length alone. Only a token selected from "
            "the target's own scores could enter the answer. A rejected guess and every later guess in "
            "the same group were removed from the target cache."]


def decompose(d,g):
    # Align by output position rather than by call number. The sums telescope
    # even when several consecutive provisional tokens match.
    direct=d["groups"]
    parts=Counter()
    pos=0
    for call in g["groups"]:
        n=call["accept"]
        extra=call["target_us"]-direct[pos]["target_us"]
        parts["group" if call["guess"] else "singleton"]+=extra
        parts["saved"]+=sum(s["target_us"] for s in direct[pos+1:pos+1+n])
        parts["draft"]+=call["draft_us"]
        pos+=1+n
    require(pos==len(direct),"Direct baseline coverage")
    parts["draft"]+=g["draft_reset_us"]
    parts["net"]=d["total_us"]-d["ttft_us"]-(g["total_us"]-g["ttft_us"])
    parts["residual"]=parts["saved"]-parts["group"]-parts["singleton"]-parts["draft"]-parts["net"]
    return parts


def timed_tables(log,counts):
    traces={(r["pass"],r["key"],r["mode"]):r for r in log["runs"]}
    paired=[]
    account=[]
    ratios=[]
    for idx in (1,2):
        by_arm={mode:[traces[idx,key,mode] for key in log["keys"]] for mode in "DG"}
        total={}
        for arm in integrated.PHASES["time"][idx]:
            records=by_arm[arm]
            first=sum(r["ttft_us"] for r in records)
            answer=sum(r["total_us"] for r in records)
            tail=answer-first
            total[arm]=tail,answer
            faults=[sum(r["faults"][i] for r in records) for i in (0,1)]
            paired.append([idx,arm,f"{first/1e6:.3f}",f"{tail/1e6:.3f}",f"{answer/1e6:.3f}",
                           f"{(counts['outputs']-len(records))*1e6/tail:.2f}",*faults])
        ratios.append([a/b for a,b in zip(total["D"],total["G"],strict=True)])
        parts=Counter()
        for d,g in zip(by_arm["D"],by_arm["G"],strict=True):
            parts.update(decompose(d,g))
        account.append([idx,*[f"{parts[k]/1000:+.1f}" for k in
                              ("saved","group","singleton","draft","residual","net")]])
    cases=[]
    for key in log["keys"]:
        t=[]
        for idx in (1,2):
            d,g=(traces[idx,key,m] for m in "DG")
            times=[r["total_us"]-r["ttft_us"] for r in (d,g)]
            t.extend([*(f"{v/1e6:.3f}" for v in times),f"{times[0]/times[1]:.3f}×"])
        cases.append([key,*t])
    after=[r[0] for r in ratios]
    whole=[r[1] for r in ratios]
    peak=max(r["peak_kib"] for r in log["runs"])
    return ["## Integrated timing",
            f"After warm-up, direct time divided by assisted time after the first token was "
            f"**{after[0]:.3f}× and {after[1]:.3f}×**. For complete replies it was "
            f"**{whole[0]:.3f}× and {whole[1]:.3f}×**. A ratio below 1 means the assistant "
            "took longer. The two passes share one process. These are exploratory local measurements.",
            table(["Pass","Arm","First token s","Decode s","Total s","Decode IDs/s","Minor faults","Major faults"],
                  paired),
            "Each row sums the selected requests in one pass. D generates directly. G includes all "
            "assistant decisions and grouped target checks. For each prompt D ran first in pass one, "
            "G first in pass two. Throughput counts only tokens after the first. The measured interval "
            "starts with pretokenized IDs and ends at generation completion. It excludes HTTP and JSON delivery.",
            table(["Prompt","D1 s","G1 s","Ratio 1","D2 s","G2 s","Ratio 2"],cases),
            "Per-prompt times above cover decoding after the first token.",
            table(["Pass","Avoided ms","Group Δ ms","Singleton Δ ms","Draft ms","Other Δ ms","Net saved ms"],account),
            "This accounting aligns calls at the same delivered token index. Avoided time is what "
            "direct decoding spent on the extra positions covered by hits. Group and singleton deltas "
            "are measured target times minus direct times at the corresponding anchor. Subtract those "
            "deltas, all draft time and the residual bookkeeping difference from avoided time to get net "
            "decode time saved. The terms include measurement noise and changing file residency.",
            f"Context and model initialization took {log['target_us']/1e6:.3f} s for GPT-OSS and "
            f"{log['assistant_us']/1e6:.3f} s for SmolLM2. Total setup was {log['setup_us']/1e6:.3f} s. "
            f"Shared process peak RSS reached {peak/1024:.1f} MiB including warm-up. Both models "
            "remained mapped in both arms. This experiment does not isolate cold-start memory overhead."]


def build(folder):
    paths={key:folder/f"{key}.json" for key in ("control","screen","proof","time")}
    data=paths["control"].read_bytes()
    assistant=paths["screen"].read_bytes()
    doc,log=controls(data,assistant)
    out=["# SmolLM2 proposals for GPT-OSS 20B on CPU",
         "This experiment uses a small model to suggest text for a much larger model with a different "
         "vocabulary. The [protocol](protocol.md) explains the byte bridge, acceptance rule, full-score "
         "checks and reproduction commands. Six short raw prompts test prose and Python continuations on "
         "three Linux CPU workers with AVX-512 VNNI. No GPU was timed."]
    chosen=screen.summary(data,log,"all","one-gap3")
    out.append(f"The primary policy matched **{chosen['hits']} of {chosen['offers']} offered IDs**. "
               f"Replay reduced the number of post-prompt target calls from {chosen['anchors']} "
               f"to {sum(chosen['batches'].values())}. Some calls now scored two columns. "
               "The extra column and assistant both cost CPU time.")
    require(paths["proof"].exists() or not paths["time"].exists(),"Missing proof")
    if paths["proof"].exists():
        proof=paths["proof"].read_bytes()
        record=json.loads(proof)
        counts=integrated.audit(data,assistant,record)
        if paths["time"].exists():
            timing=json.loads(paths["time"].read_bytes())
            require(integrated.audit(data,assistant,timing,proof)==counts,"Changed timing workload")
            out+=timed_tables(timing,counts)
        else:
            out.append("This record contains a correctness test only. Integrated timings remain unmeasured.")
        out+=proof_tables(record,counts)
    else:
        out.append("This is an offline acceptance screen. The assistant's predicted IDs never entered "
                   "a live target request in this measurement. No integrated speed claim is made.")
    out+=screen_tables(data,log,doc)
    out+=["## Evidence",table(["Raw file","SHA-256"],
            [[f"[{path.name}](raw/{path.name})",sha256(path.read_bytes()).hexdigest()]
             for path in paths.values() if path.exists()]),
          "From the repository root, the saved results can be checked with Python 3.11 or newer "
          "without loading either model.",
          "~~~sh\npython3 -BS results/desktop/oss-assistant/test_protocol.py\n"
          "python3 -BS results/desktop/oss-assistant/report.py --check\n~~~"]
    return "\n\n".join(out)+"\n"


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=root/"raw")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--check",action="store_true")
    g.add_argument("--out",type=Path)
    a=p.parse_args()
    report=build(a.raw)
    if a.check:
        require((root/"README.md").read_text()==report,"Stale report")
        print("Reproduced research report")
    elif a.out:
        with a.out.open("x") as f:
            f.write(report)
    else:
        print(report,end="")
