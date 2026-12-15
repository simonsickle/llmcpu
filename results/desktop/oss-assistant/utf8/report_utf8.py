"""Compare the two fixed assistant transcripts against the same GPT-OSS outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import capture
from capture import require
import report
import screen
import stage


def decision(s):
    return ([s[x] for x in ("id","old","keep","base")],
            [(r["token"],r["gap"],r["proposal"]) for r in s["roll"]])


def events(y,steps):
    groups=screen.score(y,steps,"one-gap3")
    return (sum(g["match"] for g in groups),sum(len(g["proposal"]) for g in groups))


def build(raw,record):
    data=(raw/"control.json").read_bytes()
    original=(raw/"screen.json").read_bytes()
    current=record.read_bytes()
    doc,old=report.controls(data,original)
    _,new=report.controls(data,current)
    require(old["exe_sha256"]!=new["exe_sha256"],"Expected a separate executable")
    require(stage.render((ROOT.parent/"draft.cpp").read_text()).count('#include "utf8.hpp"')==1,
            "Variant source no longer applies")
    common=total=0
    rows=[]
    for r,a,b in zip(doc["requests"],old["runs"],new["runs"],strict=True):
        active=0
        for x,y in zip(a["steps"],b["steps"],strict=True):
            require(y["roll"],"UTF-8 assistant abstention")
            if x["roll"]:
                active+=1
                require(decision(x)==decision(y),"Changed a shared prediction")
        common+=active
        total+=len(b["steps"])
        base=events(r["output"],a["steps"])
        extended=events(r["output"],b["steps"])
        rows.append([r["key"],active,len(b["steps"]),"%d/%d"%base,"%d/%d"%extended])
    tables=[]
    for p in screen.POLICIES:
        x,y=(screen.summary(data,l,"all",p) for l in (old,new))
        tables.append([p,*[f"{v['hits']}/{v['offers']}" for v in (x,y)],
                       *[sum(v["batches"].values()) for v in (x,y)]])
    primary=screen.summary(data,new,"all","one-gap3")
    sections=[
        "# UTF-8 coverage for the SmolLM2 assistant",
        f"The assistant attempted a prediction at all {total} recorded positions in this six-prompt "
        f"replay, recovering **{total-common} positions** skipped by the [ASCII screen](../README.md). "
        "The original target, prompts and greedy outputs stayed fixed. "
        "The wider character set was tried after inspecting the first screen, so the examples are reused.",
        report.table(["Prompt","ASCII steps","UTF-8 steps","ASCII hits / offers","UTF-8 hits / offers"],rows),
        f"At all {common} shared positions, both runs matched on the target ID, assistant cache lengths, "
        "all recorded greedy draft IDs, top-two margins to six decimal places and translated proposal IDs. "
        "This comparison omits the timers. Steps count teacher-forced histories. Hits and offers follow "
        "the one-gap3 policy, which skips positions covered by earlier matches.",
        report.table(["Policy","ASCII hits / offers","UTF-8 hits / offers","ASCII calls","UTF-8 calls"],tables),
        f"The primary UTF-8 policy matched **{primary['hits']} of {primary['offers']} offered IDs**. "
        f"It would need {sum(primary['batches'].values())} target calls after the prompt. "
        "The two screens ran at different times. Only the ASCII policy has the live grouped verification "
        "and warm timing evidence in the parent report. This follow-up measures proposal coverage and "
        "agreement with saved target decisions. It establishes no end-to-end speedup.",
        "## Method",
        "The assistant keeps committed bytes through a split Unicode character and waits for a complete "
        "prefix before retokenizing. A complete candidate must retain the original committed target IDs "
        "and round-trip to identical new bytes. Incomplete standalone assistant pieces end that rollout. "
        "Control or empty target pieces stop proposals on the request. No replacement characters, "
        "normalization or special token parsing are used. The small validator rejects overlong encodings, "
        "surrogates, values beyond U+10FFFF and most control characters. It accepts tabs, carriage "
        "returns and newlines. These raw prompts do not establish coverage across languages.",
        "## Reproduce",
        "From the repository root, run the following offline check with Python 3.11 or later.",
        "~~~bash\npython3 -BS results/desktop/oss-assistant/utf8/report_utf8.py --check\n~~~",
        "For a new model run, follow the [parent setup](../protocol.md) first. "
        "Use an empty build directory. The source generator copies the existing worker into a fresh "
        "location and substitutes only the byte handling.",
        "~~~bash\nset -eu\nd=results/desktop/oss-assistant\nb=build/oss-assistant-utf8\n"
        "mkdir \"$b\"\npython3 -BS \"$d/utf8/stage.py\" \"$b/source\"\n"
        "c++ -std=c++17 \"$d/utf8/check.cpp\" -o \"$b/check\"\n\"$b/check\"\n"
        "bash \"$b/source/build.sh\" \"$b/draft\"\n"
        "taskset -c 0,2,4 python3 -BuS \"$d/screen.py\" --control \"$d/raw/control.json\" "
        "--exe \"$b/draft\" --out \"$b/screen.json\"\n"
        "python3 -BS \"$d/utf8/report_utf8.py\" --record \"$b/screen.json\"\n~~~",
        report.table(["File","SHA-256"],[[f"[{name}]({path})",sha256(blob).hexdigest()]
                     for name,path,blob in (("Target","../raw/control.json",data),
                                            ("ASCII","../raw/screen.json",original),
                                            ("UTF-8","screen.json",current))])
    ]
    return "\n\n".join(sections)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=ROOT.parent/"raw")
    p.add_argument("--record",type=Path,default=ROOT/"screen.json")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    text=build(a.raw,a.record)
    if a.check:
        require((ROOT/"README.md").read_text()==text,"Stale report")
        print("Reproduced UTF-8 assistant screen")
    else:
        print(text,end="")
