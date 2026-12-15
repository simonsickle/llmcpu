"""Audit the unmodified study records and reproduce the comparison tables without starting a server."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import audit
from audit import need,equal
from run import SOURCES

HERE=Path(__file__).resolve().parent
DESKTOP=HERE.parent.parent
SMOKE="5153a20b1257925f31ddaad5f5587360a5707365528c12c958c2a283ab6b96ac"
PRIOR={
    "q40-split/candidate.patch":"59fc50a100b28722c9a9bb026934b1a57f296d75c145131ebe1fd8b9d8cdebb1",
    "q40-split/large42-proof.json":"b39f384cea1a211be12c6ffd849ab088494205a1f977df567e3327f7bf4b2831",
    "q40-split/large42-128.json":"c68639989b6163d4c3ebd246755cf937349f195a0a9db3aae869484efad25bc1",
    "q40-split/p20.json":"a189d391b6874c61503417ea1e0205686a51dcb2e220c1a81851342681056491",
    "q40-prompts/request-qwen-avx2.json":"480b22a1a9967a6ded35e1e5ffda87ff1d53c556aae2b561ac21a9be3bc198f1",
}
NAMES={
    "ttft_ms":"First ID",
    "wall_ms":"Whole request",
    "prompt_ms":"Server prompt",
    "predicted_ms":"Server generation",
    "tail_ms":"Client tail",
    "setup_ms":"Setup",
}


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs(desktop):
    """Compare only identities and measurements common to the earlier experiments."""
    for name,expected in PRIOR.items():
        need(hash_file(desktop/name)==expected,"Changed reference "+name)
    ids=audit.load(desktop/"q40-prompts/request-qwen-avx2.json")
    need(ids["weights"]=="mapped" and ids["delivery_checked"] and ids["steps"]==16 and
         ids["sha256"]["model"]==audit.SHA["model"],"Reference layout or GGUF")
    for case in ("4","256"):
        audit.check_answer(case,ids["answers"][case])
    profiler=audit.load(desktop/"q40-split/p20.json")
    need(profiler["sha256"]["model"]==audit.SHA["model"] and not profiler["repack"] and
         profiler["cpus"]==[0,2,4] and profiler["exact_bytes_checked"],"Profiler identity")
    anchors={}
    for key in ("128","256"):
        trial=profiler["lengths"][key]
        need(trial["input_sha256"]==audit.INPUT[key] and trial["top"]==311 and trial["width"]==151936,
             "Profiled input or top ID")
        rows=trial["samples"]
        need(len(rows)==40 and [t["on"] for t in rows]==[False,True,True,False,True,False,False,True]*5,
             "Profiler order")
        ratios=[]
        for i in range(0,len(rows),2):
            pair={r["on"]:r["wall_ns"] for r in rows[i:i+2]}
            ratios.append(pair[False]/pair[True])
        stat=trial["summary"]["wall_ns"]
        equal([median(ratios),sum(v>1 for v in ratios),len(ratios)],
              [stat["paired"],stat["wins"],stat["pairs"]],"Profiler summary")
        anchors[key]=format_ratio(ratios)
    control=audit.load(desktop/"q40-split/large42-128.json")
    proof=audit.load(desktop/"q40-split/large42-proof.json")
    need(control["shards"]==proof["shards"]==[dict(bytes=1066227232,sha256=audit.SHA["model"])] and
         control["parity"]==proof["parity"] and not control["repack"] and
         proof["parity"]["logits"]==69_282_816 and len(control["rounds_ns"])==9 and
         control["benchmark_mask"]=="0x15","Different checker study")
    for phase,n in (("prompt",128),("decode",16)):
        ratios=[]
        for row in control["rounds_ns"]:
            rates={k:median(n*1e9/t for t in row[k][phase]) for k in ("avx512","avx512_no_q40_large")}
            ratios.append(rates["avx512"]/rates["avx512_no_q40_large"])
        need(round(median(ratios),4)==control[phase]["median_paired_avx512_over"]["avx512_no_q40_large"],
             "Fresh comparison summary")
        anchors[phase]=format_ratio(ratios)
    return anchors


def format_ratio(values):
    return f"{median(values):.3f}× ({sum(v>1 for v in values)}/{len(values)})"


def archive(directory,desktop):
    smoke,full=directory/"smoke.json",directory/"full.json"
    for p in smoke,full:
        need(p.is_file() and not p.is_symlink(),"Missing regular "+p.name)
    need(hash_file(smoke)==SMOKE,"Changed smoke check")
    need(hash_file(HERE/"sources.sha256")==SOURCES,"Different replay dependencies")
    prior=inputs(desktop)
    checks=audit.load(smoke)
    doc=audit.load(full)
    audit.verify(checks,1)
    audit.verify(doc,24)
    equal(checks["answers"],doc["answers"],"Changed answer after smoke")
    evidence=dict(model=audit.ALIAS,sha256=audit.SHA,reference_sha256=PRIOR,
                  files={"raw/"+p.name:dict(bytes=p.stat().st_size,sha256=hash_file(p)) for p in (smoke,full)},
                  sources_sha256=SOURCES,launches=dict(smoke=6,measured=len(doc["trials"])))
    return doc,prior,evidence


def table(columns,rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in
                     [columns,["---"]+["---:"]*(len(columns)-1),*rows])


def describe(x):
    return f"{x['paired']:.3f}× ({x['wins']}/{x['pairs']})"


def delays(x):
    return f"{x['medians']['off']:,.1f} → {x['medians']['on']:,.1f}"


def result_tables(doc):
    by_phase,orders=[],[]
    for key,label in NAMES.items():
        for n in audit.META["inputs"]:
            stat=doc["summary"][str(n)][key]
            by_phase.append([label,n,delays(stat),describe(stat),f"{stat['off_first']:.3f}×",
                             f"{stat['on_first']:.3f}×",
                             f"{stat['block_median']:.3f}× ({stat['block_wins']}/{stat['blocks']})"])
    # Retain all pairs. Compare the two complete six-block cycles, not arbitrary time cuts.
    for n in audit.META["inputs"]:
        rows=[r for r in doc["trials"] if r["input"]==n]
        for name in ("ttft_ms","wall_ms"):
            ratio=[]
            savings=[]
            for i in range(0,len(rows),2):
                pair={t["arm"]:t[name] for t in rows[i:i+2]}
                ratio.append(pair["off"]/pair["on"])
                savings.append(pair["off"]-pair["on"])
            mid=median(ratio)
            mad=median(abs(p-mid) for p in ratio)
            orders.append([NAMES[name],n,format_ratio(ratio[:12]),format_ratio(ratio[12:]),
                           f"{mad:.3f}",f"{min(ratio):.3f}–{max(ratio):.3f}",f"{median(savings):+,.1f}"])
    return (table(["Phase","Input IDs","A → B, ms","Paired (B wins)","A first","B first","Blocks (B wins)"],
                  by_phase),
            table(["Phase","Input IDs","First cycle","Second cycle","Ratio MAD","Range","Median ms saved"],orders))


def headline(doc):
    s=doc["summary"]
    return (f"With 128 and 256 input tokens, the median paired first-token speedups were **{describe(s['128']['ttft_ms'])}** "
            f"and **{describe(s['256']['ttft_ms'])}**. The corresponding whole-request ratios were "
            f"{describe(s['128']['wall_ms'])} and {describe(s['256']['wall_ms'])}. "
            f"The 15-token control used neither wide prompt kernel yet gave {describe(s['15']['ttft_ms'])} for the first token "
            f"and **{describe(s['15']['wall_ms'])} for the whole request**. "
            "That control exceeds both longer whole-request ratios, so this run cannot establish an end-to-end gain from splitting.")


def render(doc,prior):
    timed,cycles=result_tables(doc)
    return "\n\n".join([
        "# Mapped Qwen2.5 Q4_0 latency on a warm CPU server",
        headline(doc),
        "This experiment tests splitting the K=8,960 down projection on Qwen2.5 1.5B Q4_0. "
        "Both arms set `LLMCPU_AVX512=1`. A sets `LLMCPU_Q40_LARGE=0` for the usual kernel. "
        "B leaves it unset to permit the AVX-512 VNNI split kernel. "
        "Ratios are A time divided by B time. Above 1 favors B. A win means strictly less time for B. "
        "Each process ran one four-input, four-output warmup followed by one uncached, 16-output completion. "
        "The [six smoke launches](raw/smoke.json) are separate from [all 144 timed launches](raw/full.json).",
        "## Latency and controls",
        timed,
        "The first column of times shows two independent medians. The paired ratio is the median of the 24 adjacent-pair ratios "
        "at that input length. A-first and B-first use 12 pairs apiece. Each block ratio uses total A time over total B time "
        "for four launches. The block column reports the median of these 12 ratios and the number above 1.",
        "The primary metric is client time from starting the completion request until the first returned token (First ID), "
        "including server tokenization. Each input is one deterministic log excerpt of the stated length. "
        "The client generates that input and checks its length outside the timed request. "
        "Whole request runs through the end of the stream. Client tail subtracts first-ID time from whole time within the same request. "
        "Server generation measures 15 steps after the first ID. Server prompt and client first-token clocks have different boundaries. "
        "Setup includes loading and the health check. Setup and warmup are both outside the measured request.",
        "**Negative controls.** Neither 15-token arm logged a wide prompt tile. At both longer lengths, A and B logged the wide "
        "prompt path and only B logged a two-group split. All arms retained the same generation kernels. "
        "Movement in 15-token latency, setup and generation cannot be credited to faster split prompt products.",
        "## Repeatability",
        cycles,
        "For each length, ABBA and BAAB blocks alternate. Each six-block cycle covers all six permutations of the three prompt "
        "lengths. The 24 pairs span two complete cycles. Ratio MAD is the median absolute deviation from the paired median. "
        "The range is the minimum through maximum pair ratio. Positive milliseconds saved favor B. "
        "All observations are retained. The pairs share one VM and do not establish behavior on other CPUs.",
        "## What the checks establish",
        "The run used three workers on an AMD EPYC 9V74 Linux VM. Server and prompt pools used mask `0x15` on guest CPUs "
        "0, 2 and 4. Threads could move within that mask. Each fresh CPU server used the same executable, mapped GGUF, "
        "4,096-token context, greedy sampling and seed 1. Prompt reuse, checkpoints and speculative decoding were off. "
        "EOS was suppressed so each request performed the same amount of work. OS file pages could remain warm.",
        "The launcher checked all 2,304 measured IDs and 576 warmup IDs against server-side delivery traces across the 144 launches. "
        "Within each case it compared input, output and text hashes across arms. It required the prompt markers to appear after "
        "the four warmup deliveries and before the first measured ID. The archive retains per-launch delivery hashes, product "
        "names and counters, plus one set of consensus digests for each case. The offline checker validates those fields. "
        "It cannot recover the original streams, the chronological marker order or the number of internal kernel calls.",
        "The four- and 256-token cases also matched the answer and text digests in an [earlier mapped study]"
        "(../../q40-prompts/request-qwen-avx2.json). All four cases match the smoke digests. "
        "The two longer inputs matched the [profiler input hashes and top ID](../p20.json). "
        "The separate [456-position check](../large42-proof.json) covers 69,282,816 FP32 values on different inputs. "
        "These timed requests compare delivered answers and do not retain full vocabulary scores.",
        "## Other measurements of this kernel",
        f"The [same-process profiler](../README.md) reported {prior['128']} and {prior['256']} for isolated warm prefill "
        f"at 128 and 256 tokens. The [fresh llama-bench control](../large42-128.json) gave {prior['prompt']} for the "
        f"128-token prompt and {prior['decode']} for generation. The profiler measures prompt computation in one process. "
        "The fresh control compares rates from separate launches. The server trial measures complete user requests after warmup. "
        "The three experiments use different timings and remain separate.",
        "## Check and replay",
        "Run the offline checks with Python 3.11 or later in this directory inside a current checkout. "
        "The [manifest](manifest.json) pins the records and earlier comparisons, and [the source list](sources.sha256) identifies "
        "the benchmark helpers, native inputs and tests. The validator recomputes the tables from the complete reports.",
        "~~~sh\npython3 -BS audit.py raw/smoke.json --smoke\npython3 -BS audit.py raw/full.json --pairs 24\n"
        "python3 -BS test_server.py\npython3 -BS report.py\n~~~",
        "To repeat the measurements, follow the [pinned build instructions](../README.md#reproduce) for llmcpu revision "
        "`e33bf9e6df8cafbf4f774a76608bbd73a14aa5842d5b5266e07b2f502ce3b322` in a separate source copy. "
        "The instructions apply the [same candidate](../candidate.patch), build the CPU server and fetch the pinned model. "
        "Then use the commands below from that source root. Set `D` to the path of this server study. "
        "Use fresh output filenames and run one experiment at a time.",
        "~~~bash\nset -eu\nD=experiments/q40-split/server\nsha256sum -c \"$D/sources.sha256\"\n"
        "server=build/linux/bin/llama-server\nsha=$(sha256sum \"$server\" | cut -d' ' -f1)\n"
        "taskset -c 0,2,4 python3 -B \"$D/run.py\" --repo . --server-sha \"$sha\" --smoke --out build/http-smoke.json\n"
        "python3 -BS \"$D/audit.py\" build/http-smoke.json --server-sha \"$sha\" --smoke\n"
        "taskset -c 0,2,4 python3 -B \"$D/run.py\" --repo . --server-sha \"$sha\" --pairs 24 --out build/http-full.json\n"
        "python3 -BS \"$D/audit.py\" build/http-full.json --server-sha \"$sha\" --pairs 24\n~~~",
        "A rebuild can have a different executable digest. The `--server-sha` argument permits exactly that local digest. "
        "The historical validator pins the original executable and all controls. The replay driver uses the same launcher, "
        "request helper and delivery checks as the original and also verifies the source fingerprints and smoke answers. "
        "Pass `--bin-dir` for another CPU build directory or `--model` for an explicit path to the same GGUF. "
        "The AVX-512 VNNI markers and fixed CPU mask are required. Check placement and dispatch before interpreting the timing."
    ])+"\n"


def files(directory,desktop):
    d,prior,evidence=archive(directory,desktop)
    text=render(d,prior)
    evidence["readme_sha256"]=sha256(text.encode()).hexdigest()
    return {"README.md":text,"manifest.json":json.dumps(evidence,indent=2,sort_keys=True,allow_nan=False)+"\n"}


def check(desktop):
    directory=HERE/"raw"
    need({p.name for p in directory.iterdir()}=={"smoke.json","full.json"},"Unexpected raw archive entries")
    for name,value in files(directory,desktop).items():
        need((HERE/name).read_bytes()==value.encode(),"Different "+name)
    print("Verified six smoke launches, 144 measured launches, paired and block statistics, controls and earlier references.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--desktop-root",type=Path,default=DESKTOP,
                   help="Archive directory containing q40-split and q40-prompts")
    check(p.parse_args().desktop_root)
