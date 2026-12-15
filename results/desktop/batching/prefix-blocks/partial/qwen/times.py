"""Replay paired timing records against the exact preflight model proof and console."""
from argparse import ArgumentParser
from pathlib import Path
from gzip import decompress
import json

import archive as a
from spec import need,eq,parse,sha
import timing

OUTPUT=a.HERE/"times"
CASES=("raw","chat","fields")
NAMES={"qpartial66-time-"+case+isa for case in CASES for isa in ("","-avx2")}


class Capture:
    """Read a byte-identical expanded capture without writing a temporary file."""
    def __init__(self,data):
        self.data=data

    def read_bytes(self):
        return self.data


def inspect(name,raw,log):
    need(name in NAMES,"Unexpected timing name")
    label=name.replace("-time-","-")
    scores=parse((a.HERE/"manifest.json").read_bytes())["reports"][label]
    reference,_=a.load(label,scores)
    doc,pin=timing.validate(Capture(raw),Capture(reference),a.BINARY)
    protocol=doc["protocol"]
    eq(protocol["scores_sha256"],scores["bytes"]["sha256"],"Wrong pairing")
    summary=doc["result"]["summary"]
    lines=[]
    for i,role in enumerate(timing.ORDER):
        pair=doc["result"]["pairs"][i//2]
        lines.append(f"{i} {role} "+json.dumps(pair[role],sort_keys=True))
    lines.append(f"PASS local-runs/mx18/{name}.json {pin} "+json.dumps(summary,sort_keys=True))
    need(log==("\n".join(lines)+"\n").encode(),"Timing console mismatch")
    return dict(profile=doc["result"]["profile"],proof=label,proof_sha256=protocol["scores_sha256"],
                isa=scores["summary"]["isa"],summary=summary)


def table(records):
    lines=["# Resident HTTP timings for Qwen3 0.6B","","Each profile uses four pairs. The server starts afresh "
           "for each arm, then answers eight pretokenized questions in sequence. The sequence clock starts just "
           "before the first completion request. It includes uncached work, generation, local HTTP and JSON. "
           "It excludes server startup, model and code checks, tokenization and teardown.","",
           "The blocks and partial columns are separate medians in seconds. The speedup is the median of "
           "within-pair time ratios, blocks over partial. MAD is the median absolute deviation of those ratios. "
           "Both order columns summarize two pairs each. The sample is too small for general latency estimates."]
    keys=(("wall","Sequence"),("prompts","Server prompt time"),("decoding","Server generation time"),
          ("first","First complete response"),("second","Second complete response"),
          ("mean_completion","Mean response arrival"),("setup","Setup"),("setup_plus_wall","Setup + sequence"))
    for name,row in sorted(records.items()):
        lines.extend(["",f'## {row["profile"]} · {row["isa"]}',"",
                      f'[Scores](../raw/{row["proof"]}.json.gz) · [Timing JSON]({name}.json.gz) · [Console]({name}.log)',
                      "","| Clock | Blocks | Partial | Speedup | MAD | Wins | Blocks first | Partial first |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key,title in keys:
            if key not in row["summary"]:
                continue
            s=row["summary"][key]
            lines.append(f'| {title} | {s["blocks_s"]:.3f} | {s["partial_s"]:.3f} | {s["ratio"]:.3f}× | '
                         f'{s["mad"]:.3f} | {s["wins"]}/4 | {s["blocks_first"]:.3f}× | {s["partial_first"]:.3f}× |')
        ratios=", ".join(f"{r:.3f}×" for r in row["summary"]["wall"]["pairs"])
        lines.extend(["",f"Sequence ratios in launch order were {ratios}."])
    return ("\n".join(lines)+"\n").encode()


def load(name,record):
    compressed=(OUTPUT/(name+".json.gz")).read_bytes()
    raw=decompress(compressed)
    log=(OUTPUT/(name+".log")).read_bytes()
    eq(record["bytes"],a.identity(raw,log,compressed),"Different time file")
    return raw,log


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--only",choices=sorted(NAMES))
    parser.add_argument("--extract",type=Path)
    args=parser.parse_args()
    a.source()
    records=parse((OUTPUT/"manifest.json").read_bytes())
    need(records and set(records)<=NAMES and (not args.only or args.only in records),"Missing records")
    need({x.name for x in OUTPUT.iterdir()}==({"manifest.json","README.md"}|
         {k+ext for k in records for ext in (".json.gz",".log")}),"Timing files")
    need(table({k:v["result"] for k,v in records.items()})==(OUTPUT/"README.md").read_bytes(),"Altered timing table")
    if args.extract:
        args.extract.mkdir()
    for name,row in sorted(records.items()):
        raw,log=load(name,row)
        if args.only and name!=args.only:
            continue
        result=inspect(name,raw,log)
        eq(row["result"],result,"Timing result")
        print("VERIFIED",name,sha(raw),result["summary"]["wall"])
        if args.extract:
            with (args.extract/(name+".json")).open("xb") as stream:
                stream.write(raw)


if __name__=="__main__":
    main()
