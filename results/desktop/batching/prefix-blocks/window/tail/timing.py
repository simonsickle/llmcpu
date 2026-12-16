"""Replay the original timing reports and check the delivery tables without loading a model."""
from argparse import ArgumentParser
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def table(study, protected):
    # Each archive module loads the adjacent protocol and its pinned score records.
    sys.path.insert(0,str(study))
    import archive
    import protocol as p
    p.need(archive.HERE == p.HERE == study, "Wrong timing protocol")
    parent = archive.sources()
    meta = p.parse((study/"manifest.json").read_bytes())
    p.need(meta["rebuild_sha256"]==archive.PARENT and set(meta["reports"])==set(p.MODELS),
           "Parent build or model set")
    title = "Time to each answer with the second answer protected" if protected else "Time to each answer with an unrestricted final window"
    checker = "../timing.py" if protected else "timing.py"
    option = " --second" if protected else ""
    lines = ["# "+title, "",
             "[Score checks and scheduler](README.md) · [Report hashes](manifest.json) · "
             f"[Table verifier]({checker})", "",
             "Each model receives the same eight raw questions in four pairs of fresh launches. "
             "A uses `--prefix-window 8`, filling the window. B uses `--prefix-window 16` and sees the "
             "input pipe close after question eight. Both use one server slot and three CPU workers. "
             "The order is AB, BA, BA, AB. Every launch must deliver exactly the "
             "natural-stop output bytes from its model’s score check.", "",
             "Each clock starts before launching the Python client. Whole command includes setup, "
             "loading, inference, output and shutdown. The time for an answer ends on the first "
             "pipe read containing its complete line, so several answers can share a timestamp. "
             "The collector hashes the model and executable before each timed launch, which can "
             "warm the filesystem cache.", "",
             "A and B are separate medians in seconds. The ratio and seconds saved are medians of "
             "the four paired A/B ratios and A minus B differences. Above one favors B. Each order "
             "column covers two pairs. A tie counts as zero wins. This small trial measures one "
             "ordering of these questions.", ""]
    for alias in sorted(p.MODELS):
        records = meta["reports"][alias]
        p.need(set(records)=={"proof","time"}, "Missing proof or timing")
        extra = [HERE] if protected else []
        proof,pin,_ = archive.check_one(alias,parent,"proof",records["proof"],None,*extra)
        timing,_,_ = archive.check_one(alias,parent,"time",records["time"],(proof,pin),*extra)
        rows = timing["result"]
        p.need(len(timing["answers"])==len(rows["cumulative"])==8, "Different question count")
        label = f"{archive.PREFIX}-time-{alias}"
        lines.extend(["## "+alias, "",
                      f"[Original timing report](raw/{label}.json.gz) · [Console](raw/{label}.log)", "",
                      "| Completion | A s | B s | Paired ratio | Seconds saved | B wins | A first | B first |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        spans = [("Whole command",rows["whole"])]
        spans.extend((f"Answer {i}",record) for i,record in enumerate(rows["cumulative"],1))
        for name,record in spans:
            lines.append(f'| {name} | {record["full8_s"]:.3f} | {record["tail16_s"]:.3f} | '
                         f'{record["paired"]:.3f}× | {record["saved_s"]:+.3f} | {record["wins"]}/4 | '
                         f'{record["full8_first"]:.3f}× | {record["tail16_first"]:.3f}× |')
        def ratios(values):
            return ", ".join(f"{r:.3f}×" for r in values["ratios"])
        lines.extend(["", "In launch order the whole-command ratios were "+ratios(rows["whole"])+
                      ". For the second answer they were "+ratios(rows["cumulative"][1])+".", ""])
        print("PASS",alias, "whole",rows["whole"]["paired"],"second answer",rows["cumulative"][1]["paired"])
    lines.extend(["## Verify offline","",
                  "Run these commands in this directory with the adjacent study files present.", "",
                  "~~~bash","sha256sum -c SHA256SUMS","python3 -BS archive.py",
                  "python3 -BS "+checker+option,"~~~",""])
    return "\n".join(lines).encode()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--second",action="store_true",help="Check the protected scheduler")
    cli.add_argument("--write",action="store_true",help="Create a missing table")
    args = cli.parse_args()
    study = HERE/"second" if args.second else HERE
    path = study/"summary.md"
    expected = table(study,args.second)
    if args.write:
        with path.open("xb") as out:
            out.write(expected)
    if path.read_bytes()!=expected:
        raise SystemExit("Different delivery table")
    print("PASS",path)
