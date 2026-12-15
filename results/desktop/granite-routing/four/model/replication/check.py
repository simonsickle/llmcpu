"""Check independent eight-pair Granite timing series against both pinned score proofs."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
if not (MODEL/"archive.py").is_file():
    MODEL = MODEL/"release"
sys.path.insert(0,str(MODEL))
import archive
import study as s
from study import equal, need

SCORES = tuple(f"rows456-v2-scores-{layout}" for layout in archive.PROOFS)
TIMES = tuple(f"rows456-v2-time-{layout}" for layout in archive.PROOFS)
METRICS = {"wall_ms":"Wall","after_first_ms":"After first"}


def read(folder, names=TIMES):
    return archive.read([folder/(name+".json") for name in names])


def load_series(proofs, timings):
    need(set(proofs)==set(SCORES) and set(timings)==set(TIMES),"Both layouts required")
    with s.workload(False):
        # This verifies eight complete pairs per layout, the proof bytes,
        # the executable and runner identities, all clocks, ordered requests,
        # output hashes, dispatch markers, computed summaries and console bytes.
        reports = archive.verify({**proofs,**timings},complete=True)
    return {layout:reports["time",layout] for layout in archive.PROOFS}


def distinct(first, repeat):
    seen = set()
    for series in (first,repeat):
        for layout in archive.PROOFS:
            for launch in series[layout]["trials"]:
                clocks = tuple((item["ttft_ms"],item["wall_ms"])
                               for item in launch["requests"])
                need(clocks not in seen, "Repeated launch clocks")
                seen.add(clocks)


def groups(trials):
    single = {}
    for case in (s.req.COLD,*s.req.WARM,s.LATE):
        selected = [dict(t,requests=[r for r in t["requests"] if r["case"]==case]) for t in trials]
        single[case] = archive.combined(selected,False)
    return {**single,"Four warm":archive.combined(trials,True),
            "All five":archive.combined(trials,False)}


def buckets(report):
    trials = report["trials"]
    need(len(trials)==16,"Expected eight launch pairs")
    full = groups(trials)
    for case, reported in report["summary"].items():
        for key in METRICS:
            equal(full[case][key],reported[key],"Per-case arithmetic for "+case)
    early, late = groups(trials[:8]),groups(trials[8:])
    for group, metrics in full.items():
        for key, r in metrics.items():
            yield group, METRICS[key], r, early[group][key]["paired"], late[group][key]["paired"]


def render(first,repeat):
    text = ["# Four-worker Granite timing replication","",
            "The two series use the same [score proofs](../summary.md) and the same binaries. "
            "Each row compares eight pairs within one layout and one series. "
            "Ratios above one favor expert rows. [Method and overlap note](README.md)",""]
    for layout in archive.PROOFS:
        filename = f"rows456-v2-time-{layout}.json"
        text += [f"## {layout.capitalize()}","","[Original](../raw/"+filename+") · [Repeat](raw/"+filename+")","",
                 "| Series | Requests | Interval | Prior ms | Rows ms | Paired | Rows wins | "
                 "Prior first | Rows first | Rounds 1–4 | Rounds 5–8 |",
                 "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label, series in (("Original",first),("Repeat",repeat)):
            for group, interval, r, early, late in buckets(series[layout]):
                text.append(f"| {label} | {group} | {interval} | {r['prior']:.2f} | {r['rows']:.2f} | "
                            f"{r['paired']:.4f}× | {r['wins']}/{r['pairs']} | {r['prior_first']:.4f}× | "
                            f"{r['rows_first']:.4f}× | {early:.4f}× | {late:.4f}× |")
        text.append("")
    text += ["Time columns show arm medians. Ratios are medians of prior time divided by rows time "
             "within each matched pair. The four rightmost columns each cover four pairs. "
             "Request groups exclude startup and gaps between requests."]
    return ("\n".join(text)+"\n").encode()


def blobs(records):
    return {name+ext:data for name, pair in records.items()
            for ext,data in zip((".json",".log"),pair,strict=True)}


def audit(proofs, original, replica):
    first, repeat = load_series(proofs,original),load_series(proofs,replica)
    distinct(first,repeat)
    summary = render(first,repeat)
    files = {k:(HERE/k).read_bytes() for k in ("check.py","test_replication.py")}
    files.update({"../"+k:(MODEL/k).read_bytes() for k in ("archive.py","run.py","study.py","sources.json")})
    files.update({"../raw/"+k:v for k,v in blobs({**proofs,**original}).items()})
    files.update({"raw/"+k:v for k,v in blobs(replica).items()})
    files["summary.md"] = summary
    checks = "".join(f"{archive.digest(files[k])}  {k}\n" for k in sorted(files))
    return {"summary.md":summary,"SHA256SUMS":checks.encode()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--archive",type=Path,help="Import both original replication reports and logs once")
    mode.add_argument("--fresh",type=Path,help="Check another pair of complete timing series without writing")
    p.add_argument("--original",type=Path,default=MODEL/"raw",help="First timing series directory")
    args = p.parse_args()
    folder = HERE/"raw"
    replica = read(args.fresh or args.archive or folder)
    output = audit(read(MODEL/"raw",SCORES),read(args.original),replica)
    if args.fresh:
        sys.stdout.buffer.write(output["summary.md"])
        return
    if args.archive:
        need(not folder.exists() and not any((HERE/k).exists() for k in output),"Existing archive")
        folder.mkdir()
        for root, files in ((folder,blobs(replica)),(HERE,output)):
            for k,data in files.items():
                with (root/k).open("xb") as out:
                    out.write(data)
    need({p.name for p in folder.iterdir()}==set(blobs(replica)),"Unexpected files in raw")
    need(read(folder)==replica,"Different replication bytes")
    need(all((HERE/k).read_bytes()==data for k,data in output.items()),"Summary or checksums changed")
    print("Verified two score proofs and 32 timing pairs across both layouts and series.")


if __name__=="__main__":
    main()
