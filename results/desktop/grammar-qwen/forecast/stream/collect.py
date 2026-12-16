"""Reconstruct list accuracy, paired request times and gaps from the original Qwen traces."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from unittest.mock import patch
import json
import sys

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/grammar-qwen/forecast")
BASE = next(root/REL for root in HERE.parents if (root/REL/"fence/link.json").is_file())
if not (HERE/"stream.py").is_file():
    sys.path.insert(0,str(HERE.parent/"stream"))
import stream as p
from stream import need

# Keep the original collector's file naming checks, dependency ordering, proof
# references, transcript replay, compression, checksum and byte readback.
helper = BASE/"serve/collect.py"
raw = helper.read_bytes()
need(p.digest(raw)=="7ea4110f668e1c13df124ee185dbbcd3d2755effae33799ff8241d95cb4550c9",
     "Different original collector")
spec = spec_from_file_location("stream_collector",helper)
archive = module_from_spec(spec)
with patch.dict(sys.modules,{"schema_protocol":p}):
    exec(compile(raw,str(helper),"exec"),archive.__dict__)
prior_replay = archive.replay
archive.FIXED = ("README.md","collect.py","test_collect.py","stream.py","test_stream.py")
SETTINGS = {"schema":"15", "seed":"Early 15", "medium":"Early 31", "both":"Early 63"}


def name(key,ext):
    return "stream118-"+key+"."+ext


def manifest(pins):
    need(pins==p.expected_pins(),"Different Qwen build or driver")
    link = json.loads((BASE/"fence/link.json").read_bytes())
    for alias in archive.MODELS.values():
        cfg = p.config(alias,pins)
        need(cfg["server_sha256"]==link["products"]["bin/llama-server"],"Different executable")


def compare(a,b,first):
    """A and B use corresponding rotations. A ratio above one favors B."""
    need(len(a)==len(b)==len(first)==4 and sum(first)==2,"Expected four balanced pairs")
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def split(order):
        return median(v for v,flag in zip(ratios,first,strict=True) if flag==order)
    return dict(ratios=ratios,median=median(ratios),wins=sum(x>1 for x in ratios),
                a_first=split(True),b_first=split(False),combined=sum(a)/sum(b))


def midpoint(doc):
    rounds = doc["rounds"]
    result = {}
    for case in (*p.TIMED,"total"):
        views = doc["summary"][case]["arms"]
        result[case] = {}
        for other in ("schema","seed","both"):
            order = [g["order"].index(other)<g["order"].index("medium") for g in rounds]
            row = compare(views[other]["seconds"],views["medium"]["seconds"],order)
            if case!="total":
                def gaps(arm):
                    values = []
                    for group in rounds:
                        request, = [r for r in group["runs"][arm]["rows"] if r["case"]==case]
                        values.append(request["chunk_gap_max_ms"] or 0)
                    need(median(values)==views[arm]["median_max_gap_ms"] and
                         max(values)==views[arm]["worst_gap_ms"],"Stream gap summary")
                    return values
                a,b = gaps(other),gaps("medium")
                row["shorter_gaps"] = sum(x>y for x,y in zip(a,b,strict=True))
                row["median_gap_saved_ms"] = median(x-y for x,y in zip(a,b,strict=True))
            result[case][other] = row
    return result


def replay(files,pins):
    captures = prior_replay(files,pins)
    for key,item in captures.items():
        if key.endswith("-time"):
            item["midpoint"] = midpoint(json.loads(files[name(key,"json")]))
    return captures


def checks(lines,item):
    if "eligible" in item:
        lines.extend(["Tasks included in the timing total — "+(", ".join(item["eligible"]) or "none"),""])
    lines.extend(["| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for case,row in item["summary"].items():
        arm = row["arms"]["medium"]
        lines.append(f"| {case} | {row['values']} | {row['strict']} | {row['answer']} | {row['fp32_per_arm']:,} | "
                     f"{arm['accepted']} / {arm['offered']} | {max(arm['widths'],default=0)} |")
    lines.append("")


def timings(lines,item):
    rows = item["summary"]
    lines.extend(["Request times exclude startup. First visible text and the longest pause between "
                  "chunks are measured per request. The worst pause is the maximum over all four rounds.", "",
                  "| Task | Draft limit | Median ms | Median first text ms | Median longest pause ms | Worst pause ms |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for case in (*p.TIMED,"total"):
        for code,label in SETTINGS.items():
            r = rows[case]["arms"][code]
            times = "— | — | —" if case=="total" else (
                f"{r['visible_s']*1000:.2f} | {r['median_max_gap_ms']:.2f} | {r['worst_gap_ms']:.2f}")
            lines.append(f"| {case} | {label} | {r['median_s']*1000:.2f} | {times} |")
    lines.extend(["","Each pair compares Early 31 with one other setting. A ratio above one favors Early 31. "
                  "Order columns give the median ratio for each order. Overall divides summed times. "
                  "Pause savings are the median paired reduction in the longest gap. Negative savings mean longer pauses.",
                  "", "| Task | Other | Paired | Faster | Other first | Early 31 first | Overall | Shorter pauses | Pause savings ms |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for case in (*p.TIMED,"total"):
        for code,m in item["midpoint"][case].items():
            gap = "— | —" if case=="total" else f"{m['shorter_gaps']}/4 | {m['median_gap_saved_ms']:.2f}"
            lines.append(f"| {case} | {SETTINGS[code]} | {m['median']:.3f}× | {m['wins']}/4 | "
                         f"{m['a_first']:.3f}× | {m['b_first']:.3f}× | {m['combined']:.3f}× | {gap} |")
    lines.append("")


def summary(captures):
    lines = ["# Streaming JSON lists with a 31-token forecast", "",
             "[Method](README.md) · [All statistics](captures.json) · [Source and executable hashes](launch.sha256)", "",
             "The original setting allows 15 draft tokens. Early 15 adds the first list guess. Early 31 and "
             "Early 63 can also propose more tokens after the list format matches.", "",
             "Each score check compares all committed scores, token IDs, text and stopping conditions with direct "
             "decoding. Strict checks include one string per line. A failed grade can match direct decoding. "
             "The plain question runs twice and is counted once. The widest verification batch includes the anchor.", ""]
    for key,item in captures.items():
        model,step = archive.CASES[key]
        lines.extend([f"## {model} · {step}","",
                      f"[Report](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)",""])
        if step=="time":
            timings(lines,item)
        else:
            checks(lines,item)
    return ("\n".join(lines).rstrip()+"\n").encode()


archive.name,archive.check_manifest,archive.replay,archive.summary = name,manifest,replay,summary

if __name__=="__main__":
    archive.main(folder=HERE)
