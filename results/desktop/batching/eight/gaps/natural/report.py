"""Generate model and per-chat tables exclusively from verified measurements."""
from check import KEYS, ck


def times(digits,item):
    return f'{item["default"]:.{digits}f} | {item["gaps"]:.{digits}f} | {item["paired"]:.3f}×'


def report(index):
    lines=["# Short chat queues","",
           "Each model answers the same 32 independent questions on one server per arm. "
           "The controls use one slot and the original eight-slot scheduler. The experimental "
           "eight-slot scheduler groups separated active slots. Each answer matched the "
           "one-slot token IDs, stop type, text digest and complete FP32 logit row digests.","",
           "## Score runs","",
           "FP32 counts include 16 isolated probes. The other counts cover only the queue. "
           "Graph counts measure how often the server ran the model. Timings require separate trials.","",
           "| Model | Prompt IDs | Output IDs | EOS | FP32 values per arm | Solo calls | Default calls | Gaps calls | Gap graphs |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,e in sorted(index.items()):
        if e["kind"]!="scores": continue
        s=e["stats"]
        g=s["gaps"]
        lines.append(f'| [{e["alias"]}](raw/{label}.json.gz) | {g["prompt"]} | {g["tokens"]} | {g["eos"]} | '
                     f'{g["fp32"]:,} | {s["solo"]["calls"]} | {s["pool8"]["calls"]} | '
                     f'{g["calls"]} | {sum(g["masks"].values())} |')
    for label,e in sorted(index.items()):
        if e["kind"]!="time": continue
        t=e["stats"]
        p=e["pairs"]
        w=t["wall_s"]
        rates=t["rates"]
        a,b=rates[ck.A],rates[ck.B]
        lines.extend(["",f'## [{e["alias"]}](raw/{label}.json.gz), {p} pairs',"",
                      "Default and Gaps columns show medians across launches. Paired is the median of "
                      "default divided by gaps within each pair. Above 1 means less time or fewer calls "
                      "with gap grouping. Each launch contributes one median and one nearest-rank "
                      "p95 over its 32 requests.","",
                      "| Measure | Default | Gaps | Paired |",
                      "|---|---:|---:|---:|"])
        for name,measure,digits in (
            ("Whole queue (s)","wall_s",3),("Graph calls","calls",1),("Request latency (ms)","latency_ms",1),
            ("p95 request latency (ms)","p95_latency_ms",1),("Time from barrier to reply (ms)","finish_ms",1),
            ("p95 time from barrier to reply (ms)","p95_finish_ms",1)):
            lines.append(f"| {name} | {times(digits,t[measure])} |")
        lines.extend(["",f'Gap grouping finished first in {w["wins"]} of {p} pairs. '
                      f'The wall ratio was {w["default_first"]:.3f}× with default launched first and '
                      f'{w["gaps_first"]:.3f}× with gaps first.',"",
                      "| Other launch medians | Default | Gaps |","|---|---:|---:|"])
        for name,key in (("Requests/s","requests_s"),("Output IDs/s","ids_s"),("Live refills","refills"),
                         ("Wait before HTTP (ms)","wait_ms"),("p95 wait before HTTP (ms)","p95_wait_ms")):
            lines.append(f"| {name} | {a[key]:.2f} | {b[key]:.2f} |")
        lines.extend(["","### Per-request latency","",
                      "The interval runs from this client's HTTP submission to its parsed and validated "
                      "reply. Queue wait is excluded. The same rotation is used for both arms of each "
                      "pair. The slot that picks up a waiting question can differ.","",
                      "| Question | Prompt IDs | Output IDs | Stop | Default ms | Gaps ms | Paired | Gaps wins |",
                      "|---|---:|---:|---|---:|---:|---:|---:|"])
        for k in KEYS:
            row=t["per_request"][k]
            latency=row["latency_ms"]
            lines.append(f'| {k} | {row["prompt"]} | {row["tokens"]} | {row["stop"]} | '
                         f'{times(1,latency)} | {latency["wins"]}/{p} |')
    lines.extend(["","[Method and limitations](README.md) · [All questions](check.py) · [Capture index](captures.json)"])
    return ("\n".join(lines)+"\n").encode()
