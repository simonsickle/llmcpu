"""Validate six-order GPT-OSS timing rows offline, independently of the launcher."""
import json
import math
from pathlib import Path
import re
from statistics import median

MODEL = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
SERVER = "41b37ba1bd4f6f588cfc2e7fc94d4c7d65c16046a70d0ddc3d82711d48f644e5"
CHECKER = "be307e6fab96875b1c35ff84e1661986ff252e2c36675dbb42610e6c4fb714a7"
SINGLE = 24 * 4 * 3 * 2880 * 2880 // 32 * 17
ARMS = ("layer", "meta", "issue")
ORDERS = {
    "tiny":  "LMI MIL ILM LIM IML MLI",
    "short": "MIL ILM LMI MLI LIM IML",
    "code":  "ILM LMI MIL IML MLI LIM",
}
# Selected prompt bytes, input ID hash and output ID hash in ../oss-repeat-{prompt}.json.
EXPECTED = {
    "tiny": (SINGLE, "da07ad0b3cf2351fc55fff2a6d989e8d39d25f4beef4fd9a4ed0770233de7120",
             "f47855472ad29bf5c980fada7be748dc53a7275ea8c7af4af0fdac2d8d87200d"),
    "short": (5_525_625_600, "120510bcbefb798585a5d836454a65e21b4fc5f6c09f957846e66cfc08928c97",
              "455f298d5ddb473f6645f2a9583ec6348f223cf82205fccbfaa0d82154180993"),
    "code": (6_913_641_600, "2d1f745cad413432aaa5cb8f6316f113ffa731137d95555bbdd391dd59734c13",
             "6e096b32a853538372dd5e4739c66e57ab43da14c5eba6978eca98d07c1fafef"),
}
COUNTERS = {"read_bytes", "minor_faults", "major_faults"}
TIMES = {"wall_s", "ttft_s"}
PHASES = ("launch", "first", "repeat")
WINDOW = 2 << 20


def need(test, message):
    if not test:
        raise ValueError(message)


def unique(items):
    result = dict(items)
    need(len(result) == len(items), "Duplicate JSON key")
    return result


def load(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def fields(obj, keys):
    need(type(obj) is dict and set(obj) == set(keys), "Unexpected or missing fields")


def count(x):
    return type(x) is int and 0 <= x < 2**63


def counters(obj, keys):
    fields(obj, keys.split())
    need(all(map(count, obj.values())), "Invalid counter")


def seconds(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def priority(row, arm):
    p = row["priority"]
    if arm == "layer":
        need(p is None, "Metadata enabled in Layer")
        return
    counters(p, "cold tensors logical pages sent calls moved ok")
    need((p["cold"], p["tensors"], p["logical"], p["pages"], p["moved"], p["ok"]) ==
         (1, 72, 9_126_912, 2276, 24, 1) and 0 < p["calls"] <= 72 and
         p["calls"] <= p["sent"] <= min(p["pages"], 91*p["calls"]), "Invalid metadata coverage")


def predictions(row, arm):
    stats, reasons = row["next_plane"], row["metadata_misses"]
    need(type(stats) is list and type(reasons) is list and
         len(stats) == len(reasons) == (16 if arm == "issue" else 0), "Wrong forecast graph count")
    for i, (s, why) in enumerate(zip(stats, reasons)):
        counters(s, "cold waiting unavailable scores candidates selected ready sent expired errors suppressed")
        counters(why, "current next gate bias")
        cap = 4 if row["layer_selected_bytes"][i] == SINGLE else 8
        need(s["scores"] + s["unavailable"] <= s["waiting"] <= s["cold"] <= 23 and
             sum(why.values()) == s["unavailable"] and
             s["ready"] <= s["selected"] <= s["sent"] == s["candidates"] <= cap*s["scores"] and
             s["errors"] == s["expired"] == 0, "Inconsistent predictions or missing metadata")
        backoff = s["sent"] >= 8 and 4*s["selected"] < 3*s["sent"]
        need(s["suppressed"] <= (24-s["cold"] if backoff else 0) and
             (max(s["cold"], s["sent"]) + s["suppressed"])*4*WINDOW <= row["layer_hint_bytes"][i],
             "Prediction budget or backoff exceeded")
    if arm == "issue":
        need(sum(s["sent"] for s in stats[:8]) > 0, "No forecast advice during the first request")


def check_row(row, arm, prompt):
    fields(row, ("prelaunch_resident_pages setup_s input_sha256 first ready launch repeat through_repeat "
                 "first_minus_repeat next_plane dense_hint per_tensor_hint layer_hint_bytes layer_selected_bytes "
                 "priority metadata_misses").split())
    logical, inputs, outputs = EXPECTED[prompt]
    need(count(row["prelaunch_resident_pages"]) and row["prelaunch_resident_pages"] == 0 and
         row["dense_hint"] is True and row["per_tensor_hint"] is False, "Cold launch or reader mismatch")
    need(row["input_sha256"] == inputs and row["first"]["output_sha256"] ==
         row["repeat"]["output_sha256"] == outputs, "Input or answer differs from reference")
    selected = row["layer_selected_bytes"]
    hints = row["layer_hint_bytes"]
    need(selected == ([logical] + [SINGLE]*7)*2 and all(map(count, selected)) and
         type(hints) is list and len(hints) == 16 and sum(hints[:8]) > 0 and
         all(count(h) and h <= s for h, s in zip(hints, selected)), "Wrong expert volume")
    priority(row, arm)
    predictions(row, arm)
    for phase in ("ready", "through_repeat", *PHASES):
        x = row[phase]
        extra = TIMES if phase in PHASES else set()
        fields(x, COUNTERS | extra | ({"output_sha256"} if phase in ("first", "repeat") else set()))
        need(all(count(x[k]) for k in COUNTERS), "Invalid process counters")
        if extra:
            need(seconds(x["wall_s"]) and seconds(x["ttft_s"]) and x["ttft_s"] < x["wall_s"],
                 "Invalid request time")
    before = row["launch"]["wall_s"] - row["first"]["wall_s"]
    need(seconds(row["setup_s"]) and before >= row["setup_s"] and
         row["launch"]["ttft_s"] == before + row["first"]["ttft_s"], "Invalid launch timing")
    fields(row["first_minus_repeat"], COUNTERS | TIMES)
    for k in COUNTERS:
        need(row["ready"][k] + row["first"][k] == row["launch"][k] and
             row["launch"][k] + row["repeat"][k] == row["through_repeat"][k], "Process totals changed")
    for k, d in row["first_minus_repeat"].items():
        need(type(d) is (int if k in COUNTERS else float) and d == row["first"][k] - row["repeat"][k],
             "Incorrect first minus repeat")


def check(data, prompt, *, server=SERVER, cpus=(0, 2, 4)):
    fields(data, ("threads mask ctx steps drop_gguf model_sha256 cpus stage route_metadata prompt design "
                  "order rounds server_sha256 median_paired_speedup_over_layer median_paired_speedup_over_meta").split())
    need(data["server_sha256"] == server and re.fullmatch("[0-9a-f]{64}", server) and
         data["model_sha256"] == MODEL and data["prompt"] == prompt and data["stage"] == "issue" and
         data["design"] == "look37-all-six", "Wrong server, model, prompt or experiment")
    need(data["drop_gguf"] is True and data["route_metadata"] is True and
         all(type(data[k]) is int and data[k] == v for k,v in (("steps", 8), ("threads", 3), ("ctx", 2048))) and
         data["cpus"] == list(cpus) and len(cpus) == 3 and all(count(c) and c < 1024 for c in data["cpus"]) and
         list(cpus) == sorted(set(cpus)) and data["mask"] == hex(sum(1 << c for c in cpus)),
         "Wrong workload or CPU placement")
    modes = dict(zip("LMI", ARMS))
    orders = [[modes[k] for k in s] for s in ORDERS[prompt].split()]
    need(data["order"] == orders and type(data["rounds"]) is list and
         [list(g) for g in data["rounds"]] == orders, "Unbalanced or unexpected launch sequence")
    for i, group in enumerate(data["rounds"], 1):
        for arm, row in group.items():
            try:
                check_row(row, arm, prompt)
            except (TypeError, KeyError, ValueError) as e:
                raise ValueError(f"{prompt}, round {i}, {arm}, {e}") from e
    for base, alternatives in (("layer", ["meta", "issue"]), ("meta", ["issue"])):
        result = data["median_paired_speedup_over_" + base]
        fields(result, [p+"_"+k for p in PHASES for k in TIMES])
        for p in PHASES:
            for k in TIMES:
                values = result[p+"_"+k]
                fields(values, alternatives)
                for arm, ratio in values.items():
                    expected = median(g[base][p][k]/g[arm][p][k] for g in data["rounds"])
                    need(seconds(ratio) and expected == ratio, "Reported paired speedup does not match rows")


def journal_bytes(data):
    # The journal had a header, one compact JSON line per launch and a final completion marker.
    plan = {k:v for k,v in data.items() if not k.startswith("median_") and k != "server_sha256"}
    plan["rounds"] = []
    rows = [dict(round=i, mode=m, row=r) for i,g in enumerate(data["rounds"], 1) for m,r in g.items()]
    events = [plan, *rows, dict(server_sha256=data["server_sha256"], complete=True)]
    return b"".join((json.dumps(e, allow_nan=False, separators=(",", ":"))+"\n").encode() for e in events)
