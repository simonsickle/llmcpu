"""Offline validation of whole-model CPU read-hint trials."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GRANITE, OSS = "granite-moe", "gpt-oss-20b"
ARMS = "off", "early", "late"
PROMPTS = "tiny", "short", "code"
STEPS = 8
CHUNKS = (1, 3, 4, 7, 8, 17, 32, 128, 256)
COUNTERS = {"read_bytes", "minor_faults", "major_faults"}
SINGLE = {GRANITE: 182845440, OSS: 1269043200}
HINT = re.compile(r"llmcpu output hint (off|early|late) (tied|separate) tensor (\d+) end (\d+) "
                  r"start (\d+) calls (\d+) bytes (\d+) error (\d+) ns (\d+)")
DEMAND = re.compile(r"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes (\d+) "
                    r"hint_bytes (\d+) fallback 0")
STREAMING = "llmcpu enabled GGUF expert streaming"
DENSE = "llmcpu prefetched dense GGUF tensors"
SOURCE = "ee0e00b3db3e68b7ab21f96f291e88d6daf26c89f5888c383cc78f6a3c20e94d"
REFERENCES = "d052861677dfbfaf099ef61a00701341ad85cb63ea6c5bccd5b05212fec09cb7"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def unique(items):
    d = dict(items)
    require(len(d) == len(items), "Duplicate JSON key")
    return d


def load(p):
    return json.loads(p.read_bytes(), object_pairs_hook=unique)


def count(x):
    return type(x) is int and x >= 0


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def is_sha(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}", x)


def validate_sources(repo=None, patched=False):
    require(digest(HERE / "source.json") == SOURCE, "Source manifest changed")
    source = load(HERE / "source.json")
    require(digest(HERE / "pilot.patch") == source["patch_sha256"], "Patch changed")
    if repo is not None:
        hashes = source["source"] | (source["modified"] if patched else {})
        for name, want in hashes.items():
            require(digest(repo / name) == want, "Source changed: " + name)


require(digest(HERE / "references.json") == REFERENCES, "Numerical references changed")
REF = load(HERE / "references.json")
MODELS = REF["models"]


def legacy():
    for name, sha in REF["legacy_files"].items():
        p = HERE / "legacy" / name
        require(digest(p) == sha, "Modified historical evidence")
        report = load(p)
        require(report["model"] == GRANITE and report["weights"] == p.stem and report["scores"] == "decode"
                and report["model_sha256"] == MODELS[GRANITE]["model_sha256"]
                and report["exe_sha256"] == REF["legacy_checker_sha256"] and report["drop_gguf"] is True
                and report["steps"] == 12 and report["cpus"] == [0, 2, 4] and report["threads"] == 3,
                "Historical configuration changed")
        group, = report["rounds"]
        require(tuple(group) == ARMS, "Historical arms")
        for arm, row in group.items():
            stream = p.stem == "stream-gguf"
            hints = row["layer_hint_bytes"]
            require(row["prelaunch_resident_pages"] == 0 and row["scores"] == MODELS[GRANITE]["decode"]
                    and row["head_bytes"] == (0 if arm == "off" else 49155 * 840)
                    and row["layer_selected_bytes"] == [SINGLE[GRANITE]] * (13 if stream else 0)
                    and len(hints) == (13 if stream else 0) and (sum(hints) > 0) == stream
                    and all(count(v) and v <= SINGLE[GRANITE] for v in hints), "Historical score or byte drift")


def schedule(prompt, rounds):
    shift = PROMPTS.index(prompt)
    return [[ARMS[(int(i) + shift) % 3] for i in order]
            for order in ("012", "120", "201", "021", "210", "102")] * (rounds // 6)


def check_hint(line, model, arm):
    marker = HINT.fullmatch(line)
    tied = model == GRANITE
    require(marker and marker.group(1, 2) == (arm, "tied" if tied else "separate"), "Wrong phase or tensor")
    tensor, end, start, calls, n, err, _ = map(int, marker.groups()[2:])
    width = 49155 * 840 if tied else 201088 * 3060
    expected = tensor if tied else ((end - (128 << 20) + 4095) // 4096) * 4096
    require(tensor > 0 and tensor % 32 == 0 and end == tensor + width and end <= MODELS[model]["bytes"] and
            tensor <= start == expected < end and err == 0, "Invalid head bounds or refused hint")
    if arm == "off":
        require(calls == n == 0, "Unexpected control reads")
    else:
        require(n == end - start and calls == (20 if tied else 64), "Incomplete head reads")
    return tensor, end, start


def dispatch(meta, arm, row):
    model = meta["model"]
    scored = meta["kind"] != "timing"
    stream = meta["weights"] == "stream-gguf"
    hint = check_hint(row["hint"], model, arm)
    lines = row["trace"]
    require(type(lines) is list and (STREAMING in lines) == stream and lines.count(STREAMING) <= 1
            and lines.count(DENSE) <= int(stream), "Wrong reader")
    if model == GRANITE:
        require(any(line.startswith("llmcpu Q4_K ") and line.endswith("AVX-512 VNNI")
                    for line in lines), "No AVX-512 Q4_K")
    else:
        require(all(f"llmcpu {tag} rows AVX-512 VNNI" in lines for tag in ("Q8_0", "MXFP4")),
                "No AVX-512 Q8_0/MXFP4")
    require(("llmcpu checker repack disabled" in lines) == scored, "Wrong executable layout")
    selected, submitted = [], []
    for line in lines:
        if line.startswith("llmcpu raw GGUF demand"):
            event = DEMAND.fullmatch(line)
            require(event, "Unsupported layer dispatch")
            logical, advised = map(int, event.groups())
            require(advised <= logical, "Invalid expert hint accounting")
            selected.append(logical)
            submitted.append(advised)
        elif line not in (STREAMING, DENSE, "llmcpu checker repack disabled"):
            require(line.startswith(("llmcpu Q4_K ", "llmcpu Q8_0 ", "llmcpu MXFP4 ")) and
                    line.endswith("AVX-512 VNNI"), "Unexpected diagnostic")
    graphs = len(CHUNKS) if meta["kind"] == "full" else meta["steps"] + 1 if scored else 2 * STEPS
    require(len(selected) == (graphs if stream else 0), "Incomplete graph coverage")
    for i, logical in enumerate(selected):
        inputs = CHUNKS[i] if meta["kind"] == "full" else 1 if scored or i % STEPS else 8
        require(SINGLE[model] <= logical <= min(inputs, 4 if model == GRANITE else 8) * SINGLE[model]
                and (model != OSS or logical % (SINGLE[OSS] // (24 * 4)) == 0),
                "Unexpected routed byte count")
    if stream and meta["drop_gguf"]:
        require(sum(submitted[:graphs if scored else STEPS]) > 0, "No cold expert reads")
    if not scored:
        require(selected[:STEPS] == selected[STEPS:], "Repeat used different expert bytes")
    return hint, selected


def timing(row):
    require(positive(row["setup_s"]) and is_sha(row["input_sha256"]), "Invalid launch or input")
    for name in ("first", "repeat", "launch"):
        part = row[name]
        fields = COUNTERS | {"wall_s", "ttft_s"}
        if name != "launch":
            fields.add("output_sha256")
        require(set(part) == fields and positive(part["wall_s"]) and positive(part["ttft_s"]) and
                part["wall_s"] >= part["ttft_s"], "Invalid request record")
    for name in ("ready", "through_repeat"):
        require(set(row[name]) == COUNTERS, "Unexpected counter")
    before = row["launch"]["wall_s"] - row["first"]["wall_s"]
    require(before + 1e-9 >= row["setup_s"] and math.isclose(row["launch"]["ttft_s"],
            before + row["first"]["ttft_s"], abs_tol=1e-9), "Incorrect first-token accounting")
    for key in COUNTERS:
        require(all(count(row[k][key]) for k in ("ready", "first", "repeat", "launch", "through_repeat"))
                and row["ready"][key] + row["first"][key] == row["launch"][key]
                and row["launch"][key] + row["repeat"][key] <= row["through_repeat"][key],
                "Incorrect counter accounting")
    diff = row["first_minus_repeat"]
    require(set(diff) == COUNTERS | {"wall_s", "ttft_s"} and
            all(diff[k] == row["first"][k] - row["repeat"][k] for k in diff), "Bad warm-repeat delta")
    output = row["first"]["output_sha256"]
    require(is_sha(output) and output == row["repeat"]["output_sha256"] and
            row["delivery"] == [output, output], "Delivered IDs differ")
    return row["input_sha256"], output


def validate_row(meta, arm, row):
    pages = row["prelaunch_resident_pages"]
    ref = MODELS[meta["model"]]
    require(count(pages) and pages <= (ref["bytes"] + 4095) // 4096 and
            (not meta["drop_gguf"] or pages == 0), "Unexpected prelaunch residency")
    observed = dispatch(meta, arm, row)
    fields = {"prelaunch_resident_pages", "hint", "trace"}
    if meta["kind"] == "timing":
        require(set(row) == fields | {"setup_s", "input_sha256", "delivery", "first", "repeat", "ready",
                                      "through_repeat", "launch", "first_minus_repeat"}, "Timing fields")
        return observed, timing(row)
    require(set(row) == fields | {"scores"} and row["scores"] == ref[meta["kind"]],
            "Changed input, prefix, top IDs or vocabulary scores")
    return observed, None
