"""Offline checks for the Granite mapped-expert prototype and any archived runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from measure import run

HERE = Path(__file__).resolve().parent
RAW = HERE/"raw"
PINS = {
    "raw/link.log": "9e7bad9568ca58e50de3929469c1b87f0612c99e5fe56ab01da08a08cf684d7d",
    "raw/checker.sha256": "2ea67ef85e3a8b48455f3d72bd2fdb814bd29949c0b5c8b47d995537469fc5b7",
    "measure/PREFIX.md": "aeb7a5a5a84a5eef3f1ea9076ce27a0e2cc88d982d85cab839ecc566686de0c7",
    "measure/test_markers.py": "e92d207d7901f9394acee606c0fe7bffac8b229d2a8fe64ab7b5f12e1b4408a0",
    "raw/build.log": "0febd857a874b8d9bd2a5dba680fe5d3a56aeb796f18267320919d37eb443e0a",
    "raw/driver.sha256": "2f77c190da3cf568f59a01df8004a5c2f91271828de42531f2b8e2968811ecb3",
    "raw/units.sha256": "77693c542b326e9a5629e9e452aca1772fcba2df1de08fe88686263a528f1ddd",
    "raw/evidence.sha256": "f497da0d151f3b8ac3dc225464f92e7748b61c731ae00599caadaa83538e49ab",
    "measure/run.py": "cbab5d9863dac398b09cffb32d41ea2638288db45e37c0cc72b8746a2141af98",
    "measure/link.sh": "2f5b188c06d0c92e4f8c4df894b0996a3d5a1b34fbc912a0ed417bf8c3e1e8c5",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def native():
    for name, expected in PINS.items():
        run.need(digest(HERE/name) == expected, "Changed input " + name)
    for manifest, root in (("driver", HERE/"v3"), ("evidence", RAW)):
        for line in (RAW/f"{manifest}.sha256").read_text().splitlines():
            expected, name = line.split("  ")
            if name in {"guard", "dispatch.o", "matmul.o"}:
                continue
            run.need(digest(root/name) == expected, "Changed file " + name)
    active = 2 * 2 * 2 * 6
    controls = 2 * 2 * 2
    n = active + controls
    k, h, fan = 1024, 512, 8
    stock_values = fan * (3*h+k)
    visible_values = k*(2*fan+1)
    compared = n*(stock_values+visible_values) + active*stock_values
    line = (f"PASS Granite pipeline graphs={2*n} fused={active} experts={active*fan} rejects=42 "
            f"fp32={compared} q8k_bytes={active*fan*6*292}")
    log = (RAW/"build.log").read_text().splitlines()
    run.need(line in log and (RAW/"guards/normal.log").read_text().splitlines()[-1] == line,
             "Incomplete positive check")
    run.need(log.count("PASS Granite pipeline disabled") == 10, "Disabled checks")


def reports():
    proofs = {}
    timings = []
    for path in sorted(RAW.glob("*.json")):
        doc = json.loads(path.read_bytes())
        run.audit(doc)
        config = doc["config"]
        run.need(config["driver"] == PINS["measure/run.py"], "Changed measurement script")
        run.need((RAW/"checker.sha256").read_text().strip() == config["candidate"]+"  "+run.EXE,
                 "Different checker")
        if "trials" in doc:
            timings.append((path, doc))
        else:
            proofs[digest(path)] = path, doc
    for path, doc in timings:
        run.need(doc["proof"] in proofs, "Missing matching proof")
        _, ref = proofs[doc["proof"]]
        run.need(all(doc[k] == ref[k] for k in ["reference", "trace", "config", "schema", "control"]),
                 "Changed reference or coverage")
    return sorted(proofs.values()), timings


def summary():
    native()
    proofs, timings = reports()
    lines = ["# Mapped Granite expert pipeline", "",
             "[Method and rebuild](README.md) · [Source patch](v3/candidate.patch) · "
             "[Graph log](raw/guards/normal.log) · [Build log](raw/build.log)", "",
             "The native guard compared **3,104,768 FP32 values** and **672,768 activation bytes**. "
             "It ran 112 synthetic graphs, including 48 complete fusions with 384 observed experts. "
             "It also checked 42 rejected inputs and ten disabled settings.", ""]
    if proofs:
        lines += ["## Full vocabulary checks", "",
                  "Every continuation score matched the mapped upstream replay byte for byte "
                  "in both arms. The [two-output control](measure/PREFIX.md) independently checks the prefix events and compares another 98,310 scores per arm. The table separates the primary continuation score counts from prefix and decode fusion events.", "",
                  "| Proof | CPU IDs | Prefix | Steps | Singleton FP32 per arm | Prefix calls | Decode calls |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for path, doc in proofs:
            c = doc["config"]
            mask = ", ".join(map(str, c["cpus"]))
            lines.append(f"| [{path.stem}](raw/{path.name}) | {mask} | {c['prefix']} | {c['steps']} | "
                         f"{doc['reference']['scores']:,} | {(c['prefix']+255)//256} | {24*c['steps']:,} |")
        lines.append("")
    if timings:
        lines += ["## Warm singleton graph clocks", "",
                  "Times are independent median milliseconds per singleton. Ratios divide prior time "
                  "by candidate time within each process pair. A win requires a shorter candidate time.", "",
                  "| Timing | Prior ms | Fused ms | Median ratio | Wins | Prior first | Fused first |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for path, doc in timings:
            records = doc["trials"]
            pairs = [{r["arm"]:sum(r["us"])/len(r["us"])/1000 for r in records[i:i+2]}
                     for i in range(0,24,2)]
            wall = [p[0]/p[1] for p in pairs]
            orders = [median(value for value, arm in zip(wall, run.ORDER) if arm == s) for s in "01"]
            lines.append(f"| [{path.stem}](raw/{path.name}) | {median(p[0] for p in pairs):.3f} | "
                         f"{median(p[1] for p in pairs):.3f} | {median(wall):.4f}× | "
                         f"{sum(r>1 for r in wall)}/12 | {orders[0]:.4f}× | {orders[1]:.4f}× |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    text = summary()
    dst = HERE/"summary.md"
    if args.write:
        dst.write_text(text)
    run.need(dst.read_text() == text, "Stale summary")
    print("Verified native graph checks, source manifests and archived replay summaries.")
