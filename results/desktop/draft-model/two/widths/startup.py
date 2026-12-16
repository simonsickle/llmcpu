"""Check projection markers before any chat on the width study's measured server."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
from hashlib import file_digest
import os
import draft as r


def startup(root, pins, proposal):
    r.snapshot(root, pins)
    r.need(sorted(os.sched_getaffinity(0)) == r.CPUS, "Expected three study CPUs")
    local = r.g.operators(root)
    models = r.base.resolve(local, proposal)
    for key, path in models.items():
        with path.open("rb") as fp:
            r.need(file_digest(fp, "sha256").hexdigest() == r.MODELS[key]["sha256"], "Model changed")
    # Keep the full launch and readiness checks but send no chat requests.
    with patch.object(r, "names", return_value=()):
        for phase in ("check", "avx2"):
            m = r.config(pins, phase)
            for arm in r.ARMS:
                e = r.launch(root, local, models, m, arm)
                r.need(not e["rows"] and not e["trace"], "Unexpected chat events before the first request")
                markers = e["kernels"]
                two = markers.count(r.trace.TWO)
                four = markers.count(r.trace.FOUR)
                print(f"{phase} {arm} no requests, two-input split {two}, four-input split {four}", flush=True)
                r.need(two == int(phase == "check" and arm != "direct") and four == 0, "Startup markers")
    r.snapshot(root, pins)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("source", "pins", "draft-model"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    startup(args.source.resolve(strict=True), args.pins.read_bytes(), args.draft_model)
