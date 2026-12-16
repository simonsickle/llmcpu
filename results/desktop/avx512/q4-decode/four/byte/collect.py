"""Replay all eight rounds for the two Q4_K x4 inner loops."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"gemv.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import gemv
import native

# The prior comparison binds the server, input manifests and native
# transcript, validates each diagnostic and recalculates the clock ratios.
checks = build.helper("collect.py","cb5a4f201cc413c174c0148b1190c58c12b1dd8e206d672dc90e45502e724e6d")
archive,CASES,manifest,verify_times = checks.archive,checks.CASES,checks.manifest,checks.verify_times


def name(key,ext):
    return f"dot302-{key}.{ext}"


def report(records):
    text = checks.base.report(records).decode()
    heading = "# Four mapped Q4_K rows per activation"
    first = "A runs the existing single-row code. B requests groups of four rows."
    gemv.need(text.count(heading)==text.count(first)==1 and
              text.count("six A/B times")==sum(k.endswith("-time") for k in records),
              "Earlier report changed")
    text = text.replace(heading,"# Byte dot products in the four-row Q4_K decoder")
    text = text.replace(first,"Both settings request four rows at a time. A uses the earlier multiply-add loop. "
                      "B requests byte dot products. The marker counts use of the new loop. "
                      "EOS is ignored for fixed-length work. Counts include 16 warm-up tokens and 112 measured tokens.")
    return text.replace("six A/B times","eight A/B times").replace("x4 marker","Byte-dot marker").encode()


checks.base.name = archive.name = checks.name = name
archive.report = report

if __name__=="__main__":
    checks.base.main(folder=HERE)
