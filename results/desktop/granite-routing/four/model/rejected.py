"""Verify the two rejected preflight runs and optionally restore their unchanged driver."""
import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = b"    with patch.dict(req.CASES, {} if short else {LATE:(509,32)}):"
NEW = (b"    with (patch.dict(req.CASES, {} if short else {LATE:(509,32)}),\n"
       b"          patch.multiple(req, BATCH=BATCH, CPUS=CPUS)):")
NAMES = {
    "mapped":"e9aa7dbb88321f2ddfc628ec5868d8832d50212f33d693c21d0101a31d19d96c",
    "repack":"b0f81f3f78a76f62a7ba3122d8fccbc762f74ba668822df3405d3a96f94da099",
}
OLD_FILES = {
    "run.py":"04af3eb223936c615ba30782f678068b9534ec14ad739d24b87ff9fcb13bf52a",
    "study.py":"99cdac6f21e38474625dc1173f56d0fdd5b3a81cce5ba4da72c66f1b0faaad6e",
    "sources.json":"e8349c92b66450ef2383cb24d590c0fe6e6d21c2771d2dc81f8c187a6cdf2e7d",
}


def verify(out=None):
    files = {k:(HERE/k).read_bytes() for k in OLD_FILES}
    files["study.py"] = files["study.py"].replace(NEW,OLD)
    for name,raw in files.items():
        if sha256(raw).hexdigest()!=OLD_FILES[name]:
            raise ValueError("Old program reconstruction changed " + name)
    for layout,h in NAMES.items():
        log = (HERE/"rejected"/f"rows456-scores-{layout}.log").read_bytes()
        if sha256(log).hexdigest()!=h or not log.endswith(b"ValueError: Unexpected CPU or cache settings\n"):
            raise ValueError("Rejected log changed " + layout)
        accepted = (HERE/"raw"/f"rows456-v2-scores-{layout}.log").read_bytes()
        if log.splitlines()[:3]!=accepted.splitlines()[:3]:
            raise ValueError("Different fixed-check receipts " + layout)
    if out:
        out.mkdir()
        for name, data in files.items():
            with (out/name).open("xb") as f:
                f.write(data)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore",type=Path,help="New folder inside the llmcpu repository")
    verify(parser.parse_args().restore)
    print("Both original rejections and the complete rejected program checked.")
