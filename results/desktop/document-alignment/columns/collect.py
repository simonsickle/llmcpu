"""Add new, verified column80 reports to a local working copy of the archive."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import archive as a


def collect(directory):
    here = a.HERE
    with TemporaryDirectory(dir=here) as scratch:
        stage = Path(scratch)
        for item in ("replay", "receipts", "frozen.json"):
            (stage / item).symlink_to(here / item)
        shutil.copytree(here / "raw", stage / "raw")
        manifest = a.load((here / "records.json").read_bytes())
        additions = []
        for key in sorted(a.PROOFS | {a.TIMING}):
            report = directory / ("column80-" + key + ".json")
            if not report.is_file():
                continue
            raw = report.read_bytes()
            log = report.with_suffix(".log").read_bytes()
            if key in manifest:
                a.check(manifest[key]["raw"] == a.sha(raw) and manifest[key]["log"] == a.sha(log),
                        "Existing report changed: " + key)
                continue
            zipped = gzip.compress(raw, compresslevel=5, mtime=0)
            manifest[key] = dict(raw=a.sha(raw), gzip=a.sha(zipped), log=a.sha(log))
            for suffix, data in ((".json.gz", zipped), (".log", log)):
                dest = key + suffix
                with (stage / "raw" / dest).open("xb") as f:
                    f.write(data)
                additions.append(dest)
        new = stage / "records.json"
        new.write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        try:
            a.HERE = stage
            a.records(partial=True)
        finally:
            a.HERE = here
        if additions:
            for item in additions:
                os.link(stage / "raw" / item, here / "raw" / item)
            os.replace(new, here / "records.json")
        print(f"Verified {len(manifest)} records. Added {len(additions)//2}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Original column80-*.json and corresponding .log files")
    collect(p.parse_args().directory.resolve(strict=True))
