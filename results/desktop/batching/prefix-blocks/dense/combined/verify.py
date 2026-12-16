"""Verify the six dense-prefix changes, model-free selector and both server links."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/four/preset/collect.py").exists())
FOUR = ROOT/"results/desktop/kv-wide/four"
PRESET = FOUR/"preset"
sys.path.insert(0,str(PRESET))
import collect as earlier
from check import digest, encode, files, hashes, ledger, need, patched
import link_delta
from link import sha, SERVER

DELTA = "13c65553a8a885d4551ccbe77a263dacf66bdd45a216e89e4b555182f1f6ef70"
SOURCE = "b4c9d0803615c971416d986f3f3c1c77314499a86c1c94a78d78c5ecf17b5fde"
SET = ("scripts/local.py", "scripts/batch_prompts.py", "src/desktop/slot_context.inc",
       "src/desktop/slots.hpp", "src/desktop/prefix_blocks.cmake", "tests/test_prefix_blocks.py")
ARCHIVE = ("README.md", "verify.py", "link_delta.py", "fixture.cpp", "after.sha256", "release.patch.gz",
           "native.json.gz", "build.json")


def sums():
    return ledger({k:sha(HERE/k) for k in ARCHIVE})


def inspect(record, patch):
    earlier.source({k:(PRESET/k).read_bytes() for k in earlier.SOURCE}, None)
    pins = json.loads((FOUR.parent/"long/build.json").read_bytes())["sources"]
    for d in (earlier.native.BASE,FOUR):
        pins.update(hashes((d/"after.sha256").read_text()))
    pins.update(earlier.AFTER)
    old = record["originals"]
    need(set(old) == set(SET) and all(digest(body.encode()) == pins[k] for k,body in old.items()),
         "Changed baseline")
    changed = hashes((HERE/"after.sha256").read_text())
    need(digest(patch) == DELTA and set(changed) == set(SET) and changed == patched(old,patch), "Source changes")
    need(digest(ledger(pins | changed)) == SOURCE, "Other inputs")
    start, finish = record["stage"], record["finish"]
    need(all(key in start for key in (SOURCE, DELTA, "252 synthetic dense prefix gate checks passed",
         sha(HERE/"fixture.cpp"),record["guard"],"Ran 389 tests","OK (skipped=4)","PASS dense candidate")),
         "Fixture and unit tests")
    need(all(key in finish for key in ("Ran 389 tests","OK (skipped=4)","PASS dense candidate link")),
         "Linked suite")
    link = record["link"]
    base, result = link["control"],link["candidate"]
    control = json.loads((FOUR/"rebuild/build.json").read_bytes())["builds"]["normal"]["outputs"]
    need(all(base[k] == v for k,v in control.items() if k in base), "Clean parent")
    need(base[SERVER] == control[SERVER] == link["baseline"] and result[SERVER] != link["baseline"],
         "Control relink")
    stock = json.loads(gzip.decompress((ROOT/"results/desktop/avx512/prompt-attention/native.json.gz").read_bytes()))
    same = stock["links"]["normal"]
    need(same["link"] == link["link"] and
         all(same["control"][k] == base[k] for k in link["link"] if not k.startswith("-")), "Link inputs")
    need(link_delta.MEMBERS == link["members"] and len(link["dependencies"]) == 5, "Replacements")
    for lib,obj in link_delta.MEMBERS.items():
        need(link["link"].count(lib)==1 and link["dependencies"].count([obj,"slots.hpp"])==1 and
             f"PASS replaced {lib} {Path(obj).name}" in finish and
             base[obj] != result[obj] and base[lib] != result[lib], "Replacement "+lib)
    for mode,digest_ in (("control",base[SERVER]),("candidate",result[SERVER])):
        need(bool(re.search(r"^PASS .+ "+digest_+r"$",finish,re.M)), "Link record "+mode)
    return dict(binary=result[SERVER], control=base[SERVER], patch=DELTA, sources_sha256=SOURCE,
                driver=record["guard"], fixture_cases=252, dependencies=link["dependencies"],
                records=digest(encode(record)))


def record():
    stage = ROOT/"local-runs/slot98/dense98"
    work = Path("/dev/shm/dense98")
    old = ROOT/"local-runs/index-check/tune96"
    need((stage/"ready").exists() and (stage/"base").read_text().strip() == earlier.TREE,"Staging")
    earlier.source({k:(PRESET/k).read_bytes() for k in earlier.SOURCE}, old)
    need(digest(ledger(files(work/"src"))) == SOURCE,"Original export")
    link = json.loads((work/"relink/link.json").read_bytes())
    for d,key in [(Path("/dev/shm/full95/src"),"control"),(work/"src","candidate")]:
        for path,h in link[key].items():
            need(sha(d/"build/linux"/path) == h, path)
    need(sha(work/"relink/original") == link["baseline"], "Original executable")
    need(sha(HERE/"link_delta.py") == sha(stage.parent/"dense-record/link.py"),"Driver")
    data = dict(guard=sha(work/"guard"),link=link,originals={k:(old/k).read_text() for k in SET},
                stage=(stage.parent/"dense-stage.log").read_text(),
                finish=(stage.parent/"dense-verify.log").read_text())
    patch = (stage/"release.patch").read_bytes()
    need((stage/"after.sha256").read_bytes() == (HERE/"after.sha256").read_bytes(),"Stage manifest")
    summary = inspect(data,patch)
    for k,body in [("build.json",encode(summary)),("native.json.gz",gzip.compress(encode(data),mtime=0)),
                   ("release.patch.gz",gzip.compress(patch,mtime=0))]:
        with (HERE/k).open("xb") as stream:
            stream.write(body)
    with (HERE/"SHA256SUMS").open("xb") as stream:
        stream.write(sums())


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record",action="store_true",help="Seal the original recordings once")
    cli.add_argument("--source",type=Path)
    args = cli.parse_args()
    if args.record:
        record()
    need((HERE/"SHA256SUMS").read_bytes() == sums(),"Checksums")
    summary = inspect(json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes())),
                      gzip.decompress((HERE/"release.patch.gz").read_bytes()))
    need((HERE/"build.json").read_bytes() == encode(summary),"Build report")
    if args.source:
        need(digest(ledger(files(args.source))) == SOURCE,"Wrong export")
    print("PASS six files, 252 selector checks, original relink and dense server",summary["binary"])


if __name__ == "__main__":
    main()
