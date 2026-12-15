"""Check the historical archive, including the original failed equality assertion."""
import argparse
from pathlib import Path
import re

import audit
from audit import require,sha
import pair_diff
import verify

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "database.json":"5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4",
    "paired-v2.json":"dca54f4b98ff685b10c555b68c97afc983f2265a117695392f764de60cf01c25",
    "paired-stable.json":"c1e8a46572499980e40a455704866f2fff2885915655a3137515a88834f86472",
}
SOURCES = ("build.sh","build-pairs.sh","routes.cpp","audit.py","capture.py",
           "verify.py","paired.py","pair_diff.py","paired_v2.py","paired_stable.py")
FILES = {*EXPECTED,*SOURCES,"test_audit.py","test_pairs.py","test_reports.py","test_diff.py",
         "archive.py","link.json","rejected.txt","README.md"}


def event_bytes(single,doc):
    """Expand the compact grouped evidence to the exact native event protocol."""
    lines = []
    for g,order in enumerate(doc["order"]):
        for layer,first in enumerate(order):
            if g:
                a,b = (int(doc[key][g-1][layer],16) for key in ("occupied","shared"))
                counts = [int(bool(a&(1<<i)))+int(bool(b&(1<<i))) for i in range(32)]
                tokens = 2
            else:
                counts,tokens = verify.multiplicities(single,0,layer)
            for op in ("gud" if first=="g" else "ugd"):
                lines.append(audit.line(len(lines),layer,op,counts,tokens))
    raw = "".join(lines).encode()
    require(sha(raw)==doc["hint_sha256"],"event stream")
    return raw


def rejection(single,ordinary):
    """Recreate the diagnostics emitted by the first strict width-two check."""
    run = ordinary["runs"]["observed"]
    ref = single["runs"]["upstream"]
    first = pair_diff.score_delta(ref,run)["changed_scores"][0]
    lines = [f"width-two {run['binary_sha256']}",
             f"width-two mismatch after input {first}, got {run['rows'][first]}, expected {ref['rows'][first]}"]
    try:
        verify.grouped_events(single,event_bytes(single,ordinary))
    except ValueError as exc:
        lines.append(f"ValueError: {exc}")
        return lines
    raise ValueError("ordinary control no longer rejects strict grouping")


def links(root, single, ordinary, ordered):
    record = audit.read(root/"link.json")
    binaries = {"check-routes":single["runs"]["observed"]["binary_sha256"],
                "check-pairs":ordinary["runs"]["observed"]["binary_sha256"],
                "upstream-check-desktop-logits":single["runs"]["upstream"]["binary_sha256"]}
    require(record["binaries"]==binaries and
            binaries["check-pairs"]==ordered["observed"]["binary_sha256"],"binary identities")
    require(record["sources"]=={name:sha((root/name).read_bytes()) for name in SOURCES},
            "observer and launcher identities")
    captured = (root/"pair_diff.py").read_bytes().split(b"\n\ndef reconstruct(",1)[0]
    require(record["paired_v2_helper"]=={"bytes":len(captured),"sha256":sha(captured)} and
            sha(captured)=="f42cc3268977a10915ad4bb906b77c5096e3ed7f6b7951649ae4b72ae43fc9bc",
            "width-two capture helper prefix")
    grouped = (root/"routes.cpp").read_text().replace("(x->ne[2] != 1 && x->ne[2] != 32)",
                    "(x->ne[2] != 1 && x->ne[2] != 2 && x->ne[2] != 32)")
    require(sha(grouped.encode())==record["grouped_cpp"],"grouped observer source")
    sibling = audit.read(root.parent/"build.json")
    require(record["llmcpu"]==sibling["llmcpu"] and record["llama_cpp"]==sibling["llama.cpp"],
            "base revisions")
    shared = record["shared_inputs"]
    require(set(shared)=={"desktop_logits.cpp.o","libllama.a","libggml.a","libggml-cpu.a","libggml-base.a"}
            and all(audit.digest(d) for d in shared.values()),"static link inputs")
    for key in ("libggml.a","libggml-cpu.a","libggml-base.a"):
        require(shared[key]==sibling["build"][key],"different graph libraries")
    log = (root/"rejected.txt").read_text().splitlines()
    require([log[0],log[1],log[-1]]==rejection(single,ordinary),"initial rejection changed")
    frames = 0
    for i,line in enumerate(log):
        if line.startswith('  File "'):
            m = re.fullmatch(r'  File "(paired|verify|audit)\.py", line (\d+), in (\w+|<module>)',line)
            require(m is not None,"traceback file")
            src = (root/(m[1]+".py")).read_text().splitlines()
            require(src[int(m[2])-1].strip()==log[i+1].strip(),"traceback source changed")
            frames += 1
    require(frames==5 and audit.digest(record["original_rejection_sha256"]),"traceback coverage")


def check(root,repo):
    sums = {}
    for row in (root/"SHA256SUMS").read_text().splitlines():
        digest,name = row.split("  ",1)
        require(name in FILES and name not in sums and sha((root/name).read_bytes())==digest,
                "invalid archive entry "+name)
        sums[name]=digest
    require(set(sums)==FILES and all(sums[k]==v for k,v in EXPECTED.items()),"historical files")
    one,two,three = [root/key for key in EXPECTED]
    result = pair_diff.verify_files(one,two,repo,three)
    single,ordinary,ordered = [audit.read(f) for f in (one,two,three)]
    require(single["cpus"]==[0,2,4] and single["steps"]==64 and ordinary["swa_tokens"]==128,
            "experiment metadata")
    require(result["histogram"]==[124,183,228,188,45] and
            single["overlap"]["aligned"]["histogram"]==[126,188,229,180,45] and
            len(result["route_changes"])==53 and
            result["route_changes"][0]==[8,17,"00210910","00200810","00214910","00000810"],
            "historical expert differences")
    require(not any(result["upstream_vs_observed"].values()) and
            result["singleton_vs_observed"]==result["singleton_vs_upstream"]==
            dict(changed_scores=list(range(2,64)),changed_winners=[[25,1131,69974],[27,279,793]]),
            "historical score differences")
    links(root,single,ordinary,ordered)
    strict = verify.grouped_events(single,event_bytes(single,ordered))
    require(strict=={k:ordered[k] for k in strict},"ordered control")
    print("PASS",len(sums),"archive entries, 64 rows, 768 layer pairs, expected rejection and ordered recovery")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("."))
    check(HERE,p.parse_args().repo)
