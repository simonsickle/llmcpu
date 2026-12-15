"""Apply two explicit Python edits in memory and verify the candidate and patch."""
from argparse import ArgumentParser
from difflib import unified_diff
from gzip import decompress
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
BASE={"scripts/batch_prompts.py":"640232b623dffd21e227b379975645f4283c82b4faeea154c78dd93168e30b56"}
EXTRA="tests/test_prefix_tail.py"


def edit(name, source):
    def change(before, after):
        nonlocal source
        if source.count(before)!=1:
            raise ValueError("Unexpected source in "+name)
        source=source.replace(before,after)

    change("def complete_ids(",
'''def prefix_tail_order(prompts):
    """Maximize hits without adding any predecessors of the second row."""
    if len(prompts) < 3:
        return list(range(len(prompts)))
    # Any prefix of row zero deeper than both the second and last rows
    # must finish before row one in every optimal fixed-endpoint order.
    # Keep those hits, then prioritize row one. Continue by finishing
    # the deepest available group, breaking ties by original ordinal.
    overlap = reusable(prompts[0], prompts[-1])
    remaining = list(range(1, len(prompts)))
    order = [0]
    while remaining:
        current = prompts[order[-1]]
        best = max(remaining, key=lambda i: reusable(current, prompts[i]))
        if remaining[0] == 1 and reusable(current, prompts[best]) <= overlap:
            best = 1
        order.append(best)
        remaining.remove(best)
    return order


def complete_ids(''')
    change('''    # Submit the first row immediately. Keeping the last row fixed as well
    # preserves the number of cached blocks across window boundaries.''',
'''    # Submit the first row immediately. Preserve both endpoints whenever
    # another window might follow, without reading ahead to check for EOF.''')
    change('''        for i in prefix_order(prompts)[1:]:''',
'''        tail = len(rows) < window
        order = prefix_tail_order(prompts) if tail else prefix_order(prompts)
        for i in order[1:]:''')
    change('''                first += 1


def process''',
'''                first += 1
        if tail:
            return


def process''')
    change('''                        "Output stays in order. Later rows can wait for the window to fill.")''',
'''                        "Output stays in order. Later rows can wait for the window to fill. "
                        "A short final window may also move its last request.")''')
    return source


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("local-runs/index-check/window62"))
    parser.add_argument("--create",action="store_true")
    args=parser.parse_args()
    patch=[]
    after={}
    for name in (*BASE, EXTRA):
        candidate=HERE/"candidate"/name
        if name in BASE:
            data=(args.repo/name).read_bytes()
            if sha256(data).hexdigest()!=BASE[name]:
                raise ValueError("Changed input "+name)
            body=edit(name,data.decode()).encode()
            if args.create:
                with candidate.open("xb") as output:
                    output.write(body)
            if body!=candidate.read_bytes():
                raise ValueError("Changed candidate "+name)
        else:
            data=b""
            body=candidate.read_bytes()
        patch.append(f"diff --git a/{name} b/{name}\n")
        if not data:
            patch.append("new file mode 100644\n")
        patch.extend(unified_diff(data.decode().splitlines(True),body.decode().splitlines(True),
                                  fromfile=f"a/{name}" if data else "/dev/null",tofile=f"b/{name}"))
        after[name]=sha256(body).hexdigest()
    diff="".join(patch).encode()
    manifest=dict(base="window62",before={**BASE,EXTRA:None},after=after,sha256=sha256(diff).hexdigest())
    for name,body in (("candidate.patch",diff),("candidate.json",(json.dumps(manifest,indent=2)+"\n").encode())):
        if args.create:
            with (HERE/name).open("xb") as output:
                output.write(body)
        path=HERE/name
        archived=HERE/"candidate.patch.gz"
        stored=decompress(archived.read_bytes()) if name=="candidate.patch" and archived.exists() else path.read_bytes()
        if stored!=body:
            raise ValueError("Changed receipt "+name)
    print(manifest["sha256"],"launcher",after["scripts/batch_prompts.py"])


if __name__=="__main__":
    main()
