"""Reconstruct the measured code from pinned text and staged diffs, without Git."""
import argparse
import ast
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BUILD = "5aaa6fc8818b5e355aac75b554ec937198bd4a208db388480a74fbf67b275654"
DRIVER = HERE / "driver"
SERVER = "09bcf92b5d1439382c1b47f247fac7bdda9f7d6131b898691bf5b26e958a879d"


def sha(blob):
    return sha256(blob).hexdigest()


def need(ok, label):
    if not ok:
        raise ValueError(label)


def read(blob):
    def unique(items):
        out = dict(items)
        need(len(out) == len(items), "Duplicate JSON key")
        return out
    def invalid(value):
        raise ValueError("Invalid number in JSON")
    return json.loads(blob, object_pairs_hook=unique, parse_constant=invalid)


def unpack(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".gz" else data


# The same strict unified-diff rules used by batching/rebuild83/provenance.py.
def object_id(kind,data):
    return sha256(kind+b" "+str(len(data)).encode()+b"\0"+data).digest()


def changes(data):
    text=data.decode()
    result={}
    sections=re.split(r"(?m)^diff --git ",text)
    git=len(sections)>1
    if not git:
        sections=re.split(r"(?m)(?=^--- a/)",text)
    need(not sections[0],"patch prefix")
    for part in sections[1:]:
        head,*hunks=re.split(r"(?m)^@@ ",part)
        lines=head.splitlines()
        need(hunks and lines[-1].startswith("+++ b/"),"missing hunk")
        name=lines[-1][6:]
        need(re.fullmatch(r"(scripts|src/desktop|tests|examples)/[A-Za-z0-9_.-]+",name)
             and name not in result and name.split("/")[-1] not in (".",".."),"patch path")
        new=lines[-2]=="--- /dev/null"
        need(new or lines[-2]=="--- a/"+name,name+" before path")
        index=None
        if git:
            need(lines[0]==f"a/{name} b/{name}","Git filenames")
            rest=lines[1:-2]
            if new:
                need(rest and rest.pop(0)=="new file mode 100644","new mode")
            if rest:
                m=re.fullmatch(r"index ([a-f0-9]+)\.\.([a-f0-9]+)(?: 100644)?",rest[0])
                need(len(rest)==1 and m,"Git mode")
                index=m.groups()
        result[name]=(new,hunks,index)
    need(result,"empty patch")
    return result


def apply(tree,data):
    out=tree.copy()
    for name,(new,hunks,index) in changes(data).items():
        need(new==(name not in tree),"incorrect preimage "+name)
        original=tree.get(name,"")
        old=original.splitlines(True)
        result=[]
        p=0
        for hunk in hunks:
            header,*rows=hunk.splitlines(True)
            match=re.fullmatch(r"-(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*\n",header)
            need(match and all(r[0] in " +-" for r in rows),"bad hunk "+name)
            a,n,b,m=[int(v or 1) for v in match.groups()]
            a=max(0,a-1)
            need(a>=p and len(result)+a-p==b-1,"shifted hunk "+name)
            pre=[s[1:] for s in rows if s[0]!="+"]
            post=[s[1:] for s in rows if s[0]!="-"]
            need((len(pre),len(post))==(n,m) and old[a:a+n]==pre,"preimage "+name)
            result+=old[p:a]+post
            p=a+n
        out[name]="".join(result+old[p:])
        if index:
            before="0"*64 if new else object_id(b"blob",original.encode()).hex()
            after=object_id(b"blob",out[name].encode()).hex()
            need(before.startswith(index[0]) and after.startswith(index[1]),"Git blob IDs "+name)
    return out




def inventory(source):
    """Read data literals, leaving the original downloader unexecuted."""
    nodes = {s.targets[0].id:s.value for s in ast.parse(source).body
             if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)}
    table = nodes["PACKAGES"]
    packages = {k.value:v.elts for k,v in zip(table.keys, table.values, strict=True)}
    lines = ["Alias\tRepository\tFilename\tBytes"]
    for alias, size in ast.literal_eval(nodes["SINGLE_FILE_BYTES"]).items():
        repo, files = packages[alias][0], packages[alias][-1]
        org = ast.literal_eval(nodes[repo.value.id])[0] if isinstance(repo, ast.Starred) else repo.value
        need(len(files.keys) == 1, "Expected a single GGUF")
        lines.append("\t".join([alias, org, files.keys[0].value, str(size)]))
    return ("\n".join(lines) + "\n").encode()


def contents(tree):
    return {k:sha(v.encode()) for k,v in tree.items()}


@lru_cache(maxsize=1)
def provenance():
    raw = (HERE/"build.json").read_bytes()
    need(sha(raw) == BUILD, "Build manifest digest")
    meta = read(raw)
    for name, code in meta["files"].items():
        file = HERE/name
        need(not file.is_symlink() and sha(file.read_bytes()) == code, "Changed build file " + name)
    receipt = HERE / "receipts"
    for key, name in (("base","base"), ("bundle83","previous"), ("resident84","tree")):
        need((receipt/name).read_text() == meta[key] + "\n", key + " receipt")
    need((receipt/"binaries.sha256").read_text() == SERVER+"  build/resident84/llama-server\n" and
         meta["server"] == SERVER and (receipt/"checker.sha256").read_text().split()[0] == meta["checker"],
         "Wrong build fingerprints")
    for mode, active in (("ungrouped",0), ("wide",12), ("restricted",0)):
        need(f"Paired KV matched all 33 chunks, {active} used AVX-512." in
             (receipt/(mode+".log")).read_text(), mode + " attention guard")
    need("List and table predictions" in (receipt/"column.log").read_text() and
         b"resident84 complete" in unpack(receipt/"residentbuild.log.gz"), "Incomplete build checks")

    material = {f.name.removesuffix(".gz"):unpack(f) for f in DRIVER.iterdir() if f.is_file()}
    native = read(material["native.json"])
    need(native["bundle_tree"] == meta["bundle83"] and native["bundle_base"] == meta["base"],
         "Bundle tree origin")
    src = HERE / "source"
    first = read(unpack(src/"preimages.json.gz"))
    need(contents(first) == meta["preimages"], "Base preimages")
    bundle = apply(first, unpack(src/"bundle83.patch.gz"))
    overlay = unpack(src/"overlay.patch.gz")
    result = apply(bundle, overlay)
    need(result == apply(first, unpack(src/"release.patch.gz")), "Combined release patch")
    need(material["candidate.patch"] == unpack(src/"author.patch.gz") and
         sha(material["candidate.patch"]) == native["candidate_patch"] and
         sha(material["resident-only.patch"]) == native["resident_patch"], "Author patch")
    need(apply(bundle, material["candidate.patch"]) == result, "Candidate and staged patch disagree")
    affected = {k for k in result if result[k] != bundle.get(k)}
    before, after = contents(bundle), contents(result)
    need(affected == set(native["before"]) == set(native["after"]) and len(affected) == 7,
         "Unexpected overlay scope")
    for k in affected:
        need([before[k],after[k]] == [native["before"][k],native["after"][k]], "Overlay file " + k)
    resident = apply(bundle, material["resident-only.patch"])
    files = {"src/desktop/" + name for name in ("slot_context.inc", "slots.hpp", "prefix_blocks.cmake")}
    need({k for k in resident if resident[k] != bundle[k]} == files and
         all(resident[k] == result[k] for k in files), "Standalone resident delta")
    for name, code in read(material["launcher.json"]).items():
        need(after["scripts/"+name] == code, "Launcher source " + name)
    need(inventory(result["scripts/fetch_desktop.py"]) == material["inventory.tsv"], "Registry contents")
    return material, (first, bundle, result)


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--materialize", type=Path, help="Create a fresh directory for the exact pilot files")
    options.add_argument("--source", type=Path, help="Check the affected files in a rebuilt checkout")
    options.add_argument("--stage", choices=("base","bundle83","resident84"), default="resident84")
    args = options.parse_args()
    material, trees = provenance()
    if args.materialize:
        args.materialize.mkdir(parents=True, exist_ok=False)
        for k, data in material.items():
            with (args.materialize/k).open("xb") as out:
                out.write(data)
    if args.source:
        which = ("base","bundle83","resident84").index(args.stage)
        for k, data in trees[which].items():
            need((args.source/k).read_bytes() == data.encode(), "Source mismatch " + k)
    print("Replayed the base, bundle83 and resident84 changes and checked all seven overlay files.")


if __name__ == "__main__":
    main()
