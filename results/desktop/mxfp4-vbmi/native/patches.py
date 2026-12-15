"""Verify the patch in this directory and optionally recover the exact input to a historical build."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
BASE = "567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a"
TREE = "e7a954a4d7f038c54b8126f4e77eb76f297df4bc4bd15f7da698ab38b3346c8f"
UPSTREAM = "88405c1afe4557e6e90e078650d94d61a3a568aa"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def validate(root=ROOT):
    build=json.loads((root/"build.json").read_bytes())
    require((build["base"],build["tree"],build["llama.cpp"])==(BASE,TREE,UPSTREAM),"Wrong build")
    clean=(root/"candidate.patch").read_bytes()
    require(digest(clean)==build["patch_sha256"] and all(line.rstrip()==line for line in clean.splitlines()),
            "Unexpected archive patch")
    # Git emits one space on blank context lines. The repository stores those lines empty.
    raw=re.sub(rb"(?m)^$(?=\n)",b" ",clean)
    require(digest(raw)==build["raw_patch_sha256"],"Git patch reconstruction")
    # The original source proposal used plain unified diff headers.
    author=re.sub(rb"(?m)^(diff --git |index ).*\n",b"",raw)
    author=re.sub(rb"(?m)^@@ (.*?) @@.*$",rb"@@ \1 @@",author)
    require(digest(author)==build["author_patch_sha256"],"Original patch reconstruction")
    for label,k in (("base","original"),("candidate","candidate")):
        lines=(root/(label+".sha256")).read_text().splitlines()
        paths={p:h for h,p in (s.split() for s in lines)}
        require(len(lines)==len(paths)==5 and paths==build[k],"Changed "+label+" files")
        require(list(paths)==[s[6:].decode() for s in author.splitlines() if s.startswith(b"+++ b/")],
                "Patch path mismatch")
    return raw,author


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--author",type=Path,help="Write the initial unified diff to a new file")
    p.add_argument("--release",type=Path,help="Write the original Git patch to a new file")
    args=p.parse_args()
    raw,author=validate()
    for label,path,content in (("release",args.release,raw),("author",args.author,author)):
        if path:
            with path.open("xb") as f:
                f.write(content)
        print(label,digest(content))


if __name__=="__main__":
    main()
