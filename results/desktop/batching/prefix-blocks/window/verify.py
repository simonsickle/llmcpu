"""Verify the measured client edit, prefix server receipts and both driver identities."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
STUDY = next(p/"results/desktop/batching/prefix-blocks" for p in HERE.parents
             if (p/"results/desktop/batching/prefix-blocks/release/sources.json").is_file())
PIN = "82b516be504eca98c2adda996c34e834e7f72308056d678ac02e94cb24578ebc"
CLIENT = "scripts/batch_prompts.py"
TEST = "tests/test_prefix_window.py"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def checked(path,expected):
    raw = path.read_bytes()
    need(digest(raw)==expected,"Changed file "+str(path))
    return raw


def apply(old,delta):
    """Apply this two-file LF text patch in memory, requiring exact line positions."""
    lines = old.splitlines(keepends=True)
    result = []
    cursor = 0
    for hunk in delta:
        header,body = hunk.split(b"\n",1)
        match = re.fullmatch(rb"-(\d+),(\d+) \+(\d+),(\d+) @@.*",header)
        need(match,"Malformed hunk")
        start,count,at,size = map(int,match.groups())
        offset = start-1 if count else start
        need(cursor<=offset<=len(lines),"Bad original range")
        result.extend(lines[cursor:offset])
        cursor = offset
        need(len(result)==at-1,"Bad patched offset")
        for line in body.splitlines(keepends=True):
            need(line[:1] in (b" ",b"+",b"-"),"Unknown diff operation")
            if line[:1]!=b"+":
                need(cursor<len(lines) and line[1:]==lines[cursor],"Source context mismatch")
                cursor += 1
            if line[:1]!=b"-":
                result.append(line[1:])
        need(cursor==offset+count and len(result)==at-1+size,"Bad hunk length")
    return b"".join(result+lines[cursor:])


def rebuild(parent,patch,edits):
    prefix,*parts = patch.split(b"diff --git ")
    need(not prefix and len(parts)==2,"Expected two edits")
    outputs = {}
    for name,part in zip((CLIENT,TEST),parts,strict=True):
        original = parent if name==CLIENT else b""
        header,*hunks = re.split(rb"(?m)^@@ ",part)
        before = [f"--- a/{name}"] if original else ["new file mode 100644","--- /dev/null"]
        need(header.decode().splitlines()==[f"a/{name} b/{name}",*before,f"+++ b/{name}"],"Changed path")
        need((digest(original) if original else None)==edits[name]["before"],"Wrong patch parent")
        outputs[name] = apply(original,hunks)
        need(digest(outputs[name])==edits[name]["after"],"Different patched "+name)
    return outputs


def history(meta,parent):
    # The published commit also contains documentation. Rebuild the earlier
    # six-edit source tree solely from the public base and release, read-only.
    def git(*args):
        return subprocess.check_output(["git","-C",str(STUDY.parents[3]),*args])
    def tree(rev):
        entries = {}
        for record in git("ls-tree","-z",rev).split(b"\0")[:-1]:
            info,name = record.split(b"\t",1)
            mode,_,oid = info.split()
            entries[name] = (mode.lstrip(b"0"),bytes.fromhex(oid.decode()))
        return entries
    base,release = meta["base_commit"],meta["release_commit"]
    raw = git("diff","--binary","--no-ext-diff",base,release,"--","scripts","src","tests")
    need(digest(raw)==meta["release_diff_sha256"],"Unexpected release diff")
    updates = {}
    for name,state in parent["source_edits"].items():
        data = git("show",release+":"+name)
        need(digest(data)==state["after"],"Historical source mismatch "+name)
        updates[name] = (b"100644",sha256(b"blob "+str(len(data)).encode()+b"\0"+data).digest())
    for folder in ("src/desktop","src","tests","scripts",""):
        entries = tree(base+":"+folder if folder else base)
        for name,entry in updates.items():
            prefix,_,leaf = name.rpartition("/")
            if prefix==folder:
                entries[leaf.encode()] = entry
        names = sorted(entries,key=lambda k:k+b"/" if entries[k][0]==b"40000" else k)
        data = b"".join(entries[k][0]+b" "+k+b"\0"+entries[k][1] for k in names)
        updates[folder] = (b"40000",sha256(b"tree "+str(len(data)).encode()+b"\0"+data).digest())
    need(updates[""][1].hex()==meta["tested_tree"],"Reconstructed release tree differs")


def verify(before=None,after=None,git=False):
    meta = json.loads(checked(HERE/"source.json",PIN))
    parent = json.loads(checked(STUDY/"release/sources.json",meta["parent_manifest_sha256"]))
    files = {name:checked(HERE/name,h) for name,h in meta["files"].items()}
    scores = json.loads(files["scores/manifest.json"])
    for name,h in scores["inputs"].items():
        checked(HERE/"scores"/name,h)
    config = json.loads((HERE/"scores/sources.json").read_bytes())
    for key in ("base_commit","tested_tree","upstream","server_sha256"):
        need(meta[key]==parent[key]==config[key],"Different "+key)
    need(meta["release_diff_sha256"]==parent["staged_diff_sha256"] and
         files["receipts/base"].decode().strip()==meta["base_commit"] and
         files["receipts/tree"].decode().strip()==meta["tested_tree"],"Release source identity")
    need(files["receipts/binaries.sha256"]==(meta["server_sha256"]+"  build/reuse51/llama-server\n").encode()
         and files["receipts/binaries.log"]==b"build/reuse51/llama-server: OK\n" and
         ("build 13171, commit "+meta["upstream"][:9]).encode() in files["receipts/version.log"] and
         files["receipts/guard.log"]==b"llmcpu prefix blocks %d %d %d %d\n","Release executable")
    need(config["models"]==parent["models"] and config["fixture_sha256"]==parent["fixture_sha256"],
         "Models or input fixture differ")
    helpers = dict(parent["helper_sha256"])
    helpers["scripts/local.py"] = parent["source_edits"]["scripts/local.py"]["after"]
    need(config["helper_sha256"]==helpers,"Launcher helpers differ")
    old = gzip.decompress(files["receipts/batch_prompts.py.gz"])
    patch = gzip.decompress(files["00-window.patch.gz"])
    need(digest(old)==parent["source_edits"][CLIENT]["after"] and
         digest(patch)==meta["window_patch_sha256"],"Parent client or patch")
    new = rebuild(old,patch,meta["source_edits"])
    need(digest(new[CLIENT])==config["client_sha256"],"Wrong measured client")
    if before is not None:
        for name,state in parent["source_edits"].items():
            checked(before/name,state["after"])
        need(not (before/TEST).exists(),"Window test already present in parent")
    if after is not None:
        for name,data in new.items():
            need((after/name).read_bytes()==data,"Different client or test "+name)
    for folder in (before,after):
        if folder is not None:
            for name,h in helpers.items():
                checked(folder/name,h)
    if git:
        history(meta,parent)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,help="Check an unmodified prefix release export")
    p.add_argument("--client",type=Path,help="Check the client and test after applying the window edit")
    p.add_argument("--history",action="store_true",help="Also reconstruct the original tree using Git history")
    args = p.parse_args()
    verify(args.parent,args.client,args.history)
    print("Verified the prefix release, client patch, drivers and build receipts.")
