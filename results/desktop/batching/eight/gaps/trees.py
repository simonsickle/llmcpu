"""Rebuild the SHA-256 Git trees in memory without writing an index or object."""
from hashlib import sha256
from io import BytesIO
import re
import subprocess

from native import digest, exported, need


def oid(kind, data):
    return sha256(kind+b" "+str(len(data)).encode()+b"\0"+data).digest()


def apply(meta, patch, starting):
    """Apply the recorded LF text edits at their exact source offsets."""
    files = starting.copy()
    _, *parts = re.split(rb"(?m)^diff --git ", patch)
    for key,part in zip(sorted(meta["before"]), parts, strict=True):
        old = files.get(key)
        need((digest(old) if old is not None else None) == meta["before"][key], "Wrong parent "+key)
        header, *hunks = re.split(rb"(?m)^@@ ", part)
        path = key.encode()
        lines = header.splitlines()
        need(lines[0] == b"a/"+path+b" b/"+path and lines[-1] == b"+++ b/"+path, "Unexpected patch path")
        if old is None:
            need(lines[1] == b"new file mode 100644" and lines[-2] == b"--- /dev/null", "Expected new file")
        else:
            need(lines[-2] == b"--- a/"+path, "Expected original file")
        src = (old or b"").splitlines(keepends=True)
        result = []
        cursor = 0
        for hunk in hunks:
            position, body = hunk.split(b"\n", 1)
            match = re.fullmatch(rb"-(\d+),(\d+) \+(\d+),(\d+) @@.*", position)
            need(match, "Bad hunk header")
            start, count, new, size = map(int, match.groups())
            offset = start-1 if count else start
            need(cursor <= offset <= len(src), "Bad source offset")
            result.extend(src[cursor:offset])
            cursor = offset
            need(len(result) == new-1, "Bad destination offset")
            for line in body.splitlines(keepends=True):
                need(line[:1] in (b" ", b"+", b"-"), "Bad hunk")
                if line[:1] != b"+":
                    need(cursor < len(src) and src[cursor] == line[1:], "Source mismatch "+key)
                    cursor += 1
                if line[:1] != b"-":
                    result.append(line[1:])
            need(cursor == offset+count and len(result) == new-1+size, "Bad hunk length")
        files[key] = b"".join(result+src[cursor:])
        need(digest(files[key]) == meta["after"][key], "Patched file differs "+key)
    return files


def reproduce(repo, parent, first, jobs):
    def git(*args, data=None):
        return subprocess.check_output(["git", "-C", str(repo), *args], input=data)

    commit = parent["base"]
    folders = {}
    for path in ("src/desktop", "src", "scripts", "tests", ""):
        entries = {}
        for item in git("ls-tree", "-z", commit+":"+path if path else commit).split(b"\0")[:-1]:
            attrs, name = item.split(b"\t",1)
            mode, _, value = attrs.split()
            entries[name] = (mode.lstrip(b"0"), bytes.fromhex(value.decode()))
        folders[path] = entries

    def tree_hash(files):
        edits = {path:(b"100644",oid(b"blob",data)) for path,data in files.items()
                 if original.get(path) != data}
        for path,base in folders.items():
            entries = base.copy()
            for name,value in edits.items():
                directory, _, leaf = name.rpartition("/")
                if directory == path:
                    entries[leaf.encode()] = value
            # Git compares a directory as if its name ended in a slash.
            order = sorted(entries, key=lambda k:k+b"/" if entries[k][0] == b"40000" else k)
            raw = b"".join(entries[k][0]+b" "+k+b"\0"+entries[k][1] for k in order)
            edits[path] = b"40000", oid(b"tree",raw)
        return edits[""][1].hex()

    names = set(parent["before"]).union(*(exported(m) for m,_ in jobs.values()))
    blobs = {}
    for name in sorted(names):
        folder, _, leaf = name.rpartition("/")
        if leaf.encode() in folders[folder]:
            blobs[name] = folders[folder][leaf.encode()][1]
    query = b"".join(k.hex().encode()+b"\n" for k in blobs.values())
    stream = BytesIO(git("cat-file", "--batch", data=query))
    original = {}
    for name,key in blobs.items():
        obj,kind,size = stream.readline().split()
        raw = stream.read(int(size))
        need(kind == b"blob" and obj == key.hex().encode() and oid(kind,raw) == key and
             stream.read(1) == b"\n", "Unexpected Git object "+name)
        original[name] = raw
    baseline = apply(parent, first, original)
    need(tree_hash(baseline) == parent["tree"], "Eight-slot parent tree mismatch")
    for tag,(meta,patch) in jobs.items():
        candidate = apply(meta, patch, baseline)
        for name,pin in exported(meta).items():
            need((digest(candidate[name]) if name in candidate else None) == pin, "Wrong source "+name)
        need(tree_hash(candidate) == meta["tree"], "Candidate tree mismatch for "+tag)
