"""Exercise the unchanged allocator and the GPT-OSS prefix guard without model weights."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import ModuleType


HERE = Path(__file__).resolve().parent
GUARD = Path("results/desktop/batching/prefix-blocks/gpt-oss/guard")
EXTRACT = "8ea99ad1985ea9d838aa1d1d0a1c7cbb1385c9e4ad1f624510bb04432757755d"
MANIFEST = "442df1b1dad8949848ca6350c5c0ce30a122716cc4bf98e31618bb2d9b75c6d9"


def expected():
    # Keep the original count of all (cut, committed length) pairs. Each
    # of the three additional boundaries can accept 128 more lengths.
    base = ("CONTROL synthetic stale cursor breaks modulo placement outside the queue contract\n"
            "PASS cuts=14336 legal=1792 malformed=13 sparse=6 geometry=33 credit=18 "
            "requests=85 hits=45 misses=40 clears=40 batches=514 writes=86636 columns=415991\n"
            "PASS aligned cuts=14336 legal=2176 extra=384 hostile=54 zero_starts=15\n")
    requests = hits = batches = writes = columns = 0
    for cut in (512, 1024, 1536):
        for size, sampled, saved in (
                (cut+256,129,0), (cut+1,1,cut), (cut+257,1,cut), (cut+257,1,cut+256),
                (cut+1,1,0), (cut+256,130,cut), (cut+1,1,0), (cut+255,3,cut),
                (cut+256,1,cut), (cut+256,2,cut), (cut+1,1,0), (cut+255,3,cut),
                (cut+1,1,0), (cut+1,1,0), (cut-1,3,0), (cut-255,1,0)):
            requests += 1
            hits += int(saved > 0)
            writes += 2 * (size + sampled - 1 - saved)
            for start in range(saved, size, 256):
                end = min(start + 256, size)
                batches += 1
                columns += end + end - max(0, start - 127)
            for start in range(size, size + sampled - 1):
                batches += 1
                columns += start + 1 + min(128, start + 1)
    return (base + f"PASS extended requests={requests} hits={hits} misses={requests-hits} "
            f"clears={requests-hits} batches={batches} writes={writes} columns={columns}\n").encode()


def pinned(path, h):
    data = path.read_bytes()
    if sha256(data).hexdigest() != h:
        raise ValueError("Source changed: " + str(path))
    return data


def compose(source, root):
    path = root/GUARD
    extract = ModuleType("guard")
    extract.__file__ = str(path/"extract.py")
    exec(compile(pinned(path/"extract.py", EXTRACT), extract.__file__, "exec"), vars(extract))
    original = json.loads(pinned(path/"raw/source.json", MANIFEST))
    cpp, manifest = extract.compose(source, root, root/".deps/llama.cpp")
    for k, h in original["inputs"].items():
        if k.startswith(("test/", "llama.cpp/")) and manifest["inputs"][k] != h:
            raise ValueError("Unexpected guard input: "+k)
    # Keep the b13171 allocator and original negative controls verbatim.
    text = cpp.decode()
    case = (HERE/"extended.inc").read_text()
    start = "int main() {"
    anchor = "                    requests,hits,misses,clears,chunks,writes,columns);"
    if text.count(start) != 1 or text.count(anchor) != 1:
        raise ValueError("Guard insertion point changed")
    return text.replace(start, case+"\n"+start).replace(anchor, anchor+"\n        extend_cases();\n        extend_chains();")


def checks(source):
    root = source
    server = (source/"build/linux/desktop-server.cpp").read_text()
    for marker in ('slot.llmcpu_extend_rewind = slot.llmcpu_oss &&',
                   'llmcpu_slots::option("LLMCPU_PREFIX_REWIND","384")',
                   'if (llmcpu_extend_rewind) res["llmcpu_prefix_rewind"] = "even-384";',
                   'llmcpu_slots::prefix_oss_extended(ctx_tgt, n_past, total, prior)',
                   'llmcpu_slots::prefix_oss_rewind(ctx_tgt, n_past, total)'):
        if server.count(marker) != 1:
            raise ValueError("Missing or duplicate server marker: " + marker)
    run(compose(source, root))


def run(text):
    with TemporaryDirectory() as d:
        build = Path(d)
        cpp = build/"state.cpp"
        cpp.write_text(text)
        exe = build/"state"
        subprocess.run([os.environ.get("CXX","c++"), "-std=c++17", "-O1", cpp, "-o", exe], check=True)
        result = subprocess.check_output([exe], env=dict(PATH=os.environ["PATH"],
                                         LLMCPU_PREFIX_OSS="gpt-oss-20b", LLMCPU_INDEPENDENT="kv"))
        if result != expected():
            raise ValueError("Wrong transition counts: " + str(result))
        print(result.decode(), end="")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    checks(p.parse_args().source.resolve(strict=True))
