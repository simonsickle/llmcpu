"""Verify the generated dense slot gate, the three Linux objects and the linked server."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import ModuleType


def need(ok,why):
    if not ok:
        raise ValueError(why)


BASE = "ef611b8820d537e7570c16333df21ede9cba0940dda2e9f5f2e083d10dbb1a50"
PARENT = "d5cd26ceda6263c55627638f04131ec1db29e4392d204c8f5b3420e3c2188631"
SERVER = "build/linux/bin/llama-server"
REL = Path("results/desktop/batching/prefix-blocks/interleaved")
ROOT = next(p for p in Path(__file__).resolve().parents if (p/REL/"build.py").is_file())
path = ROOT/REL/"build.py"
body = path.read_bytes()
need(sha256(body).hexdigest()=="ca0804718be149271c4ff3f26c109db6b4eb69cb2309338285bd9371b10e9148",
     "Changed four-slot build checker")
slots = ModuleType("interleaved_build")
slots.__file__ = str(path)
exec(compile(body,str(path),"exec"),slots.__dict__)
digest,encode,OPTIONS = slots.digest,slots.encode,slots.OPTIONS
HEADER,RULE,CONTEXT = slots.HEADER,slots.RULE,slots.CONTEXT
pages,KV = slots.pages,slots.KV
prior = (path.parent/"build.json").read_bytes()
need(digest(prior)=="ab768656d1c3e544c2acc5771c02f0a36bd529f83950a47ea1d47dffc057af87","Earlier build")
PRIOR = json.loads(prior)
BEFORE = {
    "scripts/batch_prompts.py":"f634c597297ca11993f975edc5382d6d14f1c43ea584652e33a4b27b84abddd8",
    "scripts/local.py":"a8e8f09a3b5f435928d91acf315d11684485b3680dc01b47c87db554c9ed83bb",
    RULE:"8a30a212fc149e626fae0f834995d8ecf1278871acedf47fe7bbc734c668d661",
    CONTEXT:"77d640daf86e686add7957787af9bf25410e6def0663ba3c84efc57440f4d636",
    "tests/test_prefix_blocks.py":"e930edef75949cf55ab9e54bb80e8771dab9d7de0e47031642ef712af0b0c59f",
}
# The shared checker tests each string in its compiled object and in
# llama-server. Include the terminator to reject longer control names.
CONTROLS = {
    "server":["LLMCPU_PREFIX_BLOCKS","LLMCPU_PREFIX_SLOTS","LLMCPU_PREFIX_DENSE",
              "llmcpu_prefix_block","llmcpu_prefix_slots","llmcpu_prefix_dense"],
    "context":["LLMCPU_PREFIX_SLOTS","LLMCPU_PREFIX_DENSE","LLMCPU_KV_PAGES",
               "qwen2.5-1.5b-instruct-q4_k_m.gguf","Qwen3-4B-Instruct-2507-Q4_K_M.gguf"],
}
UNITS = slots.UNITS = {k:(src,headers,tuple(s.encode()+b"\0" for s in CONTROLS[k]))
                       for k,(src,headers,_) in slots.UNITS.items()}


def check_sources(files,code):
    def stamp(entries):
        return digest("".join(h+"  "+k+"\n" for k,h in sorted(entries.items())).encode())

    src = {k:h for k,h in files.items() if not k.startswith(("build/","driver/"))}
    need(len(src)==358 and stamp(src|BEFORE)==PARENT and stamp(src)==code and
         all(src[k]!=h and re.fullmatch("[a-f0-9]{64}",src[k]) for k,h in BEFORE.items()),
         "Different candidate or patch targets")


def check_build(data,files,base,parent,code,delta):
    info = json.loads(data)
    need(encode(info)==data and set(info)==set(PRIOR)|{"controls"} and info["controls"]==CONTROLS,
         "Incomplete build receipt")
    need(info["options"]==OPTIONS and info["base"]==base==BASE and info["parent"]==parent==PARENT
         and info["source"]==code and info["patch"]==delta and info["server"]==files[SERVER],
         "Different build or inputs")
    check_sources(files,code)
    need(set(info["tools"])==set(PRIOR["tools"]) and all(info["tools"].values()),"Build tools")
    need(info["headers"]=={k:files[k] for k in pages.HEADERS} and
         info["inputs"]=={k:files[k] for k in (HEADER,RULE,CONTEXT)} and
         set(info["units"])==set(UNITS),"Compiled dependencies")
    hashes = [info["server"],info["database"],delta]
    for name,obj in ({"memory":info}|info["units"]).items():
        old = PRIOR if name=="memory" else PRIOR["units"][name]
        need(obj["upstream"]==old["upstream"] and (name=="memory" or set(obj)==set(old)),
             "Unexpected llama.cpp unit")
        hashes.extend((obj["object"],obj["unit"]))
        flags = obj["command"].split()
        need(all(flags.count(s)==1 for s in ("-c","-o","-O3","-DNDEBUG")) and
             flags[-4]=="-o" and flags[-2]=="-c" and flags[-3].endswith("/"+Path(flags[-1]).name+".o") and
             not any(s.startswith(("-O","-mavx512","-march=native","-UNDEBUG","-DLLMCPU_TEST_AVX2_ONLY"))
                     for s in flags if s!="-O3"),"Wrong Release flags")
        unit = flags[-1]
        need(unit==f"$ROOT/build/linux/desktop-{name}.cpp" or
             name=="context" and unit.startswith("$ROOT/build/linux/") and "/Unity/" in unit
             and unit.endswith(".cxx"),"Unexpected compiler input")
    need(len(hashes)==len(set(hashes)) and all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),
         "Missing or repeated build digests")


def receipt(root,base,parent,code,delta):
    need((base,parent)==(BASE,PARENT),"Unexpected source revision")
    info = json.loads(slots.receipt(root,base,parent,code,delta))
    server = (root/"build/linux/desktop-server.cpp").read_bytes()
    need(digest(server)==info["units"]["server"]["unit"],"Server source changed")
    # The earlier server already contains both selectors. Confirm that
    # the generated dense branch now accepts the validated four-slot path.
    for anchor in (b"slot.n_ctx == 2048 && llmcpu_slots::prefix_slots(ctx_tgt);",
                   b"(four_prefixes || llmcpu_slots::prefix_dense(ctx_tgt));",
                   b"slot.llmcpu_prefix_slots = four_prefixes && slot.llmcpu_blocks;"):
        need(server.count(anchor)==1,"Missing or repeated dense slot gate")
    return encode(info|{"controls":CONTROLS})


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    folder = args.files
    raw = (folder/"source.sha256").read_bytes()
    files = {k:h for h,k in (line.split() for line in raw.decode().splitlines())}
    check_sources(files,digest(raw))
    need(all(digest((args.source/k).read_bytes())==h for k,h in files.items()),"Changed source files")
    ids = ((folder/"base").read_text().strip(),digest((folder/"parent.sha256").read_bytes()),
           digest(raw),digest((folder/"release.patch").read_bytes()))
    data = receipt(args.source,*ids)
    check_build(data,files|{SERVER:digest((args.source/SERVER).read_bytes())},*ids)
    sys.stdout.buffer.write(data)
