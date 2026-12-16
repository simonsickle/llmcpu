"""Replay the source, Windows ABI and GGML comparison receipts without running any model."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess as sp
import tarfile
from tempfile import TemporaryDirectory

import checks
import patch
from graphs import P, g, i, need, prior, read

HERE = Path(__file__).resolve().parent
BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
TREE = "654c654eaf8403f3cd22e583c8bbdd4db3711e9d8aa39eab2043315d7b7ae82d"
EDIT = "e87bc1948ae512594e88dea38131d03ccd985028fbfca89ac27950bc8f16aabd"
RELEASE = "85f1b06558e5a8eee6e3aa7a4fed48f5657e381320377ee4e04d2ea09bd8664f"
CHANGED = tuple("src/desktop/"+k for k in
                ("CMakeLists.txt","fa512.inc","fa512_external.cpp","fa512_external.h","fa512_max.inc"))
DRIVERS = ("checks.py","patch.py","direct.sh","graphs.py","graphs.sh","linux.py")
SEALED = (*DRIVERS,"README.md","record.py","verify.py","after.sha256","release.patch.gz","native.json.gz","build.json")
MODES = ("normal","external","restricted")
SRC = Path("/dev/shm/max113/src")
WORK = Path("/dev/shm/max113-proof")
SOFTMAX = "llmcpu tiled attention softmax AVX-512"
CONSUMERS = {"OFF": ("22e0c04821a8395bf095ccbaef37f56ab9382dabe4d193c86ba8db4c3f1e0fd6",81060),
             "ON": ("ead68f832209b904d711e3928c53d00181082e7d73b496fe25d28963487d29a7",78503)}
RUNS = {
    "direct": """PASS 512 Windows product cases, 532480 score and 1064960 value outputs
PASS 262144 transposed FP16 values, four layouts, unchanged MXCSR
PASS 8388608 lane checks and 5120 strided mask classifications
PASS six Windows register checks on five entries, XMM6..15 low 128 bits and eight nonvolatile GPRs
""",
    "maximum": """llmcpu F32 AVX2-FMA
llmcpu tiled attention max AVX-512
PASS 2097152 rows, 64 columns, both signs, all exponents, four significands
PASS 2048 guarded tiles, 66560 mixed rows, original results and MXCSR
PASS four rounding modes and four DAZ/FTZ combinations
""",
}


def digest(data):
    return sha256(data).hexdigest()


def hashes(text):
    pairs = [s.split("  ",1) for s in text.splitlines()]
    result = {k:h for h,k in pairs}
    need(len(result)==len(pairs), "Repeated file in receipt")
    return result


def sums():
    return "".join(f"{digest((HERE/k).read_bytes())}  {k}\n" for k in sorted(SEALED)).encode()


def historical(base, edit, directory):
    """Read the whole selection and reconstruct the exact proposed Git tree in a temporary index."""
    data = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","llmcpu.ps1","Makefile"])
    with tarfile.open(fileobj=BytesIO(data)) as tar:
        originals = {f.name:tar.extractfile(f).read() for f in tar if f.isfile()}
    need({k:digest(b) for k,b in originals.items()}==base, "Source selection at parent")
    objects = directory/"objects"
    objects.mkdir()
    old = sp.check_output(["git","rev-parse","--path-format=absolute","--git-path","objects"],text=True).strip()
    env = dict(os.environ, GIT_INDEX_FILE=str(directory/"index"), GIT_OBJECT_DIRECTORY=str(objects),
               GIT_ALTERNATE_OBJECT_DIRECTORIES=old)
    sp.run(["git","read-tree",BASE],env=env,check=True)
    sp.run(["git","apply","--cached","--whitespace=error-all","-"],input=edit,env=env,check=True)
    need(sp.check_output(["git","write-tree"],env=env,text=True).strip()==TREE, "Historical Git tree")
    return {k:originals[k].decode() for k in CHANGED}


def sources(raw, release, after, history, source):
    base = hashes(read(P/"variants/source.sha256",
                       "fadfe908272666e1afbf0cccc92724d5f0e3d61594e508da15176adb518f4177").decode())
    need(len(base)==351 and set(raw["before"])==set(after)==set(CHANGED), "Source scope")
    need(digest(release)==RELEASE, "Release diff")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"src/desktop").mkdir(parents=True)
        for k in CHANGED:
            data = raw["before"][k].encode()
            need(digest(data)==base[k]!=after[k], "Changed parent "+k)
            (root/k).write_bytes(data)
        edit = patch.render(root)
        need(digest(edit)==EDIT, "Generated change")
        if history:
            need(historical(base,edit,root)==raw["before"], "Historical inputs")
        for delta in (edit,release):
            for k in CHANGED:
                (root/k).write_bytes(raw["before"][k].encode())
            sp.run(["patch","-p1","-F0","--batch","--forward","--no-backup-if-mismatch","-s"],
                   cwd=root,input=delta,check=True)
            need({k:digest((root/k).read_bytes()) for k in CHANGED}==after, "Patched file bytes")
    pins = base | after
    if source:
        for k,h in pins.items():
            read(source/k,h)
    return pins


def probes(raw, pins, objects, physical):
    cross = raw["cross.log"]
    generated = {k:digest(v.encode()) for k,v in checks.inputs().items()}
    fa, kv = objects["fa512"], objects["kv512"]
    need(fa["offsets"]=={"llmcpu_fa512_scores":0,"llmcpu_fa512_values":1872,"llmcpu_fa512_pack":3872,
                         "llmcpu_fa512_classify":4784,"llmcpu_fa512_maxima":5040}, "Five entry offsets")
    need(fa["bytes"]==5325 and fa["text_sha256"]=="bfcacaf5ffe044a93b6fcf3491dadd606924b4d298cb02f6b12388b65b851946"
         and fa["coff_sha256"]=="c4d74b77d246a48947a4ab8b6f10b157a8e785adbc884a9c226c48746ed2051b", "COFF identity")
    need(set(kv["offsets"])=={"llmcpu_kv512_"+s for s in ("scores","scores_hint","values","values_hint")},
         "Four decode symbols")
    for report in (fa,kv):
        need(report["imports"]==[] and report["text_relocations"]==0 and report["metadata"]==["_fltused"],
             "Windows object dependencies")
    for mode,(h,n) in CONSUMERS.items():
        narrow = mode=="ON"
        prompt, decode = ([],[]) if narrow else (sorted(fa["offsets"]),sorted(kv["offsets"]))
        for s in (f"PASS generated build graph restricted {narrow} external {not narrow}",
                  f"PASS consumer {h} instructions {n} zero EVEX or vpdp, prompt symbols {prompt}",
                  f"PASS Windows x64 consumer {h} {n} instructions, zero EVEX and vpdp, external symbols {decode}"):
            need(cross.splitlines().count(s)==1, "Windows caller "+s)
        if physical:
            read(WORK/mode/"desktop-ops-consumer.obj",h)
    for flag in ("-mavx512f","-mno-avx2","-mno-fma","-mno-f16c","-D__FAST_MATH__=1","-D_M_FP_FAST=1",
                 "-ULLMCPU_FA512_EXTERNAL","-DLLMCPU_TEST_AVX2_ONLY"):
        need(f"PASS {flag} 0 prompt references" in cross.splitlines(), "Caller exclusion "+flag)
    need(cross.rstrip().endswith("PASS Windows prompt maximum, build graphs, ABI and arithmetic"), "Direct run")
    libs = json.loads(prior["links"]["normal"])["control"]
    ggml = ".deps/llama.cpp/ggml/src/"
    upstream = {ggml+"ggml-impl.h":"dd1a14239cc07eadf5b32af66fc1c294831033d42507a80c5aae18279e39f51b",
                ggml+"ggml-cpu/vec.h":"438716d27a30d8229ce6107ee0bd25741ed146fb4b7fdb8cf9e29cac03b3212a",
                ggml+"ggml-cpu/ops.cpp":"dfd01f07a87fa0d49264917d1adf9a3665c459231cc4aafd4743d238ba066de8"}
    for name,expected in RUNS.items():
        trial = raw[name]
        need(trial["run.log"]==expected and expected in cross and trial["objects.json"] in cross, name+" output")
        info = json.loads(trial["objects.json"])
        caller = "probe" if name=="direct" else "maximum"
        need(info==fa | dict(caller_sha256=info["caller_sha256"],reference_sha256=fa["coff_sha256"]), name+" code")
        receipts = {k:digest(trial[k].encode()) for k in ("inputs.sha256","run.log")}
        if name=="direct":
            files = ("run.sh","objects.py","probe.cpp","registers.S","reader.py")
            units = ("fa512_external.cpp",)
            inputs = {str(WORK/"OFF/fa512_external.obj"):fa["coff_sha256"]}
            receipts.update({"objects.json":digest(trial["objects.json"].encode()),
                             "external.obj":fa["coff_sha256"],"external.o":fa["elf_sha256"],
                             caller:info["caller_sha256"]})
        else:
            files = ("maximum.cpp","maximum.sh")
            units = ("fa512.inc","CMakeLists.txt")
            inputs = upstream | {str(WORK/name/caller):info["caller_sha256"],str(WORK/"direct/external.o"):fa["elf_sha256"]}
            inputs.update({str(Path("/dev/shm/full95/src/build/linux")/k):libs[k] for k in i.GGML})
        inputs.update({str(WORK/"checks"/k):generated[k] for k in files})
        for k in (*units,"fa512_external.h","fa512_math.inc","fa512_max.inc"):
            inputs[str(SRC/"src/desktop"/k)] = pins["src/desktop/"+k]
        need(hashes(trial["inputs.sha256"])==inputs, name+" inputs")
        need(hashes(trial["receipts.sha256"])==receipts, name+" checksums")
        if physical:
            for k,h in inputs.items():
                read(Path(k),h)
            for k,h in receipts.items():
                read(WORK/name/k,h)


def graphs(raw, report, physical):
    need(set(report["builds"])==set(MODES) and set(report["objects"])=={"fa512","kv512"}, "Graph variants")
    names = sorted(k for obj in report["objects"].values() for k in obj["offsets"])
    root = WORK/"graphs"
    for mode in MODES:
        tag = "desktop-avx2" if mode=="restricted" else "linux"
        record = report["builds"][mode]
        leaves = mode=="external"
        flags = record["compile"]
        need(record["references"]==(names if leaves else []) and record["evex"]==(896 if mode=="normal" else 0),
             mode+" instructions and references")
        need(("-DLLMCPU_TEST_AVX2_ONLY" in flags)==(mode=="restricted")
             and all((k in flags)==leaves for k in i.DEFINES), mode+" flags")
        proof = raw["proofs"][mode]
        need(digest(proof.encode())==record["graph_sha256"], mode+" graph identity")
        data = json.loads(proof)
        need(data["wide"]==(mode!="restricted") and data["pack"] is True, mode+" graph options")
        g.audit(data,files=physical)
        base = json.loads(prior["links"]["restricted" if mode=="restricted" else "normal"])["control"]
        for arm,where,libs in (("previous",root/("control-"+tag),base),("candidate",root/mode,record["libraries"])):
            files = data["links"][arm]["files"]
            need(all(files[str(where/k)]==libs[k] for k in i.GGML), mode+" "+arm+" libraries")
        need(all(record["libraries"][k]==base[k] for k in i.GGML-{i.CPU}), mode+" common libraries")
        need(all(SOFTMAX not in r["candidate"]["trace"] for r in data["cases"]), mode+" softmax off")
        outputs = [(r["test"],r["candidate"]["inputs"],r["candidate"]["outputs"]) for r in data["cases"]]
        if mode=="normal":
            reference = outputs
        if leaves:
            need(outputs==reference, "External graph parity")
        visible, = [r["candidate"] for r in data["cases"] if r["test"]["name"]=="mask-visible"]
        trace = visible["trace"]+([SOFTMAX] if mode=="normal" else [])
        need(record["both"]==visible | dict(trace=trace), mode+" joint switch dispatch")
        if physical:
            obj = Path(i.OBJECT).name
            expected = {obj:record["operator"]}
            if leaves:
                expected.update({name+"-windows.o":o["elf_sha256"] for name,o in report["objects"].items()})
            for k,h in expected.items():
                need(sp.check_output(["ar","p",root/mode/i.CPU,k])==read(root/mode/k,h), mode+" member "+k)
    need("PASS 198 graph pairs plus three independent softmax dispatch checks" in raw["graphs.log"], "Graph run")


def inspect(raw, release, after, history=False, source=None, physical=False):
    pins = sources(raw,release,after,history,source)
    report = json.loads(raw["report.json"])
    probes(raw,pins,report["objects"],physical)
    graphs(raw,report,physical)
    prior_build = json.loads((P/"reductions/both/build.json").read_bytes())["builds"]
    linux = {}
    for tag,mode in (("linux","normal"),("desktop-avx2","restricted")):
        h = prior_build[mode]["operator"]
        need(f"{tag} prior {h} new {h}\nPASS {tag} same Linux GCC object after normalizing source paths"
             in raw["linux.log"], "GCC identity "+tag)
        if physical:
            read(Path("/dev/shm/max113-unchanged")/(tag+".o"),h)
        linux[tag] = h
    return dict(parent=BASE,tree=TREE,patch=RELEASE,changed=after,consumers=CONSUMERS,linux=linux,**report)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--source",type=Path)
    args = cli.parse_args()
    need((HERE/"SHA256SUMS").read_bytes()==sums(), "Archive checksums")
    native = json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes()))
    delta = gzip.decompress((HERE/"release.patch.gz").read_bytes())
    changed = hashes((HERE/"after.sha256").read_text())
    report = inspect(native,delta,changed,args.history,args.source)
    need(i.encode(report)==(HERE/"build.json").read_bytes(), "Build summary")
    print("PASS five Windows prompt entries, 198 graph pairs, three joint switch checks and two Linux identities")
