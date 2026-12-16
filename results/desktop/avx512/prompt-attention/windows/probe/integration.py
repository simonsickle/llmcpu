"""Link three Linux operators and check full CPU graphs with the verified Windows functions."""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
RES = Path("results/desktop")
ROOT = next(p for p in HERE.parents if (p/RES/"kv-wide/long/link.py").is_file())
sys.path.insert(0, str(ROOT/RES/"kv-wide/long"))
from link import GGML, LIB, OBJECT, SERVER, link_command, need, ninja, sha

CPU = LIB+"libggml-cpu.a"
GUARD = ROOT/RES/"avx512/prompt-attention/mask/guard.py"
DEFINES = ["-DLLMCPU_"+op+"_"+key+"=1" for op in ("KV512","FA512") for key in ("EXTERNAL","MS_ABI")]
SOURCES = ("CMakeLists.txt", "grouped_attention.inc", "kv512.inc", "kv512_external.h",
           "kv512_math.inc", "fa512.inc", "fa512_math.inc", "fa512_external.h", "fa512_external.cpp")


def command(*args):
    print(shlex.join([str(s) for s in args]), flush=True)
    sp.run(args, check=True)


def capture(*args):
    return sp.check_output(args, text=True)


def leaf(name, obj):
    # The input objects have the same basename. Give each a distinct
    # archive member, without changing the bytes from GNU objcopy.
    spec = spec_from_file_location("probe_"+name, HERE/"objects.py")
    parser = module_from_spec(spec)
    spec.loader.exec_module(parser)
    if name == "kv512":
        parser.NAMES = {"llmcpu_kv512_"+k for k in ("scores","scores_hint","values","values_hint")}
        parser.reader.NAMES = parser.NAMES
    windows = obj.with_suffix(".obj")
    report = parser.inspect(windows, obj)
    return parser, obj, report


def compile_flags(build, source):
    db = json.loads((build/"compile_commands.json").read_bytes())
    row, = [e for e in db if Path(e["file"]).name == "desktop-ops.cpp"]
    cpp = build/"desktop-ops.cpp"
    need(Path(row["directory"]).resolve() == build and Path(row["file"]).resolve() == cpp, "Operator path")
    need(str(source/"src/desktop/fa512.inc") in cpp.read_text(), "Missing prompt code")
    args = shlex.split(row["command"])
    need(args[0] == "/usr/bin/c++" and args[-4:] == ["-o",OBJECT,"-c",str(cpp)], "Operator flags")
    need(not any(x in args for x in ("-MD","-MMD","-MF")) and
         not any("_EXTERNAL" in s or "_MS_ABI" in s for s in args), "Unexpected compile command")
    return args


def source_pair(parent, source, flavour):
    old, new = (p/"build"/flavour for p in (parent,source))
    inputs = link_command(old)
    for kind in (OBJECT,"llama-server"):
        a = ninja(old,"commands",kind).splitlines()[-1].replace(str(parent),"ROOT")
        b = ninja(new,"commands",kind).splitlines()[-1].replace(str(source),"ROOT")
        need(a == b, "Unrelated command change "+kind)
    args = compile_flags(new, source)
    need(("LLMCPU_TEST_AVX2_ONLY" in " ".join(args)) == (flavour == "desktop-avx2"), "AVX2 mode")
    pins = {k:sha(old/k) for k in [OBJECT,SERVER,*inputs] if not k.startswith("-")}
    return old, args, inputs, pins


def server(old, dest, inputs, candidate=None, leaves=None):
    path = dest/SERVER
    path.parent.mkdir(parents=True)
    args = ["/usr/bin/c++","-O3","-DNDEBUG","-o",str(path)]
    if leaves:
        args.append("-Wl,-z,noexecstack")
    for arg in inputs:
        root = candidate if candidate and arg == CPU else old
        args.append(arg if arg.startswith("-") else str(root/arg))
    command(*args)
    stack, = [s for s in capture("readelf","-Wl",path).splitlines() if "GNU_STACK" in s]
    need(stack.split()[-2] == "RW", "Executable stack")
    symbols = capture("nm","--defined-only",path)
    names = set(re.findall(r"^\S+\s+[Tt]\s+(llmcpu_(?:kv|fa)512_\w+)$",symbols,re.M))
    expected = {k for parser,_,_ in (leaves or {}).values() for k in parser.NAMES}
    need(names == expected,"Incorrect linked Windows symbol set")
    if leaves:
        binary = path.read_bytes()
        for parser,obj,_ in leaves.values():
            code,entries = parser.elf(obj.read_bytes())
            parser.caller(binary,code,entries)
    command(path, "--version")
    return dict(sha256=sha(path), stack=stack.split()[-2], windows=sorted(names), command=args)


def operator(old, dest, flags, variant, leaves):
    flags = flags.copy()
    obj = dest/Path(OBJECT).name
    dest.mkdir()
    flags[-3] = str(obj)
    if leaves:
        flags[1:1] = DEFINES
    command(*flags)
    pending = set(re.findall(r"\bllmcpu_(?:kv|fa)512_\w+",capture("nm","-u",obj)))
    expected = {k for parser,_,_ in leaves.values() for k in parser.NAMES}
    need(pending == expected,"Unexpected Windows references "+str(pending))
    asm = capture("objdump","-d","-w","-Mintel",obj)
    evex = len(re.findall(r"^\s*[0-9a-f]+:\t62 ",asm,re.M))
    need((evex > 0) == (variant == "normal"), "Wrong operator instruction selection")
    (dest/LIB).mkdir(parents=True)
    for filename in sorted(GGML):
        shutil.copyfile(old/filename,dest/filename)
    archive = dest/CPU
    names = capture("ar","t",archive).splitlines()
    need(names.count(obj.name) == 1 and sp.check_output(["ar","p",archive,obj.name]) ==
         (old/OBJECT).read_bytes(),"Original operator")
    extra = []
    for name,(_,path,record) in leaves.items():
        member = dest/(name+"-windows.o")
        shutil.copyfile(path,member)
        need(sha(member) == record["elf_sha256"], "Changed Windows object")
        extra.append(member)
    command("ar","rs",archive,obj,*extra)
    need(capture("ar","t",archive).splitlines() == names+[p.name for p in extra], "Archive order")
    for member in (obj,*extra):
        need(sp.check_output(["ar","p",archive,member.name]) == member.read_bytes(), "Member bytes")
    return dict(compile=flags, operator=sha(obj), evex=evex, references=sorted(pending),
                libraries={k:sha(dest/k) for k in sorted(GGML)})


def graphs(old, dest, variant, libraries, parent):
    out = dest/"guard"
    kind = "restricted" if variant == "restricted" else "wide"
    command(sys.executable,"-BuS",GUARD,"run",dest,old,out,kind,"--pack")
    path = out/"proof.json"
    command(sys.executable,"-BS",GUARD,"audit","--files",path)
    data = json.loads(path.read_bytes())
    for key,folder,pins in [("candidate",dest,libraries),("previous",old,parent)]:
        hashes = data["links"][key]["files"]
        need(all(hashes[str(folder/k)] == pins[k] for k in GGML),"Graph library mismatch")
    need(len(data["cases"]) == 63 and sum(r["test"]["values"] for r in data["cases"]) == 10971136,
         "Graph coverage")
    return data


def encode(body):
    return (json.dumps(body,sort_keys=True,indent=2)+"\n").encode()


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("parent","source","kv","fa","out"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    parent,source,kv,fa,out = (p.resolve() for p in (args.parent,args.source,args.kv,args.fa,args.out))
    need(Path.cwd() == ROOT and parent != source, "Run at project root with a separate candidate")
    need(not out.exists() and not args.out.is_symlink(), "Fresh output directory required")
    out.mkdir()
    os.environ.update(TMPDIR=str(out), LC_ALL="C", PYTHONDONTWRITEBYTECODE="1")
    leaves = {"kv512":leaf("kv512",kv),"fa512":leaf("fa512",fa)}
    src = source/"src/desktop"
    inputs = [src/k for k in SOURCES]+[kv,fa,kv.with_suffix(".obj"),fa.with_suffix(".obj"),
              GUARD,GUARD.with_name("probe.cpp"),HERE/"objects.py",Path(__file__).resolve()]
    configs = {}
    for flavour in ("linux","desktop-avx2"):
        configs[flavour] = source_pair(parent,source,flavour)
        inputs.extend(source/"build"/flavour/k for k in ("desktop-ops.cpp","compile_commands.json"))
    frozen = {str(p):sha(p) for p in inputs}
    report = dict(sources=frozen,objects={k:r for k,(_,_,r) in leaves.items()},controls={},builds={})
    for flavour,(old,_,items,pins) in configs.items():
        control = server(old,out/("control-"+flavour),items)
        need(control["sha256"] == pins[SERVER], "Changed control server "+flavour)
        report["controls"][flavour] = dict(server=control,inputs=pins,link=items)
        print("PASS control",flavour,control["sha256"],flush=True)

    reference = None
    for variant in ("normal","external","restricted"):
        flavour = "desktop-avx2" if variant == "restricted" else "linux"
        old,flags,items,pins = configs[flavour]
        extern = leaves if variant == "external" else {}
        dest = out/variant
        result = operator(old,dest,flags,variant,extern)
        result["server"] = server(old,dest,items,dest,extern)
        graph = graphs(old,dest,variant,result["libraries"],pins)
        result["graph_sha256"] = sha(dest/"guard/proof.json")
        if variant == "normal":
            reference = graph
        elif variant == "external":
            for a,b in zip(reference["cases"],graph["cases"],strict=True):
                need(a["test"] == b["test"] and all(a["candidate"][k] == b["candidate"][k]
                     for k in ("inputs","outputs")), "Changed Windows graph "+a["test"]["name"])
        report["builds"][variant] = result
        (dest/"link.json").write_bytes(encode(result))
        print("PASS",variant,result["server"]["sha256"],result["evex"],len(result["references"]),flush=True)
    for old,_,_,pins in configs.values():
        need(all(sha(old/k) == h for k,h in pins.items()), "Parent build changed")
    need(all(sha(Path(k)) == h for k,h in frozen.items()), "Changed test inputs")
    (out/"report.json").write_bytes(encode(report))
    print("PASS two identical control links, three operators, eight Windows functions, 189 graph pairs")


if __name__ == "__main__":
    main()
