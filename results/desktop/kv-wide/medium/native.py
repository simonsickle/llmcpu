"""Replay the single-query split and check medium-mask dispatch and all original sums."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = dict(LLMCPU_KV512="1", LLMCPU_KV512_PREFETCH="1")
ALL = BASE | dict(LLMCPU_KV512_MID="1")
AVX2 = ALL | dict(LLMCPU_AVX512="0", LLMCPU_VNNI="0")
# The 20 middle cases include one ordinary visible 2,049-column graph.
# It contributes ten partials even when the medium switch is absent.
PARTIAL = {
    "prior": ("medium", 10, BASE),
    "medium": ("medium", 40, ALL),
    "no-prefetch": ("medium", 40, ALL | dict(LLMCPU_KV512_PREFETCH="0")),
    "bad-prefetch": ("medium", 40, ALL | dict(LLMCPU_KV512_PREFETCH="01")),
    "prior-32-head": ("four", 24, ALL),
    "prior-long": ("long", 100, ALL | dict(LLMCPU_KV512_LONG="1")),
    "padded-key": ("1", 3, ALL),
    "padded-value": ("2", 3, ALL),
    "padded-both": ("3", 3, ALL),
    "medium-only": ("medium", 0, dict(LLMCPU_KV512_MID="1")),
    "zero": ("medium", 10, ALL | dict(LLMCPU_KV512_MID="0")),
    "bad-mid": ("medium", 10, ALL | dict(LLMCPU_KV512_MID="01")),
    "bad-kv": ("medium", 0, ALL | dict(LLMCPU_KV512="01")),
    "vl": ("medium", 0, ALL | dict(LLMCPU_AVX512="256")),
    "avx2": ("medium", 0, AVX2),
    "stock": ("medium", 0, ALL | dict(LLMCPU_STOCK="1")),
    "no-f32": ("medium", 0, ALL | dict(LLMCPU_NO_F32="1")),
}
# Padded columns, prefix before padding, workers, route with the new option.
GRAPHS = ((1024,1024,3,"off"), (1025,1025,3,"medium"),
          (1280,1024,3,"off"), (1280,1025,3,"medium"),
          (2048,1025,3,"medium"), (2048,2048,3,"medium"),
          (2048,2048,1,"off"), (2048,2048,2,"off"), (2048,2048,4,"off"),
          (2049,2048,3,"off"), (2049,2049,3,"prior"), (2304,2049,4,"prior"))
ARMS = {"off":("normal",{}), "prior":("normal",BASE), "medium":("normal",ALL),
        "avx2":("normal",AVX2), "restricted":("restricted",ALL), "external-ms":("external-ms",ALL)}
PAIR = "llmcpu paired KV AVX-512"
PREFETCH = "llmcpu paired KV prefetch AVX-512"
FOUR = "llmcpu paired KV four queries AVX-512"
LONG = "llmcpu paired KV long AVX-512"
MID = "llmcpu paired KV medium AVX-512"


def need(value, why):
    if not value:
        raise ValueError(why)


def chunks(mode):
    return {"medium":300, "four":300, "long":270}.get(mode,15)


def partial_line(name):
    mode, hits, _ = PARTIAL[name]
    return f"PASS {name} {hits}/{chunks(mode)} paired partials, all splits match"


def graph_line(columns, visible, workers, route):
    return (f"PASS 16 heads, {columns} columns, prefix before padding {visible}, {workers} workers, "
            f"route={route}, 2048 FP32 values match under all six settings")


def expected():
    return ("\n".join([*(partial_line(name) for name in PARTIAL),
                         *(graph_line(*row) for row in GRAPHS)])+"\n").encode()


def verify_split(root):
    ggml = root/".deps/llama.cpp/ggml/src/ggml-cpu/ops.cpp"
    source = ggml.read_text()
    generated = (root/"build/linux/desktop-ops.cpp").read_text()
    for text in (source, generated):
        for marker in (
            "const bool use_split_kv_path = !use_ref && !kv_rows && (neq1 == 1 && neq3 == 1) && "
            "kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= 512;",
            "const int64_t chunk_size = (nek1 + nth - 1) / nth;",
            "const int64_t ic_start = ith * chunk_size;",
            "const int64_t ic_end   = std::min(ic_start + chunk_size, nek1);",
            "ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);",
        ):
            need(marker in text, "Unexpected b13171 split or reducer: "+marker)
    need(generated.count("llmcpu_kv_chunk(params, dst, ic_start, ic_end,")==1, "Missing split hook")


def compile_probes(root, work, env):
    build = root/"build/linux"
    commands = json.loads((build/"compile_commands.json").read_bytes())
    src = build/"desktop-ops.cpp"
    row, = (r for r in commands if Path(r["file"]).resolve()==src)
    argv = shlex.split(row["command"])
    pos = argv.index("-o")
    need(Path(row["directory"]).resolve()==build and argv[pos+2:]==["-c",str(src)]
         and not any("LLMCPU_TEST_AVX2_ONLY" in k or "LLMCPU_KV512_EXTERNAL" in k for k in argv),
         "Expected an ordinary desktop-ops.cpp build")
    cc = argv[:pos]
    ggml = root/".deps/llama.cpp/ggml"
    lib = build/"llama/ggml/src"
    archives = [lib/k for k in ("libggml-cpu.a","libggml.a","libggml-base.a")]

    def command(*words):
        proc = sp.run(words, cwd=build, env=env, capture_output=True)
        if proc.returncode:
            sys.stderr.buffer.write(proc.stdout+proc.stderr)
            raise RuntimeError("Compiler or linker failed")

    obj = work/"partial.o"
    command(argv[0],"-O2","-DNDEBUG","-std=c++17","-march=x86-64-v3","-DGGML_USE_CPU",
            "-DGGML_SCHED_MAX_COPIES=4","-I",root/"tests","-I",ggml/"include","-I",ggml/"src",
            "-I",ggml/"src/ggml-cpu","-c",HERE/"partial.cpp","-o",obj)

    # The normal link pulls desktop-ops from the production archive. For
    # each isolated variant, supply its replacement before the same archive.
    variants = {"normal":[], "restricted":["-DLLMCPU_TEST_AVX2_ONLY"],
                "external-ms":["-DLLMCPU_KV512_EXTERNAL","-DLLMCPU_KV512_MS_ABI"]}
    for name, flags in variants.items():
        extra = []
        if flags:
            extra.append(work/(name+".o"))
            command(*cc,*flags,"-c",src,"-o",extra[0])
        if name=="external-ms":
            extra.append(work/"external-kv.o")
            command(*cc,"-DLLMCPU_KV512_MS_ABI","-c",root/"src/desktop/kv512_external.cpp","-o",extra[1])
            symbols = sp.check_output(["nm","-u",extra[0]],env=env,text=True)
            for key in ("scores","scores_hint","values","values_hint"):
                need("llmcpu_kv512_"+key in symbols.split(), "Missing external call "+key)
        command(argv[0],obj,*extra,"-Wl,--start-group",*archives,"-Wl,--end-group",
                "-pthread","-ldl","-lm","-o",work/name)


def invoke(exe, params, env, want):
    p = sp.run([exe,*map(str,params)], env=env, capture_output=True, text=True)
    markers = [line for line in p.stderr.splitlines() if line.startswith(("llmcpu paired KV","llmcpu grouped KV"))]
    if p.returncode or markers!=want:
        sys.stderr.write(p.stdout+p.stderr)
        raise RuntimeError(f"Failed {exe.name} {params}, expected {want}")
    return p.stdout


def run(root):
    verify_split(root)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(LC_ALL="C",LLMCPU_TRACE="1",LLMCPU_STOCK="0",LLMCPU_AVX512="512")
    with TemporaryDirectory(prefix="kv-mid-",dir=os.environ.get("TMPDIR")) as tmp:
        work = Path(tmp).resolve()
        compile_probes(root,work,env)
        for name,(mode,hits,flags) in PARTIAL.items():
            markers = []
            if hits:
                markers.append(PAIR)
                if not mode.isdigit() and flags.get("LLMCPU_KV512_PREFETCH")=="1":
                    markers.append(PREFETCH)
                if mode=="four":
                    markers.append(FOUR)
                elif mode=="long":
                    markers.append(LONG)
                elif flags.get("LLMCPU_KV512_MID")=="1":
                    markers.append(MID)
            output = invoke(work/"normal",[mode],env|flags,markers)
            header = {"four":"Four-query","long":"Long"}.get(mode,"Paired")
            need(output==f"{header} KV matched all {chunks(mode)} chunks, {hits} used AVX-512.\n",output)
            print(partial_line(name), flush=True)

        for length,visible,workers,route in GRAPHS:
            reference = None
            for name,(binary,flags) in ARMS.items():
                markers = []
                if route!="off" and (name in ("medium","external-ms") or (name=="prior" and route=="prior")):
                    markers = [PAIR,PREFETCH]
                    if route=="medium":
                        markers.append(MID)
                result = work/f"graph-{length}-{visible}-{workers}-{name}.bin"
                need(not result.exists(), "Duplicate graph")
                invoke(work/binary,["graph",length,visible,workers,result],env|flags,markers)
                data = result.read_bytes()
                need(len(data)==2048*4 and (reference is not None or name=="off"), "Graph output size or control")
                if reference is None:
                    reference = data
                need(data==reference, f"Different full attention output, {length}/{visible}/{workers} {name}")
            print(graph_line(length,visible,workers,route), flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    run(cli.parse_args().source.resolve(strict=True))
