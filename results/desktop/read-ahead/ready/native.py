"""Check the worker ordering on simulated pages and the actual GGML MXFP4 graph."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
CONTROLS=(
    ({},0),
    ({"LLMCPU_RAW_READY":"0"},0),
    ({"LLMCPU_RAW_READY":"01"},0),
    ({"LLMCPU_RAW_READY":"observe"},1),
    ({"LLMCPU_RAW_READY":"1"},2),
    ({"LLMCPU_RAW_READY":"1","LLMCPU_RAW_META":"0","LLMCPU_RAW_NEXT":"0"},2),
    *(({"LLMCPU_RAW_READY":"1", "LLMCPU_"+k:v},0) for k,v in (
        ("STOCK","1"),("RAW_DEMAND","0"),("PREFETCH","experts"),("AVX512","0"),
        ("AVX512","256"),("VNNI","0"),("MX_STRIP","128"),("MX_STRIP","0"),
        ("RAW_ROWS","128"),("NO_MXFP4","1"),("NO_PAIRS","1"),("NO_SGEMM","1"),
        ("RAW_NEXT","observe"),("RAW_NEXT","issue"),("RAW_META","1"),("PACK_DIR","unused"),
        ("PACK_CREATE","1"),("SIMPLE_REQUIRED","1"),("SCREEN","1"),("RAW_TEAM","1"),
        ("GRAMMAR_ROWS","1"))),
)
SNAPSHOTS="PASS 816 page snapshots, 14 metadata rejections and 7 interrupted or invalid traces"
GRAPHS="PASS 21 paired MXFP4 graphs, 14 mixed, three active workers, exact FP32 output"
FIRST="PASS worker-zero hint, unchanged counter reset, barrier, strip path and expert loop"
LAST="PASS Linux mixed-residency schedule and disabled controls"


def expected():
    return ("\n".join([FIRST,f"PASS {len(CONTROLS)} runtime controls",SNAPSHOTS,GRAPHS,LAST,""])).encode()


def generated(source,build):
    # Check placement before compiling the harness. All workers must reach
    # the original barrier exactly once, including on a declined route.
    mat=(build/"desktop-matmul.c").read_text()
    op=mat[mat.index("static void ggml_compute_forward_mul_mat_id("):]
    op=op[:op.index("static void ggml_compute_forward(")]
    positions=[op.index(x) for x in (
        "MMID_MATRIX_ROW(i02, matrix_row_counts[i02])", "if (can_order && ith==0)",
        "llmcpu_ready_hint(src0,", "// reset current_chunk", "*current_chunk_ctr = nth;",
        "ggml_barrier(params->threadpool);", "/raw_tasks.inc", "llmcpu_ready_order(",
        "int current_chunk = ith;", "atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed)")]
    if (positions!=sorted(positions) or op.count("ggml_barrier(")!=1 or
            op.count("atomic_current_chunk[0]+sizeof(atomic_int)")!=2):
        raise ValueError("Different counter schedule or scratch placement")
    for gate in ("!ggml_is_numa()", "!dst->src[3]", "nth==3", "ne12==1", "!params->use_ref"):
        if gate not in op[:positions[1]]:
            raise ValueError("Missing operation gate "+gate)
    marker=b"llmcpu raw GGUF ready mode "
    if marker not in (build/"desktop-context.cpp").read_bytes() or marker not in (build/"bin/llama-server").read_bytes():
        raise ValueError("Missing graph scope or executable marker")
    if (source/"src/desktop/raw_ready.hpp").read_bytes()!=(HERE/"raw_ready.hpp").read_bytes():
        raise ValueError("Different scheduling header")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--sanitize",action="store_true",help="Instrument the standalone fixture")
    a=cli.parse_args()
    source=a.source.resolve(strict=True)
    build=source/"build/linux"
    generated(source,build)
    print(FIRST,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_RAW_DEMAND="1",LLMCPU_PREFETCH="gguf",LLMCPU_STOCK="0")
    entries=json.loads((build/"compile_commands.json").read_bytes())
    [entry]=[row for row in entries if Path(row["file"]).resolve()==source/"src/desktop/dispatch.cpp"]
    words=shlex.split(entry["command"])
    if Path(entry["directory"]).resolve()!=build or "-DLLMCPU_TEST_AVX2_ONLY" in words:
        raise ValueError("Expected unrestricted dispatcher")
    lib=build/"llama/ggml/src"
    archives=[lib/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory() as work:
        binary=Path(work)/"ready"
        flags=["-O1","-g","-fno-omit-frame-pointer","-fsanitize=address,undefined","-fno-sanitize-recover=all",
               "-fno-pie","-no-pie"] if a.sanitize else ["-O2"]
        sp.run([words[0],"-std=c++17",*flags,"-Wall","-Wextra","-Werror",
                "-I",source/"src/desktop","-I",source/".deps/llama.cpp/ggml/include",HERE/"check.cpp",
                "-Wl,--wrap=llmcpu_ready_order","-Wl,--start-group",*archives,"-Wl,--end-group",
                "-lm","-pthread","-ldl","-o",binary],env=env,cwd=build,check=True)
        for settings,mode in CONTROLS:
            sp.run([binary,str(mode)],env=env|settings,check=True,timeout=30)
        print(f"PASS {len(CONTROLS)} runtime controls",flush=True)
        data=sp.check_output([binary],env=env|{"LLMCPU_RAW_READY":"1"},timeout=120)
        if data!=f"{SNAPSHOTS}\n{GRAPHS}\n".encode():
            raise ValueError("Unexpected graph coverage")
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    print(LAST)


if __name__=="__main__":
    main()
