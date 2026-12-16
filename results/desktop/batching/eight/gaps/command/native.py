"""Compile slot-window, map ownership, and dense context eligibility guards."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/eight/gaps")
GAPS = next(p/REL for p in HERE.parents if (p/REL/"scope.cpp").is_file())
DENSE = GAPS.parents[1]/"prefix-blocks/dense"
SCOPE = "e400a8d12a5b6d778d8907c471ead6dbcf920549930b49b908567515bdcc7e3b"


def checks(root, fixture):
    src = root/"src/desktop"
    code = (GAPS/"scope.cpp").read_bytes()
    if sha256(code).hexdigest()!=SCOPE:
        raise ValueError("Changed v3 ownership test")
    scope = code.decode()
    env = {k:v for k,v in os.environ.items() if not k.startswith("LLMCPU_")}
    flags = [env.get("CXX","c++"),"-std=c++17","-O2","-Wall","-Wextra","-Werror","-pthread"]
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        # Limit the standalone ownership fixture to the two live scopes.
        text = (src/"slot_context.inc").read_text()
        (tmp/"slot_context.inc").write_text("namespace llmcpu_slots {\n" + text[text.index("struct active_rows {"):])
        sp.run([*flags,"-I",tmp,"-I",src,GAPS/"scope.cpp","-o",tmp/"scope"],check=True)
        sp.run([*flags,root/"tests/slot_windows.cpp","-o",tmp/"windows"],check=True)
        for value in (None,"01","0","1"):
            child = env if value is None else env | dict(LLMCPU_SLOT_GAPS=value)
            sp.run([tmp/"scope","on" if value=="1" else "off"],env=child,check=True)
            sp.run([tmp/"windows"],env=child,check=True)
            print("PASS slot map and live ownership, LLMCPU_SLOT_GAPS",value or "unset",flush=True)
        # The earlier synthetic model only provided an empty batch. Borrow
        # the existing ownership test's token types and keep every old check.
        header = ("#pragma once\n#include <memory>\n#include <cassert>\n#define GGML_ASSERT(x) assert(x)\n"
                  + scope[scope.index("struct token {"):scope.index("static constexpr int LLAMA_PROCESS_TYPE_DECODE")])
        (tmp/"llama-batch.h").write_text(header)
        raw = fixture.read_text()
        if raw.count("struct llama_batch_ext {};")!=1:
            raise ValueError("Unexpected dense context fixture")
        (tmp/"dense.cpp").write_text(raw.replace("struct llama_batch_ext {};", "#include <llama-batch.h>"))
        # The dense fixture must include the entire implementation.
        sp.run([*flags,"-I",src,"-I",tmp,"-I",DENSE/"fixture",tmp/"dense.cpp","-o",tmp/"dense"],check=True)
        sp.run([tmp/"dense"],env=env,check=True)
        print("PASS dense context eligibility with the current slot implementation",flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--fixture",type=Path,default=DENSE/"combined/fixture.cpp")
    args = cli.parse_args()
    checks(args.source.resolve(strict=True),args.fixture)
