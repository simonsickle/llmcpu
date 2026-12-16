"""Model-free checks against the generated server and corresponding context gates."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def expected():
    return b"PASS four prefix histories, two mapped Qwen profiles, old gates, request and block isolation\n"


def fragment(source, start, stop):
    if source.count(start)!=1:
        raise ValueError("Expected one gate at "+start)
    i = source.index(start)
    return source[i:source.index(stop,i)]


def extract(context,server,out):
    (out/"selector.inc").write_text("".join(fragment(context,start,"\n}\n")+"\n}\n"
            for start in ("static bool plain_kv(", "static bool dense_qwen(",
                          "static bool dense_prefix_layout(", "bool prefix_dense(", "bool prefix_slots(")))
    (out/"server.inc").write_text(fragment(server,"const bool four_prefixes =",
                                          'std::getenv("LLMCPU_PREFIX_PARTIAL")));')+
                                  'std::getenv("LLMCPU_PREFIX_PARTIAL")));\n            }\n')
    (out/"reuse.inc").write_text(fragment(server,"const int common = n_past;",
                                         "if (slot.llmcpu_oss && n_past > 0)").rstrip()+"\n")


def checks(root):
    desktop = root/"src/desktop"
    build = root/"build/linux"
    context = (desktop/"slot_context.inc").read_text()
    server = (build/"desktop-server.cpp").read_text()
    if f'#include "{desktop}/slot_context.inc"' not in (build/"desktop-context.cpp").read_text():
        raise ValueError("Missing context gate")
    for marker in ('res["llmcpu_prefix_slots"] = 4;',
                   'res["llmcpu_prefix_dense"] = llmcpu_dense;',
                   'slot.llmcpu_prefix_slots = four_prefixes && slot.llmcpu_blocks;',
                   '(four_prefixes || llmcpu_slots::prefix_dense(ctx_tgt));',
                   'if (!slots.empty() && slots.front().llmcpu_blocks)',
                   'send_error(task, "Expected one explicit CPU prefix slot", ERROR_TYPE_INVALID_REQUEST);',
                   'llmcpu_slots::prefix_request(slots,task)',
                   'slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get())'):
        if server.count(marker)!=1:
            raise ValueError("Missing or duplicate server gate: "+marker)
    if server.index("llmcpu_slots::prefix_request(slots,task)")>server.index("slot_sched.select(get_slot_infos()"):
        raise ValueError("Request validation must precede slot selection")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(LLMCPU_PREFIX_BLOCKS="1",LLMCPU_PREFIX_SLOTS="4",LLMCPU_KV_PAGES="1",
               LLMCPU_INDEPENDENT="kv",LLMCPU_DEMAND="1",LLMCPU_STOCK="0",
               LLMCPU_MATRIX_ROWS="0",LLMCPU_BATCH_MIN="2")
    with TemporaryDirectory() as d:
        out = Path(d)
        extract(context,server,out)
        binary = out/"gates"
        sp.run([env.get("CXX","c++"),"-std=c++17","-O2","-Wall","-Wextra","-Werror",
                "-I",desktop,"-I",out,HERE/"gates.cpp","-o",binary],env=env,check=True)
        result = sp.check_output([binary],env=env)
        if result!=expected():
            raise ValueError("Unexpected guard output")
        print(result.decode(),end="")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    checks(cli.parse_args().source.resolve(strict=True))
