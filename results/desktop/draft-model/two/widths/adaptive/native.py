"""Verify the adaptive draft window against the generated b13171 server without models."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = "3bb186685948b4251ad826cf5505d430a1f444ac0704e3c9c57f08f1a2c06118"
BEFORE = {
    "src/desktop/simple_kv.cmake":"5403d8af5cbc8d8460e0e53c77f7762aca598091a8465cb76f41de821cd13443",
    "src/desktop/simple_kv.hpp":"31e174a7ee91211f4fb7d06fdef658b4aeb5d3d32bca7617bbe5f3907aa10545",
    "tests/simple_kv.inc":"e412eea084a1e72a9ede040549fd6dd6276b456dc6bd086bc84def4a1666b392",
}
AFTER = {
    "src/desktop/simple_kv.cmake":"49ade8ae8ed4367b0d520ab7594df81cdffba4dc4c905b2930d338bca532830c",
    "src/desktop/simple_kv.hpp":"e45658afc30ceb5e31f72595e08559a7aac5328783772f6ee99a42c300b21d80",
    "tests/simple_kv.inc":"d7cff725da7f88b609385ec8bb236076a90bb6614a20a6fa0b437faeb4835c27",
}
UPSTREAM = "7d0a3f2d8573ac73dcb7972c03724602b6f0b8c5ee72d96f537ed3b5588cc251"
SPECULATIVE = "dfe72774215ca3a30111af718fcad60dc4665fd49c43e3ca33ffdc61c2cf98d1"
CONTEXT = "7b2786eb888209041e7218de667ebe1c69db605f3d42729f9e0675a0983aacc5"
ACCEPT = "40032aa511bc6d37e6cecfaf2baecb0e2a5926949d779699a4b9788bd13a625c"
GUARD = "7a8707c8b1a18af9f5cd5310379bb53ad132b08cbd9340c8bed3ed14611ed1a0"
VERDICTS = b"Draft-simple prefix and all 135 target verdict lengths passed."
WINDOW = b"Simple draft window history and budget limits passed."


def need(ok, message):
    if not ok:
        raise ValueError(message)


def expected():
    return (b"Integrated draft tests and the complete check-kquants suite passed.\n"
            b"131071 possible verdict histories and 786426 next outcomes match the independent rule.\n"
            b"Startup guards, ineligible requests, failed staging, replay and resets passed.\n"
            b"Widths 1-15. Ordinary verdicts 135. Matching nonfinal EOG 105. Final EOG with bonus 15.\n"
            b"16 adaptive requests of 32 windows. Every retained cache prefix matches direct replay.\n"
            b"Optimized and ASan/UBSan controls agree with and without tracing.\n")


def compiler(folder):
    entries = re.findall(r"^CMAKE_CXX_COMPILER:FILEPATH=(.+)$", (folder/"CMakeCache.txt").read_text(), re.M)
    need(len(entries)==1 and Path(entries[0]).samefile(sp.check_output(["which","c++"],text=True).strip()),
         "Test with the C++ compiler used in the release")
    return entries[0]


def pinned(body, expected):
    need(sha256(body).hexdigest()==expected, "Expected SHA-256 "+expected)
    return body


def extract(data, start, end):
    need(data.count(start)==1, "Missing or repeated source anchor "+str(start))
    i = data.index(start)
    return data[i:data.index(end,i)+len(end)]


def pieces(root):
    changed = {k:pinned((root/k).read_bytes(),h) for k,h in AFTER.items()}
    llama = root/".deps/llama.cpp"
    upstream = pinned((llama/"common/sampling.cpp").read_bytes(),UPSTREAM)
    pinned((llama/"common/speculative.cpp").read_bytes(),SPECULATIVE)
    pinned((llama/"tools/server/server-context.cpp").read_bytes(),CONTEXT)
    sampler = extract(upstream,b"std::vector<llama_token> common_sampler_sample_and_accept_n("
                      b"struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs,",
                      b"\n}\n")
    code = changed["src/desktop/simple_kv.cmake"]

    def block(start):
        return extract(code,start,b"\n]=])").removesuffix(b"]=])")

    return {
        "sampler.inc":pinned(sampler,ACCEPT),
        "fields.inc":block(b"    bool spec_is_replay = false;\n    bool allow_simple_kv"),
        "reset.inc":block(b"        spec_is_replay = false;\n        simple_kv = {};"),
        "setup.inc":block(b"            slot.spec    = spec.get();\n            const auto & cfg="),
        "begin.inc":block(b"                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();\n"),
        "stage.inc":extract(code,b"            const bool retain = slot.simple_kv.width && slot.simple_kv.stage(",
                            b"if (slot.simple_adapt && !retain) slot.simple_window={};\n"),
        "replay.inc":block(b"                if (slots.size()==1 && slots.front().simple_kv.staged) {"),
        "server.inc":pinned(block(b"                if (slot.simple_kv.staged) {"),GUARD),
    }


def ordered(data, steps):
    pos = 0
    for step in steps:
        pos = data.index(step,pos)+len(step)


def generated(files, sampler, server, draft):
    for name, body in files.items():
        unit = sampler if name=="sampler.inc" else server
        need(unit.count(body)==1,"Missing or duplicated "+name)
    ordered(server,(
        files["fields.inc"],b"void reset()",files["reset.inc"],b"int get_n_draft_max() const",
        b"int n_draft_max = n_ctx - prompt.n_tokens() - 2;",b"n_remaining() - 1",
        b"void release()",b"reset();",b"callback_on_release(id);",files["setup.inc"],
        b"                int n_draft_max = slot.get_n_draft_max();",b"if (n_draft_max > 0) {",
        b"slot.spec_ckpt.update_pos(",files["begin.inc"],b"/* .n_max    = */ n_draft_max,",
        b"common_speculative_draft(spec.get());",files["stage.inc"],files["replay.inc"],
        b"accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);",
        b"const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();",
        files["server.inc"],b"slot.spec_draft = std::move(accepted);",b"const auto ids = std::move(slot.spec_draft);",
        b"slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});",b"slot.sampled = ids.back();",
        b"slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);",b"if (!process_token(result, slot))",
        b"slot.release();"))
    ordered(draft,(
        b"struct common_speculative_impl_draft_simple",b"batch.add(dp.id_last, dp.pos0, seq_id, true);",
        b"common_sampler_get_candidates(smpl, true)",b"result.push_back(id);",
        b"(params.n_max <= (int) result.size())",b"(dp.n_max > 0 && dp.n_max <= (int) result.size())",
        b"drafting[seq_id] = false;",b"n_drafting--;",b"continue;"))


def verify(root):
    files = pieces(root)
    folder = root/"build/linux"
    generated(files,*((folder/("desktop-"+k+".cpp")).read_bytes() for k in ("sampling","server","speculative")))
    return files


def trace_events():
    # Reconstruct what should have been logged from the scripted target
    # outcomes, including the two interrupted wider requests.
    events = ["llmcpu simple adapt 3 3 3"]*2

    def reuse(n, k):
        events.append(f"llmcpu simple reused {min(k+1,n)} {int(k==n)}")

    for n in range(1,16):
        for k in range(n+1):
            reuse(n,k)
            if k<n:
                if k+1<n:
                    events.append(f"llmcpu simple matched EOG {k+1} {n}")
                reuse(n,k+(k+1==n))

    for seed in range(16):
        history = []
        for i in range(32):
            h,n = sum(history),len(history)
            width = 3 if i not in (11,21) and ((h+1)/(n+2))**2>.5 else 1
            events.append(f"llmcpu simple adapt {h} {n} {width}")
            k = min(width,(seed*i+seed**2+i//7)%7)
            reuse(width,k)
            history = (history+[1]*k+[0]*(k<width))[-16:]
    return ("\n".join(events)+"\n").encode()


def harness(root, files, cxx, env):
    with TemporaryDirectory() as tmp:
        for name,body in files.items():
            (Path(tmp)/name).write_bytes(body)
        flags = (["-O2"],["-O1","-fsanitize=address,undefined","-fno-sanitize-recover=all",
                           "-fno-omit-frame-pointer","-fno-pie","-no-pie"])
        for i,options in enumerate(flags):
            binary = Path(tmp)/("check"+str(i))
            sp.run([cxx,"-std=c++17",*options,"-Wall","-Wextra","-Werror","-I",tmp,"-I",
                    root/"src/desktop",HERE/"check.cpp","-o",binary],check=True,env=env)
            for trace in (False,True):
                child = env|({"LLMCPU_TRACE_DRAFT":"1"} if trace else {})
                run = sp.run([binary],env=child,capture_output=True)
                if run.returncode:
                    sys.stderr.buffer.write(run.stdout+run.stderr)
                    run.check_returncode()
                markers = b"llmcpu simple tokenizer verified\n"*12
                need(run.stderr==markers+(trace_events() if trace else b""),"Unexpected control events")
                need(run.stdout==b"".join(expected().splitlines(True)[1:-1]),"Control counts")


def exercise(root,files):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    folder = root/"build/linux"
    run = sp.run([folder/"bin/check-kquants"],env=env,capture_output=True)
    if run.returncode:
        sys.stderr.buffer.write(run.stdout+run.stderr)
        run.check_returncode()
    need(all(run.stdout.splitlines().count(marker)==1 for marker in (VERDICTS,WINDOW)) and
         run.stdout.endswith(b"Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 match upstream bit for bit, "
                             b"including signed extremes and output guards.\n"),"Incomplete kernel suite")
    harness(root,files,compiler(folder),env)
    return expected()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    root = cli.parse_args().source.resolve(strict=True)
    sys.stdout.buffer.write(exercise(root,verify(root)))
