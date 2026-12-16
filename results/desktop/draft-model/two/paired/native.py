"""Exercise the generated draft-simple paths without loading the language models."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BEFORE = {
    "src/desktop/CMakeLists.txt":"64a49a5576e4bd04ad6a267da71c6abf4205d35d72927361528d0531b1377653",
    "src/desktop/simple_kv.cmake":"5403d8af5cbc8d8460e0e53c77f7762aca598091a8465cb76f41de821cd13443",
    "src/desktop/simple_kv.hpp":"31e174a7ee91211f4fb7d06fdef658b4aeb5d3d32bca7617bbe5f3907aa10545",
    "tests/simple_kv.inc":"e412eea084a1e72a9ede040549fd6dd6276b456dc6bd086bc84def4a1666b392",
}
AFTER = {
    "src/desktop/CMakeLists.txt":"e0e354deff058ae42082b5b9641ce37724fa5a003ce524e67b2b6d8e0bdf94f8",
    "src/desktop/simple_kv.cmake":"7323b9b6e9d8887072bf3097a471e5640be8a100fb5a1911885ae6435e9bde92",
    "src/desktop/simple_kv.hpp":"be59638f2e43e615764f828f4b2c15c19196e70cafd7560fc23af2a80f046591",
    "src/desktop/simple_pair.cmake":"e3a9cf7d1fef2b5b91ececab8118acb837c701b4ff1c595f72da5dfe17964ab7",
    "tests/simple_kv.inc":"afe4fa920c5a95ddc52075de2557bde21b208b8b576d2db03135330730701e7a",
}
UPSTREAM = "7d0a3f2d8573ac73dcb7972c03724602b6f0b8c5ee72d96f537ed3b5588cc251"
SPECULATIVE = "dfe72774215ca3a30111af718fcad60dc4665fd49c43e3ca33ffdc61c2cf98d1"
CONTEXT = "7b2786eb888209041e7218de667ebe1c69db605f3d42729f9e0675a0983aacc5"
ACCEPT = "40032aa511bc6d37e6cecfaf2baecb0e2a5926949d779699a4b9788bd13a625c"
GUARD = "879f921defd1e68eeae81b8cbeac7c737a94db5abb94317cafd4f9b261e42bce"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def expected():
    return (b"Integrated check-kquants passed the draft tests and the complete kernel suite.\n"
            b"Widths 1-15. Ordinary verdicts 135. Matching nonfinal EOG 105. Final EOG with bonus 15.\n"
            b"Budget and context cases 36. Excluded settings 16. Stops or cancellations with pending rows 4.\n"
            b"64 seven-window sequences. Paired calls 192. Ordinary calls 256. Every prefix matches replay.\n"
            b"Verified 759 cache traces, 105 early EOG markers and 192 paired markers.\n")


CALL = "a242ca408db6da42698a93cbf0f09896b0ff310ac9fd95961072cb6f9ffe7669"


def pinned(data,digest):
    need(sha256(data).hexdigest()==digest,"Expected SHA-256 "+digest)
    return data


def extract(data,start,end):
    need(data.count(start)==1,"Missing or repeated code anchor "+repr(start))
    pos = data.index(start)
    return data[pos:data.index(end,pos)+len(end)]


def pieces(root,combined=False):
    cmake = "src/desktop/CMakeLists.txt"
    source = {name:(root/name).read_bytes() for name in AFTER}
    for name,digest in AFTER.items():
        if not combined or name!=cmake:
            pinned(source[name],digest)
    need(source[cmake].count(b"include(dspark.cmake)\ninclude(simple_pair.cmake)")==1,
         "Expected the private draft generation hook")
    llama = root/".deps/llama.cpp"
    upstream = pinned((llama/"common/sampling.cpp").read_bytes(),UPSTREAM)
    pinned((llama/"common/speculative.cpp").read_bytes(),SPECULATIVE)
    pinned((llama/"tools/server/server-context.cpp").read_bytes(),CONTEXT)
    sampler = extract(upstream,b"std::vector<llama_token> common_sampler_sample_and_accept_n("
                      b"struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs,",
                      b"\n}\n")
    kv,pair = source["src/desktop/simple_kv.cmake"],source["src/desktop/simple_pair.cmake"]
    guard = extract(kv,b"                if (slot.simple_kv.staged) {",
                    b"                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);\n")
    dispatch = extract(source[cmake],b"                if (drafting.size()==1 && drafting.front()->simple_tail.pos>=0) {",
                       b"                    common_speculative_draft(spec.get());\n                }\n")
    return {
        "sampler.inc":pinned(sampler,ACCEPT),
        "server.inc":pinned(guard,GUARD),
        "call.inc":pinned(dispatch,CALL),
        "reset.inc":extract(kv,b"        spec_is_replay = false;\n        simple_kv = {};",
                            b"        simple_tail = {};\n"),
        "setup.inc":extract(kv,b"                slot.allow_simple_pair=flag(",b";\n"),
        "begin.inc":extract(kv,b"                            const auto next=slot.prompt.tokens.pos_next();",
                            b"std::min(n_draft_max,params_base.speculative.draft.n_max));\n"),
        "pending.inc":extract(kv,b"                        if (slot.simple_tail.pos>=0 && slot.simple_kv.width!=1)",
                              b'throw std::runtime_error("Missing paired draft anchor");\n'),
        "validate.inc":extract(pair,b"    if (tail>=0 && (!spec ||",
                               b'throw std::runtime_error("Unexpected paired draft configuration");\n'),
        "batch.inc":extract(pair,b"            if (tail>=0) batch.add(",
                            b"batch.add(dp.id_last, dp.pos0, seq_id, true);\n"),
        "row.inc":extract(pair,b"                const int row=tail>=0",b"common_sampler_sample(smpl, ctx_dft, row, true);\n"),
    }


def ordered(data,steps):
    pos = 0
    for step in steps:
        pos = data.index(step,pos)+len(step)


def generated(files,sampler,server,draft):
    # Compile only fragments present verbatim in the generated release.
    for name,body in files.items():
        unit = (sampler if name=="sampler.inc" else draft if name in ("batch.inc","row.inc","validate.inc") else server)
        need(unit.count(body)==1,"Missing or duplicated "+name)
    ordered(server,(
        b"void prompt_clear()",b"mem.seq_rm(id, -1, -1);",b"prompt.clear();",
        b"void reset()",files["reset.inc"],b"int get_n_draft_max() const",
        b"int n_draft_max = n_ctx - prompt.n_tokens() - 2;",b"n_remaining() - 1",
        b"void release()",b"reset();",b"callback_on_release(id);",
        b'if (flag("LLMCPU_SIMPLE_REQUIRED","1"))',b"llmcpu simple tokenizer verified",files["setup.inc"],
        b"llmcpu simple pair enabled",b"const int n_draft_max = slot.get_n_draft_max();",
        b"if (slot.allow_simple_kv && slot.id==0",files["begin.inc"],files["pending.inc"],files["call.inc"],
        b"slot.simple_kv.stage(",b"if (saved.matches(batch.view.tokens)) return;",
        b"llama_memory_seq_rm(llama_get_memory(ctx_dft),0,saved.base,-1);",
        b"accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);",
        b"const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();",
        files["server.inc"],b"slot.spec_draft = std::move(accepted);",b"const auto ids = std::move(slot.spec_draft);",
        b"slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});",b"slot.sampled = ids.back();",
        b"slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);",b"if (!process_token(result, slot))",
        b"slot.release();"))
    ordered(draft,(
        b"struct common_speculative_impl_draft_simple",b"draft(dparams,LLAMA_TOKEN_NULL);",
        b"void draft(common_speculative_draft_params_vec & dparams, llama_token tail)",
        files["batch.inc"],b"llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get())",
        files["row.inc"],b"common_sampler_get_candidates(smpl, true)",b"result.push_back(id);",
        b"void common_speculative_draft(common_speculative * spec)",b"llmcpu_simple_draft(spec,LLAMA_TOKEN_NULL);",
        files["validate.inc"],b"static_cast<common_speculative_impl_draft_simple *>(impl.get())->draft(dparams,tail);",
        b"impl->draft(dparams);",b"impl->n_call_draft++;"))


def verify(root,combined=False):
    files = pieces(root,combined)
    build = root/"build/linux"
    generated(files,*((build/("desktop-"+name+".cpp")).read_bytes() for name in ("sampling","server","speculative")))
    return files


def expected_trace():
    lines = []
    def reuse(width,matched):
        lines.append(f"llmcpu simple reused {min(width,matched+1)} {int(matched==width)}")
    for n in range(1,16):
        for k in range(n+1):
            reuse(n,k)
            if k<n:
                if k+1<n:
                    lines.append(f"llmcpu simple matched EOG {k+1} {n}")
                reuse(n,k+(k+1==n))
    for _ in range(18):
        reuse(1,0)
        reuse(1,1)
    for _ in range(16+4):
        reuse(1,1)
    # Every pattern ends in a mandatory miss. Its final call consumes
    # any outstanding draft row from the previous six positions.
    for bits in range(64):
        for step in range(7):
            if step and bits & (1<<(step-1)):
                lines.append("llmcpu simple paired")
            reuse(1,(bits>>step)&1)
    need(len(lines)==759+105+192,"Control count")
    return ("\n".join(lines)+"\n").encode()


def exercise(root,files):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    run = sp.run([root/"build/linux/bin/check-kquants"],capture_output=True,env=env)
    if run.returncode:
        sys.stderr.buffer.write(run.stdout+run.stderr)
        run.check_returncode()
    need(run.stdout.splitlines().count(b"Draft-simple prefix and all 135 target verdict lengths passed.")==1 and
         run.stdout.endswith(b"Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 match upstream bit for bit, "
                             b"including signed extremes and output guards.\n"),"Integrated tests incomplete")
    with TemporaryDirectory() as tmp:
        for name,body in files.items():
            (Path(tmp)/name).write_bytes(body)
        exe = Path(tmp)/"check"
        sp.run(["c++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-I",tmp,
                "-I",root/"src/desktop",HERE/"check.cpp","-o",exe],env=env,check=True)
        for trace in (False,True):
            run = sp.run([exe],capture_output=True,env=env|({"LLMCPU_TRACE_DRAFT":"1"} if trace else {}))
            if run.returncode:
                sys.stderr.buffer.write(run.stdout+run.stderr)
                run.check_returncode()
            need(run.stderr==(expected_trace() if trace else b""),"Server events differ")
            need(run.stdout==b"".join(expected().splitlines(True)[1:-1]),"Unexpected case counts")
    return expected()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--combined",action="store_true",help="allow unrelated CMake edits for a merged product")
    args = cli.parse_args()
    source = args.source.resolve(strict=True)
    sys.stdout.buffer.write(exercise(source,verify(source,args.combined)))
