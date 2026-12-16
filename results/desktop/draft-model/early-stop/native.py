"""Reproduce the old rejection and the corrected draft-EOG handling without a model."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
OLD = "9909119324c1beedf9c0b209b5fc7039b821d357ec4af1199705467d2b208e83"
AFTER = {
    "src/desktop/simple_kv.cmake":"5403d8af5cbc8d8460e0e53c77f7762aca598091a8465cb76f41de821cd13443",
    "src/desktop/simple_kv.hpp":"31e174a7ee91211f4fb7d06fdef658b4aeb5d3d32bca7617bbe5f3907aa10545",
    "tests/simple_kv.inc":"e412eea084a1e72a9ede040549fd6dd6276b456dc6bd086bc84def4a1666b392",
}
UPSTREAM = "7d0a3f2d8573ac73dcb7972c03724602b6f0b8c5ee72d96f537ed3b5588cc251"
CONTEXT = "7b2786eb888209041e7218de667ebe1c69db605f3d42729f9e0675a0983aacc5"
ACCEPT = "40032aa511bc6d37e6cecfaf2baecb0e2a5926949d779699a4b9788bd13a625c"
GUARD = "0d1691bea605d852d4c55dfb2bafb8069f803e33ab7b356ceb344c8acafa1b5d"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def pinned(body,expected):
    need(sha256(body).hexdigest()==expected,"Expected SHA-256 "+expected)
    return body


def extract(body,start,end,expected):
    need(body.count(start)==1,"Missing or repeated code anchor")
    i = body.index(start)
    return pinned(body[i:body.index(end,i)+len(end)],expected)


def pieces(root):
    changed = {k:pinned((root/k).read_bytes(),h) for k,h in AFTER.items()}
    # Recover the actual previous header, even away from the Git history.
    header = changed["src/desktop/simple_kv.hpp"].replace(b", bool target_eog=false",b"")
    i = header.index(b"if (kept<width && result.back()==expected[kept+1]) {")
    j = header.index(b"        return int(kept==width);",i)
    parent = pinned(header[:i]+b"if (kept<width && result.back()==expected[kept+1]) return -1;\n"+header[j:],OLD)
    llama = root/".deps/llama.cpp"
    upstream = pinned((llama/"common/sampling.cpp").read_bytes(),UPSTREAM)
    pinned((llama/"tools/server/server-context.cpp").read_bytes(),CONTEXT)
    sampler = extract(upstream,b"std::vector<llama_token> common_sampler_sample_and_accept_n("
                     b"struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs,",
                     b"\n}\n",ACCEPT)
    guard = extract(changed["src/desktop/simple_kv.cmake"],b"                if (slot.simple_kv.staged) {",
                    b"                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);\n",GUARD)
    return {"parent_kv.hpp":parent,"sampler.inc":sampler,"server.inc":guard}


def verify(root):
    files = pieces(root)
    build = root/"build/linux"
    sampler = (build/"desktop-sampling.cpp").read_bytes()
    server = (build/"desktop-server.cpp").read_bytes()
    need(sampler.count(files["sampler.inc"])==1 and server.count(files["server.inc"])==1,
         "Sampler or server acceptance block changed")
    # The generated server must select this sampler, compute the rollback
    # from the full result, drop its final target ID, then trim both caches.
    position = 0
    for step in (b"llmcpu simple tokenizer verified", b"if (saved.matches(batch.view.tokens)) return;",
                 b"accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);",
                 b"const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();",
                 files["server.inc"], b"slot.spec_draft = std::move(accepted);",
                 b"const auto ids = std::move(slot.spec_draft);",
                 b"slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});",
                 b"slot.sampled = ids.back();", b"slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);"):
        position = server.index(step,position)+len(step)
    return files


def expected():
    return (b"Draft-simple prefix and all 135 target verdict lengths passed.\n"
            b"Widths 1-15. Ordinary verdicts 135. Target EOG verdicts 135.\n"
            b"Matched nonfinal EOG rejected by parent and accepted by fix 105.\n"
            b"Matched final EOG with bonus accepted 15. Without bonus rejected 15.\n"
            b"Rejected truncated non-EOG matches 120, changed prefixes 105, invalid states or rows 90.\n"
            b"Verified 390 cache traces and 105 early EOG markers.\n")


def expected_trace():
    lines = []
    for width in range(1,16):
        for kept in range(width+1):
            lines.extend([f"llmcpu simple reused {min(kept+1,width)} {int(kept==width)}"]*2)
            if kept<width:
                if kept+1<width:
                    lines.append(f"llmcpu simple matched EOG {kept+1} {width}")
                lines.append(f"llmcpu simple reused {kept+1} {int(kept+1==width)}")
    return ("\n".join(lines)+"\n").encode()


def exercise(root,files):
    with TemporaryDirectory() as tmp:
        for k,v in files.items():
            (Path(tmp)/k).write_bytes(v)
        exe = Path(tmp)/"early"
        sp.run(["c++","-std=c++17","-O0","-Wall","-Wextra","-Werror","-I",tmp,
                "-I",root/"src/desktop","-I",root/"tests",HERE/"early.cpp","-o",exe],check=True)
        run = sp.run([exe],env=dict(os.environ,LLMCPU_TRACE_DRAFT="1"),capture_output=True,check=True)
    need(run.stderr==expected_trace(),"Server cache updates or early-stop trace")
    need(run.stdout==expected().rsplit(b"\n",2)[0]+b"\n","Unexpected verdict or control counts")
    return expected()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    root = cli.parse_args().source.resolve(strict=True)
    sys.stdout.buffer.write(exercise(root,verify(root)))
