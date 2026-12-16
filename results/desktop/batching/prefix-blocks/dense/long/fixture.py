"""Extend the original dense guard fixture with 4096-context combinations."""
from argparse import ArgumentParser
from pathlib import Path


MARKER = '''        // Existing multi-slot mode stays independent of the prefix selector.'''
CHECKS = '''        // A 4096-position context, matching prompt batch and physical cache
        // must all agree. The existing 256-token microbatch is unchanged.
        p.n_ctx_seq=4096;
        TEST(!dense());
        cache.ctx=4096;
        TEST(!dense());
        p.n_batch=4096;
        TEST(dense());
        DECLINE(p.n_ctx_seq,2048);
        DECLINE(cache.ctx,2048);
        DECLINE(cache.ctx,8192);
        DECLINE(p.n_batch,2048);
        DECLINE(p.n_batch,8192);
        DECLINE(p.n_ubatch,512);
        DECLINE(p.n_seq_max,2);
        DECLINE(p.flash_attn,false);
        DECLINE(p.kv_unified,true);
        DECLINE(m.hparams.n_swa,128);
        DECLINE(m.gpu,1);
        DECLINE(cache.v,GGML_TYPE_Q4_K);
        DECLINE(m.files[0].size,m.files[0].size-1);
        for (int w : {1,2,3,4,64,256}) {
            p.n_threads=w;
            TEST(dense()==(w==3));
            p.n_threads_batch=w;
            TEST(dense()==(w==3));
            p.n_threads_batch=3;
        }
        p.n_threads=3;
        for (const auto * setting : {name,other,"1","0",""}) {
            setenv("LLMCPU_PREFIX_PARTIAL",setting,1);
            TEST(!dense());
        }
        unsetenv("LLMCPU_PREFIX_PARTIAL");
        // Even equal sizes remain unsupported at any other length.
        for (const uint32_t ctx_size : {256u,1024u,2049u,3840u,4095u,4097u,8192u}) {
            p.n_ctx_seq=p.n_batch=cache.ctx=ctx_size;
            TEST(!dense());
        }
        p.n_ctx_seq=p.n_batch=cache.ctx=2048;
        TEST(dense());
'''


def render(source):
    if source.count(MARKER) != 1:
        raise ValueError("Expected the dense/combined fixture")
    return source.replace(MARKER, CHECKS + MARKER)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path, help="dense/combined/fixture.cpp")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = render(args.fixture.read_text())
    with args.output.open("x") as f:
        f.write(result)
