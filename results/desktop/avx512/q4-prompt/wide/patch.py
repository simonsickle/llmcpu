"""Build a dense-only, opt-in Q4_K 16-row tile delta for the b13171 desktop tree."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

HERE = Path(__file__).resolve().parent


def once(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f"Expected a unique anchor {old!r}")
    return text.replace(old,new)


def assembly(text):
    # This file is already a CMake dependency on Windows and assembled
    # after fold6_512.inc, which supplies the same transpose primitives.
    start = '#ifdef _WIN32\n.section .rdata,"dr"'
    return once(text, start, (HERE/"kernel.inc").read_text()+"\n"+start)


def product(text):
    declaration = "void llmcpu_fold4_w8(int, void *, const void *);\n"
    text = once(text, declaration, declaration+'''int llmcpu_f4x8(int, void *, const char * const *, size_t);
void llmcpu_f4w16(int, void *, const void *);
void llmcpu_f4w_tile_512(int, float *, const void *, const void *, int);
void llmcpu_f4w_fma_512(int, float *, const void *, const void *, int);
''')
    start = "struct Kernels {"
    text = once(text, start, '''#ifndef LLMCPU_TEST_AVX2_ONLY
// Transpose the 16 output rows of a dense Q4_K tile. With one row per
// lane, VNNI consumes signed Q8_K inputs directly. The ordinary tile
// uses a bias and a compensating sum for the opposite operand order.
struct alignas(64) WidePanel {
    uint8_t x[max_tokens/8][2368];
    uint8_t w[5248];
    float acc[max_rows*max_tokens];
};
static_assert(sizeof(WidePanel)<=512*1024 && offsetof(WidePanel,acc)%64==0);

bool wide_enabled() {
    static const bool use=[] {
        const auto * s=std::getenv("LLMCPU_FOLD4_W16");
        return s && !std::strcmp(s,"1") && llmcpu_avx512() && llmcpu_use_fold4();
    }();
    return use;
}

bool wide_shape(int blocks, int rows, int tokens) {
    // With wide K, switch only for a short tile where groups of
    // eight need less padding than the ordinary groups of sixteen.
    return rows%16==0 && (blocks<=10 || (blocks<=38 && tokens<=40 && (tokens-1)%16<8));
}

bool product16(WidePanel & panel, int blocks, int rows, int tokens, const char * weights,
               const char * input, float * dst, size_t pitch) {
    const auto dot=tiled_fma ? llmcpu_f4w_fma_512 : llmcpu_f4w_tile_512;
    const int groups=(tokens+7)/8;
    const int row_bytes=blocks*weight_bytes;
    const size_t token_bytes=size_t(blocks)*input_bytes;
    const char * src[max_tokens];
    for (int j=0; j<groups*8; ++j) src[j]=input+std::min(j,tokens-1)*token_bytes;
    std::fill_n(panel.acc,rows*8*groups,0.f);
    for (int k=0; k<blocks; ++k) {
        // A prequantized input may carry arbitrary signed sums. A pair
        // that would overflow int16 declines the entire private tile.
        if (llmcpu_f4x8(groups,panel.x,src,size_t(k)*input_bytes)) return false;
        for (int i=0; i<rows; i+=16) {
            const char * w=weights+size_t(i)*row_bytes+size_t(k)*weight_bytes;
            if (row_bytes>=4096 && i+16<rows) {
                for (int r=16; r<32; ++r)
                    for (int off=0; off<weight_bytes; off+=64)
                        _mm_prefetch(w+size_t(r)*row_bytes+off,_MM_HINT_T0);
            }
            llmcpu_f4w16(row_bytes,panel.w,w);
            dot(groups,panel.acc+i,panel.w,panel.x,rows*4);
        }
    }
    for (int j=0; j<tokens; ++j)
        std::memcpy(dst+j*pitch,panel.acc+j*rows,size_t(rows)*sizeof(float));
    return true;
}
#endif

'''+start)
    # A failed wide tile may have consumed part of the scratch space.
    # Start the previous workspace's lifetime anew before retrying it.
    start = "    auto * panel = ::new (workspace) Workspace;"
    text = once(text, start, '''#ifndef LLMCPU_TEST_AVX2_ONLY
    const bool wide=!five && !p->use_ref && capacity>=sizeof(WidePanel) && wide_enabled();
#endif''')
    return once(text, '''        product(*panel,blocks,r.rows,r.cols,weights+size_t(r.row)*blocks*bytes,
                input+size_t(r.col)*blocks*input_bytes,static_cast<float *>(dst->data)+r.col*pitch+r.row,pitch,five);''',
                r'''        const auto * a=weights+size_t(r.row)*blocks*bytes;
        const auto * b=input+size_t(r.col)*blocks*input_bytes;
        auto * c=static_cast<float *>(dst->data)+r.col*pitch+r.row;
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (wide && wide_shape(blocks,r.rows,r.cols)) {
            auto * transposed=::new (workspace) WidePanel;
            if (product16(*transposed,blocks,r.rows,r.cols,a,b,c,pitch)) {
                static const bool traced=std::getenv("LLMCPU_TRACE") &&
                    std::fprintf(stderr,"llmcpu Q4_K dense 16x8 AVX-512 VNNI\n");
                (void)traced;
                continue;
            }
        }
#endif
        auto * panel=::new (workspace) Workspace;
        product(*panel,blocks,r.rows,r.cols,a,b,c,pitch,five);''')


def tests(text):
    text = once(text, "template<class Block>\nstatic void fold4_reference",
                "enum class FoldSums { extreme, ordinary, last };\n\ntemplate<class Block>\nstatic void fold4_reference")
    text = once(text, "int m, int n, int blocks, std::mt19937 & gen) {",
                "int m, int n, int blocks, std::mt19937 & gen, FoldSums sums) {")
    text = once(text, '''            if (j==3) std::fill_n(x.bsums,16,INT16_MIN);
            if (j==4) std::fill_n(x.bsums,16,INT16_MAX);''',
                '''            if (sums==FoldSums::extreme || (sums==FoldSums::last && k+1==blocks)) {
                if (j==3) std::fill_n(x.bsums,16,INT16_MIN);
                if (j==4) std::fill_n(x.bsums,16,INT16_MAX);
            }''')
    text = once(text, "    struct Shape { int rows, tokens, blocks; };",
                "    struct Shape { int rows, tokens, blocks; FoldSums sums=FoldSums::extreme; };")
    text = once(text, "{128,64,1},{168,129,20},{200,255,3},{256,256,2}}) {",
                '''{128,64,1},{168,129,20},{200,255,3},{256,256,2},
                        {16,8,10,FoldSums::ordinary},{32,24,38,FoldSums::ordinary},
                        {64,37,10,FoldSums::ordinary},{128,127,6,FoldSums::ordinary},
                        {128,128,10,FoldSums::last},{128,255,6,FoldSums::ordinary}}) {
        if (five && shape.sums!=FoldSums::extreme) continue;''')
    text = once(text, "fold4_reference(*ref,weights.data(),x.data(),m,n,b,gen);",
                "fold4_reference(*ref,weights.data(),x.data(),m,n,b,gen,shape.sums);")
    # The current directed-zero case exercises only routed readers.
    anchor = "        check_folded_routes(route,16,16,1,w,x,*ref,ws->data);\n"
    return once(text, anchor, anchor+'''        if constexpr (!five) {
            auto * ctx=ggml_init({ggml_tensor_overhead()*3,nullptr,true});
            if (!ctx) std::exit(2);
            auto * weights=ggml_new_tensor_2d(ctx,type,256,16);
            auto * inputs=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_K,256,16);
            auto * dst=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,16,16);
            float out[16][16];
            weights->data=w;
            inputs->data=x;
            dst->data=out;
            dst->src[0]=weights;
            dst->src[1]=inputs;
            ggml_compute_params params{};
            params.nth=1;
            if (!product(&params,dst,ws->data,TILED_WS_SLOT,128,256,0)) std::exit(2);
            for (int i=0; i<16; ++i) for (int j=0; j<16; ++j)
                if (std::memcmp(&out[j][i],&ref->acc[i*TILED_TILE_ROWS+j],sizeof(float))) std::exit(2);
            ggml_free(ctx);
        }
''')


def render(source):
    changes = {"src/desktop/fold4.cpp":product,"src/desktop/fold4_512.inc":assembly,
               "tests/fold4.inc":tests}
    parts = []
    for key, edit in sorted(changes.items()):
        old = (source/key).read_text()
        new = edit(old)
        if new==old or not new.endswith("\n"):
            raise ValueError(key)
        parts.append(f"diff --git a/{key} b/{key}\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+key,"b/"+key))
    return "".join(parts).encode()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    body = render(args.source)
    with args.output.open("xb") as f:
        f.write(body)
