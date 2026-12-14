#include "dense_layout.hpp"
#include "rows.h"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
void llmcpu_bf12_pair(int, float *, const void *, const void *, const void *, int);
void llmcpu_q8_packed_cols(int, float *, const void *, const void *, int);
void llmcpu_q8d_cols(int, float *, const void *, const void *, int);
uint32_t llmcpu_prepare32_mantissa(int, void *, const void *, int);
bool llmcpu_use_bf16();
void llmcpu_expand_bf16(int, float *, const void *, size_t, int);
uint32_t llmcpu_prepare32(int, void *, const void *, int);
}

static const llmcpu::DenseData * layout(const ggml_tensor * w) {
    if (!w->extra || !w->buffer || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
            (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_Q8_0) ||
            w->ne[0] < 64 || w->ne[0] > 8192 || w->ne[0]%64 ||
            w->ne[1] <= 0 || w->ne[1] > 1048576) return nullptr;
    const auto * name = ggml_backend_buffer_name(w->buffer);
    if (std::strcmp(name,"CPU") && std::strcmp(name,"CPU_Mapped")) return nullptr;
    const auto & data = *static_cast<const llmcpu::DenseData *>(w->extra);
    if (data.owner != w || data.original != w->data) return nullptr;
    return &data;
}

extern "C" const void * llmcpu_dense_tiles(const ggml_tensor * w) {
    if (w->type == GGML_TYPE_BF16 && w->ne[1]%4==0) {
        const auto * data = layout(w);
        return data && data->tables ? data : nullptr;
    }
    if (w->type != GGML_TYPE_Q8_0 || w->ne[1]%8) return nullptr;
    const auto * data = layout(w);
    // Pass the layout and its matched storage as a single opaque view.
    return data && !data->tables ? data : nullptr;
}

// The normal ggml activation conversion and barrier have already run.
// Decode straight from the compact data. No global weights are rewritten
// and no unpacked matrix is materialized.
extern "C" bool llmcpu_dense_one(const ggml_compute_params * p, const ggml_tensor * w,
                                   const void * input, float * y) {
    const auto * found = layout(w);
    if (!found) return false;
    const auto & data = *found;
    const int width = int(w->ne[0]), rows = int(w->ne[1]);
    if (w->type == GGML_TYPE_BF16) {
        if (!data.tables || rows%4 || !llmcpu_use_bf16()) return false;
        const auto first = rows/2*p->ith/p->nth;
        const auto end = rows/2*(p->ith+1)/p->nth;
        if (first == end) return true;
        alignas(32) static thread_local float x[8192];
        llmcpu_expand_bf16(width/8,x,input,2*width,1);
        llmcpu_bf12_pair(width/64,y+first*2,data.packed+size_t(first)*2*(width/64)*98,x,data.tables,end-first);
        static const bool trace = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu BF16 high-byte lookup AVX2\n");
            return true;
        }();
        (void) trace;
        return true;
    }
    if (data.tables || rows%8 || !llmcpu_use_pairs(w->type,width,w->nb[1],rows,1)) return false;
    const auto first = rows/8*p->ith/p->nth;
    const auto end = rows/8*(p->ith+1)/p->nth;
    alignas(32) static thread_local uint8_t x[256*96];
    const auto prepare = data.diagonal ? llmcpu_prepare32_mantissa : llmcpu_prepare32;
    if (prepare(width/32,x,input,128)) return false;
    if (first == end) return true;
    if (data.diagonal) {
        llmcpu_q8d_cols(width/64,y+first*8,data.packed+size_t(first)*(width/64)*544,x,end-first);
        static const bool trace = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired Q8_0 AVX-VNNI\n");
            return true;
        }();
        (void) trace;
        return true;
    }
    llmcpu_q8_packed_cols(width/64,y+first*8,data.packed+size_t(first)*(width/64)*544,x,end-first);
    static const bool trace = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled Q8_0 AVX-VNNI\n");
        return true;
    }();
    (void) trace;
    return true;
}
