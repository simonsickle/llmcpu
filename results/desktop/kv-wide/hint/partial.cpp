// Link the same two parity fixtures to the actual post-build CPU archive.
// Each invocation sees a fresh dispatch cache and trace-once state.
#include "ops.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
bool llmcpu_kv_chunk(const ggml_compute_params *,ggml_tensor *,int64_t,int64_t,float *,int64_t,bool);
}

#include "paired_attention.inc"

int main(int argc,char ** argv) {
    if (argc!=2) return 2;
    ggml_cpu_init();
    if (!std::strcmp(argv[1],"all")) {
        check_paired_attention();
    } else if (std::strlen(argv[1])==1 && argv[1][0]>='0' && argv[1][0]<='3') {
        check_prefetch_attention(argv[1][0]-'0');
    } else {
        return 2;
    }
}
