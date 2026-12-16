// Link the production partial helper to the extended source fixture.
#include "ops.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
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
    const auto * mode=argv[1];
    if (!std::strcmp(mode,"short")) check_paired_ranges(false);
    else if (!std::strcmp(mode,"long")) check_paired_ranges(true);
    else if (std::strlen(mode)==1 && mode[0]>='1' && mode[0]<='3')
        check_paired_ranges(true,mode[0]-'0');
    else return 2;
}
