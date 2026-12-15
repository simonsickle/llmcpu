// Test-only observer. The production implementation still receives every call.
#include "ggml-backend.h"
#include "rows.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" decltype(llmcpu_hint) __real_llmcpu_hint;

namespace {
[[noreturn]] void reject(const char * reason) {
    std::fprintf(stderr, "mxroutes rejected %s\n", reason);
    std::_Exit(51);
}

int descriptor() {
    const char * in = std::getenv("LLMCPU_ROUTE_FD");
    char * end = nullptr;
    const long fd = in ? std::strtol(in, &end, 10) : -1;
    if (!end || *end || fd < 3 || fd > INT_MAX) reject("descriptor");
    return int(fd);
}
} // namespace

extern "C" void __wrap_llmcpu_hint(const ggml_tensor * w, const int64_t * counts,
                                    int experts, const ggml_tensor * x) {
    // In the row-major CPU backend only worker zero calls this hook, after
    // matrix_row_counts is complete and before the first compute barrier.
    static const int fd = descriptor();
    static unsigned seq = 0;
    if (!w || !counts || !x || experts != 32 || w->type != GGML_TYPE_MXFP4 ||
        w->ne[0] != 2880 || w->ne[1] != 2880 || w->ne[2] != 32 || w->ne[3] != 1 ||
        w->nb[0] != 17 || w->nb[1] != 1530 || w->nb[2] != 4406400 ||
        !w->buffer || !ggml_backend_buffer_is_host(w->buffer) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        std::strcmp(ggml_backend_buffer_name(w->buffer), "CPU_Mapped")) reject("weights");
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 2880 || (x->ne[1] != 1 && x->ne[1] != 4) ||
        (x->ne[2] != 1 && x->ne[2] != 32) || x->ne[3] != 1) reject("activation shape");

    // A row per projection. Never read tensor payloads or activation values.
    constexpr char hex[] = "0123456789abcdef";
    char row[65] = {};
    int total = 0;
    for (int e = 0; e < 32; ++e) {
        if (counts[e] < 0 || counts[e] > x->ne[2]) reject("expert multiplicity");
        const int n = int(counts[e]);
        row[2*e] = hex[n >> 4];
        row[2*e+1] = hex[n & 15];
        total += n;
    }
    if (total != 4*x->ne[2]) reject("top four");
    if (seq >= 65*72 || dprintf(fd, "%u %s %d %d %s\n", seq++, ggml_get_name(w),
                                int(x->ne[1]), int(x->ne[2]), row) < 0) reject("event stream");
    __real_llmcpu_hint(w, counts, experts, x);
}
