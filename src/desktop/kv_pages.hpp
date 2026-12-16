#pragma once

#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/mman.h>

namespace llmcpu_kv_pages {

inline void trace(const char * action, size_t bytes) {
    const char * value = std::getenv("LLMCPU_TRACE");
    if (value && !std::strcmp(value, "1")) {
        std::fprintf(stderr, "llmcpu KV pages %s %zu bytes\n", action, bytes);
    }
}

// These callbacks belong exclusively to buffers backed by a dedicated
// anonymous mapping. Each mapping owns even the unused tail of its last page.
inline void release(ggml_backend_buffer_t buf) {
    munmap(buf->context, buf->size);
}

inline void clear(ggml_backend_buffer_t buf, uint8_t value) {
    // On Linux, discarding private anonymous pages restores zero-fill on
    // demand, including all padding. Locked pages can reject this advice.
    if (value == 0 && madvise(buf->context, buf->size, MADV_DONTNEED) == 0) {
        trace("cleared", buf->size);
        return;
    }
    std::memset(buf->context, value, buf->size);
}

inline ggml_backend_buffer_t backing(ggml_backend_buffer_type_t, size_t bytes) {
    auto * cpu = ggml_backend_cpu_buffer_type();
    if (bytes < 16 * 1024 * 1024) {
        return ggml_backend_buft_alloc_buffer(cpu, bytes);
    }
    void * base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        return ggml_backend_buft_alloc_buffer(cpu, bytes);
    }
    if (!base || reinterpret_cast<uintptr_t>(base) % ggml_backend_buft_get_alignment(cpu)) {
        munmap(base, bytes);
        return ggml_backend_buft_alloc_buffer(cpu, bytes);
    }

    // b13171 uses the same CPU tensor accessors for allocated and borrowed
    // memory. Keep ownership here until the buffer object is constructed.
    auto unmap = [bytes](void * p) { munmap(p, bytes); };
    std::unique_ptr<void, decltype(unmap)> owner(base, unmap);
    auto * buf = ggml_backend_cpu_buffer_from_ptr(base, bytes);
    if (!buf) {
        return ggml_backend_buft_alloc_buffer(cpu, bytes);
    }
    buf->buft = cpu;
    buf->iface.free_buffer = release;
    buf->iface.clear = clear;
    owner.release();
    trace("mapped", bytes);
    // Advise only our own KV mapping, before its first write. Acceptance
    // lets Linux use transparent huge pages without guaranteeing promotion.
    const char * huge = std::getenv("LLMCPU_KV_HUGE");
    if (huge && !std::strcmp(huge, "1")) {
        bool advised = false;
#ifdef MADV_HUGEPAGE
        advised = madvise(base, bytes, MADV_HUGEPAGE) == 0;
#endif
        trace(advised ? "huge-advised" : "huge-unavailable", bytes);
    }
    return buf;
}

inline ggml_backend_buffer_t allocate(ggml_context * ctx, ggml_backend_buffer_type_t type, const char * name) {
    const char * pages = std::getenv("LLMCPU_KV_PAGES");
    const char * stock = std::getenv("LLMCPU_STOCK");
    if (!pages || std::strcmp(pages, "1") || (stock && std::strcmp(stock, "0")) ||
            !name || std::strcmp(name, "kv cache") || type != ggml_backend_cpu_buffer_type()) {
        return ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
    }

    // Only this synchronous allocation uses the local copy. The upstream
    // planner calls backing for positive sizes and every returned buffer
    // references the permanent CPU type, including all fallback allocations.
    auto local = *type;
    local.iface.alloc_buffer = backing;
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, &local);
}

} // namespace llmcpu_kv_pages
