"""Generate Linux demand-zero backing for the pinned CPU KV allocator."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


BUILD = r'''
# Use the pinned tensor allocator and change only the backing storage of
# selected KV buffers. Keep upstream files and multi-backend builds intact.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   AND GGML_AVAILABLE_BACKENDS STREQUAL "ggml-cpu" AND NOT GGML_BACKEND_DL)
    set(MEMORY_SOURCE "${LLAMA}/src/llama-memory.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MEMORY_SOURCE}")
    file(READ "${MEMORY_SOURCE}" MEMORY_TEXT)
    replace_once(MEMORY_TEXT
        "buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer"
        "buf.reset(llmcpu_kv_pages::allocate(ctx, buft, name)); // real buffer")
    set(PRIVATE_MEMORY "${CMAKE_CURRENT_BINARY_DIR}/desktop-memory.cpp")
    file(CONFIGURE OUTPUT "${PRIVATE_MEMORY}"
        CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/kv_pages.hpp\"\n@MEMORY_TEXT@" @ONLY)
    set_source_files_properties("${MEMORY_SOURCE}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
    set_source_files_properties("${PRIVATE_MEMORY}" TARGET_DIRECTORY llama PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION TRUE INCLUDE_DIRECTORIES "${LLAMA}/ggml/src")
    target_sources(llama PRIVATE "${PRIVATE_MEMORY}")
endif()
'''

HEADER = r'''#pragma once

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
'''


def render(root):
    cmake = "src/desktop/CMakeLists.txt"
    header = "src/desktop/kv_pages.hpp"
    anchor = 'target_sources(ggml-base PRIVATE "${PRIVATE_ALLOC}")\n'
    text = (root / cmake).read_bytes().decode()
    if text.count(anchor) != 1 or (root / header).exists():
        raise ValueError("Unexpected desktop source")
    result = []
    for name, old, new in ((cmake, text, text.replace(anchor, anchor+BUILD)), (header, "", HEADER)):
        result.append(f"diff --git a/{name} b/{name}\n")
        if not old:
            result.append("new file mode 100644\n")
        result.extend(unified_diff(old.splitlines(True), new.splitlines(True),
                                   "a/"+name if old else "/dev/null", "b/"+name))
    return "".join(result).encode()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    delta = render(args.source)
    with args.output.open("xb") as out:
        out.write(delta)
