// Exercise llama_memory_bufs in the server's static libraries. Linker wrappers
// distinguish the optional THP hint from discarding the contents on a clear.
#include "ggml-cpp.h"
#include "ggml-backend-impl.h"
#include "llama-memory.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #cond); std::_Exit(1); \
} } while (false)

namespace {
constexpr size_t threshold = 16u << 20;
constexpr size_t boundary = size_t(1) << 32;
size_t page_size, bytes;
void * owned;
std::string_view mode, hint;
bool watch, wrapped;
int maps, hints, clears, releases;
int accepted = -1;
}

extern "C" {
void * __real_mmap(void *, size_t, int, int, int, off_t);
int __real_madvise(void *, size_t, int);
int __real_munmap(void *, size_t);
ggml_backend_buffer_t __real_ggml_backend_cpu_buffer_from_ptr(void *, size_t);

void * __wrap_mmap(void * p, size_t n, int prot, int flags, int fd, off_t offset) {
    if (!watch) return __real_mmap(p, n, prot, flags, fd, offset);
    CHECK(!owned && !maps && !p && n == bytes && prot == (PROT_READ | PROT_WRITE));
    CHECK(flags == (MAP_PRIVATE | MAP_ANONYMOUS) && fd == -1 && offset == 0);
    ++maps;
    if (mode == "deny-map") {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    owned = __real_mmap(p, n, prot, flags, fd, offset);
    CHECK(owned && owned != MAP_FAILED && uintptr_t(owned) % page_size == 0);
    return owned;
}

ggml_backend_buffer_t __wrap_ggml_backend_cpu_buffer_from_ptr(void * p, size_t n) {
    if (watch && owned && p == owned) {
        CHECK(n == bytes && !wrapped);
        if (mode == "deny-buffer") return nullptr;
        auto * buf = __real_ggml_backend_cpu_buffer_from_ptr(p, n);
        CHECK(buf);
        wrapped = true;
        return buf;
    }
    return __real_ggml_backend_cpu_buffer_from_ptr(p, n);
}

int __wrap_madvise(void * p, size_t n, int advice) {
    if (!watch) return __real_madvise(p, n, advice);
    CHECK(wrapped && owned && p == owned && n == bytes);
    if (advice == MADV_DONTNEED) {
        ++clears;
        CHECK(__real_madvise(p, n, advice) == 0);
        return 0;
    }
    CHECK(advice == MADV_HUGEPAGE && !hints && !clears);
    ++hints;
    if (hint == "accept") {
        accepted = 1;
        return 0;
    }
    if (hint == "deny") {
        accepted = 0;
        errno = EINVAL;
        return -1;
    }
    CHECK(hint == "real");
    const int status = __real_madvise(p, n, advice);
    accepted = status == 0;
    return status;
}

int __wrap_munmap(void * p, size_t n) {
    if (!watch) return __real_munmap(p, n);
    CHECK(owned && p == owned && n == bytes && !releases);
    CHECK(__real_munmap(p, n) == 0);
    ++releases;
    owned = nullptr;
    return 0;
}
}

static void check_cold() {
    std::vector<unsigned char> pages((bytes + page_size - 1) / page_size);
    CHECK(mincore(owned, bytes, pages.data()) == 0);
    for (auto v : pages) CHECK(!(v & 1));
}

static void probe() {
    const bool dummy = mode == "metadata";
    const char * role = mode == "role" ? "other cache" : "kv cache";
    auto cpu = ggml_backend_cpu_buffer_type();
    auto copy = *cpu;
    auto type = mode == "type" ? &copy : cpu;
    bytes = mode == "small" ? threshold - 32 : mode == "exact" ? threshold :
            mode == "sparse" ? boundary + 32 : threshold + 32;
    ggml_context_ptr ctx(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
    auto * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, int64_t(bytes - 1));
    auto buf = llama_memory_bufs::alloc_buf(ctx.get(), type, dummy, role);
    CHECK(t->buffer == buf.get() && ggml_backend_buffer_get_type(buf.get()) == type);
    if (dummy) {
        CHECK(!t->data && !owned && !ggml_backend_buffer_get_size(buf.get()));
        return;
    }
    auto * data = static_cast<unsigned char *>(t->data);
    CHECK(data && data == ggml_backend_buffer_get_base(buf.get()) && ggml_backend_buffer_get_size(buf.get()) == bytes);
    if (!owned) return;
    CHECK(wrapped && data == owned);
    // Advice itself must not prefault the cache. A clear must still discard
    // every resident page, including the last byte of the tail padding.
    check_cold();
    const size_t spots[] = {0, page_size - 1, page_size, bytes - 33, bytes - 32, bytes - 2, bytes - 1};
    for (int pass = 0; pass < 2; ++pass) {
        for (auto i : spots) CHECK(data[i] == 0);
        for (auto i : spots) data[i] = 0x79;
        for (auto i : spots) CHECK(data[i] == 0x79);
        ggml_backend_buffer_clear(buf.get(), 0);
        check_cold();
    }
    for (auto i : spots) CHECK(data[i] == 0);
}

int main(int argc, char ** argv) {
    CHECK(argc == 3);
    mode = argv[1];
    hint = argv[2];
    const long size = sysconf(_SC_PAGESIZE);
    CHECK(size > 32 && size_t(size) < threshold);
    page_size = size_t(size);
    CHECK(ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()) == 32);
    watch = true;
    probe();
    watch = false;
    CHECK(!owned);
    std::printf("%zu %d %d %d %d %d\n", bytes, maps, hints, clears, releases, accepted);
}
