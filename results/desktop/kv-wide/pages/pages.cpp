// Exercise llama_memory_bufs in the same static libraries as the CPU server.
// Linker wrappers observe calls from those libraries, not glibc's own malloc.
#include "ggml-cpp.h"
#include "ggml-backend-impl.h"
#include "llama-memory.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

#define CHECK(test) do { if (!(test)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #test); std::_Exit(1); \
} } while (false)

namespace {
constexpr size_t threshold = 16u << 20;
constexpr size_t large = size_t(1) << 32;
size_t bytes, page_size;
void * owned;
bool watch, deny_map, deny_buffer, deny_clear;
int maps, clears, releases;
}

extern "C" {
void * __real_mmap(void *, size_t, int, int, int, off_t);
int __real_madvise(void *, size_t, int);
int __real_munmap(void *, size_t);
ggml_backend_buffer_t __real_ggml_backend_cpu_buffer_from_ptr(void *, size_t);

ggml_backend_buffer_t __wrap_ggml_backend_cpu_buffer_from_ptr(void * p, size_t n) {
    if (watch && deny_buffer && p == owned) {
        CHECK(owned && n == bytes);
        return nullptr;
    }
    return __real_ggml_backend_cpu_buffer_from_ptr(p, n);
}

void * __wrap_mmap(void * hint, size_t n, int prot, int flags, int fd, off_t offset) {
    if (!watch) return __real_mmap(hint, n, prot, flags, fd, offset);
    CHECK(!owned && !maps && !hint && n == bytes && prot == (PROT_READ | PROT_WRITE));
    CHECK(flags == (MAP_PRIVATE | MAP_ANONYMOUS) && fd == -1 && offset == 0);
    ++maps;
    if (deny_map) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    owned = __real_mmap(hint, n, prot, flags, fd, offset);
    CHECK(owned && owned != MAP_FAILED && uintptr_t(owned) % page_size == 0);
    return owned;
}

int __wrap_madvise(void * p, size_t n, int action) {
    if (!watch) return __real_madvise(p, n, action);
    CHECK(owned && p == owned && n == bytes && action == MADV_DONTNEED);
    ++clears;
    if (deny_clear) {
        // Even if the first page was discarded, the rest still needs a full zero fill.
        CHECK(__real_madvise(p, page_size, action) == 0);
        errno = EINVAL;
        return -1;
    }
    CHECK(__real_madvise(p, n, action) == 0);
    return 0;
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

static ggml_context_ptr context() {
    return ggml_context_ptr(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
}

static void sparse() {
    // Cross 4 GiB without committing that much physical memory.
    bytes = large + 32;
    auto ctx = context();
    auto * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, int64_t(bytes - 1));
    auto cpu = ggml_backend_cpu_buffer_type();
    auto buffer = llama_memory_bufs::alloc_buf(ctx.get(), cpu, false, "kv cache");
    CHECK(owned && t->buffer == buffer.get() && t->data == owned);
    CHECK(ggml_backend_buffer_get_type(buffer.get()) == cpu && ggml_backend_buffer_get_size(buffer.get()) == bytes);
    check_cold();
    auto * data = static_cast<unsigned char *>(owned);
    const size_t indexes[] = {0, page_size - 1, page_size, large - 1, large, bytes - 2, bytes - 1};
    for (auto i : indexes) {
        CHECK(data[i] == 0);
        data[i] = 23;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);
    check_cold();
    for (auto i : indexes) CHECK(data[i] == 0);
}

static void exercise(std::string_view mode) {
    const bool dummy = mode == "metadata";
    const char * role = mode == "role" ? "kv cache extended" : "kv cache";
    auto cpu = ggml_backend_cpu_buffer_type();
    auto copy = *cpu; // Same host and callbacks, different type identity.
    auto type = mode == "type" ? &copy : cpu;
    bytes = mode == "small" ? threshold - 32 : mode == "exact" ? threshold : threshold + 32;
    auto ctx = context();
    auto * first = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, int64_t(bytes - 32));
    auto * tail = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 31);
    auto * view = ggml_view_1d(ctx.get(), tail, 12, 3);

    // Neither binding new tensors nor clearing their buffer may change existing storage.
    alignas(64) unsigned char guard[192];
    std::memset(guard, 0x7b, sizeof guard);
    {
        ggml_backend_buffer_ptr borrowed;
        ggml_tensor * old = nullptr;
        if (!dummy) {
            borrowed.reset(ggml_backend_cpu_buffer_from_ptr(guard + 64, 64));
            old = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 64);
            CHECK(ggml_backend_tensor_alloc(borrowed.get(), old, guard + 64) == GGML_STATUS_SUCCESS);
        }

        llama_memory_bufs store(dummy);
        auto buf = store.emplace(std::move(ctx), type, role);
        CHECK(first->buffer == buf && tail->buffer == buf && view->buffer == buf);
        CHECK(ggml_backend_buffer_get_type(buf) == type && ggml_backend_buffer_is_host(buf));
        auto sizes = store.memory_breakdown();
        CHECK(sizes.size() == 1 && sizes.at(type) == bytes);
        if (dummy) {
            CHECK(!first->data && !tail->data && !view->data && ggml_backend_buffer_get_size(buf) == 0);
            return;
        }
        CHECK(old->buffer == borrowed.get() && old->data == guard + 64);
        auto * data = static_cast<unsigned char *>(ggml_backend_buffer_get_base(buf));
        CHECK(data == first->data && ggml_backend_buffer_get_size(buf) == bytes);
        CHECK(tail->data == data + bytes - 32 && view->data == data + bytes - 29);
        if (owned) {
            CHECK(data == owned);
            check_cold();
        }
        auto filled = [&](unsigned char n) {
            return std::all_of(data, data + bytes, [n](unsigned char v){ return v == n; });
        };
        CHECK(filled(0));
        ggml_backend_buffer_clear(buf, 0xad);
        CHECK(filled(0xad));
        const unsigned char values[] = {1, 3, 5, 7};
        unsigned char result[sizeof values]{};
        ggml_backend_tensor_set(view, values, 0, sizeof values);
        ggml_backend_tensor_get(tail, result, 3, sizeof result);
        CHECK(std::memcmp(result, values, sizeof result) == 0);
        deny_clear = mode == "deny-clear";
        ggml_backend_buffer_clear(buf, 0);
        if (owned && !deny_clear) check_cold();
        CHECK(filled(0));
        deny_clear = false;
        // Dirty just the ends of a page and the padding after the last tensor.
        data[0] = data[page_size - 1] = data[page_size] = data[bytes - 1] = 0xed;
        ggml_backend_buffer_clear(buf, 0);
        if (owned) check_cold();
        CHECK(filled(0));
    }
    for (auto v : guard) CHECK(v == 0x7b);
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    const std::string_view mode(argv[1]);
    CHECK(ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()) == 32);
    const long page = sysconf(_SC_PAGESIZE);
    CHECK(page > 32 && size_t(page) < threshold);
    page_size = size_t(page);
    deny_map = mode == "deny-map";
    deny_buffer = mode == "deny-buffer";
    watch = true;
    if (mode == "sparse") sparse();
    else exercise(mode);
    CHECK(!owned);
    watch = false;
    std::printf("%zu %d %d %d\n", bytes, maps, clears, releases);
}
