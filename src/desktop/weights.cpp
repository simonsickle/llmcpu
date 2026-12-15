// CPU_REPACK weights have the same size as the GGUF originals, but store
// eight rows together. Either produce that layout in RAM, or map a prepared
// copy directly as the ggml buffer. The OS can page experts in independently.
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "cpu.hpp"
#include "ggml-backend-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "raw_demand.hpp"
#ifdef __linux__
#include "raw_metadata.hpp"
#endif
#include "routes.hpp"
#include "expert_reads.hpp"
#include "rows.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#endif

extern "C" bool llmcpu_vnni();
extern "C" void llmcpu_record_pack(int, void *, const void *);
extern "C" void llmcpu_split_pack(int, void *, const void *);
extern "C" unsigned llmcpu_touch(unsigned, const void *, size_t);
extern "C" void llmcpu_pack(int, void *, const void *, size_t, int);
extern "C" void llmcpu_pack_mxfp4(int, void *, const void *, size_t, int);

namespace {
bool stock() {
    const char * s = std::getenv("LLMCPU_STOCK");
    return s && !std::strcmp(s, "1");
}

void pack_tiles(ggml_tensor * t, const void * src, size_t bytes) {
    const auto blocks = int(t->ne[0] / ggml_blck_size(t->type));
    const auto stride = size_t(blocks) * ggml_type_size(t->type);
    const auto pack = t->type == GGML_TYPE_MXFP4 ? llmcpu_pack_mxfp4 : llmcpu_pack;
    const auto tiles = ggml_nrows(t) / 8;
    // Give each worker whole eight-row groups, including at expert
    // boundaries. Small tensors stay on the calling thread.
    const unsigned grain = (t->type == GGML_TYPE_MXFP4 ? 8u : 4u) << 20;
    unsigned workers=std::max(1u,std::thread::hardware_concurrency());
#ifdef __linux__
    cpu_set_t mask;
    if (!sched_getaffinity(0,sizeof mask,&mask) && CPU_COUNT(&mask)>0)
        workers=std::min(workers,unsigned(CPU_COUNT(&mask)));
#endif
    const int nth = int(std::min<uint64_t>({1 + bytes/grain, uint64_t(tiles), workers, 8}));
    auto run = [&](int ith) {
        const auto begin = tiles * ith / nth;
        const auto end   = tiles * (ith+1) / nth;
        const auto off   = begin * stride * 8;
        pack(blocks, static_cast<char *>(t->data) + off,
             static_cast<const char *>(src) + off, stride, int(end-begin));
    };
    std::array<std::thread, 7> pool;
    int launched = 0;
    try {
        for (; launched < nth - 1; ++launched) pool[launched] = std::thread(run, launched);
    } catch (const std::system_error &) {
        // Complete every unclaimed slice if the OS declines another thread.
    }
    for (int i = launched; i < nth; ++i) run(i);
    for (int i = 0; i < launched; ++i) pool[i].join();
}

struct expert_group {
    std::vector<const ggml_tensor *> weights;
    std::vector<bool> requested;
    llmcpu::ReadLayer reads;
};

struct PackHint {
    char * base;
    bool operator()(llmcpu::ReadSpan span) const noexcept {
        auto * address=base+span.offset;
#ifdef __linux__
        // A repeated selection may still be warm, or it may have been
        // evicted. Check the *current* residency without faulting it in.
        static const long page=sysconf(_SC_PAGESIZE);
        if (page>0) {
            const size_t skip=span.offset%size_t(page);
            const size_t n=(skip+span.bytes+page-1)/page;
            unsigned char status[65]; // 256 KiB, plus an unaligned edge
            if (n<=sizeof(status) && !mincore(address-skip,span.bytes+skip,status) &&
                std::all_of(status,status+n,[](unsigned char v){return v&1;})) return false;
            return !madvise(address-skip,span.bytes+skip,MADV_WILLNEED);
        }
#endif
        try {
            llama_prefetch({{address,span.bytes}});
            return true;
        } catch (const std::bad_alloc &) {
            return false; // all hints are optional
        }
    }
};

// A new file mapping can already be backed by the OS page cache. In that
// case asking Windows to prefetch gigabytes can cost more than using the
// mapping directly. Probe a few bytes that computation will need anyway.
// The timing threshold affects I/O hints only. Even a false hit leaves an
// ordinary file-backed mapping, with the same bytes and fault handling.
bool slow_pages(const llama_memory_ranges & ranges) {
    using clock = std::chrono::steady_clock;
    const auto samples = std::min<size_t>(6, ranges.size());
    for (size_t i = 0; i < samples; ++i) {
        const auto & range = ranges[(2*i+1)*ranges.size()/(2*samples)];
        const auto start = clock::now();
        (void) *static_cast<const volatile unsigned char *>(range.addr);
        if (clock::now() - start >= std::chrono::microseconds(18)) return true;
    }
    return false;
}

bool slow_file(const void * data, size_t bytes) {
    llama_memory_ranges samples;
    for (size_t i = 0; i < 6; ++i) {
        samples.push_back({static_cast<const char *>(data) + (bytes/12)*(2*i+1), 1});
    }
    return slow_pages(samples);
}

// Advisory only. Under memory pressure prefer the router's small reads.
bool room_for(size_t bytes) {
#ifdef _WIN32
    MEMORYSTATUSEX info{};
    info.dwLength = sizeof info;
    return GlobalMemoryStatusEx(&info) && bytes < info.ullAvailPhys / 2;
#elif defined(_SC_AVPHYS_PAGES)
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    return pages > 0 && page_size > 0 && bytes < size_t(pages) * page_size / 2;
#else
    (void) bytes;
    return false;
#endif
}

struct alignas(64) CacheLine { unsigned char data[64]; };

struct mapping {
    std::unique_ptr<CacheLine[]> decode;
    llmcpu_records records{};
    void * base = nullptr;
    size_t bytes;
    bool creating;
    bool adaptive = false;
    std::thread prefetcher;
    int pending = 0;
    std::mutex hints;
    std::unordered_map<std::string, expert_group> layers;
    std::unordered_map<const void *, expert_group *> by_tensor;
    std::unique_ptr<llmcpu::ExpertReader<PackHint>> reader;
    int lookahead = 0;

    void start_reader() {
        try {
            // All lookahead stays within this mapping. Unsupported
            // layouts retain the ordinary synchronous stream path.
            for (auto & entry : layers) {
                auto & layer=entry.second;
                for (const auto * t : layer.weights) {
                    if (t->ne[3]!=1 || !ggml_is_contiguous(t) ||
                        !layer.reads.add(bytes,uintptr_t(t->data)-uintptr_t(base),
                                         t->nb[2],layer.requested.size())) return;
                }
            }
            const auto * flag=std::getenv("LLMCPU_LOOKAHEAD");
            lookahead=flag && flag[0]>='1' && flag[0]<='3' && !flag[1] ? flag[0]-'0' : 0;
            reader=std::make_unique<llmcpu::ExpertReader<PackHint>>(lookahead,PackHint{static_cast<char *>(base)});
            if (std::getenv("LLMCPU_TRACE"))
                std::fprintf(stderr,"llmcpu expert reader %zu layers lookahead %d\n",layers.size(),lookahead);
        } catch (const std::bad_alloc &) {
        } catch (const std::system_error &) {
        }
    }

    void track(const ggml_tensor * t) {
        const std::string name = t->name;
        const auto split = name.find(".ffn_");
        if (t->ne[2] < 2 || split == std::string::npos || name.find("_exps.") == std::string::npos)
            return;
        auto & layer = layers[name.substr(0, split) + "/" + std::to_string(t->ne[2])];
        layer.weights.push_back(t);
        layer.requested.resize(size_t(t->ne[2]), false);
        by_tensor[t->data] = &layer;
    }

    bool open(const std::filesystem::path & path) {
#ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(), creating ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ,
                                  FILE_SHARE_READ, nullptr, creating ? CREATE_NEW : OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER size;
        const bool valid = creating || (GetFileSizeEx(file, &size) && uint64_t(size.QuadPart) == bytes);
        HANDLE section = valid ? CreateFileMappingW(file, nullptr, creating ? PAGE_READWRITE : PAGE_READONLY,
                                                    DWORD(bytes >> 32), DWORD(bytes), nullptr) : nullptr;
        CloseHandle(file);
        if (!section) return false;
        base = MapViewOfFile(section, creating ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, bytes);
        CloseHandle(section);
#else
        const int fd = ::open(path.c_str(), creating ? O_RDWR | O_CREAT | O_EXCL : O_RDONLY, 0600);
        if (fd < 0) return false;
        struct stat info;
        const bool valid = creating ? !ftruncate(fd, off_t(bytes))
                                    : !fstat(fd, &info) && uint64_t(info.st_size) == bytes;
        if (valid) {
            base = mmap(nullptr, bytes, creating ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0);
            if (base == MAP_FAILED) base = nullptr;
        }
        close(fd);
#endif
        return base != nullptr;
    }

    ~mapping() {
        if (reader) {
            const auto stats=reader->stop();
            if (std::getenv("LLMCPU_TRACE")) {
                std::fprintf(stderr,"llmcpu expert reads routes %llu replaced %llu forecasts %llu matches %llu"
                                    " demand_bytes %llu forecast_bytes %llu skipped_bytes %llu\n",
                             (unsigned long long)stats.routes,(unsigned long long)stats.replaced,
                             (unsigned long long)stats.predicted,(unsigned long long)stats.matched,
                             (unsigned long long)stats.selected_bytes,(unsigned long long)stats.predicted_bytes,
                             (unsigned long long)stats.skipped_bytes);
                if (lookahead>=2)
                    std::fprintf(stderr,"llmcpu expert router forecasts %llu matches %llu\n",
                                 (unsigned long long)stats.router_forecasts,(unsigned long long)stats.router_matches);
            }
        }
        if (prefetcher.joinable()) prefetcher.join();
        if (!base) return;
#ifdef _WIN32
        UnmapViewOfFile(base);
#else
        munmap(base, bytes);
#endif
    }
};

// Keep the original mapping for prompt products. This optional view is
// built only for eligible packed tensors and lives exactly as long as the
// mapping. The offset of every matrix is identical in both views.
void prepare_records(mapping & mem, const std::vector<ggml_tensor *> & tensors, int prefix) {
    const auto * mode = std::getenv("LLMCPU_Q4_RECORDS");
    const bool split = mode && !std::strcmp(mode,"2");
    if (!mode || (!split && std::strcmp(mode,"1")) || mem.creating || !llmcpu_vnni() ||
        mem.bytes > SIZE_MAX-63 || !room_for(mem.bytes)) return;
    const auto start = std::chrono::steady_clock::now();
    constexpr int chunk = 4096;
    constexpr int stride = 1152;
    struct Task { size_t offset; int blocks; };
    try {
        std::vector<Task> tasks;
        size_t total = 0;
        for (int i=0; i<prefix; ++i) {
            const auto * t = tensors[i];
            if (t->type != GGML_TYPE_Q4_K) continue;
            const size_t at = uintptr_t(t->data)-uintptr_t(mem.base);
            const size_t bytes = ggml_nbytes(t);
            if (!t->data || t->ne[0] <= 0 || t->ne[0]%256 || t->ne[1] <= 0 || t->ne[1]%8 ||
                !ggml_is_contiguous(t) || at >= mem.bytes || bytes > mem.bytes-at || bytes%stride) return;
            for (size_t k=0; k<bytes/stride; k+=chunk)
                tasks.push_back({at+k*stride,int(std::min<size_t>(chunk,bytes/stride-k))});
            total += bytes;
        }
        if (!total) return;
        std::unique_ptr<CacheLine[]> copy(new CacheLine[(mem.bytes+63)/64]);
        auto * target = reinterpret_cast<unsigned char *>(copy.get());
        const auto * src = static_cast<const unsigned char *>(mem.base);
        std::atomic<size_t> next{0};
        auto worker = [&] {
            for (;;) {
                const auto k = next.fetch_add(1,std::memory_order_relaxed);
                if (k >= tasks.size()) break;
                const auto & job = tasks[k];
                const auto pack = split ? llmcpu_split_pack : llmcpu_record_pack;
                pack(job.blocks,target+job.offset,src+job.offset);
            }
        };
        std::array<std::thread,7> helpers;
        try {
            const auto count = std::min<size_t>({8,tasks.size(),std::thread::hardware_concurrency()});
            for (size_t k=1; k<count; ++k) helpers[k-1] = std::thread(worker);
        } catch (const std::system_error &) {
            // The caller and any threads already started can finish.
        } catch (const std::bad_alloc &) {
        }
        worker();
        for (auto & helper : helpers) if (helper.joinable()) helper.join();
        mem.decode = std::move(copy);
        mem.records = {mem.base,target,mem.bytes,split};
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::fprintf(stderr,"llmcpu repacked %zu Q4_K records, %zu bytes, %.2f ms\n",total/stride,mem.bytes,ms);
    } catch (const std::bad_alloc &) {
        // The ordinary mapping remains ready to use.
    }
}

void unmap(ggml_backend_buffer_t b) { delete static_cast<mapping *>(b->context); }
void * mapped_base(ggml_backend_buffer_t b) { return static_cast<mapping *>(b->context)->base; }

// Some models mix repacked gate/up projections and row-major down
// projections. An original GGUF mapping remains owned by the model.
// Only borrow the current tensor during this callback. No raw mapping
// pointers or page residency assumptions survive across calls.
std::atomic<bool> stream_raw{false};

void hint_raw(const ggml_tensor * t, const int64_t * counts, int experts) {
    if (!stream_raw.load(std::memory_order_relaxed) || !t->data || experts < 2 ||
        t->ne[2] != experts || t->ne[3] != 1 || !std::strstr(t->name, "_exps.") ||
        !ggml_is_contiguous(t) || !ggml_backend_buffer_is_host(t->buffer)) return;
    llama_memory_ranges ranges;
    const size_t stride = t->nb[2];
    for (int i=0; i<experts; ) {
        if (!counts[i]) {
            ++i;
            continue;
        }
        const int first = i++;
        while (i < experts && counts[i]) ++i;
        ranges.push_back({static_cast<const char *>(t->data) + first*stride, (i-first)*stride});
    }
    if (!ranges.empty() && slow_pages(ranges)) {
        static const bool traced = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu GGUF expert read-ahead\n");
            return true;
        }();
        (void) traced;
        llama_prefetch(std::move(ranges));
    }
}

// The router has already selected its experts. Ask the OS for their gate,
// up and down projections in one operation, without changing the order of
// computation. The bitmap suppresses repeated I/O hints during generation.
// A dropped page can always be faulted in again by an ordinary CPU load.
void hint_experts(const ggml_tensor * t, const int64_t * counts, int experts, const ggml_tensor * input) {
    if (!t->buffer) return;
    if (t->buffer->iface.free_buffer != unmap) {
        hint_raw(t, counts, experts);
        return;
    }
    auto & mem = *static_cast<mapping *>(t->buffer->context);
    const auto found = mem.by_tensor.find(t->data);
    if (found == mem.by_tensor.end()) return;
    auto & group = *found->second;
    if (group.requested.size() != size_t(experts)) return;
    if (mem.reader) {
        const auto it=std::find_if(group.weights.begin(),group.weights.end(),
                                   [t](const ggml_tensor * w){return w->data==t->data;});
        if (it!=group.weights.end()) {
            const bool forecast=mem.lookahead>=2 && input && input->data &&
                    input->type==GGML_TYPE_F32 && ggml_is_vector(input) && ggml_is_contiguous(input) &&
                    input->ne[0]>0 && input->ne[0]==t->ne[0] && !std::strstr(t->name,"down_exps.");
            // src1 is [width, slots, tokens, 1]. A multi-token batch can
            // select disjoint experts, leaving every nonzero count at one.
            const bool single=input && ggml_is_matrix(input);
            mem.reader->select(group.reads,size_t(it-group.weights.begin()),counts,group.requested.size(),
                               forecast ? static_cast<const float *>(input->data) : nullptr,
                               forecast ? size_t(input->ne[0]) : 0,mem.lookahead!=0,single);
        }
        return;
    }
    llama_memory_ranges ranges;
    {
        std::lock_guard<std::mutex> lock(mem.hints);
        for (int i=0; i<experts; ++i) {
            if (counts[i] <= 0 || group.requested[i]) continue;
            group.requested[i] = true;
            for (auto tensor : group.weights) {
                const auto stride = tensor->nb[2];
                ranges.push_back({static_cast<const char *>(tensor->data) + i*stride, stride});
            }
        }
    }
    if (!ranges.empty() && (!mem.adaptive || slow_pages(ranges))) {
        static const bool traced = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu selected expert read-ahead\n");
            return true;
        }();
        (void) traced;
        llama_prefetch(std::move(ranges));
    }
}

#ifdef __linux__
void after_raw_demand(const ggml_tensor * t,const ggml_tensor * input,const int64_t * counts) {
    auto * graph=llmcpu::RawDemand<llama_layer>::current;
    if (graph && graph->lookahead && graph->lookahead->allowance)
        graph->lookahead->run(graph->owner(),graph->position(),t,input,counts);
}
#endif

// Opt-in stream-gguf path. The current graph owns all projections. Issue
// actual selected ranges synchronously, then discard every borrowed address.
void hint_raw_demand(const ggml_tensor * t, const int64_t * counts, int experts, const ggml_tensor * input) {
    auto * graph=llmcpu::RawDemand<llama_layer>::current;
    auto submit=[&](const llmcpu::RawRuns & runs) {
#ifdef __linux__
        static const long page=sysconf(_SC_PAGESIZE);
        if (page<=0) return false;
        const auto previous=graph->hinted;
        if (auto * watch=graph->lookahead) {
            // select() has validated this layer and all its sibling tensors.
            const size_t index=graph->index_of(t);
            const auto & layer=graph->owner()[index];
            const unsigned bit=t==layer.ffn_up_exps ? 1u : t==layer.ffn_gate_exps ? 2u : 4u;
            watch->settle(index,bit,runs,llmcpu::RawLookahead::resident);
        }
        auto advise=[&](uintptr_t addr, size_t bytes, size_t payload) {
            graph->demand+=payload;
            unsigned char status[512]; // 2 MiB at 4 KiB per page
            const size_t n=1+(bytes-1)/size_t(page);
            auto * ptr=reinterpret_cast<void *>(addr);
            if (n<=sizeof(status) && !mincore(ptr,bytes,status) &&
                    std::all_of(status,status+n,[](unsigned char v){return v&1;})) return true;
            if (madvise(ptr,bytes,MADV_WILLNEED)) return false;
            graph->hinted+=payload;
            return true;
        };
        const bool ok=runs.each([&](uintptr_t addr,size_t bytes) {
            return llmcpu::raw_page_runs(addr,bytes,size_t(page),advise);
        });
        if (ok && graph->lookahead) graph->lookahead->arm(graph->hinted-previous);
        return ok;
#else
        try {
            llama_memory_ranges ranges;
            uint64_t bytes=0;
            runs.each([&](uintptr_t addr,size_t size) {
                ranges.push_back({reinterpret_cast<const void *>(addr),size});
                bytes+=size;
                return true;
            });
            llama_prefetch(std::move(ranges));
            graph->demand+=bytes;
            graph->hinted+=bytes; // attempted bytes, the platform helper returns void
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
#endif
    };
    if (graph && graph->select(t,counts,experts,submit)) return;
    if (graph) ++graph->fallback;
    hint_experts(t,counts,experts,input);
}

std::filesystem::path directory() {
#ifdef _WIN32
    const wchar_t * p = _wgetenv(L"LLMCPU_PACK_DIR");
#else
    const char * p = std::getenv("LLMCPU_PACK_DIR");
#endif
    return p ? std::filesystem::path(p) : std::filesystem::path();
}

bool source_matches(const char * path) {
#ifdef _WIN32
    const auto source = _wgetenv(L"LLMCPU_PACK_SOURCE");
#else
    const auto source = std::getenv("LLMCPU_PACK_SOURCE");
#endif
    if (!source || !path || !*path) return false;
    std::error_code error;
    return std::filesystem::equivalent(std::filesystem::path(source), std::filesystem::u8path(path), error);
}

// Separate contexts have separate files. The model/shard identity and
// checksums live in the Python manifest. This key covers ggml allocation
// order, tensor shapes, types, names and alignment within one context.
void mix(uint64_t & h, const void * data, size_t size) {
    auto p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * UINT64_C(1099511628211);
}
} // namespace

// Prepare independent, byte-sized copies of next-layer gates for I/O.
// Only consecutive layers within one owned pack qualify. Raw GGUF and
// graph addresses never survive this setup function or a route callback.
void llmcpu_prepare_readers(const std::vector<std::pair<std::string,ggml_tensor *>> & tensors) {
    const auto * mode=std::getenv("LLMCPU_PREFETCH");
    const auto * flag=std::getenv("LLMCPU_LOOKAHEAD");
    if (!mode || std::strcmp(mode,"pipeline") || !flag ||
        (std::strcmp(flag,"2") && std::strcmp(flag,"3")) || stock()) return;
    try {
        std::unordered_map<std::string,const ggml_tensor *> routers;
        std::vector<mapping *> packs;
        for (const auto & entry : tensors) {
            const auto * t=entry.second;
            if (!t || !t->buffer || !t->data) continue;
            if (t->type==GGML_TYPE_F32 && std::strstr(t->name,".ffn_gate_inp.weight") &&
                    ggml_is_matrix(t) && ggml_is_contiguous(t) && ggml_backend_buffer_is_host(t->buffer))
                routers.emplace(entry.first,t);
            if (t->buffer->iface.free_buffer!=unmap) continue;
            auto * pack=static_cast<mapping *>(t->buffer->context);
            if (pack->reader && pack->lookahead>=2 && std::find(packs.begin(),packs.end(),pack)==packs.end())
                packs.push_back(pack);
        }
        size_t total=0, limit=size_t(128)<<20;
        for (auto * mem : packs) for (auto & entry : mem->layers) {
            const std::string & name=entry.first;
            if (name.compare(0,4,"blk.")!=0) continue;
            char * end=nullptr;
            const long layer=std::strtol(name.c_str()+4,&end,10);
            if (layer<0 || layer>=65535 || end==name.c_str()+4 || *end!='/') continue;
            const auto next="blk."+std::to_string(layer+1);
            auto group=mem->layers.find(next+end);
            auto gate=routers.find(next+".ffn_gate_inp.weight");
            if (group==mem->layers.end() || gate==routers.end()) continue;
            auto & target=group->second.reads;
            const auto * w=gate->second;
            const size_t n=target.streak.size();
            if (size_t(w->ne[1])!=n || w->ne[0]<=0 || w->ne[0]>8192) continue;
            const size_t bytes=((n+15)/16)*16*size_t(w->ne[0]);
            if (bytes>limit) continue;
            // Count the allocation even if a non-finite scale makes
            // this gate ineligible after the buffer has been allocated.
            limit-=bytes;
            if (target.gate.prepare(static_cast<const float *>(w->data),size_t(w->ne[0]),n)) {
                entry.second.reads.following=&target;
                ++total;
            }
        }
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu prepared %zu expert read routers\n",total);
    } catch (const std::bad_alloc &) {
        // Any successfully prepared gates are usable. Others read on demand.
    }
}

const llmcpu_records * llmcpu_record_view(
        const std::vector<std::pair<std::string,ggml_tensor *>> & tensors) {
    for (const auto & entry : tensors) {
        const auto * t = entry.second;
        if (t && t->type == GGML_TYPE_Q4_K && t->buffer && t->buffer->iface.free_buffer == unmap) {
            const auto & m = *static_cast<mapping *>(t->buffer->context);
            if (m.records.packed) return &m.records;
        }
    }
    return nullptr;
}

// These tensors use the original GGUF mapping. Do not touch lazy tables,
// sparse token embeddings or a large bank of experts at model load.
void llmcpu_direct_weights(const std::vector<ggml_tensor *> & direct) {
    const char * hint = std::getenv("LLMCPU_PREFETCH");
    if (!hint || stock() || std::getenv("LLMCPU_PACK_CREATE")) return;
    const bool adaptive = !std::strcmp(hint, "adaptive");
    if (!adaptive && std::strcmp(hint, "experts") && std::strcmp(hint, "gguf") &&
        std::strcmp(hint, "pipeline")) return;
    llama_memory_ranges dense, experts;
    size_t dense_bytes = 0, expert_bytes = 0;
    for (const auto * t : direct) {
        const size_t n = ggml_nbytes(t);
        if (n < (256u << 10) || std::strstr(t->name, "token_embd")) continue;
        if (t->ne[2] > 1 && std::strstr(t->name, "_exps.")) {
            experts.push_back({t->data, n});
            expert_bytes += n;
        } else {
            dense.push_back({t->data, n});
            dense_bytes += n;
        }
    }
    const bool cold=room_for(dense_bytes) && slow_pages(dense);
#ifdef __linux__
    const auto * priority=std::getenv("LLMCPU_RAW_META");
    if (priority && !std::strcmp(priority,"1") && llmcpu::raw_demand_enabled() &&
        !experts.empty() && !dense.empty() && llmcpu::RawLookahead::compatible()) {
        llmcpu::RawMetadata meta;
        const bool ok=!cold || (meta.collect(direct) &&
            meta.submit(llmcpu::RawLookahead::resident,[](uintptr_t addr,size_t length) {
                return !madvise(reinterpret_cast<void *>(addr),length,MADV_WILLNEED);
            }) && meta.remove_gates(dense));
        if (std::getenv("LLMCPU_TRACE")) meta.report(cold,ok);
    }
#endif
    if (cold) {
        llama_prefetch(std::move(dense));
        std::fprintf(stderr, "llmcpu prefetched dense GGUF tensors\n");
    }
    if (experts.empty()) return;
    if (adaptive && expert_bytes <= (size_t(10) << 30) && room_for(expert_bytes)) {
        if (slow_pages(experts)) {
            llama_prefetch(std::move(experts));
            std::fprintf(stderr, "llmcpu prefetched small GGUF expert pool\n");
        }
    } else {
        stream_raw.store(true, std::memory_order_relaxed);
        llmcpu_set_hint(llmcpu::raw_demand_enabled() ? hint_raw_demand : hint_experts);
#ifdef __linux__
        if (llmcpu::raw_demand_enabled() && llmcpu::RawLookahead::configured())
            llmcpu_set_after_hint(after_raw_demand);
#endif
        std::fprintf(stderr, "llmcpu enabled GGUF expert streaming\n");
    }
}

ggml_backend_buffer_t llmcpu_alloc_ctx(ggml_context * ctx, ggml_backend_buffer_type_t type, const char * source) {
    const auto dir = directory();
    if (dir.empty() || stock() || std::strcmp(ggml_backend_buft_name(type), "CPU_REPACK"))
        return ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);

    if (!source_matches(source)) {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu separate model uses original weights\n");
        return ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
    }
    auto mem = std::make_unique<mapping>();
    mem->creating = std::getenv("LLMCPU_PACK_CREATE") != nullptr;
    uint64_t layout = UINT64_C(14695981039346656037);
    const auto alignment = ggml_backend_buft_get_alignment(type);
    // An embedded MTP head can append weights to the ordinary model.
    // Require an exact prefix match on tensor names, shapes, types,
    // alignment, allocation order and the existing mapping's byte size.
    const auto trunk_id = !mem->creating ? std::getenv("LLMCPU_PACK_TRUNK") : nullptr;
    const uint64_t trunk = trunk_id ? std::strtoull(trunk_id, nullptr, 10) : 0;
    std::vector<ggml_tensor *> tensors;
    int prefix = 0;
    mix(layout, &alignment, sizeof alignment);
    for (auto t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data || t->view_src || !ggml_is_contiguous(t))
            return ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
        mix(layout, t->name, std::strlen(t->name) + 1);
        mix(layout, t->ne, sizeof t->ne);
        mix(layout, &t->type, sizeof t->type);
        tensors.push_back(t);
        if (trunk_id && layout == trunk) prefix = int(tensors.size());
    }
    if (trunk_id && !prefix) {
        std::fprintf(stderr, "llmcpu prediction head changes the model layout, cannot reuse the pack\n");
        return nullptr;
    }
    if (!trunk_id) prefix = int(tensors.size());
    mem->pending = prefix;
    mem->bytes = ggml_backend_buft_get_alloc_size_n(type, tensors.data(), prefix);
    const auto name = std::to_string(trunk_id ? trunk : layout) + ".pack";
    if (!mem->bytes || !mem->open(dir / name)) {
        std::fprintf(stderr, "llmcpu failed to map %s (%zu bytes)\n", name.c_str(), mem->bytes);
        return nullptr;
    }

    // Preserve the upstream tensor initializer and set callback, so types
    // other than Q4_K still get their original kernel and packing scheme.
    auto prototype = ggml_backend_buft_alloc_buffer(type, alignment);
    if (!prototype) return nullptr;
    ggml_backend_buffer_i iface = {};
    iface.get_base = mapped_base;
    iface.free_buffer = unmap;
    iface.init_tensor = prototype->iface.init_tensor;
    if (mem->creating) iface.set_tensor = prototype->iface.set_tensor;
    ggml_backend_buffer_free(prototype);
    auto buffer = ggml_backend_buffer_init(type, iface, mem.get(), mem->bytes);
    if (!buffer) return nullptr;
    auto mapped = mem.release();
    const auto hint = std::getenv("LLMCPU_PREFETCH");
    mapped->adaptive = !mapped->creating && hint && !std::strcmp(hint, "adaptive");
    const bool pipeline = !mapped->creating && hint && !std::strcmp(hint, "pipeline");
    const bool stream = mapped->adaptive || pipeline || (!mapped->creating && hint && !std::strcmp(hint, "experts"));
    ggml_tallocr alloc = ggml_tallocr_new(buffer);
    for (int i=0; i<prefix; ++i) {
        auto t = tensors[i];
        if (ggml_tallocr_alloc(&alloc, t) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
        if (stream) mapped->track(t);
    }
    prepare_records(*mapped,tensors,prefix);
    // Short requests on the looped 128-expert model touch a substantial
    // fraction of its small pack. The 256-expert model benefits more from
    // selective reads. Keep an explicit override for both strategies.
    const bool small_pool = mapped->adaptive && room_for(mapped->bytes) && (mapped->layers.empty() ||
        (mapped->bytes <= (size_t(10) << 30) && mapped->layers.begin()->second.requested.size() <= 128));
    if (stream && !mapped->layers.empty() && !small_pool) {
        if (pipeline) mapped->start_reader();
#ifdef __linux__
        // Gate/up/down projections are sparse, but the surrounding
        // attention tensors are always needed. Hint those separately
        // during setup, so a dense fault needn't pull in adjacent experts.
        const auto dense_hint=std::getenv("LLMCPU_PACK_DENSE");
        if (!dense_hint || std::strcmp(dense_hint,"0")) {
            try {
                constexpr size_t limit=128u << 20;
                size_t dense_bytes=0;
                llama_memory_ranges dense;
                for (int i=0; i<prefix; ++i) {
                    const auto * t=tensors[i];
                    const size_t size=ggml_nbytes(t);
                    if (t->ne[2]!=1 || t->ne[3]!=1 || size>limit-dense_bytes || !ggml_is_contiguous(t) ||
                        std::strstr(t->name,"token_embd") || mapped->by_tensor.count(t->data)) continue;
                    dense_bytes+=size;
                    dense.push_back({t->data,size});
                }
                if (dense_bytes) {
                    llama_prefetch(std::move(dense));
                    if (std::getenv("LLMCPU_TRACE"))
                        std::fprintf(stderr,"llmcpu prefetched dense pack %zu bytes\n",dense_bytes);
                }
            } catch (const std::bad_alloc &) {
                // Unhinted pages follow the ordinary mapped path.
            }
        }
#endif
        llmcpu_set_hint(hint_experts);
    }
    if (small_pool && slow_file(mapped->base, mapped->bytes)) {
        // Let loading and graph setup overlap disk I/O. The lifetime of
        // the mapping includes the worker, even if a later load fails.
        auto prefetch = [mapped] { llama_prefetch({{mapped->base, mapped->bytes}}); };
        try {
            mapped->prefetcher = std::thread(prefetch);
            std::fprintf(stderr, "llmcpu started background pack read-ahead\n");
        } catch (const std::system_error &) {
            prefetch();
        }
#ifdef _WIN32
    } else if (small_pool && mapped->layers.empty() && std::getenv("LLMCPU_PRIME")) {
        // Even a warm file can incur page faults in a new process. Map
        // the dense weights during tokenizer setup. Stop at the last
        // strided byte inside this mapping. The destructor joins first.
        constexpr size_t stride = 16*1024;
        const size_t steps = 1 + (mapped->bytes-1)/stride;
        if (steps <= UINT32_MAX) {
            try {
                mapped->prefetcher = std::thread(llmcpu_touch, unsigned(steps), mapped->base, stride);
                std::fprintf(stderr, "llmcpu priming warm pack with 1 thread at 16 KiB\n");
            } catch (const std::system_error &) {
                // Ordinary demand paging is still available.
            }
        }
#endif
    } else if (!mapped->creating && hint && !std::strcmp(hint, "all")) {
        llama_prefetch({{mapped->base, mapped->bytes}});
        std::fprintf(stderr, "llmcpu prefetched full pack\n");
    }
    std::fprintf(stderr, "llmcpu %s %s %zu bytes\n", mapped->creating ? "creating" : "mapped",
                 name.c_str(), mapped->bytes);
    if (prefix < int(tensors.size())) {
        const int extra = int(tensors.size()) - prefix;
        auto head = ggml_backend_buft_alloc_buffer_n(type, tensors.data()+prefix, extra);
        if (!head) {
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
        std::fprintf(stderr, "llmcpu packed prediction head separately, %d tensors, %zu bytes\n",
                     extra, ggml_backend_buffer_get_size(head));
        ggml_backend_buffer_t buffers[] = { buffer, head };
        return ggml_backend_multi_buffer_alloc_buffer(buffers, 2);
    }
    return buffer;
}

extern "C" void llmcpu_set_tensor(ggml_tensor * t, const void * data, size_t off, size_t bytes) {
    if (stock() || !t->buffer || t->view_src || off != 0 || bytes != ggml_nbytes(t) ||
        std::strcmp(ggml_backend_buffer_name(t->buffer), "CPU_REPACK")) {
        ggml_backend_tensor_set(t, data, off, bytes);
        return;
    }
    auto cache = t->buffer->iface.free_buffer == unmap ? static_cast<mapping *>(t->buffer->context) : nullptr;
    if (cache && !cache->creating) return; // already resident or faulted in by the first expert use

    // In the pinned ggml build only AVX2 selects the MXFP4 8x8 layout.
    // Keep the 4x4 layout and all partial writes on their original path.
    static const bool mx8 = llmcpu::detect().supported() && ggml_cpu_has_avx2() &&
                            !std::getenv("LLMCPU_NO_MX_PACK");
    const bool mx = t->type == GGML_TYPE_MXFP4 && mx8;
    const int block = mx ? 32 : 256;
    if ((mx || t->type == GGML_TYPE_Q4_K) && t->ne[0] > 0 && t->ne[0] % block == 0 &&
        t->ne[1] > 0 && t->ne[1] % 8 == 0 && t->ne[0] / block <= INT32_MAX &&
        ggml_nrows(t) >= 8 && ggml_nrows(t) / 8 <= INT32_MAX && ggml_is_contiguous(t)) {
        if (std::getenv("LLMCPU_TRACE")) {
            static std::once_flag traced[2];
            std::call_once(traced[mx], [mx] {
                std::fprintf(stderr, "llmcpu %s_pack AVX2\n", mx ? "MXFP4" : "Q4_K");
            });
        }
        pack_tiles(t, data, bytes);
    } else {
        ggml_backend_tensor_set(t, data, off, bytes);
    }
    if (cache && --cache->pending == 0) {
        std::fprintf(stderr, "llmcpu packed %zu bytes\n", cache->bytes);
        std::fflush(stderr);
    }
}
