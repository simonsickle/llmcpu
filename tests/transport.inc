// Optional Windows-only microbenchmark. Dynamically link the NVIDIA
// driver here so neither the host inference runtime nor its build needs a
// CUDA toolkit. PCIe timing excludes model math and includes synchronization.
#ifdef _WIN32
#include <array>
#include <stdexcept>
#include <string>

extern "C" void llmcpu_barrier(volatile void *, volatile void *, volatile void *, unsigned);
namespace {
using DevicePtr = uint64_t;
struct Driver {
    HMODULE dll = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    template<class... Args> auto load(const char * name) {
        auto sym = dll ? GetProcAddress(dll, name) : nullptr;
        if (!sym) throw std::runtime_error(std::string("Missing CUDA driver symbol ") + name);
        return reinterpret_cast<int (WINAPI *)(Args...)>(sym);
    }
    static void check(int status) {
        if (status) throw std::runtime_error("CUDA driver returned " + std::to_string(status));
    }
    void * context = nullptr;
    void * host = nullptr;
    DevicePtr gpu = 0;
    char name[256]{};
    int device = 0;
    bool pushed = false;
    template<class Arg> void release(const char * symbol, Arg value) noexcept {
        if (auto proc = GetProcAddress(dll, symbol))
            reinterpret_cast<int (WINAPI *)(Arg)>(proc)(value);
    }
    ~Driver() {
        if (gpu) release("cuMemFree_v2", gpu);
        if (host) release("cuMemFreeHost", host);
        void * old = nullptr;
        if (pushed) release("cuCtxPopCurrent_v2", &old);
        if (context) release("cuDevicePrimaryCtxRelease_v2", device);
        if (dll) FreeLibrary(dll);
    }
    void init(size_t bytes) {
        check(load<unsigned>("cuInit")(0));
        check(load<int *,int>("cuDeviceGet")(&device, 0));
        check(load<char *,int,int>("cuDeviceGetName")(name, sizeof name, device));
        check(load<void **,int>("cuDevicePrimaryCtxRetain")(&context, device));
        check(load<void *>("cuCtxPushCurrent_v2")(context));
        pushed = true;
        check(load<void **,size_t,unsigned>("cuMemHostAlloc")(&host, bytes, 0));
        check(load<DevicePtr *,size_t>("cuMemAlloc_v2")(&gpu, bytes));
    }
};

using Wall = std::chrono::steady_clock;
using Samples = std::array<double, 7>;
static void report_link(const char * name, Samples times, size_t bytes) {
    std::printf("\"%s\":{\"bytes\":%llu,\"seconds\":[", name, (unsigned long long) bytes);
    for (size_t i=0; i<times.size(); ++i) std::printf("%s%.9f", i ? "," : "", times[i]);
    std::sort(times.begin(), times.end());
    std::printf("],\"median_GB_s\":%.4f}", bytes/times[3]/1e9);
}
}

int transport() try {
    if (!llmcpu_vnni()) return 2;
    constexpr int experts = 256, active = 8, projections = 3, rounds = 64;
    constexpr size_t slab = 2048*512/256*sizeof(block_q4_K);
    static_assert(slab == 576*1024);
    constexpr size_t bank = experts*projections*slab;
    constexpr size_t routed = rounds*active*projections*slab;
    ggml_cpu_init();
    Driver d;
    d.init(bank);
    auto * host = static_cast<unsigned char *>(d.host);
    auto * stream = static_cast<void *>(nullptr);
    auto upload = d.load<DevicePtr,const void *,size_t,void *>("cuMemcpyHtoDAsync_v2");
    auto download = d.load<void *,DevicePtr,size_t,void *>("cuMemcpyDtoHAsync_v2");
    auto sync = d.load<>("cuCtxSynchronize");
    auto send = [&](DevicePtr dst, const void * src, size_t size) {
        Driver::check(upload(dst, src, size, stream));
    };
    std::array<std::array<int,active>,rounds> selection;
    std::array<int,experts> order;
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 random(13900);
    for (auto & turn : selection) {
        std::shuffle(order.begin(), order.end(), random);
        std::copy_n(order.begin(), active, turn.begin());
    }
    for (int i=0; i<experts*projections; ++i) {
        auto * data = host+i*slab;
        std::memset(data, 0x31, slab);
        // Finite scales with a repeatable expert-dependent payload.
        for (size_t j=0; j<slab; j+=sizeof(block_q4_Kx8)) {
            data[j+128] = (unsigned char) i;
            data[j+129] = (unsigned char) (i>>8);
        }
    }
    auto source = [&](int t, int p, int worker) {
        return host+(p*experts+selection[t][worker])*slab;
    };
    auto sweep = [&] {
        for (int t=0; t<rounds; ++t) {
            for (int p=0; p<projections; ++p) for (int w=0; w<active; ++w)
                send(d.gpu+(p*active+w)*slab, source(t,p,w), slab);
            Driver::check(sync());
        }
    };
    auto up = [&] { send(d.gpu, host, bank); Driver::check(sync()); };
    auto down = [&] { Driver::check(download(host, d.gpu, bank, stream)); Driver::check(sync()); };
    auto time = [](auto fn) {
        Samples result;
        fn();
        for (double & sample : result) {
            auto start = Wall::now();
            fn();
            sample = std::chrono::duration<double>(Wall::now()-start).count();
        }
        return result;
    };
    auto bulk = time(up);
    auto back = time(down);
    auto selected = time(sweep);
    std::vector<unsigned char> check(projections*active*slab);
    Driver::check(d.load<void *,DevicePtr,size_t>("cuMemcpyDtoH_v2")(check.data(), d.gpu, check.size()));
    for (int p=0; p<projections; ++p) for (int w=0; w<active; ++w)
        if (std::memcmp(check.data()+(p*active+w)*slab, source(rounds-1,p,w), slab))
            throw std::runtime_error("Transferred expert data changed");

    std::atomic<int> ready{0}, go{0};
    alignas(128) unsigned workers = active;
    alignas(128) unsigned arrivals = 0;
    alignas(128) unsigned generation = 0;
    auto gate = [&] { llmcpu_barrier(&workers, &arrivals, &generation, ~0u); };
    std::array<std::array<Wall::time_point,7>,active> ends;
    std::vector<std::thread> pool;
    std::array<float,active> checksum;
    for (int w=0; w<active; ++w) pool.emplace_back([&,w] {
        if (!pin(2*w)) std::exit(2);
        std::array<block_q8_K,8> x;
        std::array<float,2048> y;
        for (auto & v : x) {
            v.d = 0.125f;
            std::memset(v.qs, 3, sizeof v.qs);
            for (auto & s : v.bsums) s = 48;
        }
        auto compute = [&] {
            for (int t=0; t<rounds; ++t) {
                for (int p=0; p<projections; ++p) {
                    const int blocks = p == 2 ? 2 : 8;
                    llmcpu_q4k(blocks, y.data(), source(t,p,w), x.data(), p == 2 ? 256 : 64);
                    gate();
                }
            }
        };
        compute();
        for (int i=0; i<7; ++i) {
            ++ready;
            while (go.load(std::memory_order_acquire) <= i) std::this_thread::yield();
            compute();
            ends[w][i] = Wall::now();
        }
        checksum[w] = std::accumulate(y.begin(), y.end(), 0.f);
    });
    std::array<Wall::time_point,7> starts;
    for (int i=0; i<7; ++i) {
        while (ready.load() != active*(i+1)) std::this_thread::yield();
        starts[i] = Wall::now();
        go.store(i+1,std::memory_order_release);
    }
    for (auto & worker : pool) worker.join();
    Samples compute{};
    for (int w=0; w<active; ++w) {
        if (!std::isfinite(checksum[w]) || !checksum[w]) throw std::runtime_error("Invalid CPU output");
        for (int i=0; i<7; ++i)
            compute[i] = std::max(compute[i], std::chrono::duration<double>(ends[w][i]-starts[i]).count());
    }
    std::printf("{\"gpu\":\"%s\",\"mask\":\"0x5555\",\"rounds\":%d,\"experts\":%d,\"active\":%d,"
                "\"projections\":%d,\"slab_bytes\":%zu,", d.name, rounds, experts, active, projections, slab);
    report_link("upload", bulk, bank); std::printf(",");
    report_link("download", back, bank); std::printf(",");
    report_link("routed_upload", selected, routed); std::printf(",");
    report_link("routed_cpu", compute, routed); std::puts("}");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
#else
int transport() { std::fprintf(stderr, "The PCIe benchmark requires the Windows CUDA driver.\n"); return 2; }
#endif
