#include "read_router.hpp"
#include <utility>

// I/O guesses must match the signed, zero-centered integer reference.
// Use a local seed so the other kernel fixtures stay unchanged.
static void check_read_router() {
    llmcpu::ReadRouter router;
    std::mt19937 gen(11891);
    auto check = [](bool ok) {
        if (!ok) {
            std::fputs("Read router mismatch\n",stderr);
            std::exit(2);
        }
    };
    for (auto shape : {std::pair{64,1}, {64,17}, {1024,32}, {8192,19}, {64,1024}}) {
        const auto [n, count] = shape;
        std::vector<float> w(n*count), x(n);
        for (auto & v : w) v = float(int(gen()%255)-127);
        for (int r=0; r<count; ++r) {
            w[r*n] = 127.f;
            for (int i=0; i<n; ++i) w[r*n+i] *= (r%7)+1;
        }
        check(router.prepare(w.data(),n,count) && router.width() == size_t(n));
        check(router.guess(x.data()) == -1 && router.guess(nullptr) == -1);
        for (int trial=0; trial<8; ++trial) {
            for (auto & v : x) v = trial < 2 ? (trial ? 127.f : -127.f) : float(int(gen()%255)-127);
            x.back() = trial ? 127.f : -127.f;
            int id = -1;
            int64_t best = INT64_MIN;
            for (int r=0; r<count; ++r) {
                int64_t score = 0;
                for (int i=0; i<n; ++i) score += int(w[r*n+i])*int(x[i]);
                if (score > best) { id = r; best = score; }
            }
            const auto saved = x;
            check(router.guess(x.data()) == id && saved == x);
        }
        x.back() = std::numeric_limits<float>::quiet_NaN();
        check(router.guess(x.data()) == -1);
        w.back() = std::numeric_limits<float>::infinity();
        check(!router.prepare(w.data(),n,count) && !router.width());
    }
    float x[64] = {1}, w[3*64] = {-1};
    check(router.prepare(w,64,3) && router.guess(x) == 1);
    const uint8_t hit1[]={0,1,0}, hit2[]={0,1,1}, all[]={1,1,1};
    check(router.guess(x,hit1,1)==-1 && router.guess(x,hit1,2)==2 &&
          router.guess(x,hit2,2)==-1 && router.guess(x,hit2,3)==0 &&
          router.guess(x,all,3)==-1 && router.guess(x,all,0)==-1);
    // Rounding 0.5 away from zero selects row 0 in the quantized copy.
    // The original floating-point gate would pick row 1.
    w[0] = .5f; w[1] = 127.f;
    w[64] = .6f; w[65] = 63.5f;
    check(router.prepare(w,64,2));
    auto ready = std::move(router);
    w[0] = -127.f;
    check(ready.guess(x) == 0 && !router.width() && router.guess(x) == -1);
    check(!router.prepare(nullptr,64,1) && !router.prepare(w,65,1) &&
          !router.prepare(w,0,1) && !router.prepare(w,8256,1) &&
          !router.prepare(w,64,0) && !router.prepare(w,64,1025) &&
          !router.width() && router.guess(x) == -1);
}
