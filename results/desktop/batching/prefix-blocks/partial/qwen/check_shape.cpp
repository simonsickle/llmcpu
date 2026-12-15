// Model-free comparison against independent boundary enumeration.
// This file is for a later build. The executable is not part of the CLI.
#include "candidate/src/desktop/prefix_blocks.hpp"
#include <cstdio>

static bool check(int previous, int current, int raw) {
    int expected=0;
    for (int c=256; c<previous && c<current && c<=raw; c+=256) expected=c;
    const int begin=expected;
    if (previous<=begin+256 && current<=begin+256) {
        for (int k=begin+16; k<previous && k<current && k<=raw; k+=16) {
            const bool wide=previous-k>=64 && current-k>=64;
            const bool short_query=previous-begin<64 && current-begin<64 &&
                                   previous-k>=16 && current-k>=16;
            if (wide || short_query) expected=k;
        }
    }
    const int found=llmcpu_prefix::partial(raw,previous,current);
    if (expected==found) return true;
    std::fprintf(stderr,"old=%d next=%d common=%d expected=%d observed=%d\n",
                 previous,current,raw,expected,found);
    return false;
}

int main() {
    for (int a=0; a<=256; ++a)
        for (int b=1; b<=256; ++b)
            for (int c=0; c<=b; ++c)
                if (!check(a,b,c)) return 1;
    for (int page=1; page<8; ++page)
        for (int a : {1,15,16,17,31,32,47,48,63,64,65,79,80,95,96,127,128,159,160,255,256})
            for (int b=1; b<=256; ++b)
                for (int c=0; c<=b; c+=8)
                    if (!check(256*page+a,256*page+b,256*page+c)) return 2;
    for (int a=1; a<=2048; a+=17)
        for (int b=1; b<=2048; b+=13)
            for (int c=0; c<=b; c+=31)
                if (!check(a,b,c)) return 3;
    std::puts("PASS Qwen-only partial prefix integer bounds");
}
