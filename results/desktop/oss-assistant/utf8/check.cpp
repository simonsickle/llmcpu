#include <string>
#include "utf8.hpp"

int main() {
    for (auto good:{"simple\n\t",u8"viñeta",u8"“yes”",u8"•",u8"👋","\xc2\xa0","\xe0\xa0\x80",
                    "\xf0\x90\x80\x80","\xf4\x8f\xbf\xbf"})
        if (!supported(good)) return 1;
    for (auto bad:{"","\x7f","\xc2","\x80","\xc1\xa1","\xc2\x9f","\xe0\xa0","\xed\xa0\x80",
                   "\xe0\x9f\xbf","\xf0\x8f\xbf\xbf","\xf4\x90\x80\x80","\xf5\x80\x80\x80"})
        if (supported(bad)) return 2;
    std::string multi="\xf0\x9f";
    if (supported(multi)) return 3;
    multi+="\x91\x8b";
    return supported(multi) ? 0 : 4;
}
