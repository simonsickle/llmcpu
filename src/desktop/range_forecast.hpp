#pragma once
#include "series.hpp"
#include "splice.hpp"
#include <charconv>
#include <string>
#include <string_view>
#include <vector>

extern "C" int llmcpu_advance8(int count, int32_t * output, const int32_t * last_three);

namespace llmcpu {

// Fit a continuation to four complete rows of input. A stated range
// limits the proposal only. The model still chooses the actual ending.
struct RangeForecast {
    using View = std::string_view;
    static constexpr int lanes=8;
    static constexpr int max_rows=2048;
    struct Line {
        View fixed[lanes+1]{};
        int widths[lanes]{};
        int fields=0;
    };
    static bool digit(char ch) { return '0'<=ch && ch<='9'; }
    static int decimal(View & s) {
        int value=0;
        size_t pos=0;
        while (pos<s.size() && digit(s[pos])) {
            if (pos==6) return -1;
            value=10*value+s[pos++]-'0';
        }
        s.remove_prefix(pos);
        return pos ? value : -1;
    }
    static bool parse(View s, Line & row, int32_t * values) {
        if (s.empty() || s.size()>1024) return false;
        for (;;) {
            const auto pos=s.find_first_of("0123456789");
            row.fixed[row.fields]=s.substr(0,pos);
            if (pos==View::npos) return row.fields>0;
            if (row.fields==lanes) return false;
            s.remove_prefix(pos);
            const auto before=s.size();
            const int value=decimal(s);
            if (value<0) return false;
            values[row.fields]=value;
            row.widths[row.fields++]=int(before-s.size());
        }
    }

    // Only an index that advances by one, matches the first requested
    // number and continues in the same direction can set the length.
    static int horizon(View instruction,const int32_t * last,int fields) {
        int count=0;
        for (size_t i=0; i<instruction.size(); ++i) {
            if (!digit(instruction[i]) || (i && Splice::word(instruction[i-1]))) continue;
            View tail=instruction.substr(i);
            const int start=decimal(tail);
            if (start<0) continue;
            tail=Splice::trim(tail);
            if (!Splice::take(tail,"through") && !Splice::take(tail,"to") &&
                !Splice::take(tail,"..") && !Splice::take(tail,"-")) continue;
            const int end=decimal(tail);
            if (end<0 || (!tail.empty() && Splice::word(tail.front()))) continue;
            const int n=1+std::abs(end-start);
            if (n>max_rows) continue;
            for (int k=0; k<fields; ++k) {
                const int step=last[k]-last[k-lanes];
                if (std::abs(step)!=1 || last[k]+step!=start || (end-start)*step<0 ||
                    last[k-lanes]-last[k-2*lanes]!=step) continue;
                if (count && count!=n) return 0;
                count=n;
            }
        }
        return count;
    }

    static std::string predict(View request) {
        if (request.size()>(1u<<20)) return {};
        request=Splice::trim(request);
        const auto split=std::min(request.find("\n\n"),request.find("\r\n\r\n"));
        if (split==View::npos || split>4096) return {};
        const View instruction=request.substr(0,split);
        View body=Splice::trim(request.substr(split));
        const View newline=body.find("\r\n")==View::npos ? "\n" : "\r\n";
        Line rows[4];
        int32_t sample[4*lanes]{};
        for (int j=3; j>=0; --j) {
            const auto br=body.rfind('\n');
            if (br==View::npos && j>0) return {};
            const View line=br==View::npos ? body : body.substr(br+1);
            if (!parse(line,rows[j],sample+lanes*j)) return {};
            if (br!=View::npos) {
                body=body.substr(0,br);
                if (!body.empty() && body.back()=='\r') body.remove_suffix(1);
            }
        }
        const auto & shape=rows[3];
        int padded[lanes]{};
        for (int j=0; j<4; ++j) {
            if (rows[j].fields!=shape.fields) return {};
            for (int k=0; k<=shape.fields; ++k)
                if (rows[j].fixed[k]!=shape.fixed[k]) return {};
            for (int k=0; k<shape.fields; ++k) {
                int divisor=1;
                for (int d=1; d<rows[j].widths[k]; ++d) divisor*=10;
                if (divisor>1 && sample[lanes*j+k]<divisor)
                    padded[k]=std::max(padded[k],rows[j].widths[k]);
            }
        }
        const int n=horizon(instruction,sample+3*lanes,shape.fields);
        if (!n) return {};
        const int degree=llmcpu_period(lanes,sample);
        if (!degree) return {};
        std::vector<int32_t> forecast(n*lanes);
        if (!llmcpu_advance8(n,forecast.data(),sample+lanes)) return {};
        std::string out;
        for (int j=0; j<n; ++j) {
            if (j) out+=newline;
            for (int k=0; k<shape.fields; ++k) {
                out+=shape.fixed[k];
                char digits[8];
                auto end=std::to_chars(digits,digits+sizeof digits,forecast[j*lanes+k]).ptr;
                for (int d=int(end-digits); d<padded[k]; ++d) out+='0';
                out.append(digits,end);
            }
            out+=shape.fixed[shape.fields];
            if (out.size()>(1u<<18)) return {};
        }
        if (std::getenv("LLMCPU_TRACE")) {
            std::fprintf(stderr,"llmcpu finite differences AVX2 %d %d\n",degree,lanes);
            std::fprintf(stderr,"llmcpu requested range AVX2 %d %d\n",n,shape.fields);
        }
        return out;
    }
};
} // namespace llmcpu
