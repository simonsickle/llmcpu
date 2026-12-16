#pragma once
#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace llmcpu {

// Learn how this response formats rows from this request. For example,
// "oak" and "ash" on separate lines can become get_oak("oak"), then
// get_ash("ash"). Two successive spans of the answer must share every
// literal byte and differ only where the corresponding source fields do.
// No schema, model training, or cross-request cache is needed.
class RowForecast {
    using View = std::string_view;
    size_t cols = 0;
    std::vector<std::string> cells;
    static constexpr size_t max_bytes = 1u<<18;

    static View trim(View s, View spaces=" \t\r\n") {
        const auto first = s.find_first_not_of(spaces);
        if (first == View::npos) return {};
        return s.substr(first,s.find_last_not_of(spaces)-first+1);
    }
    static bool word(char c) {
        return ('0'<=c && c<='9') || ('a'<=c && c<='z') || ('A'<=c && c<='Z') ||
               static_cast<unsigned char>(c)>=128;
    }
    static bool field(View text, size_t pos, View value) {
        if (text.substr(pos,value.size()) != value) return false;
        const auto end=pos+value.size();
        return !(pos && word(text[pos-1]) && word(value.front())) &&
               !(end < text.size() && word(text[end]) && word(value.back()));
    }
    static size_t find(View text, View value, size_t start) {
        while ((start=text.find(value,start)) != View::npos) {
            if (field(text,start,value)) return start;
            ++start;
        }
        return View::npos;
    }

    // Extract just the names from flat declarations, JSON keys or a
    // bulleted list. The answer supplies its own indentation and syntax.
    static RowForecast identifiers(View source) {
        const auto first=source.find('\n');
        if (first==View::npos) return {};
        auto top=trim(source.substr(0,first));
        if (top=="{" || (top.substr(0,10)=="interface " && top.back()=='{')) {
            if (source.back()!='}') return {};
            source=trim(source.substr(first+1,source.size()-first-2),"\r\n");
        } else if (top.substr(0,6)=="class " && top.back()==':') {
            source.remove_prefix(first+1);
        }
        const auto end=source.find('\n');
        if (end==View::npos) return {};
        top=trim(source.substr(0,end));
        const bool bullet=top.substr(0,2)=="- " || top.substr(0,2)=="* ";
        if (!bullet && top.find(':')==View::npos) return {};
        const char quote=top.front()=='"' || top.front()=='\'' ? top.front() : 0;
        const auto prefix=source.substr(0,source.find_first_not_of(" \t")+(bullet ? 2 : 0));
        RowForecast table;
        while (!source.empty()) {
            const auto newline=source.find('\n');
            auto line=source.substr(0,newline);
            if (line.size()>1024 || table.cells.size()>=2048 || line.substr(0,prefix.size())!=prefix) return {};
            line.remove_prefix(prefix.size());
            if (line.empty() || line.front()==' ' || line.front()=='\t') return {};
            if (!bullet) {
                const auto colon=line.find(':');
                if (colon==View::npos) return {};
                // Leave e.g. "oak:1;red" to the delimited-table parser.
                auto value=trim(line.substr(colon+1));
                if (!value.empty() && (value.back()==';' || value.back()==',')) value.remove_suffix(1);
                if (trim(value).empty() || value.find_first_of(":,;|\t")!=View::npos) return {};
                line=line.substr(0,colon);
            }
            auto name=trim(line);
            if (quote) {
                if (name.size()<2 || name.front()!=quote || name.back()!=quote) return {};
                name=name.substr(1,name.size()-2);
            }
            if (name.empty() || name.size()>128 || ('0'<=name.front() && name.front()<='9')) return {};
            for (char c : name) if (c!='_' && !word(c)) return {};
            table.cells.emplace_back(name);
            if (newline==View::npos) break;
            source.remove_prefix(newline+1);
        }
        if (table.cells.size()<4) return {};
        table.cols=1;
        return table;
    }

    // Record the offsets of fields in the first span. Matching the second
    // span in parallel also supports reordered and repeated columns.
    std::string fit(size_t first, View a, View b, View partial) const {
        struct Slot { size_t at, col; } slots[16];
        size_t count=0, i=0, j=0;
        while (i<a.size() && j<b.size()) {
            size_t col=cols;
            for (size_t k=0; k<cols; ++k) {
                const auto & x=cells[first+k];
                const auto & y=cells[first+cols+k];
                if (x!=y && field(a,i,x) && field(b,j,y)) {
                    if (col!=cols) return {}; // ambiguous source column
                    col=k;
                }
            }
            if (col==cols) {
                if (a[i++]!=b[j++]) return {};
            } else {
                if (count==16) return {};
                slots[count++]={i,col};
                i+=cells[first+col].size();
                j+=cells[first+cols+col].size();
            }
        }
        if (!count || i!=a.size() || j!=b.size()) return {};

        std::string out;
        size_t checked=0;
        for (size_t row=first+2*cols; row<cells.size(); row+=cols) {
            size_t start=0;
            for (size_t k=0; k<count; ++k) {
                const auto & s=slots[k];
                out.append(a.substr(start,s.at-start));
                out.append(cells[row+s.col]);
                start=s.at+cells[first+s.col].size();
            }
            // The trailing literal can include the start of the next
            // record. Never invent a row beyond the source or guess EOS.
            if (row+cols<cells.size()) out.append(a.substr(start));
            if (out.size()>max_bytes) return {};
            if (checked<partial.size()) {
                const auto n=std::min(out.size(),partial.size())-checked;
                if (out.compare(checked,n,partial.substr(checked,n))) return {};
                checked+=n;
            }
        }
        if (out.size()<=partial.size()) return {};
        out.erase(0,partial.size());
        return out;
    }
public:
    bool empty() const { return !cols; }

    // A narrow source format for table conversions. Keep only values,
    // never keys or guessed formatting. The first object fixes column
    // order. Unsupported input goes back to the existing row matcher.
    static RowForecast json_rows(View source) {
        if (source.size()>max_bytes) return {};
        source=trim(source);
        auto take=[&](char c) {
            if (source.empty() || source.front()!=c) return false;
            source=trim(source.substr(1));
            return true;
        };
        // Unescaped, nonempty printable ASCII. Do not normalize spaces
        // inside a JSON string or confuse escapes with field boundaries.
        auto quoted=[&]() -> View {
            if (source.empty() || source.front()!='"') return {};
            const auto end=source.find('"',1);
            if (end<2 || end>129) return {};
            const auto value=source.substr(1,end-1);
            if (value.front()==' ' || value.back()==' ') return {};
            for (unsigned char c : value)
                if (c<32 || c>=127 || c=='\\') return {};
            source=trim(source.substr(end+1));
            return value;
        };
        if (!take('[')) return {};
        RowForecast table;
        View keys[8];
        size_t rows=0;
        do {
            if (rows==2048 || !take('{')) return {};
            View values[8];
            size_t n=0;
            do {
                if (n==8 || (rows && n==table.cols)) return {};
                const auto key=quoted();
                if (key.empty() || (rows && key!=keys[n]) || !take(':')) return {};
                const auto value=quoted();
                if (value.empty()) return {};
                // Duplicate values in one object make field matches ambiguous.
                for (size_t i=0; i<n; ++i)
                    if (key==keys[i] || value==values[i]) return {};
                keys[n]=key;
                values[n++]=value;
                table.cells.emplace_back(value);
            } while (take(','));
            if (!take('}') || (rows && n!=table.cols)) return {};
            table.cols=n;
            ++rows;
        } while (take(','));
        if (rows<4 || !take(']') || !source.empty()) return {};
        return table;
    }

    // Simple delimited text only. Reject uneven tables, empty fields,
    // partial rows and oversized inputs. Strings belong to this request.
    static RowForecast parse(View source) {
        RowForecast table;
        if (source.size()>max_bytes || source.find('\0')!=View::npos) return {};
        if (trim(source).substr(0,3)=="```") {
            source=trim(source);
            const auto newline=source.find('\n');
            if (newline==View::npos || newline+4>source.size() ||
                source.substr(source.size()-3)!="```") return {};
            source=source.substr(newline+1,source.size()-newline-4);
        }
        auto names=identifiers(trim(source,"\r\n"));
        if (!names.empty()) return names;
        source=trim(source);
        const bool list=source.find('\n')==View::npos;
        const char sep=list ? ',' : '\n';
        const auto head=source.substr(0,source.find(sep));
        const auto index=head.find_first_of("\t,|;");
        const char delim=index==View::npos ? '\0' : head[index];
        size_t rows=0;
        for (;;) {
            const auto end=source.find(sep);
            View line=trim(source.substr(0,end));
            if (++rows>2048 || line.empty() || line.size()>1024) return {};
            size_t n=0;
            for (;;) {
                const auto cut=line.find(delim);
                auto value=trim(line.substr(0,cut));
                if (value.size()>=2 && (value.front()=='"' || value.front()=='\'') &&
                    value.front()==value.back()) value=value.substr(1,value.size()-2);
                if (++n>8 || value.empty() || value.size()>128) return {};
                table.cells.emplace_back(value);
                if (cut==View::npos) break;
                line.remove_prefix(cut+1);
            }
            if (table.cols && n!=table.cols) return {};
            table.cols=n;
            if (end==View::npos) break;
            source.remove_prefix(end+1);
        }
        if (rows<4) return {};
        return table;
    }

    // Try only the first three values of a one-column source. A value
    // that needs escaping or UTF-8 handling waits for the normal learner.
    std::string schema_prefix(View emitted) const {
        // Some chat templates emit a JSON fence before the opening
        // bracket. Inspect only the remaining view. The grammar and
        // committed token sequence still include the entire opening.
        constexpr View fence="```json\n";
        if (emitted.substr(0,fence.size())==fence) emitted.remove_prefix(fence.size());
        if (cols!=1 || cells.size()<4 || cells[0]==cells[1] || cells[1]==cells[2] ||
            cells[0]==cells[2] || emitted.substr(0,2)!="[\n") return {};
        const size_t quote=emitted.find_first_not_of(' ',2);
        if (quote==View::npos || quote<=2 || quote>18 || emitted[quote]!='"') return {};
        const auto first=emitted.substr(quote+1);
        if (first.size()>cells[0].size() || cells[0].compare(0,first.size(),first)) return {};
        for (size_t row=0; row<3; ++row)
            for (const unsigned char c : cells[row])
                if (c<32 || c>=127 || c=='"' || c=='\\') return {};
        const std::string join="\","+std::string(emitted.substr(1,quote));
        return cells[0].substr(first.size())+join+cells[1]+join+cells[2];
    }

    // Test one more row after just one observed transition. Stop at
    // the third anchor. Only remaining() can authorize a longer guess,
    // and it still needs two complete spans from the actual output.
    std::string probe(View emitted) const {
        if (!cols || emitted.empty() || emitted.size()>2048) return {};
        const auto & x=cells[0], & y=cells[cols], & z=cells[2*cols];
        if (x==y || y==z || x==z || emitted.size()<y.size()) return {};
        const size_t q=emitted.size()-y.size();
        if (!field(emitted,q,y)) return {};
        const auto p=find(emitted,x,0);
        if (p==View::npos || p+x.size()>=q || q-p>1024 ||
            find(emitted,y,0)!=q || find(emitted,z,0)!=View::npos) return {};
        const auto span=emitted.substr(p,q-p);
        if (span.find_first_of("\n\t,;|")==View::npos) return {};
        const bool inline_list=span.find('\n')==View::npos;
        std::string next;
        size_t count=0;
        for (size_t i=0; i<span.size();) {
            size_t col=cols;
            for (size_t k=0; k<cols; ++k) if (field(span,i,cells[k])) {
                if (col!=cols) return {};
                col=k;
            }
            if (col==cols) {
                if (inline_list && word(span[i])) return {};
                next+=span[i++];
            } else {
                if (++count>16) return {};
                next+=cells[cols+col];
                i+=cells[col].size();
            }
        }
        if (next.size()<=y.size() || next.compare(0,y.size(),y)) return {};
        return next.substr(y.size())+z;
    }

    std::string remaining(View emitted) const {
        if (!cols || emitted.size()>16384) return {};
        // An optional header may be skipped. Three successive distinct
        // values delimit two complete transitions and a partial third.
        for (size_t first=0; first<=cols && first+4*cols<=cells.size(); first+=cols) {
            for (size_t k=first; k<first+cols; ++k) {
                const auto & a=cells[k], & b=cells[k+cols], & c=cells[k+2*cols];
                if (a==b || b==c || a==c) continue;
                const auto p=find(emitted,a,0);
                if (p==View::npos) continue;
                const auto q=find(emitted,b,p+a.size());
                if (q==View::npos || q-p>1024) continue;
                const auto r=find(emitted,c,q+b.size());
                if (r==View::npos || r-q>1024) continue;
                auto out=fit(first,emitted.substr(p,q-p),emitted.substr(q,r-q),emitted.substr(r));
                if (!out.empty()) return out;
            }
        }
        return {};
    }
};
} // namespace llmcpu
