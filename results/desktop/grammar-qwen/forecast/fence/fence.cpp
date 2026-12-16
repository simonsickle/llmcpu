// Exercise the same optional source matcher and literal-extension logic.
// The input pieces reproduce the opener in the Qwen2.5 trace. A simple
// byte tokenizer isolates proposal handling from the real-model checks.
#include "schema_forecast.hpp"
#include <cstdio>

using llmcpu::RowForecast;
using llmcpu::SchemaForecast;
using llmcpu::Splice;
using Tokens=Splice::Tokens;
using Source=SchemaForecast::Source;

extern "C" size_t llmcpu_previous(const int32_t * ids,size_t n,int32_t last) {
    while (n && ids[n-1]!=last) --n;
    return n;
}

static void check(bool ok,const char * name) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s\n",name);
        std::exit(1);
    }
}

static Tokens encode(const std::string & text) {
    return Tokens(text.begin(),text.end());
}

static bool append(int32_t id,std::string & text) {
    switch (id) {
        case 73594: text+="```"; break;
        case 2236: text+="json"; break;
        case 198: text+="\n"; break;
        case 9640: text+="[\n"; break;
        case 262: text+="   "; break;
        case 330: text+=" \""; break;
        default:
            if (id<=0 || id>127) return false;
            text.push_back(char(id));
    }
    return true;
}

int main() {
    const std::string fence="```json\n";
    const std::string opener="[\n    \"";
    const auto names=RowForecast::parse("Amina\nBruno\nClara\nDaniel");
    for (size_t spaces=1; spaces<=16; ++spaces) {
        const std::string indent(spaces,' ');
        const auto plain="[\n"+indent+"\"";
        const auto separator="\",\n"+indent+"\"";
        const auto expected="Amina"+separator+"Bruno"+separator+"Clara";
        for (size_t n=0;n<=5;++n) {
            const auto prefix=plain+expected.substr(0,n);
            check(names.schema_prefix(prefix)==expected.substr(n),"original prefix");
            check(names.schema_prefix(fence+prefix)==expected.substr(n),"fenced prefix");
        }
        check(names.remaining(fence+plain+expected)==separator+"Daniel","later learner");
    }
    for (size_t n=0;n<=fence.size();++n)
        check(names.schema_prefix(fence.substr(0,n)).empty(),"partial fence");
    for (const auto * bad : {"```\n","```JSON\n"," ```json\n","```json\r\n","```json \n",
                             "```json\n```json\n","```json\n\n","```json\ntext","x\n```json\n"})
        check(names.schema_prefix(bad+opener).empty(),"inexact or repeated opener");
    for (const auto * bad : {"[","[\"","[\n\"","[\n   ","[\n  \"B","[\n  \"Aminax","[\n  \"Amina\"",
                             "[\n                 \"","[\n\t\"","{\n    \""})
        check(names.schema_prefix(fence+bad).empty(),"ineligible body");
    check(RowForecast::parse("A;1\nB;2\nC;3\nD;4").schema_prefix(fence+opener).empty(),"multiple columns");
    check(RowForecast::parse("A\nB\\C\nD\nE").schema_prefix(fence+opener).empty(),"escaped value");
    std::puts("PASS 96 paired prefixes, original learner, partial and unsupported openings");

    Splice splice;
    splice.prefix=2;
    splice.try_row=true;
    splice.rows=names;
    const Tokens ids{1,2,73594,2236,198,9640,262};
    const int32_t last=330;
    const auto before=ids;
    std::string text;
    for (size_t i=splice.prefix;i<ids.size();++i) check(append(ids[i],text),"input piece");
    check(append(last,text) && text==fence+opener,"Qwen2.5 opening");
    SchemaForecast f{true,true,false};
    Tokens literal=encode("Am");
    auto submit=[&] { return f.offer(splice,ids,last,6,63,literal,append,encode); };
    check(submit()==Source::seed && literal==encode(names.schema_prefix(opener).substr(0,15)),"trial");
    check(ids==before && splice.candidate.empty() && splice.trial.empty() &&
          !splice.learned_at && splice.try_row && !splice.rows.empty(),"unchanged history");
    literal.clear();
    check(submit()==Source::literal && literal.empty(),"no repeated trial after rejection");
    f.begin();
    literal=encode("Al");
    check(submit()==Source::literal && literal==encode("Al"),"literal mismatch");
    f.begin();
    literal.clear();
    f.seed=false;
    check(submit()==Source::literal && literal.empty() && !f.tried,"disabled");
    f.seed=true;
    check(submit()==Source::seed,"new request");
    std::puts("PASS six-ID opener, exact literal precedence, trial cap, reset and disabled path");
}
