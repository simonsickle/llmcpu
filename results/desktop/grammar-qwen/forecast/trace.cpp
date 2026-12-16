// Exercise the real planner with a one-byte tokenizer and explicit committed prefixes.
#include "schema_forecast.hpp"
#include <cstdio>
#include <numeric>

using llmcpu::SchemaForecast;
using llmcpu::Splice;
using llmcpu::RowForecast;
using Tokens=Splice::Tokens;
using Source=SchemaForecast::Source;

extern "C" size_t llmcpu_previous(const int32_t * ids,size_t count,int32_t last) {
    while (count && ids[count-1]!=last) --count;
    return count;
}

static void require(bool ok,const char * what) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s\n",what);
        std::exit(1);
    }
}

static Tokens encode(const std::string & text) {
    return Tokens(text.begin(),text.end());
}

static bool append(int32_t id,std::string & body) {
    if (id<=0 || id>127) return false;
    body+=char(id);
    return true;
}

static void controls() {
    auto select=[](bool seed,bool wide,bool lookup=true) {
        auto result=SchemaForecast::configured(lookup);
        require(result.seed==seed && result.wide==wide && !result.tried,"feature controls");
    };
    select(false,false);
    setenv("LLMCPU_SCHEMA_SEED","1",1);
    select(true,false);
    setenv("LLMCPU_SCHEMA_WIDE","01",1);
    select(true,false);
    setenv("LLMCPU_SCHEMA_SEED","01",1);
    setenv("LLMCPU_SCHEMA_WIDE","1",1);
    select(false,true);
    setenv("LLMCPU_SCHEMA_SEED","1",1);
    select(true,true);
    select(false,false,false);
    for (auto key : {"LLMCPU_GRAMMAR_ROWS","LLMCPU_GRAMMAR_SCAN","LLMCPU_SCREEN"}) {
        setenv(key,"1",1);
        select(false,false);
        unsetenv(key);
    }
    setenv("LLMCPU_SOURCE","0",1);
    select(false,false);
    unsetenv("LLMCPU_SOURCE");
    for (auto key : {"LLMCPU_STOCK","LLMCPU_STABLE","LLMCPU_SUFFIX","LLMCPU_SCHEMA_SOURCE","LLMCPU_QWEN_GRAMMAR"}) {
        const std::string before=std::getenv(key);
        unsetenv(key);
        select(false,false);
        setenv(key,"invalid",1);
        select(false,false);
        setenv(key,before.c_str(),1);
        select(true,true);
    }
    setenv("LLMCPU_QWEN_GRAMMAR","qwen3-4b",1);
    select(false,false);
    setenv("LLMCPU_QWEN_GRAMMAR","qwen2.5-1.5b",1);
    select(true,true);
    std::puts("PASS independent controls, exact flag values and unsupported combinations");
}

static void seed() {
    Splice s;
    s.prefix=2;
    s.rows=RowForecast::parse("oak\nash\nbirch\nelm");
    s.try_row=true;
    for (unsigned spaces : {1,2,4,16}) {
        const std::string indent(spaces,' ');
        const auto start="[\n"+indent+"\"";
        const auto join="\",\n"+indent+"\"";
        const auto next="oak"+join+"ash"+join+"birch";
        for (size_t n=0;n<=3;++n)
            require(s.rows.schema_prefix(start+next.substr(0,n))==next.substr(n),"exact emitted bytes");
        require(s.rows.remaining(start+next)==join+"elm","ordinary learner after seed");
    }
    for (const auto * start : {"","[","[\n  ","[\"","[ \"","[\n\"","[\n\t\"",
                                "[\n                 \"","[\n  \"A","[\n  \"oakx","[\n  \"oak\"","{\""})
        require(s.rows.schema_prefix(start).empty(),"reject unsupported opener");
    for (const auto * text : {"oak\nash\nbirch","oak\noak\nash\nbirch","oak\nash\noak\nbirch",
                               "oak\nash\nash\nbirch","o\"ak\nash\nbirch\nelm",
                               "oak\nash\nb\\irch\nelm","oak\n\xe2\x98\x83\nbirch\nelm",
                               "oak\nash\nb\001irch\nelm","oak;a\nash;b\nbirch;c\nelm;d"})
        require(RowForecast::parse(text).schema_prefix("[\n  \"").empty(),"reject unsupported source");

    const Tokens ids=encode("xx[\n  ");
    SchemaForecast f{true,true,false};
    const auto expected=encode("oak\",\n  \"ash\",\n");
    Tokens literal=encode("oa");
    require(f.offer(s,ids,'"',6,63,literal,append,encode)==Source::seed && literal==expected,"seed and prefix");
    require(f.tried && s.candidate.empty() && s.try_row && !s.rows.empty() && !s.learned_at,
            "no learner advancement");
    literal.clear();
    require(f.offer(s,ids,'"',6,63,literal,append,encode)==Source::literal && literal.empty(),"one attempt");
    f.begin();
    literal=encode("ol");
    require(f.offer(s,ids,'"',6,63,literal,append,encode)==Source::literal &&
            literal==encode("ol") && f.tried,"reject competing literal");
    f.begin();
    literal.clear();
    require(f.offer(s,ids,'"',6,2,literal,append,encode)==Source::seed && literal==encode("oa"),"tiny limit");
    f.begin();
    literal.clear();
    auto drift=[](const std::string & text){ return encode(text+" "); };
    require(f.offer(s,ids,'"',6,63,literal,append,drift)==Source::literal && literal.empty(),
            "tokenizer round trip");
    f.begin();
    require(f.offer(s,ids,-1,6,63,literal,append,encode)==Source::literal && !f.tried,"invalid anchor");
    s.trial=encode("ash");
    require(f.offer(s,ids,'"',6,63,literal,append,encode)==Source::probe &&
            literal==encode("ash") && !f.tried,"ordinary probe priority");
    std::puts("PASS exact JSON prefix, first three values, rejection, retry, clipping and request reset");
}

static void wide() {
    Splice s;
    s.prefix=2;
    s.learned_at=11;
    s.candidate.resize(157);
    std::iota(s.candidate.begin(),s.candidate.end(),100);
    auto prefix=[&](size_t emitted) {
        Tokens ids{77,78};
        ids.insert(ids.end(),s.candidate.begin(),s.candidate.begin()+emitted-1);
        return ids;
    };
    for (bool wide : {false,true}) {
        SchemaForecast f{true,wide,false};
        for (size_t n : {11,26,27,43,154,157}) for (size_t cap : {0,1,14,15,16,31,32,63,64,511}) {
            auto ids=prefix(n);
            const int32_t last=s.candidate[n-1];
            const size_t max_group=wide ? (n<27 ? 31 : 63) : 15;
            const size_t count=std::min({max_group,cap,s.candidate.size()-n});
            Tokens literal;
            const auto kind=f.offer(s,ids,last,6,cap,literal,append,encode);
            require(kind==(!count ? Source::literal : count>15 ? Source::wide : Source::probe),"actual width");
            require(literal==Tokens(s.candidate.begin()+n,s.candidate.begin()+n+count),"exact continuation");
        }
        auto rejected=prefix(40);
        rejected[s.prefix+15]=-42;
        require(f.limit(s,rejected,s.candidate[39],511)==15,"committed mismatch");
        Tokens out;
        require(f.offer(s,rejected,s.candidate[39],6,511,out,append,encode)==Source::probe &&
                out.size()==15,"recovered suffix");
        require(f.limit(s,prefix(40),-42,511)==15,"anchor mismatch");
        Tokens literal{8000};
        require(f.offer(s,prefix(40),s.candidate[39],6,511,literal,append,encode)==Source::literal &&
                literal==Tokens{8000},"literal mismatch");
        // A previously rejected long guess must not advance the next proposal.
        literal.clear();
        require(f.offer(s,prefix(12),s.candidate[11],6,511,literal,append,encode)==
                (wide ? Source::wide : Source::probe) && literal.front()==s.candidate[12] &&
                literal.size()==(wide ? 31u : 15u),"rollback to committed prefix");
    }
    std::puts("PASS 120 aligned budgets, exact tail, suffix recovery and rollback");
}

int main() {
    controls();
    seed();
    wide();
}
