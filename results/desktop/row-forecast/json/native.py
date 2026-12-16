"""Exercise the JSON row parser and splice handoff with a byte tokenizer."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory


CONFIGS = {
    "optimized": ["-O2", "-DNDEBUG"],
    "sanitized": ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"],
}
MESSAGES = b"""List and table predictions, partial records, ambiguity and rejected anchors passed.
PASS JSON syntax, unsupported values, truncation, field, row and byte limits
llmcpu JSON rows
llmcpu row probe 9 candidate tokens
llmcpu row forecast 14 candidate tokens
llmcpu JSON rows
PASS splice mode, limits, verified alignment, mismatch, legacy controls and reset
"""


def expected():
    return b"".join((name + "\n").encode() + MESSAGES for name in CONFIGS)


# All control IDs fall outside the byte vocabulary. This test exercises
# the actual source parser and planner, without needing a model or GGML.
STUBS = r'''#include "splice.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
using llama_token=int32_t;
struct llama_context {};
struct llama_vocab {};
const llama_context * llama_get_model(llama_context * c) { return c; }
const llama_vocab * llama_model_get_vocab(const llama_context *) {
    static const llama_vocab vocab{};
    return &vocab;
}
bool llama_vocab_is_control(const llama_vocab *, int id) { return id==300; }
bool llama_vocab_is_eog(const llama_vocab *, int id) { return id==301; }
int llama_token_to_piece(const llama_vocab *, int id, char * out, int n, int, bool) {
    if (id<0 || id>255 || !n) return -1;
    out[0]=char(id);
    return 1;
}
int llama_tokenize(const llama_vocab *, const char * text, int n, int * out, int cap, bool, bool) {
    if (cap<n) return -n;
    for (int i=0; i<n; ++i) out[i]=static_cast<unsigned char>(text[i]);
    return n;
}
extern "C" size_t llmcpu_previous(const int32_t * ids, size_t n, int32_t last) {
    while (n && ids[n-1]!=last) --n;
    return n;
}
// No range plan is needed for the extrapolate-mode negative control.
namespace llmcpu {
struct RangeForecast {
    static std::string predict(const std::string &) { return {}; }
    static std::string remaining(const std::string &,const std::string &) { return {}; }
};
}
#include "proposals.inc"

'''

CHECKS = r'''
#define REQUIRE(test) do { if (!(test)) { std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#test); std::exit(1); } } while (false)
using Plan=llmcpu::Splice;
using Rows=llmcpu::RowForecast;
using Tokens=Plan::Tokens;
const std::string records=R"([{"name":"Ana","city":"Oslo"},{"name":"Bob","city":"Lyon"},)"
                          R"({"name":"Jen","city":"Bath"},{"name":"Lee","city":"Lima"}])";
std::string many(const std::string & row,int n=4) {
    std::string text="[";
    for (int i=0; i<n; ++i) text+=(i ? "," : "")+row;
    return text+"]";
}
void parser() {
    for (size_t i=0; i<records.size(); ++i)
        REQUIRE(Rows::json_rows(records.substr(0,i)).empty());
    for (int c=0; c<=255; ++c) {
        auto data=records;
        data[data.find("Ana")+1]=char(c);
        const bool allowed=c>=32 && c<127 && c!='"' && c!='\\';
        REQUIRE(Rows::json_rows(data).empty()!=allowed);
    }
    for (auto bad : {"{}",R"({"":"x"})",R"({"a":{}})",R"({"a":false})",R"({"a":1})",
                     R"({"a":" x"})",R"({"a":"x",})",R"({"a" "x"})",R"({"a":"x" "b":"y"})",
                     R"({"a":"x","a":"y"})",R"({"a":"x","b":"x"})"})
        REQUIRE(Rows::json_rows(many(bad)).empty());
    const std::string one=" \r\n{ \t\"a\" \n:\r \"x y,z\" }\n";
    REQUIRE(!Rows::json_rows(many(one,2048)).empty());
    REQUIRE(Rows::json_rows(many(one,2049)).empty());
    const std::string eight=R"("a":"A","b":"B","c":"C","d":"D","e":"E","f":"F","g":"G","h":"H")";
    REQUIRE(!Rows::json_rows(many("{"+eight+"}")).empty());
    REQUIRE(Rows::json_rows(many("{"+eight+R"(,"i":"I"})")).empty());
    for (int k : {1,128,129}) for (int v : {1,128,129}) {
        auto row="{\""+std::string(k,'k')+"\":\""+std::string(v,'v')+"\"}";
        REQUIRE(Rows::json_rows(many(row)).empty()==(k>128 || v>128));
    }
    auto big=records+std::string(262144-records.size(),' ');
    REQUIRE(!Rows::json_rows(big).empty() && Rows::json_rows(big+" ").empty());
    std::puts("PASS JSON syntax, unsupported values, truncation, field, row and byte limits");
}
Tokens bytes(const std::string & text) { return {text.begin(),text.end()}; }
void splice() {
    llama_context ctx;
    Plan s;
    const auto prompt=bytes("Convert the following JSON objects to CSV in the same order.\n\n"+records);
    const std::string start="name,city\nAna,Oslo\nBob";
    const std::string probe=",Lyon\nJen";
    const std::string rest=",Bath\nLee,Lima";
    for (auto mode : {"schema","extrapolate","edit","splice"}) {
        setenv("LLMCPU_SUFFIX",mode,1);
        if (!std::strcmp(mode,"splice")) setenv("LLMCPU_JSON_ROWS","0",1);
        s.begin(&ctx,prompt);
        REQUIRE(s.rows.probe(start).empty() && s.rows.remaining(start+probe).empty());
    }
    unsetenv("LLMCPU_JSON_ROWS");
    setenv("LLMCPU_SOURCE","0",1);
    s.begin(&ctx,prompt);
    REQUIRE(!s.needs_refit());
    unsetenv("LLMCPU_SOURCE");
    s.begin(&ctx,prompt);
    REQUIRE(s.try_row && s.rows.probe(start)==probe && s.candidate.empty());
    auto predict=[&](std::string answer, size_t n) {
        auto ids=prompt;
        ids.insert(ids.end(),answer.begin(),answer.end()-1);
        s.refit(&ctx,ids,answer.back());
        return s.propose(ids,answer.back(),6,n);
    };
    REQUIRE(predict(start,127)==bytes(probe) && !s.learned_at);
    REQUIRE(predict(start+probe,127)==bytes(rest) && s.learned_at==start.size()+probe.size());
    REQUIRE(predict(start+probe,7)==bytes(rest.substr(0,7)));
    REQUIRE(predict(start+probe+"X",127).empty());
    setenv("LLMCPU_JSON_ROWS","1",1);
    s.begin(&ctx,bytes("Convert the following JSON objects to CSV in the same order:\n"+records));
    REQUIRE(s.try_row && !s.learned_at && s.candidate.empty() && s.rows.probe(start)==probe);
    s.begin(&ctx,bytes("Convert these names to columns in a new table please.\n\noak\nash\nbirch\nmaple"));
    REQUIRE(s.rows.remaining("oak,ash,birch")==",maple" && s.rows.probe(start).empty());
    s.begin(&ctx,bytes("Describe why the moon has phases in one brief sentence."));
    REQUIRE(!s.needs_refit() && s.candidate.empty() && s.trial.empty());
    std::puts("PASS splice mode, limits, verified alignment, mismatch, legacy controls and reset");
}
int main() {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    check_proposals();
    parser();
    splice();
}
'''


def run(source):
    suffix = (source/"src/desktop/suffix.cpp").read_text()
    start = suffix.index("static std::vector<llama_token> splice_tokens(")
    end = suffix.index("// Called only by the existing active Qwen schema path.", start)
    transcript = bytearray()
    for name, flags in CONFIGS.items():
        with TemporaryDirectory() as work:
            path = Path(work)
            test = path/"test.cpp"
            test.write_text(STUBS + suffix[start:end] + CHECKS)
            exe = path/"test"
            sp.run(["c++", "-std=c++17", *flags, "-Wall", "-Wextra", "-Werror",
                    "-I", source/"src/desktop", "-I", source/"tests", test, "-o", exe], check=True)
            env = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TRACE="1")
            transcript.extend((name + "\n").encode())
            p = sp.run([exe], stdout=sp.PIPE, stderr=sp.STDOUT, env=env)
            if p.returncode or p.stdout != MESSAGES:
                raise ValueError(p.stdout.decode(errors="replace"))
            transcript.extend(p.stdout)
    if transcript != expected():
        raise ValueError("Unexpected transcript")
    return bytes(transcript)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(run(args.source))
