"""Build the two independent JSON array proposal experiments against a clean export."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

HERE=Path(__file__).resolve().parent
SRC=Path("src/desktop")


def swap(body, before, after):
    if body.count(before)!=1:
        raise ValueError(f"Expected one patch site for {before!r}")
    return body.replace(before,after)


def cmake(body):
    line=r'string(PREPEND DRAFT_TEXT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/lookup_budget.hpp\"\n")'
    body=swap(body,line,line+"\n"+line.replace("lookup_budget.hpp","schema_forecast.hpp"))
    line="    bool schema_source = false;"
    body=swap(body,line,line+"\n    llmcpu::SchemaForecast schema_forecast;")
    line="        cost_lookup = splice_ctx && !schema_source && only_lookup &&"
    body=swap(body,line,"""        if (schema_source && splice_ctx)
            schema_forecast = llmcpu::SchemaForecast::configured(only_lookup);
"""+line)
    line="        if (splice_ctx) splice.begin(splice_ctx,prompt);"
    body=swap(body,line,line+"\n        if (schema_source) schema_forecast.begin();")
    return swap(body,r'''                        if (splice.extend_literal(llmcpu_schema_guess,
                                splice.propose(*dp.prompt,dp.id_last,config.size_ngram,std::min<size_t>(15,config.size_mgram))) &&
                                std::getenv("LLMCPU_TRACE"))
                            std::fprintf(stderr,"llmcpu schema source %zu\n",llmcpu_schema_guess.size());''',
        '''                        schema_forecast.extend(splice,splice_ctx,*dp.prompt,dp.id_last,
                                               config.size_ngram,config.size_mgram,llmcpu_schema_guess);''')


def learner(body):
    line="    // Test one more row after just one observed transition. Stop at"
    return swap(body,line,r'''    // Try only the first three values of a one-column source. A value
    // that needs escaping or UTF-8 handling waits for the normal learner.
    std::string schema_prefix(View emitted) const {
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

'''+line)


def suffix(body):
    inc='#include "splice.hpp"'
    body=swap(body,inc,inc+'\n#include "schema_forecast.hpp"')
    line="void llmcpu_prepare_series(llama_context * ctx) {"
    return swap(body,line,r'''// Called only by the existing active Qwen schema path. All IDs,
// including a source prefix beyond a fixed literal, remain guesses.
void llmcpu::SchemaForecast::extend(Splice & s, llama_context * ctx, const Tokens & ids,
                                    int32_t last, size_t minimum, size_t cap, Tokens & literal) {
    const auto * vocab=seed && !tried ? llama_model_get_vocab(llama_get_model(ctx)) : nullptr;
    auto append=[&](int32_t id,std::string & text) {
        if (!vocab || id<0 || llama_vocab_is_control(vocab,id) || llama_vocab_is_eog(vocab,id))
            return false;
        char piece[1024];
        const int n=llama_token_to_piece(vocab,id,piece,sizeof piece,0,false);
        if (n<=0 || text.size()+n>1024) return false;
        text.append(piece,n);
        return true;
    };
    auto encode=[&](const std::string & text) { return splice_tokens(vocab,text); };
    const auto kind=offer(s,ids,last,minimum,cap,literal,append,encode);
    if (kind==Source::literal || !std::getenv("LLMCPU_TRACE")) return;
    if (kind==Source::seed) std::fprintf(stderr,"llmcpu schema seed %zu\n",literal.size());
    if (kind==Source::wide) std::fprintf(stderr,"llmcpu schema wide %zu\n",literal.size());
    std::fprintf(stderr,"llmcpu schema source %zu\n",literal.size());
}

'''+line)


def delta(path,old,new):
    if old==new or not new.endswith("\n"):
        raise ValueError(f"Unexpected patch contents for {path}")
    a,b="a/"+str(path),"b/"+str(path)
    header=f"diff --git {a} {b}\n"
    if not old:
        header+="new file mode 100644\n"
        a="/dev/null"
    return header+"".join(unified_diff(old.splitlines(True),new.splitlines(True),fromfile=a,tofile=b))


def patch(source):
    files=[]
    for name,fn in (("CMakeLists.txt",cmake),("row_forecast.hpp",learner),("suffix.cpp",suffix)):
        path=SRC/name
        before=(source/path).read_bytes().decode()
        files.append(delta(path,before,fn(before)))
    name="schema_forecast.hpp"
    if (source/SRC/name).exists():
        raise ValueError("Use a fresh source tree")
    files.append(delta(SRC/name,"",(HERE/name).read_bytes().decode()))
    return "".join(files).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    body=patch(args.source)
    with args.output.open("xb") as out:
        out.write(body)
