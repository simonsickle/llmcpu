"""Generate the optional JSON input adapter for the existing splice planner."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


PARSER = r'''    // A narrow source format for table conversions. Keep only values,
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

'''

SELECT = r'''            const char * json=std::getenv("LLMCPU_JSON_ROWS");
            if (kind && !std::strcmp(kind,"splice") && (!json || std::strcmp(json,"0"))) {
                rows=RowForecast::json_rows(source);
                if (!rows.empty() && std::getenv("LLMCPU_TRACE"))
                    std::fprintf(stderr,"llmcpu JSON rows\n");
            }
            if (rows.empty()) rows=RowForecast::parse(source);
'''

TESTS = r'''    // A flat array can supply values for reordered columns, but it
    // never determines the layout or counts uncommitted predictions.
    const std::string records=R"([{"name":"Ana","city":"Oslo"},{"name":"Bob","city":"Lyon"},)"
                              R"({"name":"Jen","city":"Bath"},{"name":"Lee","city":"Lima"}])";
    const auto objects=RowForecast::json_rows(" \n"+records+"\r\n");
    if (objects.probe("name,city\nAna,Oslo\nBob")!=",Lyon\nJen" ||
        objects.remaining("city,name\nOslo,Ana\nLyon,Bob\nBath")!=",Jen\nLima,Lee" ||
        !objects.remaining("Ana,Oslo\nBob;Lyon\nJen").empty() ||
        !objects.remaining("Ana,Oslo\nBob,Lyon\nJen,Wrong").empty()) std::exit(1);
    const auto start=records.substr(0,records.rfind('{'));
    for (auto final : {R"({"name":"Lee","city":"Lima",})", R"({"city":"Lima","name":"Lee"})",
                       R"({"name":"Lee","name":"Lima"})", R"({"name":"Lee","city":"Lee"})",
                       R"({"name":"Lee"})", R"({"name":"Lee","city":["Lima"]})",
                       R"({"name":"Lee","city":null})", R"({"name":"Lee","city":""})",
                       R"({"name":"Lee","city":"Li\u006da"})", R"({"name":"Lee","city":"Lima "} )"})
        if (!RowForecast::json_rows(start+final+"]").empty()) std::exit(1);
    if (!RowForecast::json_rows(records+"x").empty() ||
        !RowForecast::json_rows(start+"]").empty() ||
        !RowForecast::json_rows(start.substr(0,start.size()-1)+"]").empty()) std::exit(1);
'''


def render(source):
    before = "    // Simple delimited text only. Reject uneven tables, empty fields,\n"
    names = '    const auto names=RowForecast::parse("oak\\nash\\nbirch\\nmaple\\ncedar");\n'
    edits = {
        "src/desktop/row_forecast.hpp": (before, PARSER + before),
        "src/desktop/suffix.cpp": ("            rows=RowForecast::parse(source);\n", SELECT),
        "tests/proposals.inc": (names, TESTS + names),
    }
    lines = []
    for path, (anchor, change) in sorted(edits.items()):
        old = (source/path).read_bytes().decode()
        if old.count(anchor) != 1:
            raise ValueError("Different source anchor in " + path)
        new = old.replace(anchor, change)
        lines.append(f"diff --git a/{path} b/{path}\n")
        lines.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    return "".join(lines).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("xb") as f:
        f.write(render(args.source))
