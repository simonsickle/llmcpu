// Exercise source-only row predictions against completions kept outside
// the algorithm. No model, tokenizer, or network is required.
static void check_proposals() {
    using llmcpu::RowForecast;
    using Plan=llmcpu::Splice;
    Plan::Tokens literal{12,7};
    if (Plan::extend_literal(literal,{12}) || Plan::extend_literal(literal,{12,7}) ||
        Plan::extend_literal(literal,{12,8,3}) || literal!=Plan::Tokens{12,7} ||
        !Plan::extend_literal(literal,{12,7,3}) || literal!=Plan::Tokens{12,7,3}) std::exit(1);
    literal.clear();
    if (Plan::extend_literal(literal,{}) || !Plan::extend_literal(literal,{5,4}) ||
        literal!=Plan::Tokens{5,4}) std::exit(1);
    // A flat array can supply values for reordered columns, but it
    // never determines the layout or counts uncommitted predictions.
    const std::string records=R"([{"name":"Ana","city":"Oslo"},{"name":"Bob","city":"Lyon"},)"
                              R"({"name":"Jen","city":"Bath"},{"name":"Lee","city":"Lima"}])";
    const auto objects=RowForecast::json_rows(" \n"+records+"\r\n");
    if (objects.probe("name,city\nAna,Oslo\nBob")!=",Lyon\nJen" ||
        objects.remaining("city,name\nOslo,Ana\nLyon,Bob\nBath")!=",Jen\nLima,Lee" ||
        !objects.remaining("Ana,Oslo\nBob;Lyon\nJen").empty() ||
        !objects.remaining("Ana,Oslo\nBob,Lyon\nJen,Wrong").empty()) std::exit(1);
    // A sample line after a colon must not hide the actual JSON input.
    for (std::string nl : {"\n","\r\n"}) {
        const auto sample="print(\"Oslo: Ana\")"+nl+nl+records;
        const auto prompt="Start with this line:"+nl+sample;
        Plan::View tail;
        const auto parts=Plan::sections(prompt,true,&tail);
        if (parts.second!=sample || parts!=Plan::sections(prompt,true) || tail!=records ||
            RowForecast::json_rows(tail).probe("name,city\nAna,Oslo\nBob")!=",Lyon\nJen") std::exit(1);
    }
    for (const auto & prefix : {"Items:\noak\nash","Data:\n[","Data:\n{","Example:\n```",
                                 "<document>\nStart:\nsample","Example:\n<document>"}) {
        const auto prompt=std::string(prefix)+"\n\n"+records;
        Plan::View tail="stale";
        Plan::sections(prompt,true,&tail);
        if (!tail.empty()) std::exit(1);
    }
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
    const auto names=RowForecast::parse("oak\nash\nbirch\nmaple\ncedar");
    if (names.probe("[\"oak\",\"ash")!="\",\"birch" ||
        names.probe("def get_oak(x):\r\n\treturn x['oak']\r\n\r\ndef get_ash")!=
            "(x):\r\n\treturn x['ash']\r\n\r\ndef get_birch" ||
        RowForecast::parse("name;city\nAna;Oslo\nBob;Lyon\nJen;Bath")
            .probe("name,city\nAna")!=",Oslo\nBob") std::exit(1);
    for (auto text : {"", "oak and ash", "oak, then ash", "oak, as", "soak,ash", "oak,dash",
                      "birch,oak,ash", "oak,ash!", "oak,ash,ash", "oak,ashwood"})
        if (!names.probe(text).empty()) std::exit(1);
    const auto tags=RowForecast::parse("birch\ncaf\xc3\xa9\nOslo\nmaple");
    if (!tags.probe("birch\ncaf\xc3").empty() || tags.probe("birch\ncaf\xc3\xa9")!="\nOslo" ||
        !tags.probe("birch\ncaf\xc3\xa8").empty() ||
        !RowForecast::parse("a,a\nb,b\nc,c\nd,d").probe("a\nb").empty() ||
        !names.probe("oak\n"+std::string(1025,'a')+"\nash").empty()) std::exit(1);
    // A one-shot trial never becomes evidence or overwrites the full plan.
    for (size_t limit : {0,1,7,15,31,511}) {
        Plan t;
        t.trial.assign(24,11);
        t.rows=names;
        if (t.propose({1,2},3,6,limit).size()!=std::min<size_t>(15,limit) ||
            !t.propose({1,2,3},99,6,limit).empty() || t.learned_at || !t.candidate.empty() ||
            !t.rows.remaining("oak,ash!birch").empty()) std::exit(1);
    }
    const std::string code="get_oak(\"oak\")\nget_ash(\"ash\")\nget_birch(\"birch\")\nget_maple(\"maple\")\nget_cedar(\"cedar";
    for (size_t n=code.find("birch")+5; n<=code.size(); ++n) {
        if (names.remaining(code.substr(0,n))!=code.substr(n)) std::exit(1);
    }
    // Extract names only. All code, tabs and blank lines come from the
    // model, including the prefix of each declaration after the first.
    const auto [command,source]=Plan::sections("Repeat for these fields:\r\n```python\r\nclass Row:\r\n"
        "    oak: str\r\n    ash: int\r\n    birch: str\r\n    maple: str\r\n    cedar: int\r\n```",true);
    if (!Plan::copy_request(command)) std::exit(1);
    const auto fields=RowForecast::parse(source);
    std::string getters;
    for (std::string key : {"oak","ash","birch","maple","cedar"}) {
        if (!getters.empty()) getters+="\"]\r\n\r\n";
        getters+="def read_"+key+"(obj):\r\n\treturn obj[\""+key;
    }
    for (size_t n=getters.find("birch")+5; n<=getters.size(); ++n)
        if (fields.remaining(getters.substr(0,n))!=getters.substr(n)) std::exit(1);
    getters.replace(getters.find('\t'),1,"    ");
    if (!fields.remaining(getters.substr(0,getters.find("birch")+5)).empty()) std::exit(1);
    for (auto list : {"- oak\n- ash\n- birch\n- maple",
                      "interface T {\n oak: string;\n ash: string;\n birch: number;\n maple: string;\n}",
                      "{\n  \"oak\": 2,\n  \"ash\": 4,\n  \"birch\": 5,\n  \"maple\": 1\n}"})
        if (RowForecast::parse(list).remaining("oak; ash; birch")!="; maple") std::exit(1);
    for (auto list : {"- oak\n- ash\n* birch\n- maple", " oak: str\n ash: str\n  birch: str\n maple: str"})
        if (!RowForecast::parse(list).remaining("oak; ash; birch").empty()) std::exit(1);
    if (Plan::sections("Fields\n```text\na\nb\nc\nd\n```",true).second!="```text\na\nb\nc\nd\n```" ||
        !Plan::sections("Fields:\na\nb\nc\nd").second.empty() ||
        Plan::edit("Rename oak to beech.\n\noak: str\nash: int\nbirch: str\nmaple: int")!=
            "beech: str\nash: int\nbirch: str\nmaple: int") std::exit(1);
    if (RowForecast::parse("oak:1;red\nash:2;green\nbirch:3;blue\nmaple:4;orange")
            .remaining("red,green,blue")!=",orange" ||
        !RowForecast::parse(std::string("a\nb\nc\nd\0e",9)).empty()) std::exit(1);
    const auto csv=RowForecast::parse("user,zip\r\nAli,5001\r\nAna,60\r\nBob,17\r\nDrew,4\r\nEve,27\r\n");
    const std::string response="Here:\n<5001> Ali\n<60> Ana\n<17> Bob\n<4> Drew\n<27> Eve";
    for (size_t n=response.find("17")+2; n<=response.size(); ++n) {
        if (csv.remaining(response.substr(0,n))!=response.substr(n)) std::exit(1);
    }
    if (RowForecast::parse("oak,ash,birch,maple,cedar").remaining(
            "[\"oak\", \"ash\", \"birch")!="\", \"maple\", \"cedar") std::exit(1);
    const auto cities=RowForecast::parse("Auckland\nBern\nCairo\nMalm\xc3\xb6\nOslo");
    if (cities.remaining("Auckland; Bern; Cairo; Malm\xc3")!="\xb6; Oslo" ||
        cities.remaining("Auckland; Bern; Cairo; Malm\xc3\xb6")!="; Oslo") std::exit(1);
    // Only two matching records, a change of delimiter, a partial field,
    // a changed output or an ambiguous field should decline a long draft.
    for (auto text : {"oak::ash", "oak::ash--birch", "oak::ash::bir",
                      "oak::ash::birch!!", "soak::ash::birch", "oak::cedar::birch"})
        if (!names.remaining(text).empty()) std::exit(1);
    if (!RowForecast::parse("a,a\nb,b\nc,c\nd,d").remaining("a b c").empty()) std::exit(1);
    for (auto raw : {"", "a,b,c", "one\n\ntwo\nthree\nfour", "a,b\nx,y\nu,v\nw", "a,b,,c"})
        if (!RowForecast::parse(raw).empty()) std::exit(1);
    if (!RowForecast::parse(std::string(262145,'z')).empty() ||
        !names.remaining(std::string(16385,'x')).empty()) std::exit(1);
    // A failed guess is absent from the committed IDs. It cannot serve
    // as evidence for a larger first block or an ambiguous realignment.
    Plan plan;
    plan.prefix=2;
    plan.learned_at=24;
    for (int i=0; i<600; ++i) plan.candidate.push_back(i);
    Plan::Tokens ids={13,19};
    for (int i=0; i<23; ++i) ids.push_back(i);
    if (plan.propose(ids,23,6,127).size()!=31 || !plan.propose(ids,99,6,127).empty()) std::exit(1);
    for (int i=23; i<39; ++i) ids.push_back(i);
    for (size_t limit : {0,1,7,31,127,511})
        if (plan.propose(ids,39,6,limit).size()!=limit) std::exit(1);
    // Joining equal bytes works with more, fewer or the same token count.
    // A prefix of a piece, a different byte and an EOG-like ID all fail.
    auto append=[](int id,std::string & text) {
        const char * pieces[]={"prefix",",M","ad",",","Mad",",Mad","next","\xc3","\xa9","\xc3\xa9","\xa8"};
        if (id<0 || id>=11) return false;
        text+=pieces[id];
        return true;
    };
    plan.learned_at=1;
    plan.candidate={0,1,2,6};
    const auto unchanged=plan.candidate;
    for (int id : {3,4,-1})
        if (plan.realign({10,11,0},id,append) || plan.candidate!=unchanged) std::exit(1);
    if (!plan.realign({10,11,0,3},4,append) || plan.candidate!=Plan::Tokens{0,3,4,6} ||
        !plan.realign({10,11,0},5,append) || plan.candidate!=Plan::Tokens{0,5,6} ||
        !plan.realign({10,11,0,1},2,append) || plan.candidate!=unchanged) std::exit(1);
    plan.candidate={0,9,6};
    if (plan.realign({10,11,0},7,append) || plan.realign({10,11,0,7},10,append) ||
        plan.candidate!=Plan::Tokens{0,9,6} || !plan.realign({10,11,0,7},8,append) ||
        plan.candidate!=Plan::Tokens{0,7,8,6}) std::exit(1);
    if (!Plan::copy_request("Please repeat exactly.") || Plan::copy_request("a copyright notice")) std::exit(1);
    // Local rejoining requires an earlier verified copy. An unmatched
    // opener or an unrelated two-token suffix is insufficient.
    Plan copy;
    copy.prefix=2;
    copy.copy.enabled=true;
    for (int i=0; i<96; ++i) copy.candidate.push_back(i);
    if (!copy.propose({99,99,111,112,113,114,13},14,6,127).empty() ||
        copy.fallback_limit(7,127)!=127) std::exit(1);
    Plan::Tokens past={99,99,0};
    if (copy.propose(past,1,6,127).size()!=15) std::exit(1);
    auto clean=copy;
    auto exact=past;
    for (int i=1; i<=16; ++i) exact.push_back(i);
    if (clean.propose(exact,17,6,127).size()!=78) std::exit(1);
    for (int i=1; i<=9; ++i) past.push_back(i);
    for (int id : {111,112,13}) {
        if (!copy.propose(past,id,6,127).empty() || copy.fallback_limit(past.size(),127)!=0)
            std::exit(1);
        past.push_back(id);
    }
    auto ambiguous=copy;
    ambiguous.candidate[19]=13;
    ambiguous.candidate[20]=14;
    if (!ambiguous.propose(past,14,6,127).empty()) std::exit(1);
    auto expired=copy;
    const Plan::Tokens unrelated(40,777);
    if (!expired.propose(unrelated,777,6,127).empty() || expired.fallback_limit(40,127)!=127)
        std::exit(1);
    auto narrow=copy;
    if (narrow.propose(past,14,6,1)!=Plan::Tokens{15} ||
        copy.propose(past,14,6,127)!=Plan::Tokens{15,16,17,18,19,20,21}) std::exit(1);
    for (int i=14; i<=30; ++i) past.push_back(i);
    if (copy.propose(past,31,6,127).size()<=7) std::exit(1);
    std::puts("List and table predictions, partial records, ambiguity and rejected anchors passed.");
}
