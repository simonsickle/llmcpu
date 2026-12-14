// Independent scalar recurrence, including the upper and lower exits.
static void check_range_forecast() {
    if (llmcpu_advance8(0,nullptr,nullptr)) std::exit(1);
    std::mt19937 rng(198453);
    unsigned valid=0, rejected=0;
    for (int t=0; t<4000; ++t) {
        const int n=1+rng()%120;
        int32_t seeds[24];
        for (int k=0; k<8; ++k) {
            const int a=1000+rng()%998000, d=int(rng()%1001)-500, s=int(rng()%51)-25;
            seeds[k]=a;
            seeds[8+k]=std::clamp(a+d,0,999999);
            seeds[16+k]=std::clamp(a+2*d+s,0,999999);
        }
        if (t%7==0) {
            const int end=t%2 ? 999999 : 0;
            seeds[0]=seeds[8]=end+(end ? -1 : 1);
            seeds[16]=end;
        }
        std::vector<int32_t> out(n*8+2,-9);
        const int ok=llmcpu_advance8(n,out.data()+1,seeds);
        bool expected=true;
        for (int j=1; j<=n; ++j) for (int k=0; k<8; ++k) {
            const int64_t a=seeds[k],b=seeds[k+8],c=seeds[k+16];
            const int64_t next=c+j*(c-b)+j*(j+1)/2*(c-2*b+a);
            if (next<0 || next>999999) expected=false;
            if (ok && next!=out[1+(j-1)*8+k]) std::exit(1);
        }
        if (ok!=int(expected) || out.front()!=-9 || out.back()!=-9) std::exit(1);
        ok ? ++valid : ++rejected;
    }
    using F=llmcpu::RangeForecast;
    auto forecast=[](const std::string & input, const std::string & expected) {
        const auto output=F::predict(input);
        if (output!=expected) {
            std::fprintf(stderr,"Forecast mismatch for %s, got [%s], expected [%s]\n",
                         input.c_str(),output.c_str(),expected.c_str());
            std::exit(1);
        }
    };
    forecast("Add rows 5 through 7.\n\np01:19\np02:22\np03:25\np04:28","p05:31\np06:34\np07:37");
    forecast("Continue 8 TO 10\r\n\r\n4,16\r\n5,25\r\n6,36\r\n7,49\r\n","8,64\r\n9,81\r\n10,100");
    forecast("Count 4-2\n\n8\n7\n6\n5","4\n3\n2");
    forecast("Continue the column 99..101\n\n095\n096\n097\n098","099\n100\n101");
    forecast("Continue 5 through 6\n\n1,2\n2,4\n3,6\n4,12","");
    forecast("Continue 5 through 6\n\n1,2\n2,4\nb3,6\n4,8","");
    forecast("Continue 5 through 6\n\n2,4\n3,6\n4,8","");
    forecast("Continue 7 through 8\n\n1,2\n2,4\n3,6\n4,8","");
    forecast("Continue 5 through 6\n\n1,2\n2,4\n3,6\n4,1000000","");
    forecast("Continue 5 to 8 or 5 to 99\n\n1\n2\n3\n4","");
    forecast("Continue 5 to 999999\n\n1\n2\n3\n4","");
    forecast("Continue 5 to 9\n\n1,4\n2,3\n3,2\n4,1","");
    forecast("Continue 5 through 6\n\n1,2,3,4,5,6,7,8,9\n2,2,3,4,5,6,7,8,9\n3,2,3,4,5,6,7,8,9\n4,2,3,4,5,6,7,8,9","");
    forecast("Rows 5 to 13 but revise entry 8.\n\n1\n2\n3\n4","5\n6\n7");
    forecast("Rows 6 to 1, note 3 and 4.\n\n10\n9\n8\n7","6\n5");
    forecast("Rows 5 to 9, skip 5.\n\n1\n2\n3\n4","");
    forecast("Rows 5 to 9, use v6a.\n\n1\n2\n3\n4","5\n6\n7\n8\n9");
    forecast("Generate 5 through 9. Return the 5 new rows with 7 columns.\n\n1\n2\n3\n4","5\n6\n7\n8\n9");
    forecast("Range 10..16. Use 12 columns. EXCLUDE number 14.\n\n6\n7\n8\n9","10\n11\n12\n13");
    forecast("Range 10..16. Change the style. Give 12 columns.\n\n6\n7\n8\n9","10\n11\n12\n13\n14\n15\n16");
    auto refit=[](std::string_view request,std::string_view generated,std::string_view wanted) {
        const auto actual=F::remaining(request,generated);
        if (actual!=wanted) {
            std::fprintf(stderr,"Refit for [%s] got [%s], expected [%s]\n",std::string(generated).c_str(),
                         actual.c_str(),std::string(wanted).c_str());
            std::exit(1);
        }
    };
    refit("Rows 5 to 13, skip 8.","7,14\n9,16\n10,18\n11,20\n12,22\n13,","24");
    refit("Rows 5 to 13, skip 8.","9,16\n10,18\n11,20\n12,22\n13,2","4");
    refit("Rows 5 to 13, skip 8.","9,16\n10,18\n11,20\n12,22\n13,3","");
    refit("Rows 5 to 13, skip 8.","7,14\n9,16\n10,18\n11,20\n","");
    refit("Rows 5 to 13, skip 8.","10,18\n11,20\n12,22\n13,24\n","");
    refit("Rows 9 to 1. Change 7.","006\r\n005\r\n004\r\n003\r\n","002\r\n001");
    refit("Rows 5 through 21.","1\n2\n3\n4\n5\n6\n","7\n8\n9\n10\n11\n12\n13\n14\n15\n16\n17\n18\n19\n20\n21");
    refit("Rows 5 to 13.","1,2\n2,4\n3,6\n","");
    forecast("Next from 5 to 6.\n\ndef item_1():\n    return 2\n\ndef item_2():\n    return 4\n\n"
             "def item_3():\n    return 6\n\ndef item_4():\n    return 8\n",
             "def item_5():\n    return 10\n\ndef item_6():\n    return 12");
    forecast("Append records 5 through 7, but change number 7.\r\n\r\n"
             "[01]\r\nvalue=1\r\n[02]\r\nvalue=4\r\n[03]\r\nvalue=9\r\n[04]\r\nvalue=16",
             "[05]\r\nvalue=25\r\n[06]\r\nvalue=36");
    forecast("Items 5 through 6.\n\n  - id: 1\n    ok: true\n  - id: 2\n    ok: true\n"
             "  - id: 3\n    ok: true\n  - id: 4\n    ok: true",
             "  - id: 5\n    ok: true\n  - id: 6\n    ok: true");
    forecast("Items 5 through 6.\n\ni1\nf\n\ni2\nf\ni3\nf\n\ni4\nf","");
    forecast("Items 5 through 6.\n\ni1\nf\ni2\nf\ni3\nf\ni4\nx","");
    forecast("Items 5 through 6.\n\ni1\nf\ni2\nf\ni3\nf\ni4","");
    forecast("Items 5 through 6.\n\ni1\nf\n\ni2\nf\n\ni3\nf\n\ni4\nf","i5\nf\n\ni6\nf");
    const std::string records="i1\nf\n\ni2\nf\n\ni3\nf\n\ni4\nf";
    const std::string continuation="\n\ni5\nf\n\ni6\nf";
    for (size_t n=1; n<continuation.size(); ++n) {
        refit("Items 5 through 6.",records+continuation.substr(0,n),continuation.substr(n));
        refit("Items 5 through 6.",records+continuation.substr(0,n)+"!", "");
    }
    refit("Items 5 through 6.","i1\r\nv2\r\ni2\r\nv4\r\ni3\r\nv6\r\ni4\r\nv8\r\ni5\r\nv1","0\r\ni6\r\nv12");
    for (int stride=1; stride<=F::max_lines; ++stride) {
        for (int width=1; width<=stride; ++width) {
            const std::string gap(stride-width+1,'\n');
            std::string sample,expected;
            for (int i=1; i<=10; ++i) {
                std::string record="key-"+std::to_string(i);
                for (int j=1; j<width; ++j) record+="\n  value";
                std::string & dest=i<=4 ? sample : expected;
                if (!dest.empty()) dest+=gap;
                dest+=record;
            }
            forecast("Items 5 through 10.\n\n"+sample,expected);
            const auto next=gap+expected;
            for (size_t n=1; n<next.size(); ++n)
                refit("Items 5 through 10.",sample+next.substr(0,n),next.substr(n));
        }
    }
    if (!valid || !rejected) std::exit(1);
    std::printf("AVX2 range forecasts passed, %u within range and %u rejected.\n",valid,rejected);
}
