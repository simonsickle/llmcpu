"""Generate six-entry checks in a fresh directory using the five-entry experiment's adapters."""
from argparse import ArgumentParser
from pathlib import Path
from runpy import run_path
from struct import pack, unpack

base=run_path(str(Path("results/desktop/avx512/prompt-attention/reductions/windows/max/checks.py")))
once,fetch=base["once"],base["fetch"]
SOFT=base["MAX"].parent/"softmax"


def constants():
    terms="0x1.8p23 0x1.715476p+0 0x1.7f7d1cp-20 0x1.62e4p-1 0x1.0e4020p-7 0x1.573e2ep-5 0x1.555e66p-3 0x1.fffdb6p-2 0x1.ffffecp-1"
    bits=[unpack("<I",pack("<f",float.fromhex(x)))[0] for x in terms.split()]
    words=[0,4,8,12,2,6,10,14]+[0]*8+bits+[0x3f800000,0x42ac0000,0x7fffffff,0x5555]
    return ",".join(f"0x{x:08x}u" for x in words)


def inputs():
    files=base["inputs"]()
    for key in ("objects.py","consumer.py"):
        files[key]=once(files[key],', "maxima")',', "maxima", "softmax")')
    files["objects.py"]=files["objects.py"].replace("all five Windows prompt","all six Windows prompt").replace(
        "five externally visible","six externally visible")
    files["run.sh"]=once(files["run.sh"],"fa512_max.inc}","fa512_max.inc,fa512_softmax.inc}")
    files["probe.cpp"]=once(files["probe.cpp"],'    std::puts("PASS six Windows register checks on five entries,',
        '''    const uint32_t words[]={'''+constants()+'''};
    static_assert(sizeof words==sizeof llmcpu_fa512_terms);
    require(!std::memcmp(words,&llmcpu_fa512_terms,sizeof words),"softmax FP32 constants");
    double denom=-1.;
    for (int i=0; i<64; ++i) x[i]=1.f;
    test(llmcpu_fa512_softmax, uintptr_t(x), 0x3f800000, uintptr_t(&denom), uintptr_t(&llmcpu_fa512_terms));
    require(denom==64.,"guarded softmax");
    x[0]=100.f;
    denom=-1.;
    test(llmcpu_fa512_softmax, uintptr_t(x), 0x3f800000, uintptr_t(&denom), uintptr_t(&llmcpu_fa512_terms));
    require(denom==-1. && x[0]==100.f,"guarded softmax fallback");
    std::puts("PASS eight Windows register checks on six entries,''')
    body=fetch(SOFT/"probe.cpp","4e5746a1013c6ab26fd9a8d72f57c51110254de12b261e473b0ff74873bf573a")
    body=once(body,"static unsigned comparisons;","static unsigned comparisons, accepted, rejected;")
    body=once(body,"    std::memcpy(b,a,sizeof(a));",'''    std::memcpy(b,a,sizeof(a));
    alignas(64) float c[96];
    std::memcpy(c,a,sizeof(a));
    _mm_setcsr(env);
    int expected=1;
    for (int k=0; k<64; ++k) {
        const auto lane=_mm_sub_ss(_mm_set_ss(src[k]),_mm_set_ss(maximum));
        const auto u=unsigned(_mm_cvtsi128_si32(_mm_castps_si128(lane)));
        expected&=int((u&0x7fffffffu)<=0x42ac0000u);
    }
    uint32_t bits;
    std::memcpy(&bits,&maximum,sizeof bits);
    _mm_setcsr(env);
    double sum_c=-17.25;
    const int result=llmcpu_fa512_softmax(c+start,bits,&sum_c,&llmcpu_fa512_terms);
    const unsigned state_c=_mm_getcsr();
    require(result==expected,"softmax leaf status");
    if (!result) {
        ++rejected;
        require(!std::memcmp(c,a,sizeof(a)) && sum_c==-17.25,"fallback wrote data");
    } else ++accepted;''')
    body=once(body,"    const unsigned state_a=_mm_getcsr();",'''    const unsigned state_a=_mm_getcsr();
    if (result) require(!std::memcmp(c,a,sizeof(a)) && !std::memcmp(&sum_a,&sum_c,sizeof(sum_c))
                         && state_a==state_c,"accepted leaf result");''')
    body=once(body,"    _mm_setcsr(old);",r'''    _mm_setcsr(old);
    require(accepted && rejected && accepted+rejected==comparisons,"leaf counts");
    std::printf("PASS softmax ABI leaf %u accepted, %u unchanged on fallback\n",accepted,rejected);''')
    files["softmax.cpp"]=body
    test=fetch(SOFT/"softmax.sh","df4138d3842c96577afcb24d59c63be2eed0ccf5fbee71bbca7198f19d9831a4")
    test=test.replace("$d/probe.cpp","$d/softmax.cpp")
    test=once(test,"out=$3","out=$3\nobj=$4")
    test=once(test,'sha256sum "$d/softmax.cpp"','sha256sum "$obj" "$d/softmax.cpp"')
    test=once(test,"-march=x86-64-v3","-march=x86-64-v3 -maccumulate-outgoing-args "
              "-DLLMCPU_FA512_MS_ABI=1 -DLLMCPU_FA512_EXTERNAL=1")
    test=once(test,'    -Wl,-z,noexecstack ','    "$obj" -Wl,-z,noexecstack ')
    files["softmax.sh"]=test
    return files


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    files=inputs()
    args.output.mkdir()
    for key,body in files.items():
        with (args.output/key).open("xb") as f:
            f.write(body.encode())
    print("PASS generated six-entry checks",len(files))
