"""Generate five-entry probes in a fresh folder. Preserve every published four-entry study."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

ROOT=Path("results/desktop/avx512")
PRIOR=ROOT/"prompt-attention/windows"
MAX=ROOT/"prompt-attention/reductions/max"


def hash_bytes(data):
    return sha256(data).hexdigest()


def once(body,old,new):
    if body.count(old)!=1:
        raise ValueError("Expected one occurrence of "+repr(old))
    return body.replace(old,new)


def fetch(path,digest):
    data=path.read_bytes()
    if hash_bytes(data)!=digest:
        raise ValueError(f"Unexpected {path}")
    return data.decode()


def inputs():
    old=ROOT/"windows-paired/probe/objects.py"
    orig="c6ec7d9ea53beb420ad2190478a6cefda00766a71230dad9370897528e452bb7"
    reader=once(fetch(old,orig),"len(set(symbols.values()))==4","len(set(symbols.values()))==len(NAMES)")
    parser=fetch(PRIOR/"probe/objects.py","a85aa59cf015a7a441c10a2b0afbbee3aac08ad1df48497773a196a79b7c0106")
    parser=once(parser,"all four Windows prompt","all five Windows prompt")
    parser=once(parser,"four externally visible","five externally visible")
    parser=once(parser,f'PRIOR = Path("{old.as_posix()}")','PRIOR = Path("reader.py")')
    parser=once(parser,"ROOT = next(parent for parent in HERE.parents if (parent/PRIOR).is_file())","ROOT = HERE")
    parser=once(parser,orig,hash_bytes(reader.encode()))
    parser=once(parser,'("scores", "values", "pack", "classify")',
                '("scores", "values", "pack", "classify", "maxima")')
    consumer=fetch(PRIOR/"verify-consumer.py","b2355df8b484fc8808d9ce21379f6f6923e221f6b79859d4357988fcc0828cc7")
    consumer=once(consumer,'("scores", "values", "classify", "pack")',
                  '("scores", "values", "classify", "pack", "maxima")')
    probe=fetch(PRIOR/"probe/probe.cpp","f83b2fed87f73ccb3adc8f0048c1b356e8830f9112d2b2c40ad8254789c4171c")
    probe=once(probe,'    std::puts("PASS four Windows register checks,',
               '''    // One tile entirely takes the fallback. The other writes all 64 maxima.
    test(llmcpu_fa512_maxima, uintptr_t(z), uintptr_t(x), 64, 0x7fffffff);
    for (int i=0; i<4096; ++i) x[i]=i%2 ? -2.f : 1.f;
    test(llmcpu_fa512_maxima, uintptr_t(z), uintptr_t(x), 64, 0x7fffffff);
    for (int i=0; i<64; ++i) require(z[i]==1.f, "guarded maximum", i);
    std::puts("PASS six Windows register checks on five entries,''')
    runner=fetch(PRIOR/"probe/run.sh","b34d420d94364c43d6281729d60149fd7ed203af49b7bee1f97ebc3d73ffa6a6")
    runner=once(runner,"fa512_math.inc}","fa512_math.inc,fa512_max.inc}")
    runner=once(runner,str(old),'\"$d/reader.py\"')
    frame=fetch(PRIOR/"probe/registers.S","71ea97644f3fa2f293ee9976c309019ac5334fe33a4afcaf73be2dbe8fcdb560")
    direct=fetch(MAX/"maximum.cpp","ef80113472198f2cfa55cf86f7795f9221044067bb227c459d1f50e6d5859b1d")
    test=fetch(MAX/"maximum.sh","845256b8b58c8315724005f2a17063a342ff0ae619c924de18d99832f511e948")
    test=once(test,"out=$3","out=$3\nobj=$4")
    test=once(test,'sha256sum "$d/maximum.cpp"','sha256sum "$obj" "$d/maximum.cpp"')
    test=once(test,"-march=x86-64-v3","-march=x86-64-v3 -maccumulate-outgoing-args "
              "-DLLMCPU_FA512_MS_ABI=1 -DLLMCPU_FA512_EXTERNAL=1")
    test=once(test,'    -Wl,-z,noexecstack ','    "$obj" -Wl,-z,noexecstack ')
    return {"reader.py":reader,"objects.py":parser,"consumer.py":consumer,"probe.cpp":probe,
            "run.sh":runner,"registers.S":frame,"maximum.cpp":direct,"maximum.sh":test}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    files=inputs()
    args.output.mkdir()
    for key,body in files.items():
        with (args.output/key).open("xb") as f:
            f.write(body.encode())
    print("PASS generated five-entry checks",len(files))
