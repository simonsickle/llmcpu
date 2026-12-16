"""Derive a parameterized probe from the exact two-process driver. No changes to the kernels."""
from hashlib import sha256
from pathlib import Path
import sys

PARENT="a352c0c591ae371f6709408e52fcd1ce6377d0f7152bc2d009e36826efb3b794"


def make(raw):
    if sha256(raw).hexdigest()!=PARENT:
        raise ValueError("Expected the measured direct.cpp")
    source=raw.decode()

    def replace(a,b):
        nonlocal source
        if source.count(a)!=1:
            raise ValueError("Wrong parent location "+a)
        source=source.replace(a,b)

    replace("constexpr int steps=16, width=151936, threads=3, context=4096;",
            """constexpr int steps=16, width=151936, context=4096;
int threads=0,cpu_mask=0,rotation=0;""")
    replace("        for (int cpu:{0,2,4}) if (CPU_ISSET(cpu,&mask)) seen|=1<<cpu;",
            """        for (int cpu=0;cpu<=4;++cpu) if (CPU_ISSET(cpu,&mask)) seen|=1<<cpu;""")
    replace("need(seen==0x15,", "need(seen==cpu_mask,")
    replace("trial(pair,first[pair]^mode,mode,seed,false);",
            """const int shift=rotation+(n==3584?4:n==517?6:0);
            trial(pair,first[(pair+shift)%8]^mode,mode,seed,false);""")
    replace('need((small || !std::strcmp(argv[2],"qwen3-4b")) &&', 'need(small &&')
    replace('''    const int selected=std::atoi(argv[6]);
    need(!selected || std::find(std::begin(lengths),std::end(lengths),selected)!=std::end(lengths),"length");''',
            '''    need(!std::strcmp(argv[6],"0"),"only the calibrated lengths");
    const bool short_control=flag("KVMULTI_SHORT","1");
    need(short_control || flag("KVMULTI_SHORT","0"),"short control setting");
    if (flag("KVMULTI_CPUS","0")) {
        threads=1; cpu_mask=0x01; rotation=0;
    } else if (flag("KVMULTI_CPUS","0,2")) {
        threads=2; cpu_mask=0x05; rotation=2;
    } else if (flag("KVMULTI_CPUS","0,2,3,4")) {
        threads=4; cpu_mask=0x1d; rotation=4;
    } else {
        need(false,"unverified CPU topology");
    }''')
    replace('''    need(!sched_getaffinity(0,sizeof(mask),&mask) && CPU_COUNT(&mask)==threads &&
         CPU_ISSET(0,&mask) && CPU_ISSET(2,&mask) && CPU_ISSET(4,&mask),"taskset");''',
            '''    need(!sched_getaffinity(0,sizeof(mask),&mask) && CPU_COUNT(&mask)==threads,"thread count");
    for (int i=0;i<=4;++i)
        need((CPU_ISSET(i,&mask)!=0)==((cpu_mask&(1<<i))!=0),"worker placement");''')
    replace("for (int c:{0,2,4}) opts.cpumask[c]=true;",
            "for (int c=0;c<=4;++c) opts.cpumask[c]=(cpu_mask&(1<<c))!=0;")
    replace("ids.resize(selected?selected:lengths[2]);","ids.resize(lengths[2]);")
    replace(r'<<",\"tokens\":";',r'<<",\"threads\":"<<threads<<",\"mask\":"<<cpu_mask<<",\"tokens\":";')
    replace("if (!selected || selected==n) probe.run(n);","if (n!=517 || short_control) probe.run(n);")
    return source.encode()


if __name__=="__main__":
    sys.stdout.buffer.write(make(Path(sys.argv[1]).read_bytes()))
