"""Audit the Q4_K traversal, oracle checks and six-way paired trial."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from math import prod
from pathlib import Path
import re
from statistics import geometric_mean, median
import subprocess as sp
from tarfile import open as tar_open

HERE = Path(__file__).resolve().parent
BASE = "5ac4d89ba567576132498cd715f28df8bd71fbcc672a9775ea2f351d939189d1"
PRIOR = "154e3d285528ed4e0b5bfb033b830f93ccb98f902b7cf31a4db0dd5e5958a8a7"
ROOT = "results/desktop/avx512/q4-decode/two/"
SOURCES = "45b09926422cd5ccd85ec11df9fdd3403a2dd764073713d5c874f9cb03da74f6"
DUAL = "03facdb6bc927f95ea020ae995a06eab775c021e466c0dd267607e54e2cf2043"
ORACLE = "d9bf338c7b238404976da87725cf0b1ea439c8dd1442677e2f62db085a2d1905"
WIDTHS = (1024,1536,2560,3072,8960,9728)
ARMS = ("x1","dual","split","t0_2","t1_4","t1_6")
INPUTS = ("build.sh","run.sh","dual.inc","split.inc","check.cpp","bench.cpp","sources.sha256","capture.py")
TOOLS = (*INPUTS,"test_capture.py","README.md")
RAW = ("guard.log","touch-guard.log","check.log","touch.log","timings.tsv")
PRODUCTS = ("variants.S","variants.o","touch.o","check","check-touch","bench","bench-touch")
GUARD = b"PASS Q4_K dual traversal guarded inputs and all five score pairs\n"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def ledger(files):
    return "".join(digest(v)+"  "+k+"\n" for k,v in files.items()).encode()


def encoded(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def order(r):
    seq = [ARMS[(i+r)%6] for i in (0,1,5,2,4,3)]
    return seq if r<6 else seq[::-1]


def geometry(i):
    k = (WIDTHS+WIDTHS[-2:]+WIDTHS)[i]
    strip = 64 if 6<=i<8 else 128
    size = strip*(k//256)*144
    n = ((64<<20)+size-1)//size
    return (k,strip,n,1) if i<8 else (k,strip,1,n)


def lines(raw,n):
    rows = raw.decode("ascii").split("\n")
    need(len(rows)==n+1 and rows[-1]=="","Incomplete records")
    return rows[:-1]


def scores(raw):
    rows = lines(raw,15)
    need(rows[-1]=="PASS" and digest(("\n".join(rows[:6]+rows[8:])+"\n").encode())==ORACLE,
         "Different outputs on the twelve original shapes")
    out = []
    for i,line in enumerate(rows[:-1]):
        row = line.split("\t")
        need(row[:-1]==list(map(str,geometry(i))) and re.fullmatch("[0-9a-f]{16}",row[-1]),
             "Reference shape or digest")
        out.append(row[-1])
    # 192 half-strips and 96 full strips cover exactly the same 12,288 rows.
    need(out[7]==out[5],"Changed 9,728-column projection")
    return out


def stats(raw,checks):
    records = iter(lines(raw,1008))
    need(len(checks)==14,"Missing reference digests")
    result = {arm:[] for arm in ARMS[1:]}
    for i,code in enumerate(checks):
        k,strip,strips,passes = geometry(i)
        ticks = {a:[] for a in ARMS}
        for r in range(12):
            for j,arm in enumerate(order(r)):
                fields = next(records).split("\t")
                prefix = list(map(str,(*geometry(i),r,j,arm)))
                need(fields[:-2]==prefix and re.fullmatch("[1-9][0-9]{0,18}",fields[-2])
                     and int(fields[-2])<2**63 and fields[-1]==code,"Invalid interval "+"/".join(prefix))
                ticks[arm].append(int(fields[-2]))
        work = strip*(k//256)*144*strips*passes
        for arm,rows in result.items():
            def ratios(base):
                return [Fraction(x,y) for x,y in zip(ticks[base],ticks[arm],strict=True)]
            paired = ratios("x1")
            early = [order(r).index("x1")<order(r).index(arm) for r in range(12)]
            need(sum(early)==6,"Order imbalance")
            def split(first):
                return median(v for v,e in zip(paired,early,strict=True) if e==first)
            control = "x1" if arm=="dual" else "dual" if arm=="split" else "split"
            rows.append(dict(a=work/median(ticks["x1"]),b=work/median(ticks[arm]),paired=median(paired),
                             wins=sum(v>1 for v in paired),ab=split(True),ba=split(False),
                             relative=median(ratios(control))))
    return result


def aggregate(rows):
    need(len(rows)==14,"Incomplete comparison")
    # Exact medians and products keep the strict boundaries independent
    # of display rounding. Only the first six cases contribute wins.
    series = [[r[k] for r in rows[:6]] for k in ("paired","ab","ba")]
    wins = sum(r["wins"] for r in rows[:6])
    floor = min(r["paired"] for r in rows)
    passed = (wins>=48 and floor>=Fraction(97,100) and
              all(prod(values)>Fraction(limit,100)**6 for values,limit in zip(series,(106,102,102),strict=True)))
    return (*map(geometric_mean,series),wins,float(floor),passed)


def report(cases,r):
    out = ["# Four weight streams for two Q4_K inputs","",
           "[Method](README.md) · [Clocks](timings.tsv) · [Build](receipt.json) · [Scores](check.log)","",
           f"One Linux worker on {r['processor']}, logical CPU {r['cpu']}. "
           "Ratios above one favor the listed kernel. The six original streaming cases decide the mean, "
           "win count and order checks. The minimum covers all fourteen cases.","",
           "| Kernel vs x1 | Stream mean | Wins | x1 first | Kernel first | Minimum | Model trial |",
           "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for arm,rows in cases.items():
        m,ab,ba,wins,floor,passed = aggregate(rows)
        status = "Control" if arm=="dual" else "Yes" if passed else "No"
        out.append(f"| {arm} | {m:.4f}× | {wins}/72 | {ab:.4f}× | {ba:.4f}× | {floor:.4f}× | {status} |")
    out += ["","## Changes in traversal and prefetch","",
            "The denominator is the kernel on the right. These geometric means use directly paired timings "
            "for each comparison. The two 64-row streams and the six repeated strips are separate controls.","",
            "| Comparison | Six streams | Two 64-row streams | Six repeats |",
            "| --- | ---: | ---: | ---: |"]
    for arm,rows in cases.items():
        control = "x1" if arm=="dual" else "dual" if arm=="split" else "split"
        group = lambda sample: geometric_mean(d["relative"] for d in sample)
        out.append(f"| {control} / {arm} | {group(rows[:6]):.4f}× | {group(rows[6:8]):.4f}× | "
                   f"{group(rows[8:]):.4f}× |")
    out += ["","## Individual cases","",
            "Logical weight rates divide weight bytes by the median duration. Each paired column "
            "uses twelve x1/kernel ratios. Each order column uses six.",""]
    for label,index in (("Streaming",range(6)),("Shorter strips",range(6,8)),("Repeated strips",range(8,14))):
        out += ["### "+label,"",
                "| Width | Rows | Kernel | x1 GB/s | Kernel GB/s | Paired | Wins | x1 first | Kernel first |",
                "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for i in index:
            k,strip,_,_ = geometry(i)
            for arm,rows in cases.items():
                row = rows[i]
                out.append(f"| {k:,} | {strip} | {arm} | {row['a']:.2f} | {row['b']:.2f} | "
                           f"{float(row['paired']):.4f}× | {row['wins']}/12 | "
                           f"{float(row['ab']):.4f}× | {float(row['ba']):.4f}× |")
        out.append("")
    return "\n".join(out).encode()


def history(manifest):
    need(digest(manifest)==SOURCES,"Unexpected source ledger")
    def archive(rev,keys):
        raw = sp.check_output(["git","archive",rev,*keys])
        with tar_open(fileobj=BytesIO(raw)) as tree:
            return {k:tree.extractfile(k).read() for k in keys}
    keys = [line.split("  ")[1] for line in manifest.decode().splitlines()]
    files = archive(BASE,keys)
    need(ledger(files)==manifest,"Historical source changed")
    pins = {ROOT+"dual.inc":DUAL,ROOT+"check.log":ORACLE,ROOT+"sources.sha256":SOURCES}
    old = archive(PRIOR,list(pins))
    need({k:digest(v) for k,v in old.items()}==pins,"Different original experiment")
    main = files["src/desktop/kquants_vl.S"]
    anchor = b'#include "q4rows_512.inc"\n'
    need(main.count(anchor)==1,"Assembly insertion point")
    return main.replace(anchor,anchor+b'#include "dual.inc"\n#include "split.inc"\n') + \
           b'.comm ggml_table_f32_f16,262144,64\n'


def assembly(path,names):
    """Read the instructions and all referenced 64-byte tables from each ELF."""
    def dump(*args):
        return sp.check_output(["objdump",*args,path],text=True).splitlines()
    parts, = [s.split() for s in dump("-h") if " .rodata " in s]
    size,vma,_,offset = (int(x,16) for x in parts[2:6])
    raw = path.read_bytes()
    need(raw[:6]==b"\x7fELF\x02\x01" and raw[18:20]==b"\x3e\0","Expected x86-64 ELF")
    obj = raw[16:18]==b"\1\0"
    tables = raw[offset:offset+size]
    relocs = {}
    if obj:
        for s in dump("-r","-j",".text"):
            if re.match("[0-9a-f]+ ",s):
                pos,kind,ref = s.split()
                relocs[int(pos,16)] = (kind,ref)
    result = {}
    for name in names:
        lines = dump("-dw","-Mintel","--disassemble="+name)
        first, = [int(s.split()[0],16) for s in lines if s.endswith(" <"+name+">:")]
        body,constants = bytearray(),bytearray()
        used,ops = set(),[]
        for line in lines:
            if not re.match(r"\s*[0-9a-f]+:\t",line):
                continue
            addr,data,op = line.split("\t")
            need(int(addr[:-1],16)==first+len(body),"Discontinuous "+name)
            ops.append((first+len(body)," ".join(op.split("#")[0].split())))
            code = bytes.fromhex(data)
            if "[rip" in op:
                need("ZMMWORD PTR" in op and len(code)==10,"Unexpected table reference")
                pos = first+len(body)+len(code)-4
                if obj:
                    kind,ref = relocs[pos]
                    need(kind=="R_X86_64_PC32" and ref.startswith(".rodata+") and code[-4:]==bytes(4),
                         "Unexpected relocation")
                    target = int(ref[7:],16)+4
                else:
                    target = pos+4+int.from_bytes(code[-4:],"little",signed=True)-vma
                need(0<=target<=size-64 and (vma+target)%64==0,"Table address")
                constants.extend(tables[target:target+64])
                code = code[:-4]+bytes(4)
                used.add(pos)
            body.extend(code)
        if obj:
            need({p for p in relocs if first<=p<first+len(body)}==used,"Unexpected relocation in "+name)
        need(body.endswith(b"\xc3") and constants,"Incomplete "+name)
        result[name] = (digest(body),digest(constants),ops)
    return result


ORIGINAL = ("llmcpu_q4rows_pack2","llmcpu_q4rows_2","llmcpu_q4dual_512")
EXTRA = tuple("llmcpu_q4dual_"+arm for arm in ARMS[2:])
# Normalized instruction bytes and the concatenated 64-byte lookup tables
# from the earlier archived variants.o (before adding any split traversal).
PINNED = {
    ORIGINAL[0]:("f5310b0366a9dba5ff1067cca97e48511cad9fa7544fb1bb76589b6b1322b4d6",
                 "4790faa650278c3cc725ba6ea4bd66801cc931a0f186185e74641f64ecd0fdc1"),
    ORIGINAL[1]:("d7478e50ac3cd8b13e229df0abef025d44154931349fd358a33baf3c431bffb9",
                 "867e7b149d98cf4062167e1e0808825ba022bcbec7ca4c45ff034ab5c5bbcf42"),
    ORIGINAL[2]:("a4eb0cea6cb80292895e169cbc762cfce7388f8a426320fdee62b42ad11a26ac",
                 "277a64c2cedf534fb7f7aad256da1ec5291e235c4e2ff221175c3a0f3975d60d"),
}
FULL = "8d6ebb110390e7117764d16f72f5ed00b85c999d572dcae14713720160938d85"


def traversal(code,touch):
    """Reconstruct every split instruction from the original arithmetic and expected addresses."""
    def sequence(key):
        return [(addr,re.sub(r"\[rip[+-]0x\w+\]","[rip]",op.split(" <")[0])) for addr,op in code[key][2]
                if "nop" not in op and op!="xchg ax,ax"]

    need(all(code[k][:2]==expected for k,expected in PINNED.items()),"Different original kernels")
    base = [op for _,op in sequence(ORIGINAL[2])]
    group = "vxorps zmm0,zmm0,zmm0"
    header = "vmovdqu xmm6,XMMWORD PTR [r8]"
    start = base[:base.index("mov ecx,ecx")]+["kmovd k3,r10d","mov ecx,ecx","shr r10d,0x2",
            "imul r10,rcx","imul r10,r10,0x90"]+base[base.index("imul rcx,rcx,0x2c0"):base.index(group)]
    setup = base[base.index(group):base.index(header)]
    loop = base[base.index(header):base.index("add rcx,0x2c0")+1]
    reduce = base[base.index("vshuff32x4 zmm6,zmm0,zmm1,0x44"):base.index("vmovups XMMWORD PTR [rdx],xmm4")]
    stores = ["kmovd ecx,k3","lea rax,[rcx+rcx*2]","vextractf128 xmm5,ymm4,0x1"]
    for reg,v in (("rdx","xmm4"),("r11","xmm5")):
        stores.append(f"vmovss DWORD PTR [{reg}],{v}")
        stores.extend(f"vextractps DWORD PTR [{reg}+{offset}],{v},{i:#x}"
                      for i,offset in enumerate(("rcx*1","rcx*2","rax*1"),1))
    stores += ["add rdx,0x4","add r11,0x4","kmovd eax,k1","sub eax,0x4","kmovd k1,eax"]
    for name,arm in zip(EXTRA,ARMS[2:],strict=True):
        need(code[name][1]==PINNED[ORIGINAL[2]][1],"Different lookup tables")
        addresses,ops = zip(*sequence(name))
        target = f"{addresses[ops.index(group)]:x}"
        entry,hints,exit_ops = [],[],["jne "+target]
        if arm=="split":
            plain = target
        else:
            kind,distance = arm.split("_")
            lead = int(distance)
            entry = [f"cmp rcx,{2**64-704*lead:#x}","jg "+plain,"kmovd eax,k1","cmp eax,0x4","je "+plain]
            exit_ops = ["cmp eax,0x4","je "+plain,"jmp "+target]
            for stream in ("r8","r8+r10*1","rax","rax+r10*1"):
                for offset in (16,80):
                    address = f"[{stream}+{144*lead+offset+63*touch:#x}]"
                    hints.append("cmp BYTE PTR "+address+",0x0" if touch else "prefetch"+kind+" BYTE PTR "+address)
        body = start+entry+setup
        branch = f"jne {addresses[len(body)]:x}"
        expected = body+hints+loop+[branch]+reduce+stores+exit_ops+["vzeroupper","ret"]
        need(list(ops)==expected,"Wrong traversal, hint, fallback or store in "+name)
    return {k:v[0] for k,v in code.items()}


def verify_sites(native):
    records = {}
    for touch,names in ((False,("variants.o","check","bench")),(True,("touch.o","check-touch","bench-touch"))):
        for filename in names:
            codes = traversal(assembly(native/filename,ORIGINAL+EXTRA),touch)
            key = "touch" if touch else "normal"
            need(records.setdefault(key,codes)==codes,"Linked instructions differ in "+filename)
    return records


def capture(native,tools):
    functions = verify_sites(native)
    files = {k:(native/k).read_bytes() for k in (*PRODUCTS,*RAW,"tools","cpu","inputs.sha256")}
    for name,keys in (("native",(*PRODUCTS,*RAW[:4],"tools","inputs.sha256")),("timing",("timings.tsv","cpu"))):
        need((native/(name+".sha256")).read_bytes()==ledger({k:files[k] for k in keys}),"Changed "+name)
    need(files["inputs.sha256"]==ledger({k:tools[k] for k in INPUTS}),"Changed harness")
    need(re.fullmatch(rb"(0|[1-9][0-9]*)\n",files["cpu"]),"Unexpected CPU")
    model = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    return encoded(dict(base=BASE,prior=PRIOR,processor=model,cpu=int(files["cpu"]),functions=functions,
                        compilers=files["tools"].decode().splitlines(),products={k:digest(files[k]) for k in PRODUCTS},
                        logs={k:digest(files[k]) for k in RAW},inputs=digest(ledger(tools))))


def validate(data,check_history):
    need(digest(data["sources.sha256"])==SOURCES and digest(data["dual.inc"])==DUAL,"Changed original inputs")
    r = json.loads(data["receipt.json"])
    need(encoded(r)==data["receipt.json"] and set(r)=={"base","prior","processor","cpu","compilers",
         "products","logs","inputs","functions"} and r["base"]==BASE and r["prior"]==PRIOR
         and r["processor"] and type(r["cpu"]) is int and r["cpu"]>=0
         and len(r["compilers"])==3 and all(r["compilers"]) and set(r["products"])==set(PRODUCTS)
         and len(set(r["products"].values()))==len(PRODUCTS)
         and all(re.fullmatch("[0-9a-f]{64}",h) for h in r["products"].values())
         and r["logs"]=={k:digest(data[k]) for k in RAW}
         and r["inputs"]==digest(ledger({k:data[k] for k in TOOLS})),"Unexpected receipt")
    f = r["functions"]
    need(set(f)=={"normal","touch"} and all(set(v)==set(ORIGINAL+EXTRA) for v in f.values())
         and all(f["normal"][k]==PINNED[k][0] for k in ORIGINAL)
         and all((f["normal"][k]==f["touch"][k])==(k not in EXTRA[1:]) for k in ORIGINAL+EXTRA)
         and len({h for group in f.values() for h in group.values()})==10
         and all(re.fullmatch("[0-9a-f]{64}",h) for group in f.values() for h in group.values()),
         "Kernel identities")
    need(data["guard.log"]==data["touch-guard.log"]==GUARD,"Guard checks")
    need(data["check.log"]==data["touch.log"] and digest(data["check.log"])==FULL,"Reference scores")
    if check_history:
        need(digest(history(data["sources.sha256"]))==r["products"]["variants.S"],"Assembly changed")
    return report(stats(data["timings.tsv"],scores(data["check.log"])),r)


def main():
    cli = ArgumentParser(description=__doc__)
    for arg in ("objects","native","write"):
        cli.add_argument("--"+arg,type=Path)
    cli.add_argument("--history",action="store_true")
    args = cli.parse_args()
    if args.objects:
        need(not (args.write or args.native or args.history),"Object inspection only")
        verify_sites(args.objects)
        print("PASS Q4_K split traversal, table loads, hints and diagnostic reads")
        return
    need(not args.write or args.native,"Supply --native for a new archive")
    data = {k:(HERE/k).read_bytes() for k in TOOLS}
    data.update({k:((args.native or HERE)/k).read_bytes() for k in RAW})
    data["receipt.json"] = (capture(args.native,{k:data[k] for k in TOOLS}) if args.native else
                            (HERE/"receipt.json").read_bytes())
    data["summary.md"] = validate(data,args.history)
    data["SHA256SUMS"] = ledger(dict(sorted(data.items())))
    dest = args.write or HERE
    if args.write:
        dest.mkdir(parents=True)
        for k,v in data.items():
            with (dest/k).open("xb") as f:
                f.write(v)
    need(all((dest/k).read_bytes()==v for k,v in data.items()),"Different archive bytes")
    print(data["summary.md"].decode().split("## Changes")[0].strip())
    print("PASS",len(data),"files")


if __name__=="__main__":
    main()
