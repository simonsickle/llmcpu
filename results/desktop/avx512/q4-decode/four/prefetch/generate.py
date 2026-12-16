"""Derive six bounded prefetch variants from the published x4 loop."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re

BASE="6921092a04e1c3d392a57fe09cf0db65779b24f1f571140df99420745b8a416b"
FILES={
    "kquants.S":"85ca2154668d1f4fda83cf31d2b6c794b4aed43ce52c8811df23ac2b9f6b684c",
    "kquants_vl.S":"81e663558e8d037ee45770db94d8b41727d4b8301a017192b96e43f150e46959",
    "q4rows_512.inc":"cf5e07865c184834bf8aa42d4562ac1fd3f7b795c26fd42fa469aa31bbd5936c",
    "q4raw_256.inc":"448aabd492a4168176dee219cc873cc337ede442fefa383bf8117f7920ea59b1",
    "q4raw_512.inc":"0335bd649d622e4d918607ecafd0eccf80c1806a6e51c6d3d68893f1e847e2f5",
    "cpu.hpp":"840451227fec438ff08632b46d42b70ef449ac3eef2b1ca29e60422e166b6b20",
}
ORIGINAL="llmcpu_q4raw4_512"
ARMS=tuple((t,d) for t in (0,1) for d in (2,4,6))


def verify(code,t,d):
    lines=[line.strip() for line in code.splitlines() if line.strip().startswith("prefetch")]
    if len(lines)!=8:
        raise ValueError("Expected two offsets on each stream")
    hints=[]
    for line in lines:
        m=re.fullmatch(r"prefetcht([01]) \[(r8|r10)(\+r11)?\+(\d+)\]",line)
        if not m or int(m[1])!=t:
            raise ValueError("Unexpected instruction")
        hints.append((2*(m[2]=="r10")+bool(m[3]),int(m[4])))
    # Each stream holds rows/4 entire rows. k1 counts total rows still
    # pending. k1 & -8 is nonzero exactly when a next group exists.
    for blocks in (1,2,3,4,5,6,7,10,19,38,64):
        for rows in (4,8,12,28,128,852):
            span=rows//4*blocks*144
            mask=-8 if blocks>=d else 0
            for r in range(rows//4):
                if ((rows-r*4)&mask)!=0:
                    for k in (0,blocks-1):
                        for n,(part,offset) in enumerate(hints):
                            pos=part*span+(r*blocks+k)*144+offset
                            expected=(n//2)*span+(r*blocks+k+d)*144+(16 if n%2==0 else 80)
                            if pos!=expected or not part*span<=pos<=((part+1)*span-64):
                                raise ValueError("Hint outside stream")
                elif blocks>=d and r+1<rows//4:
                    raise ValueError("Missed eligible group")


def variant(body,t,d):
    suffix=f"t{t}_{d}"
    code=body.replace(ORIGINAL,"llmcpu_q4raw4_prefetch_"+suffix)
    for label in ("group","k"):
        code=code.replace(".Lq4f_"+label,".L"+suffix+"_"+label)
    # A group contains four rows. A distance <= blocks reaches at most
    # the following row, and no hints run on the last group.
    mask=f"""    xor eax,eax
    cmp ecx,{d}
    jb .L{suffix}_mask
    mov eax,-8
.L{suffix}_mask:
    kmovd k3,eax
"""
    hints="    ktestd k1,k3\n    jz .L"+suffix+"_skip\n"
    for ptr in ("r8","r8+r11","r10","r10+r11"):
        for offset in (16,80):
            hints+=f"    prefetcht{t} [{ptr}+{d*144+offset}]\n"
    hints+=".L"+suffix+"_skip:\n"
    for anchor,extra in (("    kmovd k1,r10d\n    kmovd k2",mask),("    vmovdqu xmm3,[r8]",hints)):
        if code.count(anchor)!=1:
            raise ValueError("Expected exactly one insertion point")
        code=code.replace(anchor,extra+anchor)
    verify(code,t,d)
    return code


def render(source):
    folder=source/"src/desktop"
    for name,h in FILES.items():
        if sha256((folder/name).read_bytes()).hexdigest()!=h:
            raise ValueError("Unexpected source "+name)
    text=(folder/"q4rows_512.inc").read_text()
    helpers=text[text.index(".macro q4f_row"):text.index("kernel "+ORIGINAL)]
    body=text[text.index("kernel "+ORIGINAL):text.index(".purgem q4f_pair")]
    # Extract the shared entry/exit, x1, preparation and unmodified x4
    # definitions. No linkage to the unrelated kernels or ggml is needed.
    asm=(folder/"kquants.S").read_text()
    macros=asm[asm.index(".macro kernel "):asm.index(".macro finish ")]
    shared=(folder/"q4raw_256.inc").read_text()
    arith=shared[shared.index(".macro q45_minimum "):shared.index(".macro q5d_bit ")]
    raw=(folder/"q4raw_512.inc").read_text()
    baseline=raw[:raw.index("q4raw_row llmcpu_q5raw")] + raw[raw.index(".purgem q4raw_row"):]
    tail=text[text.index("#ifdef _WIN32",text.index(".purgem q5_codes")):]
    return ('.intel_syntax noprefix\n#define LLMCPU_VL\n'+macros+arith+baseline+tail+'\n.text\n'+helpers+
            "".join(variant(body,t,d) for t,d in ARMS)+
            '.purgem q4f_pair\n.purgem q4f_row\n.section .note.GNU-stack,"",@progbits\n').encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    data=render(args.source)
    with args.out.open("xb") as out:
        out.write(data)
