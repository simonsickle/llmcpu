"""Derive an unchanged x8 comparison and four Q8_0 hint variants."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

BASE="4d03b4ab4114f390ef38d9e6547fef741565fc7c6467e041dfa5835790ada62a"
FILES={
    "kquants.S":"85ca2154668d1f4fda83cf31d2b6c794b4aed43ce52c8811df23ac2b9f6b684c",
    "kquants_vl.S":"81e663558e8d037ee45770db94d8b41727d4b8301a017192b96e43f150e46959",
    "rows_512.inc":"fde191600f3c7c851fd3dc9cd5d102249059952c99aafc7489626c934e0fabba",
    "rows_512.hpp":"8697fdca99c0953805faed4a728458951a65dbdc960e357e82323d4aefa74a75",
    "rows.h":"00532f6c84ca0600a0a472e2917abcd9dba3a764ebfe95b599c5fdaee94d9c71",
    "dispatch.cpp":"9c8734f8cced57e094dc640c8b5881ee397aa7b0ebb6f4aeb2a9ac6bc781699e",
    "matrix.cpp":"771951dc39bda1871f39714ca1bd3a1776e659f384d424c15a68a2af41be0619",
    "cpu.hpp":"840451227fec438ff08632b46d42b70ef449ac3eef2b1ca29e60422e166b6b20",
}
ARMS=tuple((t,d) for t in (0,1) for d in (8,16))


def once(text,anchor,replacement):
    if text.count(anchor)!=1:
        raise ValueError("Expected exactly one "+anchor)
    return text.replace(anchor,replacement)


def variants(text):
    # The comparison still expands the existing macro with its default
    # parameters. Only the four extra symbols unroll by two blocks.
    start=".macro rows_tile name,bits,count,rows,pitch=64"
    text=once(text,start,start+",distance=0,hint=prefetcht0,repeat=1")
    anchor=r".LR_body\@:"
    text=once(text,anchor,anchor+r"""
    .set .LR_hint\@,\distance
    .rept \repeat""")
    for w,reg in enumerate(("r8","rax","rax","rax"),16):
        anchor=rf"rows_weights \bits,{reg},{w},{w+4}"
        pair=[rf"{reg}{pitch}+34*\distance" for pitch in ("","+r10")]
        # A prefetch can silently ignore inaccessible memory. The second
        # build reads the last byte of a 64-byte window at each address.
        code=(r".if .LR_hint\@"+"\n#ifdef PROBE_HINTS\n"+
              "".join(f"        cmp BYTE PTR [{addr}+63],0\n" for addr in pair)+
              "#else\n"+"".join(f"        \\hint [{addr}]\n" for addr in pair)+
              "#endif\n    .endif\n    ")
        text=once(text,anchor,code+anchor)
    end="    dec ecx\n    jne .LR_body\\@"
    text=once(text,end,r"""    dec ecx
    .if .LR_hint\@
        je .LR_done\@
        .set .LR_hint\@,0
    .endif
    .endr
    jne .LR_body\@
.LR_done\@:""")
    # Caller selects only even B >= distance and supplies an entire
    # subsequent row in each of the eight streams. Last hinted block
    # B-2 plus distance <= 2B-2 leaves at least 68 bytes for the probe.
    calls="".join(f"rows_tile llmcpu_rows8_1_t{t}_{d},8,1,8,64,{d},prefetcht{t},2\n"
                  for t,d in ARMS)
    return once(text,".purgem rows_weights",calls+".purgem rows_weights")


def render(source):
    folder=source/"src/desktop"
    for name,h in FILES.items():
        if sha256((folder/name).read_bytes()).hexdigest()!=h:
            raise ValueError("Unexpected source "+name)
    asm=(folder/"kquants.S").read_text()
    macros=asm[asm.index(".macro kernel "):asm.index(".macro finish ")]
    rows=variants((folder/"rows_512.inc").read_text())
    return ('.intel_syntax noprefix\n#define LLMCPU_VL\n'+macros+rows+
            '\n.section .note.GNU-stack,"",@progbits\n').encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--root","--source",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    data=render(args.root)
    with args.out.open("xb") as out:
        out.write(data)
