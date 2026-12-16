"""Emit the Windows softmax candidate with the even-lane add mask in the scalar caller's table."""
from argparse import ArgumentParser
from pathlib import Path
from runpy import run_path

base=run_path(str(Path(__file__).with_name("patch.py")))
once=base["once"]


def header(body):
    body=base["header"](body)
    body=once(body,"    int32_t magnitude;","    int32_t magnitude;\n    uint32_t even_mask;")
    body=once(body,"sizeof(llmcpu_fa512_exp_data)==112","sizeof(llmcpu_fa512_exp_data)==116")
    return once(body,"0x3f800000,86.f,0x7fffffff,","0x3f800000,86.f,0x7fffffff,0x5555,")


def softmax(body):
    body=base["softmax"](body)
    return once(body,"_mm512_maskz_add_ps(0x5555,","_mm512_maskz_add_ps(static_cast<__mmask16>(t.even_mask),")


def render(src):
    generator=base["render"]
    generator.__globals__.update(header=header,softmax=softmax)
    return generator(src)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    patch=render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
