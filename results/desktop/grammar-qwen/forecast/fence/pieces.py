"""Check the six recorded opening pieces in the Qwen2.5 GGUF metadata."""
from argparse import ArgumentParser
from pathlib import Path
from struct import unpack_from

EXPECTED={73594:"```",2236:"json",198:"\n",9640:"[\n",262:"   ",330:' "'}


def opening(model):
    if model.stat().st_size!=1117320736:
        raise ValueError("Use the same Q4_K_M GGUF as the original Qwen2.5 1.5B proof")
    with model.open("rb") as f:
        data=f.read(4<<20)
    if data[:8]!=b"GGUF\x03\0\0\0":
        raise ValueError("GGUF version")
    k,=unpack_from("<Q",data,16)
    off=24

    def read(typ,n):
        nonlocal off
        result,=unpack_from(typ,data,off)
        off+=n
        return result

    def string():
        nonlocal off
        length=read("<Q",8)
        off+=length
        if off>len(data):
            raise ValueError("Opening token outside metadata prefix")
        return data[off-length:off].decode("utf-8")

    for _ in range(k):
        name=string()
        kind=read("<I",4)
        n=1
        if kind==9:
            kind=read("<I",4)
            n=read("<Q",8)
        if name=="tokenizer.ggml.tokens":
            if kind!=8 or n<=max(EXPECTED):
                raise ValueError("Wrong vocabulary")
            pieces={}
            for i in range(max(EXPECTED)+1):
                token=string()
                if i in EXPECTED:
                    pieces[i]=token.replace("Ġ"," ").replace("Ċ","\n")
            return pieces
        if kind==8:
            for _ in range(n):
                string()
        else:
            off+=n*(1,1,2,2,4,4,4,1,0,0,8,8,8)[kind]
    raise ValueError("No token list")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    got=opening(cli.parse_args().model)
    print("Qwen2.5 opening",[(i,got[i]) for i in EXPECTED])
    if got!=EXPECTED:
        raise ValueError("Different emitted pieces")
    print("PASS",repr("".join(got[i] for i in EXPECTED)))
