"""Check the two-input Q4_K functions and their data against the screened ELF code."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from types import ModuleType


HERE = Path(__file__).resolve().parent
SCREEN = Path("results/desktop/avx512/q4-decode/two/streams")
ROOT = next(p for p in HERE.parents if (p/SCREEN/"receipt.json").exists())


def pinned(name,expected):
    path = ROOT/SCREEN/name
    data = path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError("Changed screen "+name)
    return data


# The screen records hashes of complete, relocation-normalized instruction
# streams. Its traversal audit also ties both split loops to the same table
# digest as the earlier adjacent-row kernel.
screen = ModuleType("screen")
screen.__file__ = str(ROOT/SCREEN/"capture.py")
exec(compile(pinned("capture.py","f77dfe30bcddc725c93c18cabfb3919c54d135326d3877643a39ed4a80c74681"),
             screen.__file__,"exec"),screen.__dict__)
receipt = json.loads(pinned("receipt.json","79ddfd9e802c96ae5625d4f8369d292a58b8c934ec91da2bbaa261ab6d6a90b7"))
need,digest = screen.need,screen.digest
PACK,PLAIN,ADJACENT = screen.ORIGINAL
SPLIT,HINTED = screen.EXTRA[:2]
NAMES = (PACK,PLAIN,SPLIT,HINTED)
SIZES = (320,582,1740,1846)
READS = (2,8,17,17)


def expected(object_sha,linked_sha):
    entries = {}
    for name,size,count in zip(NAMES,SIZES,READS,strict=True):
        index = name if name in (PACK,PLAIN) else ADJACENT
        entries[name] = dict(size=size,sha256=receipt["functions"]["normal"][name],
                             table_reads=count,tables_sha256=screen.PINNED[index][1])
    return dict(reference=receipt["products"]["variants.o"],object=object_sha,
                linked=list(linked_sha),functions=entries)


def functions(path):
    # Verify the destination of the three cross-function jumps explicitly.
    # Their displacement bytes alone cannot identify the other function.
    code = screen.assembly(path,NAMES)
    split = code[SPLIT][2][0][0]
    hinted = code[HINTED][2][0][0]
    plain = split+0x53
    need(dict(code[SPLIT][2]).get(plain)=="vxorps zmm0,zmm0,zmm0","Missing unhinted group")
    jumps = [(m[1],int(m[2],16)) for _,op in code[HINTED][2]
             if (m:=re.match(r"^(jg|je|jne|jmp) ([0-9a-f]+)\b",op))]
    need(jumps==[("jg",plain),("je",plain),("jne",hinted+0xa0),("je",plain),("jmp",hinted+0x6d)],
         "Different prefetch fallback or loop")
    result = {}
    for name,(body,constants,ops) in code.items():
        need(ops[-1][1]=="ret","Unexpected function end")
        result[name] = dict(size=ops[-1][0]+1-ops[0][0],sha256=body,
                            table_reads=sum("[rip" in op for _,op in ops),tables_sha256=constants)
    return result


def verify(obj,*linked):
    hashes = []
    for index,path in enumerate((obj,*linked)):
        data = path.read_bytes()
        kind = int.from_bytes(data[16:18],"little")
        need(kind==1 if not index else kind in (2,3),"Wrong ELF type")
        hashes.append(digest(data))
        need(functions(path)==expected("",[])["functions"],"Q4_K code or table mismatch in "+path.name)
    return expected(hashes[0],hashes[1:])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--object",type=Path,required=True)
    parser.add_argument("--binary",type=Path,action="append",required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.object,*args.binary),indent=2,sort_keys=True))
