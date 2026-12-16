"""Recognize one exact Markdown opening in an already sampled JSON list."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path

PATH=Path("src/desktop/row_forecast.hpp")
PARENT="27ac89c3a22fa22fad9afa5ce299a5f670024af31dbc55dd9ae9147c2da98fe6"


def change(data):
    if sha256(data).hexdigest()!=PARENT:
        raise ValueError("Expected the tested schema forecast header")
    old=data.decode()
    anchor="    std::string schema_prefix(View emitted) const {\n"
    if old.count(anchor)!=1:
        raise ValueError("Unknown prefix matcher")
    addition=r'''        // Some chat templates emit a JSON fence before the opening
        // bracket. Inspect only the remaining view. The grammar and
        // committed token sequence still include the entire opening.
        constexpr View fence="```json\n";
        if (emitted.substr(0,fence.size())==fence) emitted.remove_prefix(fence.size());
'''
    new=old.replace(anchor,anchor+addition)
    a,b="a/"+str(PATH),"b/"+str(PATH)
    body=unified_diff(old.splitlines(True),new.splitlines(True),fromfile=a,tofile=b)
    return (f"diff --git {a} {b}\n"+"".join(body)).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    diff=change((args.source/PATH).read_bytes())
    with args.output.open("xb") as f:
        f.write(diff)
