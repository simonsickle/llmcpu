"""Prepare the shipping grouped helper with two extra benchmark arms."""
from pathlib import Path
from hashlib import sha256
import sys

root=Path('src/desktop')
for filename,expected in (
    ('kv512.inc','1654fd0bea9a9455230b3dc0b97078da7f24940db28ae4004bc7563c45f1651e'),
    ('grouped_attention.inc','592d0420127704888420e45fbe06cc71fbc0d2de8e109039dcc0dddf9f8cd82e'),
):
    data=(root/filename).read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError('Unexpected source '+filename)

source=data.decode().split('// A query may lie in a padded QSA slice')
if len(source)!=2:
    raise ValueError('Wrong helper boundary')
body=source[0]
for old,new in (
    ('int kv_group_width(', '#include "tiles.inc"\n\nint kv_group_width('),
    ('bool kv_grouped(', '__attribute__((noinline,noclone)) bool kv_grouped(int arm,'),
    ('    if (wide) return kv_heads<2,true>', '''    if (wide && arm>0) {
        if (!partials || ith!=0 || nth!=1 || group!=2 || stride>INT32_MAX) return false;
        return arm==1 ? tile48::apply<false>(dst,begin,end,partials,stride)
                      : tile48::apply<true>(dst,begin,end,partials,stride);
    }
    if (wide) return kv_heads<2,true>'''),
):
    if body.count(old)!=1:
        raise ValueError('Missing or repeated fragment '+old)
    body=body.replace(old,new)
with (Path(sys.argv[1])/'helpers.inc').open('xb') as f:
    f.write(body.rstrip().encode()+b'\n')
