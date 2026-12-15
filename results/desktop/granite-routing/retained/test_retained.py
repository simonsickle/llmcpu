"""Offline checks of the bit planes, static profile generator and coverage controls."""
from copy import deepcopy
import hashlib
import json
import unittest
import study as s


def splat(q,l):
    data=bytearray(4*len(q))
    for i in range(4):
        data[i::4]=q.translate(bytes((b+l[i])&255 for b in range(256)))
    return bytes(data)


def rotate(value,shift,mask,count):
    # Use independent dword lanes, even for the highest byte.
    low=(1<<shift)-1
    fill=int.from_bytes(low.to_bytes(4,"little")*count,"little")
    return ((value<<shift)&(mask^fill)) | ((value>>(32-shift))&fill)


def fixture():
    n=2
    prompt=list(range(128))
    z="0"*64
    x=dict(prompt=prompt,steps=n,pairs=2,poll=50,repack=False,
           prompt_sha256=hashlib.sha256(json.dumps(prompt,separators=(",",":")).encode()).hexdigest(),
           logits_sha256=z,prefill_sha256=z,width=49155,batch=128,ubatch=128,context=256,
           greedy=[2,3,4],samples=[])
    for i in range(4):
        on=1<=i<=2
        x["samples"].append(dict(on=on,worker_products=36*n,gates=1536*n,taken=1536*n if on else 0,
            wall_ns=990 if on else 1000,cpu_ns=2900,voluntary=0,involuntary=0,minor=0,major=0,
            runqueue_ns=None))
    h=dict(archives=dict.fromkeys(s.old.LIBS,z),model=s.MODEL,sources=s.sources(),
           executables=dict.fromkeys(["guard","guard-avx2","guard-win","profile"],z))
    return dict(meta=s.META,sha256=h,run=x,events=sorted(s.events(False)),
                summary=s.old.summarize(x["samples"],n))


class Retained(unittest.TestCase):
    def test_planes(self):
        # Each byte position sees all (QL,QH) pairs, with different neighbors.
        vals=bytes(range(256))
        q=splat(vals*256,[43,88,57,195])
        h=splat(b"".join(bytes([i])*256 for i in vals),[40,93,143,218])
        L=int.from_bytes(q,"little")
        H=int.from_bytes(h,"little")
        n=len(q)//4
        mask=(1<<(32*n))-1
        pattern=lambda x:int.from_bytes(bytes([x])*len(q),"little")
        for shift in (4,2):
            r=rotate(H,shift,mask,n)
            lo=(r&pattern(0x30))|(L&pattern(15))
            hi=rotate((r&pattern(3))|(L&pattern(0xf0)),28,mask,n)
            self.assertTrue(lo==((L&pattern(15))|((H<<shift)&pattern(0x30))))
            self.assertTrue(hi==(((L>>4)&pattern(15))|((H>>(4-shift))&pattern(0x30))))
        # Both ternary logical immediates. Index bits encode operand order.
        logic=lambda f,a,b,c:1&(f>>(4*a+2*b+c))
        for i in range(8):
            a,b,c=i//4,(i//2)&1,i&1
            self.assertEqual(logic(0xf8,a,b,c),a|(b&c))
            self.assertEqual(logic(0xf4,a,b,c),a|(b&(1-c)))

    def test_source(self):
        build=s.load(s.HERE/"build.json")
        self.assertEqual(s.sources()["generated"],build["sources"]["generated"])
        c=s.cpp()
        self.assertEqual(c.count("int main("),1)
        self.assertEqual(c.count("{"),c.count("}"))
        self.assertEqual(c.count("namespace {"),2)
        self.assertNotIn("q40_prompt512",c)
        src=s.asm()
        for macro in ("kernel","end_kernel","reduce_rows"):
            self.assertEqual(src.count(".macro "+macro+" "),1)
        self.assertEqual(src.count(".Lgroups:"),1)
        self.assertIn(".seh_savexmm",src)
        self.assertIn("vpmaddubsw",src)
        self.assertIn("vpdpwssd",src)

    def test_malformed(self):
        original=fixture()
        s.validate(original)
        for field in ("on","gates","worker_products","taken","cpu_ns"):
            d=deepcopy(original)
            d["run"]["samples"][1][field]=0
            with self.assertRaises(ValueError):
                s.validate(d)
        for bad in ("samples","prompt","greedy"):
            d=deepcopy(original)
            d["run"][bad].pop()
            with self.assertRaises(ValueError):
                s.validate(d)
        d=deepcopy(original)
        d["summary"]["wall_ns"]["paired"]=8
        with self.assertRaises(ValueError):
            s.validate(d)


if __name__=="__main__":
    unittest.main()
