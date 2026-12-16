"""Adversarial checks on both source stages, four-way statistics and archive readback."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
from collect import build, four, gemv


def fixture():
    parent = gemv.table((c.FOUR/"parent.sha256").read_bytes())
    after = gemv.table((c.FOUR/"after.sha256").read_bytes()) | {k:"a"*64 for k in c.Q6}
    before = {k:parent[k] for k in c.EDITED}
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in sorted(after)).encode()
    source = gemv.ledger(parent|after)
    server = "d"*64
    launch = parent|after|{gemv.BINARY:server,gemv.DRIVER:c.digest(Path(gemv.__file__).read_bytes())}
    units = {k:dict(command=f"cc -O3 -DNDEBUG -o out -c $ROOT/{k}", object=str(i)*64, includes=v)
             for i,(k,v) in enumerate((four.build.UNITS|build.EXTRA).items())}
    receipt = dict(options=four.build.OPTIONS,server=server,source=c.digest(source),patch=c.digest(delta),
                   tools=dict.fromkeys(("cc","c++","cmake","ninja"),"version"),database="a"*64,
                   generated=dict.fromkeys(four.build.GENERATED|{"desktop-matmul.c"},"b"*64),
                   units=units,checker="c"*64,four=build.helpers())
    return {"source.sha256":source,"parent.sha256":gemv.ledger(parent),
            "before.sha256":gemv.ledger(before),"after.sha256":gemv.ledger(after),
            "launch.sha256":gemv.ledger(launch),"base.txt":(c.BASE+"\n").encode(),
            "native.log":c.native.expected(),"q4.log":four.native.expected(),
            "release.patch.gz":gzip.compress(delta,mtime=0),"build.json":build.encode(receipt)}


def timed():
    # B always wins against A and C always loses. D wins by a factor of
    # two if A ran first and loses by a factor of two otherwise.
    launches = []
    for n,order in enumerate(c.ORDERS,1):
        values = dict(A=4,B=2,C=8,D=2 if order.index("A")<order.index("D") else 8)
        for label in order:
            v = values[label]
            rows = [dict(name="warm")]
            for task,tokens in (("cache",48),("brief",64)):
                rows.append(dict(name=task,clock=[v*i for i in range(1,tokens+3)],tokens=[0]*tokens,
                                 predicted_ms=1000*v*tokens,prompt_ms=1000*v))
            arm = c.ARMS["ABCD".index(label)]
            launches.append(dict(arm=arm,pair=n,rows=rows))
    return dict(launches=launches,summary=gemv.summary(launches,True))


def raw(key):
    tag,phase = c.CASES[key]
    s = dict(requests=3,prompts=100,outputs=113,eos=1,fp32=100000)
    doc = dict(phase=phase,config=dict(model=gemv.MODELS[tag]),summary=s)
    if phase=="time":
        doc.update(timed())
    return {c.name(key,"json"):build.encode(doc),c.name(key,"log"):phase.encode()}


class Archive(unittest.TestCase):
    def setUp(self):
        self.validate = self.enterContext(patch.object(gemv,"validate",side_effect=lambda body,*args:json.loads(body)))
        self.enterContext(patch.object(gemv,"console",side_effect=lambda doc:doc["phase"].encode()))

    def test_source(self):
        m = fixture()
        c.manifest(m,None)
        for key,bad in (("base.txt",b"a"*64+b"\n"),("native.log",m["q4.log"]),("q4.log",m["native.log"]),
                        ("parent.sha256",b""),("source.sha256",b""),("after.sha256",b""),
                        ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(m|{key:bad},None)
        k = "src/desktop/q4rows_512.inc"
        for file in ("launch.sha256","after.sha256","source.sha256"):
            m[file] = gemv.ledger(gemv.table(m[file])|{k:"e"*64})
        with self.assertRaisesRegex(ValueError,"Wrong Q4_K sources"):
            c.manifest(m,None)

    def test_build(self):
        m = fixture()
        info = json.loads(m["build.json"])
        for key,bad in (("options",{}),("four",{}),("units",{}),("generated",{}),("checker",info["server"]),
                        ("server","f"*64),("source","a"*64),("patch","0"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(m|{"build.json":build.encode(info|{key:bad})},None)
        for path in ("src/desktop/kquants_vl.S","build/linux/desktop-matmul.c"):
            info = json.loads(m["build.json"])
            info["units"][path]["includes"] = []
            with self.subTest(path=path), self.assertRaises(ValueError):
                c.manifest(m|{"build.json":build.encode(info)},None)

    def test_evidence(self):
        auto,restricted,timing = (raw("q3-"+phase) for phase in ("check","avx2","time"))
        for partial in (auto,restricted,auto|raw("q2-avx2"),restricted|raw("q2-check")):
            with self.assertRaises(ValueError):
                c.replay(partial|timing,b"pins")
        self.validate.reset_mock()
        ok = timing|restricted|auto
        rows = c.replay(ok,b"pins")
        self.validate.assert_called_with(timing[c.name("q3-time","json")], b"pins",
                                         auto[c.name("q3-check","json")], restricted[c.name("q3-avx2","json")])
        for bad in ({c.name("q3-time","log"):b""}, {"other.json":b""},
                    {c.name("q3-check","json"):raw("q2-check")[c.name("q2-check","json")]}):
            with self.assertRaises(ValueError):
                c.replay(ok|bad,b"pins")
        text = c.report(rows).decode()
        self.assertIn("| 3 | 100 | 113 | 1 | 100,000 |",text)
        self.assertEqual(text.count("| 1.2500× | 4/8 | 2.0000× | 0.5000× | 0.8000× |"),15)
        self.assertIn("A / B | 2.0000× | 8/8 |",text)
        self.assertIn("A / C | 0.5000× | 0/8 |",text)

    def test_timing(self):
        doc = timed()
        c.verify_times(doc)
        for key,bad in (("paired",.8),("overall",1.25),("left_first",.5),("right_first",2),
                        ("wins",8),("ratios",[2]*8)):
            d = timed()
            d["summary"]["total"]["body"]["comparisons"]["plain/both"][key] = bad
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.verify_times(d)
        for left,right in c.PAIRS:
            with self.subTest(left=left,right=right), self.assertRaises(ValueError):
                d = timed()
                d["summary"]["brief"]["prefill"]["comparisons"][left+"/"+right]["paired"] = -1
                c.verify_times(d)
        for key,bad in (("pair",3),("arm","both"),("rows",[])):
            d = timed()
            d["launches"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.verify_times(d)
        for key,bad in (("clock",[1]),("predicted_ms",100),("name","warm")):
            d = timed()
            d["launches"][2]["rows"][1][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.verify_times(d)

    def test_readback(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            folder = root/"archive"
            folder.mkdir()
            m = fixture()
            opts = []
            for key,k in c.archive.INPUTS.items():
                p = root/k
                p.write_bytes(m[k] if key!="patch" else gzip.decompress(m[k]))
                opts += ["--"+key,str(p)]
            for k in c.archive.TOOLS:
                (folder/k).write_bytes(k.encode())
            key = "q2-check"
            for filename,body in raw(key).items():
                (root/filename).write_bytes(body)
            opts += ["--add",str(root/c.name(key,"json")),"--compare",str(root),"--require",key]
            c.main(opts,folder)
            c.main([],folder)
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)
            (root/c.name(key,"log")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.main(opts,folder)
            p = folder/"summary.md"
            p.write_bytes(p.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                c.main([],folder)


if __name__=="__main__":
    unittest.main()
