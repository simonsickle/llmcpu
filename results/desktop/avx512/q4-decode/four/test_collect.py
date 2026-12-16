"""Check build bindings, record admission and independent timing arithmetic."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
from collect import build, gemv


def fixture(count=352):
    parent = {k:"a"*64 for k in c.EDITED}
    parent.update({f"src/test{i}.cpp":"b"*64 for i in range(count-len(parent))})
    after = {k:"c"*64 for k in c.EDITED}
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in sorted(after)).encode()
    source = gemv.ledger(parent|after)
    server = "d"*64
    launch = parent|after|{gemv.BINARY:server,gemv.DRIVER:c.digest(Path(gemv.__file__).read_bytes())}
    units = {k:dict(command=f"cc -O3 -DNDEBUG -o out -c $ROOT/{k}", object=str(i)*64, includes=v)
             for i,(k,v) in enumerate(build.UNITS.items())}
    receipt = dict(options=build.OPTIONS, server=server, source=c.digest(source), patch=c.digest(delta),
                   tools=dict.fromkeys(("cc","c++","cmake","ninja"),"version"), database="a"*64,
                   generated=dict.fromkeys(build.GENERATED,"b"*64),units=units,checker="c"*64)
    return {"source.sha256":source, "parent.sha256":gemv.ledger(parent),
            "before.sha256":gemv.ledger({k:parent[k] for k in c.EDITED}), "after.sha256":gemv.ledger(after),
            "launch.sha256":gemv.ledger(launch), "base.txt":b"a"*64+b"\n", "native.log":c.native.expected(),
            "release.patch.gz":gzip.compress(delta,mtime=0), "build.json":build.encode(receipt)}


def score():
    return dict(requests=3,prompts=100,outputs=113,eos=1,fp32=100000,markers=dict(plain=0,x4=1))


def raw(key):
    tag,phase = c.CASES[key]
    data = dict(phase=phase, config=dict(model=gemv.MODELS[tag]), summary=score())
    if phase=="time":
        data.update(timed())
    return {c.name(key,"json"):build.encode(data), c.name(key,"log"):phase.encode()}


def timed():
    # AB pairs halve all B times. BA pairs double all B times. The median
    # ratio is 1.25, while aggregate time and the ratio of medians give 0.8.
    launches = []
    for n in range(1,7):
        first = n in (1,4,5)
        for arm in (("plain","x4") if first else ("x4","plain")):
            v = 4 if arm=="plain" else 2 if first else 8
            rows = [dict(name="warm")]
            for task,tokens in (("cache",48),("brief",64)):
                rows.append(dict(name=task, clock=[v*i for i in range(tokens+2)],
                                 predicted_ms=1000*v*tokens))
            launches.append(dict(arm=arm,pair=n,rows=rows))
    summary = {}
    for name,width in (("cache",48),("brief",64),("total",112)):
        n = 2 if name=="total" else 1
        stats = {}
        for k,mult in dict(first=n,body=width-n,wall=width+n,decode=width).items():
            stats[k] = dict(plain=mult*4, x4=mult*5, ratios=[2,.5,.5,2,2,.5], paired=1.25,
                            plain_first=2,x4_first=.5,wins=3,overall=.8)
        summary[name] = stats
    return dict(launches=launches,summary=summary)


class Archive(unittest.TestCase):
    def setUp(self):
        self.validate = self.enterContext(patch.object(gemv,"validate",side_effect=lambda body,*args:json.loads(body)))
        self.enterContext(patch.object(gemv,"console",side_effect=lambda doc:doc["phase"].encode()))

    @patch.object(gemv,"identity")
    def test_manifest(self,identity):
        meta = fixture()
        c.manifest(meta,None)
        identity.assert_called_once_with(meta["launch.sha256"])
        c.manifest(fixture(355),None)
        with self.assertRaises(ValueError):
            c.manifest(fixture(351),None)
        for k,v in (("base.txt",b"main\n"), ("native.log",meta["native.log"][:-1]),
                    ("parent.sha256",b""), ("source.sha256",b""), ("after.sha256",b""),
                    ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(k=k), self.assertRaises(ValueError):
                c.manifest(meta|{k:v},None)
        info = json.loads(meta["build.json"])
        for key,bad in (("options",{}),("units",{}),("generated",{}),("checker",info["server"]),
                        ("server","f"*64),("source","a"*64),("patch","0"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(meta|{"build.json":build.encode(info|{key:bad})},None)
        unit = info["units"]["src/desktop/kquants_vl.S"]
        unit["includes"] = []
        with self.assertRaises(ValueError):
            c.manifest(meta|{"build.json":build.encode(info)},None)

    def test_admission(self):
        for key in c.CASES:
            if key.endswith("-time"):
                continue
            values = raw(key)
            self.assertEqual(list(c.replay(values,b"pins")),[key])
            for bad in ({c.name(key,"log"):b""}, {"other.json":b""},
                        {c.name(key,"json"):raw("q3-time")[c.name("q3-time","json")]}):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    c.replay(values|bad,b"pins")
        with self.assertRaises(ValueError):
            c.replay({c.name("q2-check","json"):b""},b"pins")

    def test_prerequisites(self):
        auto,restricted,timing = (raw("q3-"+phase) for phase in ("check","avx2","time"))
        for partial in (auto,restricted,auto|raw("q2-avx2"),restricted|raw("q2-check")):
            with self.assertRaises(ValueError):
                c.replay(partial|timing,b"pins")
        self.validate.reset_mock()
        records = c.replay(timing|restricted|auto,b"pins")
        self.validate.assert_called_with(timing[c.name("q3-time","json")], b"pins",
                                         auto[c.name("q3-check","json")], restricted[c.name("q3-avx2","json")])
        text = c.report(records).decode()
        self.assertIn("| 3 | 100 | 113 | 1 | 100,000 | 1 |",text)
        self.assertEqual(text.count("| 1.2500× | 3/6 | 2.0000× | 0.5000× | 0.8000× |"),12)

    def test_statistics(self):
        for key,value in (("paired",.8),("plain_first",.5),("x4_first",2),("wins",6),
                          ("overall",1.25),("ratios",[2]*6),("x4",0),("plain",0)):
            doc = timed()
            doc["summary"]["total"]["body"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.verify_times(doc)
        for key,value in (("pair",2),("arm","x4"),("rows",[])):
            doc = timed()
            doc["launches"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.verify_times(doc)
        for key,value in (("clock",[1]),("predicted_ms",100),("name","warm")):
            doc = timed()
            doc["launches"][2]["rows"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.verify_times(doc)

    @patch.object(gemv,"identity")
    def test_readback(self,identity):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            folder = root/"archive"
            folder.mkdir()
            meta = fixture()
            opts = []
            for key,k in c.archive.INPUTS.items():
                p = root/k
                p.write_bytes(meta[k] if key!="patch" else gzip.decompress(meta[k]))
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
            p = root/c.name(key,"log")
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.main(opts,folder)
            p = folder/"summary.md"
            p.write_bytes(p.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                c.main([],folder)


if __name__=="__main__":
    unittest.main()
