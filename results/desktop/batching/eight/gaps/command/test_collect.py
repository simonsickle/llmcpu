"""Test report admission and the bindings between source, build and proof files."""
import gzip
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import collect as c
from collect import build, gaps


def fixture():
    old_sources = gaps.table(gaps.SOURCE.read_bytes())
    parent = {k:h for k,h in old_sources.items() if not k.startswith(("driver/","build/"))}
    parent.update(gaps.CSV_FILES)
    after = {k:"c"*64 for k in c.EDITED|c.NEW}
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in sorted(after)).encode()
    source = gaps.ledger(parent|after)
    server = "d"*64
    launch = parent|after|{gaps.BINARY:server,gaps.DRIVER:c.digest(Path(gaps.__file__).read_bytes())}
    receipt = dict(options=build.OPTIONS, server=server, source=c.digest(source), patch=c.digest(delta),
                   tools=dict.fromkeys(("cc","c++","cmake","ninja"),"version"), database="a"*64,
                   generated=dict.fromkeys(build.REQUIRED,"b"*64),commands={"cc -O3":sorted(build.REQUIRED)})
    return {"source.sha256":source, "parent.sha256":gaps.ledger(parent),
            "before.sha256":gaps.ledger({k:parent[k] for k in c.EDITED}), "after.sha256":gaps.ledger(after),
            "launch.sha256":gaps.ledger(launch), "base.txt":b"a"*64+b"\n", "native.log":c.native_log(),
            "release.patch.gz":gzip.compress(delta,mtime=0), "build.json":build.encode(receipt)}


def raw(key):
    tag,phase = c.CASES[key]
    data = dict(phase=phase, config=dict(model=gaps.MODELS[tag]), summary={})
    return {c.name(key,"json"):build.encode(data), c.name(key,"log"):phase.encode()}


class Archive(unittest.TestCase):
    @patch.object(gaps,"identity",wraps=gaps.identity)
    def test_manifest(self, identity):
        meta = fixture()
        c.manifest(meta,None)
        identity.assert_called_once_with(meta["launch.sha256"])
        for k,v in (("base.txt",b"main\n"), ("native.log",c.native_log().split(b"334")[0]),
                    ("parent.sha256",b""), ("source.sha256",b""), ("after.sha256",b""),
                    ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(k=k), self.assertRaises(ValueError):
                c.manifest(meta|{k:v},None)
        info = json.loads(meta["build.json"])
        for key,bad in (("options",{}),("commands",{}),("patch","0"*64),("server","f"*64),("source","a"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(meta|{"build.json":build.encode(info|{key:bad})},None)

    def setUp(self):
        self.validate = self.enterContext(patch.object(gaps,"validate",side_effect=lambda body,*args:json.loads(body)))
        self.enterContext(patch.object(gaps,"console",side_effect=lambda doc:doc["phase"].encode()))

    def test_independent_acceptance(self):
        for key in c.CASES:
            if key.endswith("-time"):
                continue
            values = raw(key)
            self.assertEqual(list(c.replay(values,b"pins")),[key])
            for bad in ({c.name(key,"log"):b""}, {"other.json":b""},
                        {c.name(key,"json"):raw("q3-time")[c.name("q3-time","json")]}):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    c.replay(values|bad,b"pins")

    def test_both_prerequisites(self):
        auto,restricted,timing = (raw("q3-"+phase) for phase in ("check","avx2","time"))
        for partial in (auto,restricted,auto|raw("granite-avx2"),restricted|raw("granite-check")):
            with self.assertRaises(ValueError):
                c.replay(partial|timing,b"pins")
        self.validate.reset_mock()
        self.assertEqual(len(c.replay(timing|restricted|auto,b"pins")),3)
        self.validate.assert_called_with(timing[c.name("q3-time","json")], b"pins",
                                         auto[c.name("q3-check","json")], restricted[c.name("q3-avx2","json")])

    def test_report(self):
        # The table has to use within-pair ratios and keep AB and BA separate.
        pairs = [{"pool8":{"x":4},"gaps":{"x":2}}, {"gaps":{"x":8},"pool8":{"x":4}}]*3
        stats = gaps.ck.paired(pairs,"x",1)
        summary = dict.fromkeys(("wall_s","latency_ms","p95_latency_ms","p95_finish_ms","calls"),stats)
        summary.update(requests=32,tokens=200,rates=dict.fromkeys(("pool8","gaps"),dict(requests_s=1,ids_s=2)))
        scores = dict(gaps=dict(rows=10,fp32=100,refills=8,masks={"1 3":2,"0 4":3}))
        text = c.report({"q3-check":dict(summary=scores),"q3-time":dict(summary=summary)}).decode()
        self.assertIn("| 10 | 100 | 8 | 5 |",text)
        self.assertIn("| 1.2500× | 3/6 | 2.0000× | 0.5000× |",text)


if __name__=="__main__":
    unittest.main()
