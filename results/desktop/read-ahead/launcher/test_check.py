"""Synthetic controls only. No GGUF, server, network or CPU extensions needed."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import check as c
import collect


class Proof(unittest.TestCase):
    def setUp(self):
        self.server="0"*64
        self.pins=c.ledger({k:self.server for k in (c.SERVER,"scripts/local.py",
            "scripts/weight_cache.py","scripts/fetch_desktop.py","src/desktop/CMakeLists.txt",
            "tests/test_desktop.py","src/desktop/raw_demand.hpp")})
        batch=dict(threads=3,mask="0x15")
        event=(f"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes {c.SINGLE} "
               "hint_bytes 0 fallback 0")
        self.record=dict(batch=batch,weights="stream-gguf",evidence=[*sorted(c.OPS),*([event]*20)])
        self.doc=dict(inputs=c.identity(self.pins,self.server),runs=[])
        for i,(argv,env,status) in enumerate(c.ARMS):
            trial=dict(tokens=list(range(16)),text="Paris.",timings=dict(prompt_n=5,predicted_n=16))
            data=dict(backend="cpu",model=c.MODEL,threads=3,mask="0x15",ctx=1024,ubatch_size=256,
                      operators=(c.PROFILE if i else None),draft=None,low_latency=False,fast_prefill=False,
                      batch=batch,weights="stream-gguf",prompt_ids=list(range(5)),trials=[trial])
            self.doc["runs"].append(dict(argv=argv.copy(),env=env.copy(),exit=0,stdout=json.dumps(data),
                stderr="\n".join([*status,"LLMCPU_RESULT "+json.dumps(self.record),""])))

    def validate(self):
        return c.validate(self.doc,self.pins,self.server)

    def test_matching(self):
        self.assertEqual(self.validate()["tokens"],list(range(16)))

    def test_identity(self):
        self.assertRaises(ValueError,c.validate,self.doc,self.pins,"1"*64)
        self.doc["inputs"]["driver"]="1"*64
        self.assertRaises(ValueError,self.validate)

    def test_unexpected_invocation(self):
        self.doc["runs"][1]["argv"].append("--low-latency")
        self.assertRaises(ValueError,self.validate)

    def test_different_ids(self):
        run=self.doc["runs"][1]
        data=json.loads(run["stdout"])
        data["trials"][0]["tokens"][-1]+=1
        run["stdout"]=json.dumps(data)
        self.assertRaisesRegex(ValueError,"Preset changed",self.validate)

    def test_bad_trace(self):
        trace=self.record["evidence"]
        for old,new in [("routes 24","routes 12"),("projections 72","projections 71"),
                        ("fallback 0","fallback 1"),("hint_bytes 0","hint_bytes 9999999999")]:
            with self.subTest(new=new):
                self.assertRaises(ValueError,c.demand,trace[:-1]+[trace[-1].replace(old,new)],5)
        for bad in (trace[1:],trace[:-1],trace+["llmcpu next plane cold 1"]):
            self.assertRaises(ValueError,c.demand,bad,5)

    def test_missing_status(self):
        run=self.doc["runs"][1]
        run["stderr"]=run["stderr"].removeprefix(c.MESSAGE+"\n")
        self.assertRaises(ValueError,self.validate)

    def test_preserve_console(self):
        with TemporaryDirectory() as td:
            parent=Path(td)
            p=parent/"oss101-check.json"
            pins=parent/"launch.sha256"
            pins.write_bytes(self.pins)
            raw=json.dumps(self.doc).encode()
            p.write_bytes(raw)
            stream=StringIO()
            with redirect_stdout(stream):
                c.show(self.doc,self.pins,self.server)
                print("PASS report",c.digest(raw))
            p.with_suffix(".log").write_bytes(stream.getvalue().encode())
            inputs=collect.capture(p,pins)
            self.assertIn("SHA256SUMS",collect.render(inputs,self.server))
            inputs[collect.DATA[-1]]=gzip.compress(b"changed\n")
            self.assertRaisesRegex(ValueError,"Console log mismatch",collect.render,inputs)


if __name__=="__main__":
    unittest.main()
