"""Model-free checks of the recorded build and observer evidence."""
import gzip
import json
import unittest

import verify as v


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta=v.check()
        cls.logs=v.expand(cls.meta,"logs")
        cls.scripts=v.expand(cls.meta,"scripts")
        cls.inputs=json.loads(gzip.decompress((v.HERE/"export.json.gz").read_bytes()))
        cls.patch=gzip.decompress((v.HERE/"release.patch.gz").read_bytes())

    def test_all_disconnects(self):
        for name in ("normal",*v.DISABLED):
            key="guards/"+name+".log"
            with self.subTest(key=key):
                broken=self.logs.copy()
                del broken[key]
                self.assertRaises(ValueError,v.check_graph,broken)
                broken[key]=self.logs["guards/normal.log" if name!="normal" else "guards/VNNI=0.log"]
                self.assertRaises(ValueError,v.check_graph,broken)
        extra=dict(self.logs)
        extra["guards/new.log"]="PASS Granite pipeline disabled\n"
        self.assertRaises(ValueError,v.check_graph,extra)

    def test_hidden_totals(self):
        normal=self.logs["guards/normal.log"]
        for part in v.GRAPH.split()[3:]:
            broken=dict(self.logs)
            broken["guards/normal.log"]=normal.replace(part,part+"0")
            self.assertRaises(ValueError,v.check_graph,broken)

    def test_delta(self):
        scripts=self.scripts.copy()
        scripts["delta.diff"]=scripts["delta.diff"].replace("LLMCPU_PREFETCH","LLMCPU_OTHER")
        self.assertRaises(ValueError,v.check_delta,self.meta,scripts,self.patch)
        raw=self.patch.replace(b"LLMCPU_TEST_GRANITE_LAYERS",b"LLMCPU_OTHER")
        self.assertRaises(ValueError,v.check_delta,self.meta,self.scripts,raw)

    def test_native_identity(self):
        for name in ("observer","native","checker","server","tree"):
            meta=self.meta.copy()
            meta[name]="0"*64
            self.assertRaises(ValueError,v.check_session,meta,self.logs,self.inputs,self.scripts)
        for key in ("linked.sha256","compile.log","stage.log","pipepre.log","native-guard.log","kv512.log"):
            logs=self.logs.copy()
            logs[key]=""
            self.assertRaises(ValueError,v.check_session,self.meta,logs,self.inputs,self.scripts)

    def test_hook_identity(self):
        for name in self.meta["after"]:
            inputs=dict(self.inputs)
            inputs[name]="f"*64
            self.assertRaises(ValueError,v.check_session,self.meta,self.logs,inputs,self.scripts)


if __name__=="__main__":
    unittest.main()
