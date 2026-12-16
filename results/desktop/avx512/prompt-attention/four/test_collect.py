"""Exercise incremental imports and reject mismatches without a running model."""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
import four
import test_four


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {k:test_four.example(k=="avx2") for k in c.LABELS}

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name)
        self.folder = self.src/"archive"
        self.folder.mkdir()
        for k in c.FIXED:
            (self.folder/k).write_bytes((c.HERE/k).read_bytes())
        self.inputs = {}
        for key,doc in self.docs.items():
            report,log = c.names(key)
            body = c.encode(doc)
            with redirect_stdout(StringIO()) as out:
                four.show(doc,body)
            self.inputs[key] = self.src/report
            (self.src/report).write_bytes(body)
            (self.src/log).write_bytes(out.getvalue().encode())

    def invoke(self,*args):
        with patch.object(c,"native",return_value={"server":four.SERVER}),redirect_stdout(StringIO()):
            c.main(list(map(str,args)),self.folder)

    def test_append(self):
        self.invoke("--initialize","--add",self.inputs["check"],"--compare",self.src)
        with self.assertRaisesRegex(ValueError,"Missing"):
            self.invoke("--complete")
        self.invoke("--add",self.inputs["avx2"],"--require","avx2","--compare",self.src)
        self.invoke("--complete")
        data = json.loads((self.folder/"captures.json").read_bytes())["captures"]
        self.assertEqual(set(data),set(c.LABELS))
        self.assertEqual(data["check"]["trajectory_sha256"],data["avx2"]["trajectory_sha256"])
        for k in c.LABELS:
            for name in c.names(k):
                raw = (self.src/name).read_bytes()
                self.assertEqual(gzip.decompress((self.folder/"raw"/(name+".gz")).read_bytes()),raw)
                self.assertEqual(data[k]["files"][name],dict(bytes=len(raw),sha256=c.digest(raw)))
        (self.folder/"summary.md").write_text("changed")
        with self.assertRaisesRegex(ValueError,"Changed archive"):
            self.invoke()

    def test_protect_original(self):
        path = self.inputs["check"]
        self.invoke("--initialize","--add",path)
        with self.assertRaisesRegex(ValueError,"Fresh archive"):
            self.invoke("--initialize","--add",path)
        path.with_suffix(".log").write_bytes(b"new")
        with self.assertRaisesRegex(ValueError,"Cannot replace"):
            self.invoke("--add",path)
        with self.assertRaisesRegex(ValueError,"Source mismatch"):
            self.invoke("--compare",self.src)
        self.invoke()
        (self.folder/"raw"/"extra").touch()
        with self.assertRaisesRegex(ValueError,"Unexpected raw"):
            self.invoke()

    def test_invalid_inputs(self):
        path = self.inputs["check"]
        with self.assertRaisesRegex(ValueError,"automatic"):
            self.invoke("--initialize","--add",self.inputs["avx2"])
        with self.assertRaisesRegex(ValueError,"Wrong executable"):
            self.invoke("--initialize","--add",path,"--server-sha","1"*64)
        with self.assertRaisesRegex(ValueError,"Wrong source"):
            self.invoke("--initialize","--add",path,"--pins",path)
        log = path.with_suffix(".log")
        log.write_bytes(log.read_bytes()+b"extra")
        with self.assertRaisesRegex(ValueError,"Changed console"):
            self.invoke("--initialize","--add",path)
        path.write_bytes(self.inputs["avx2"].read_bytes())
        with self.assertRaisesRegex(ValueError,"Wrong CPU"):
            self.invoke("--initialize","--add",path)
        path.with_suffix(".rejected.json").touch()
        with self.assertRaisesRegex(ValueError,"rejected"):
            self.invoke("--initialize","--add",path)
        self.assertFalse((self.folder/"raw").exists())

    def test_duplicate_key(self):
        path = self.inputs["check"]
        path.write_bytes(b'{"settings":null,'+path.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError,"Repeated key"):
            self.invoke("--initialize","--add",path)
        self.assertFalse((self.folder/"raw").exists())

    def test_compare_settings(self):
        baseline = c.prior.trajectory(self.docs["check"])
        self.assertEqual(baseline,c.prior.trajectory(self.docs["avx2"]))
        # Isolate the cross-mode comparison from the per-file driver checks.
        for mutate in (lambda d:d["rows"][0]["tokens"].append(1),
                       lambda d:d["rows"][0].update(text="changed"),
                       lambda d:d["rows"][0]["timings"].update(cache_n=1),
                       lambda d:d["rows"][-1].update(input_sha256="other"),
                       lambda d:d["launches"]["wide"]["events"].reverse()):
            doc = deepcopy(self.docs["avx2"])
            mutate(doc)
            self.assertNotEqual(baseline,c.prior.trajectory(doc))
        with patch.object(c,"audit",side_effect=[self.docs["check"],doc]):
            with self.assertRaisesRegex(ValueError,"differ between CPU settings"):
                self.invoke("--initialize","--add",*self.inputs.values())
        self.assertFalse((self.folder/"raw").exists())


if __name__=="__main__":
    unittest.main()
