"""Test archive integrity with synthetic CPU traces. No server or model is needed."""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect
import test_windows
import windows


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {k:test_windows.example(k) for k in collect.HOSTS}
        cls.info = dict(sources=windows.PINS,servers=windows.SERVERS)
        match = collect.trajectory(cls.docs["normal"])
        cls.refs = {"check":("1"*64,match),"avx2":("2"*64,match)}

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root/"serve"
        self.folder.mkdir()
        for k in collect.FIXED:
            (self.folder/k).write_bytes((collect.HERE/k).read_bytes())
        self.paths = {}
        with windows.driver(windows.PINS) as (p,_,_,_):
            for key,doc in self.docs.items():
                path = self.root/collect.names(key)[0]
                self.paths[key] = path
                raw = collect.encode(doc)
                path.write_bytes(raw)
                with redirect_stdout(StringIO()) as out:
                    windows.show(p,doc,raw)
                path.with_suffix(".log").write_text(out.getvalue())

    def run_cli(self,*options):
        with patch.object(collect,"native",return_value=self.info),\
             patch.object(collect,"controls",return_value=self.refs),redirect_stdout(StringIO()):
            collect.main(list(map(str,options)),self.folder)

    def test_incremental(self):
        self.run_cli("--initialize","--add",self.paths["normal"])
        with self.assertRaisesRegex(ValueError,"Missing"):
            self.run_cli("--complete")
        self.run_cli("--add",self.paths["external"],"--require","external")
        self.run_cli("--add",self.paths["restricted"],"--complete","--compare",self.root)
        self.run_cli("--complete")
        index = json.loads((self.folder/collect.INDEX).read_bytes())
        self.assertEqual(index["native"],self.info)
        for key,record in index["captures"].items():
            self.assertEqual(record["trajectory_sha256"],collect.digest(self.refs["check"][1]))
            self.assertEqual(record["server"],windows.SERVERS[key])
            for name in collect.names(key):
                raw = (self.root/name).read_bytes()
                self.assertEqual(record["files"][name],dict(bytes=len(raw),sha256=collect.digest(raw)))
                self.assertEqual(gzip.decompress((self.folder/"raw"/(name+".gz")).read_bytes()),raw)
        self.assertEqual(set(index["captures"]),set(collect.HOSTS))
        (self.folder/collect.TABLE).write_text("different table")
        with self.assertRaisesRegex(ValueError,"Changed archive"):
            self.run_cli()

    def test_invalid_import(self):
        path = self.paths["normal"]
        original = path.read_bytes()
        path.write_bytes(self.paths["external"].read_bytes())
        with self.assertRaises(ValueError):
            self.run_cli("--add",path)
        path.write_bytes(original)
        path.with_suffix(".log").write_text("different transcript")
        with self.assertRaisesRegex(ValueError,"Different console"):
            self.run_cli("--add",path)
        with self.assertRaisesRegex(ValueError,"Missing"):
            self.run_cli("--add",path,"--require","restricted")
        self.assertFalse((self.folder/"raw").exists())

    def test_protect_originals(self):
        key = "external"
        path = self.paths[key]
        self.run_cli("--add",path)
        log = path.with_suffix(".log")
        old = log.read_bytes()
        log.write_bytes(old+b"extra")
        with self.assertRaisesRegex(ValueError,"Cannot replace"):
            self.run_cli("--add",path)
        with self.assertRaisesRegex(ValueError,"Different source"):
            self.run_cli("--compare",self.root)
        self.run_cli()
        path.with_suffix(".rejected.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"rejected"):
            self.run_cli("--compare",self.root)
        (self.folder/"raw"/"untracked").touch()
        with self.assertRaisesRegex(ValueError,"Unexpected or missing"):
            self.run_cli()

    def test_cross_build(self):
        for k in collect.HOSTS:
            self.assertEqual(collect.trajectory(self.docs[k]),self.refs["check"][1])
        for mutate in (lambda d:d["rows"][0]["tokens"].reverse(),
                       lambda d:d["rows"][0]["timings"].update(cache_n=1),
                       lambda d:d["rows"][1].update(input_sha256="0"*64),
                       lambda d:d["summary"]["scores"]["4096"].reverse(),
                       lambda d:d["launches"]["wide"]["events"].reverse()):
            changed = deepcopy(self.docs["external"])
            mutate(changed)
            self.assertNotEqual(collect.trajectory(changed),self.refs["check"][1])
        with patch.dict(self.refs,{"avx2":("2"*64,b"other")}):
            with self.assertRaisesRegex(ValueError,"Changed score or answer"):
                self.run_cli("--add",self.paths["external"])
        self.assertFalse((self.folder/"raw").exists())


if __name__=="__main__":
    unittest.main()
