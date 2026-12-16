"""Offline checks for incremental storage and the independent build and control comparisons."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
import test_abi


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"serve"
        self.folder.mkdir()
        for k in c.FIXED:
            (self.folder/k).write_text(k)
        servers = {"normal":"a"*64,"external":"b"*64}
        self.link = c.encode(dict(source="c"*64,products=dict(control="d"*64,**servers)))
        (self.folder/"link.json").write_bytes(self.link)
        control = json.loads((c.BASE/"windows/serve/captures.json").read_bytes())
        self.files = {}
        for phase in c.MODES:
            flags = list(c.abi.EXPECTED) if phase=="check" else []
            info = dict(prompt_ids=6656,output_ids=12,fp32_per_arm=1823232,
                        markers=dict(normal=flags,external=flags[::-1]),
                        trajectory=control["captures"]["normal"]["trajectory_sha256"])
            doc = dict(phase=phase,link_sha256=c.digest(self.link),runs=dict(server_sha256=servers),summary=info)
            path = self.files[phase] = self.root/c.names(phase)[0]
            path.write_bytes(c.encode(doc))
            path.with_suffix(".log").write_bytes(self.console(doc))

    @staticmethod
    def console(doc):
        return (doc["phase"]+"\n").encode()

    def run_cli(self,*args):
        # Exercise the archive itself. test_abi.py covers the model protocol.
        with patch.object(c,"verify_build",return_value=self.link), \
             patch.object(c.abi,"validate",side_effect=lambda body,link:json.loads(body)), \
             patch.object(c.abi,"console",side_effect=self.console), redirect_stdout(StringIO()):
            c.main(list(map(str,args)),self.folder)

    def test_incremental(self):
        self.run_cli("--add",self.files["check"],"--require","check")
        with self.assertRaisesRegex(ValueError,"Incomplete coverage"):
            self.run_cli("--complete")
        self.run_cli("--add",self.files["avx2"],"--complete","--compare",self.root)
        self.run_cli("--complete","--add",self.files["avx2"])
        rows = json.loads((self.folder/"captures.json").read_bytes())["captures"]
        for key in c.MODES:
            for name in c.names(key):
                raw = (self.root/name).read_bytes()
                self.assertEqual(rows[key]["files"][name],dict(bytes=len(raw),sha256=c.digest(raw)))
                self.assertEqual(gzip.decompress((self.folder/"raw"/(name+".gz")).read_bytes()),raw)

    def test_full_protocol_replay(self):
        # Use both archived-trajectory fixtures with the real driver and transcript.
        for phase,path in self.files.items():
            doc,link = test_abi.example(phase=="avx2")
            path.write_bytes(c.abi.encode(doc))
            path.with_suffix(".log").write_bytes(c.abi.console(doc))
        (self.folder/"link.json").write_bytes(link)
        with patch.object(c,"verify_build",return_value=link), redirect_stdout(StringIO()):
            c.main(["--add",*map(str,self.files.values()),"--complete"],self.folder)
            c.main(["--complete","--compare",str(self.root)],self.folder)

    def test_different_work_or_build(self):
        path = self.files["check"]
        raw = path.read_bytes()
        for at,key,bad in [("summary","trajectory","e"*64),("summary","prompt_ids",6655),
                           ("summary","fp32_per_arm",1823231),("summary","output_ids",11),
                           ("summary","markers",dict(normal=[],external=[])),
                           ("runs","server_sha256",dict(normal="b"*64,external="a"*64)),
                           (None,"phase","avx2"),(None,"link_sha256","d"*64)]:
            doc = json.loads(raw)
            (doc[at] if at else doc)[key] = bad
            path.write_bytes(c.encode(doc))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_cli("--add",path)
            self.assertFalse((self.folder/"raw").exists())

    def test_restricted_marker(self):
        path = self.files["avx2"]
        doc = json.loads(path.read_bytes())
        doc["summary"]["markers"]["external"] = list(c.abi.EXPECTED)
        path.write_bytes(c.encode(doc))
        with self.assertRaisesRegex(ValueError,"first-use"):
            self.run_cli("--add",path)

    def test_incomplete_log_or_rejected(self):
        path = self.files["check"]
        path.with_suffix(".log").write_bytes(b"truncated\n")
        with self.assertRaisesRegex(ValueError,"Changed console"):
            self.run_cli("--add",path)
        path.with_suffix(".rejected.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"Rejected"):
            self.run_cli("--add",path)

    def test_refuse_overwrite_or_changed_original(self):
        path = self.files["check"]
        self.run_cli("--add",path)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"Cannot replace"):
            self.run_cli("--add",path)
        with self.assertRaisesRegex(ValueError,"Different originals"):
            self.run_cli("--compare",self.root)

    def test_damaged_archive(self):
        self.run_cli("--add",self.files["avx2"])
        for k in (*c.OUTPUT,"link.json","abi.py"):
            path = self.folder/k
            body = path.read_bytes()
            path.write_bytes(body+b" ")
            with self.subTest(file=k), self.assertRaises(ValueError):
                self.run_cli()
            path.write_bytes(body)
        (self.folder/"raw"/"extra").write_bytes(b"")
        with self.assertRaisesRegex(ValueError,"Incomplete or unknown"):
            self.run_cli()


if __name__=="__main__":
    unittest.main()
