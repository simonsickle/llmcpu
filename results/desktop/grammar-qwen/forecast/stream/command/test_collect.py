"""Offline tests of archive admission, record pairing and readback."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import unittest
from unittest.mock import patch

import collect as c
from collect import caps
from test_caps import sample


def fixture(key):
    return dict(model=c.MODELS[key],config={"server_sha256":caps.baseline()[caps.BINARY]},
                summary=c.reference(key))


def pair(key,doc):
    return {c.name(key,"json"):caps.encode(doc),c.name(key,"log"):caps.console(doc)}


def files():
    parent = caps.baseline()
    changed = {name:c.digest(name.encode()) for name in c.FILES}
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in changed).encode()
    return {"launch.sha256":caps.ledger(parent|changed),"base.txt":b"a"*64+b"\n",
            "before.sha256":caps.ledger({k:parent[k] for k in changed}),"after.sha256":caps.ledger(changed),
            "release.patch.gz":gzip.compress(delta,mtime=0)}


class Archive(unittest.TestCase):
    def test_source(self):
        meta = files()
        c.manifest(meta,None)
        for k,v in (("before.sha256",b""),("after.sha256",b""),("base.txt",b"main\n"),
                    ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n",mtime=0))):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(meta|{k:v},None)

    def test_server(self):
        meta = files()
        entries = caps.table(meta["launch.sha256"])
        entries[caps.BINARY] = "f"*64
        with self.assertRaises(ValueError):
            c.manifest(meta|{"launch.sha256":caps.ledger(entries)},None)

    def test_default(self):
        for key in c.MODELS:
            rows = c.reference(key)
            self.assertEqual(rows["63"],rows["default"])
            self.assertGreater(rows["15"]["seed"],0)
            self.assertEqual(rows["15"]["wide"],0)
            self.assertLessEqual(rows["15"]["width"],16)
            self.assertEqual((rows["31"]["width"],rows["63"]["width"]),(32,64))

    def test_replay(self):
        key = "q2-check"
        doc = fixture(key)
        raw = pair(key,doc)
        with patch.object(caps,"validate",side_effect=lambda body,p:json.loads(body)):
            self.assertIn(b"Same check",c.report(c.replay(raw,b"")))
            for bad in ({}, {c.name(key,"json"):b"{}"}, raw|{"x":b""},
                        raw|{c.name(key,"log"):b""},pair("q3-check",doc)):
                with self.assertRaises(ValueError):
                    c.replay(bad,b"")
            for k in c.LIMITS:
                bad = fixture(key)
                bad["summary"][k]["offered"] += 1
                with self.subTest(limit=k),self.assertRaises(ValueError):
                    c.replay(pair(key,bad),b"")

    def test_incremental(self):
        with TemporaryDirectory() as work:
            src = Path(work)
            out = src/"study"
            out.mkdir()
            for k in c.archive.TOOLS:
                (out/k).write_text(k)
            opts = []
            for k,v in files().items():
                arg = next(name for name,path in c.archive.INPUTS.items() if path==k)
                (src/k).write_bytes(gzip.decompress(v) if arg=="patch" else v)
                opts.extend(["--"+arg,str(src/k)])
            pins = (src/"launch.sha256").read_bytes()
            for k,model in c.MODELS.items():
                for name,body in pair(k,sample(pins,model)).items():
                    (src/name).write_bytes(body)
            first,second = (str(src/c.name(k,"json")) for k in c.MODELS)
            with self.assertRaises(ValueError):
                c.main(opts+["--add",first,"--complete"],out)
            self.assertFalse((out/"raw").exists())
            c.main(opts+["--add",first],out)
            rejected = Path(second).with_suffix(".rejected.json")
            rejected.write_text("{}")
            with self.assertRaises(ValueError):
                c.main(["--add",second],out)
            rejected.unlink()
            c.main(["--add",second,"--complete","--compare",work],out)
            c.main(["--complete"],out)
            Path(second).with_suffix(".log").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.main(["--compare",work],out)
            (out/"summary.md").write_text("changed")
            with self.assertRaises(ValueError):
                c.main([],out)


if __name__=="__main__":
    unittest.main()
