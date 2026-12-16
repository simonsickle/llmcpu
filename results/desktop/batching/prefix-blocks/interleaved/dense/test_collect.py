"""Check the earlier archive contract plus dense controls, prior answers and exact grading."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
import test_office as example

r = c.r
PINS = c.HERE/"launch.sha256"
with patch.dict(sys.modules,{"test_holds":example}):
    prior = r.helper(r.BASE/"interleaved/test_collect.py",
                     "77e14b4fe4940ea87cc122f0b1a69020ae5a2af0ef2d8d1eb5fd857d18b9b002")
metadata = prior.metadata


class Archive(prior.Archive):
    @classmethod
    def setUpClass(cls):
        prior.PINS = PINS
        super().setUpClass()

    def test_dense_controls(self):
        info = json.loads(self.meta["build.json"])
        for k,v in (("controls",{}),("patch","e"*64),("source","a"*64),("database",info["server"])):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(info|{k:v})},None)
        doc = deepcopy(self.docs["q2-check"])
        doc["launches"][1]["launch"]["slots"][1]["llmcpu_prefix_dense"] = "qwen3-4b"
        with self.assertRaises(ValueError):
            c.diagnostics(doc)
        doc = deepcopy(self.docs["q3-avx2"])
        doc["launches"][3]["markers"] = doc["launches"][2]["markers"]
        with self.assertRaises(ValueError):
            c.diagnostics(doc)

    def test_scores(self):
        for key in ("q2-check","q3-avx2"):
            source = self.docs[key]
            c.diagnostics(source)
            for k,v in (("index",8),("slot",5),("cached",1),("ids",[1]),("trace",[])):
                doc = deepcopy(source)
                doc["launches"][-1]["rows"][-1][k] = v
                with self.subTest(k=k),self.assertRaises(ValueError):
                    c.diagnostics(doc)
            # Both settings agree on this forged score. The historical answer check must reject it.
            doc = deepcopy(source)
            for e in doc["launches"][:2]:
                lines = e["rows"][0]["trace"]
                lines[1] = lines[1][:-64]+"f"*64
            with self.assertRaisesRegex(ValueError,"Historical score"):
                c.diagnostics(doc)
            for k in ("total","slots","best","peak_kib","cached"):
                doc = deepcopy(source)
                doc["summary"]["edges"]["four"][k] = -1
                with self.subTest(k=k),self.assertRaises(ValueError):
                    c.diagnostics(doc)

    def test_directory(self):
        for key,expected in (("q2-check",5),("q3-avx2",8)):
            source = self.docs[key]
            self.assertEqual(source["summary"]["eight"]["quality"]["correct"],expected)
            for case in c.QUEUES:
                doc = deepcopy(source)
                doc["summary"][case]["quality"]["expected"][0] += " "
                with self.assertRaises(ValueError):
                    c.diagnostics(doc)
            doc = deepcopy(source)
            doc["summary"]["eight"]["historical_sha256"] = "a"*64
            with self.assertRaises(ValueError):
                c.diagnostics(doc)
        report = c.report(c.replay(self.raw,self.pins)).decode()
        for text in ("5/8","8/8","R145","R257","Willow","R264","First to last reply"):
            self.assertIn(text,report)
        cell = c.quoted(" |"+chr(96)+"\n")
        self.assertNotIn("|",cell)
        self.assertNotIn("\n",cell)
        self.assertEqual(cell.count(chr(96)),2)

    def test_field_without_end_of_turn(self):
        doc = deepcopy(self.docs["q2-check"])
        check = doc["summary"]["edges"]
        answer = check["answers"][0]
        self.assertEqual(answer["stop"],"limit")
        answer["response"] = check["quality"]["expected"][0]
        for e in doc["launches"][2:]:
            e["rows"][0]["answer"] = answer.copy()
            e["stdout"] = r.stdout(row["answer"] for row in e["rows"])
        c.diagnostics(doc)
        check["quality"]["exact"][0] = True
        check["quality"]["correct"] += 1
        with self.assertRaisesRegex(ValueError,"Directory grade"):
            c.diagnostics(doc)

    def test_append(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root = Path(tmp)
            folder = root/"archive"
            folder.mkdir()
            for name in c.archive.TOOLS:
                (folder/name).write_bytes(name.encode())
            for name,body in self.raw.items():
                (root/name).write_bytes(body)
            options = []
            for flag,name in c.archive.INPUTS.items():
                path = root/flag
                data = self.meta[name]
                path.write_bytes(gzip.decompress(data) if flag=="patch" else data)
                options.extend(("--"+flag,str(path)))
            files = [str(root/c.name(k,"json")) for k in c.CASES]
            c.archive.main(options+["--add",files[0],"--compare",str(root)],folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--add",str(root/c.name("q2-time","json"))],folder)
            c.archive.main(["--add",*files,"--complete","--compare",str(root)],folder)
            c.archive.main(["--complete"],folder)
            (folder/"summary.md").write_text("altered\n")
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[__file__,*rest])
