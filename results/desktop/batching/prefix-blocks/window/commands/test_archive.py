"""Exercise labels, transcripts, smoke exclusions and fixed scheduler identity."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import archive
import audit


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = archive.ordered(archive.RAW.glob("*.json"))
        cls.key = "window52-smoke_qwen3-0.6b"
        cls.path = cls.files[cls.key]
        cls.doc = audit.parse(cls.path.read_bytes())

    def test_complete(self):
        with self.assertRaisesRegex(ValueError,"Missing command"):
            archive.output({self.key:self.path},True)
        self.assertNotIn("whole",self.doc["summary"])
        self.assertEqual(len(archive.stdin()),18721)
        self.assertEqual(audit.digest(archive.stdin()),audit.STDIN)

    def test_wrong_label_or_log(self):
        with TemporaryDirectory() as folder:
            for name in ("window52-chat_qwen3-0.6b","window52-smoke_granite-moe",self.key):
                path = Path(folder)/(name+".json")
                path.write_bytes(self.path.read_bytes())
                path.with_suffix(".log").write_bytes(self.path.with_suffix(".log").read_bytes()+b" ")
                with self.subTest(name=name),self.assertRaises(ValueError):
                    archive.inspect(path,{})

    def test_altered(self):
        for path,value in ((("meta","source_sha256",audit.COMMAND),"a"*64),
                           (("launches",1,"arrivals_ns"),[1]*8),
                           (("answers",0,"response"),"Different"),
                           (("meta","server_sha256"),"a"*64),
                           (("launches",1,"argv",-1),"4")):
            doc = deepcopy(self.doc)
            node = doc
            for field in path[:-1]:
                node = node[field]
            node[path[-1]] = value
            with self.subTest(field=path),self.assertRaises(ValueError):
                audit.verify(doc,archive.PINS)

    def test_raw_timing_and_wrong_prompt(self):
        model = self.doc["meta"]["model"]
        m = audit.metadata(model,True,False,archive.PINS)
        expected = archive.lengths()
        rows = deepcopy(self.doc["answers"])
        for row,(name,length) in zip(rows,expected[model],strict=True):
            self.assertEqual(row["id"],name)
            row["prompt_tokens"] = length
        data = audit.stdout(rows)
        launches = [audit.launch(m,arm,j,data,10**10,[k*10**9 for k in range(1,9)])
                    for j,pair in enumerate(audit.order(m),1) for arm in pair]
        sample = dict(meta=m,launches=launches,answers=rows,summary=audit.summarize(m,rows,launches))
        with TemporaryDirectory() as folder:
            path = Path(folder)/("window52-raw_"+model+".json")
            path.write_bytes(json.dumps(sample).encode())
            path.with_suffix(".log").write_bytes(archive.transcript(sample,audit.digest(path.read_bytes())))
            archive.inspect(path,expected)
            expected[model][0] = ("Amina",1)
            with self.assertRaisesRegex(ValueError,"Raw input lengths"):
                archive.inspect(path,expected)


if __name__=="__main__":
    unittest.main()
