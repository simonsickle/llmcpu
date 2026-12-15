"""Model-free negative checks for the release importer and timing replay."""
from copy import deepcopy
import json
import unittest

import bundle
import guard
import table
from test_study import score,timing


def encode(data):
    return (json.dumps(data,separators=(",",":"))+"\n").encode()


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc=score()
        cls.stem=bundle.name("queue","q3")
        cls.receipt=dict(server_sha256=cls.doc["server_sha256"],source=cls.doc["source"])
        cls.body=encode(cls.doc)
        cls.log=bundle.replay(cls.doc)

    def test_import(self):
        out=bundle.verify(self.stem,self.body,self.log,None,self.receipt)
        self.assertEqual(out["summary"],self.doc["summary"])
        for wrong in ("natural","queueavx2","widths","time3","cli"):
            with self.assertRaises(ValueError):
                bundle.verify(bundle.name(wrong,"q3"),self.body,self.log,None,self.receipt)
        for log in (self.log[:-1],self.log.replace(b"eight 1",b"eight 0"),self.log+b"later\n"):
            with self.assertRaises(ValueError):
                bundle.verify(self.stem,self.body,log,None,self.receipt)

    def test_assignment_and_probe(self):
        bad=deepcopy(self.doc)
        run=bad["rounds"][0]["pool8"]
        for label in ("warm","rows","reset"):
            records=run[label]
            records[0],records[1]=records[1],records[0]
            # Reversing two concurrent submissions can be valid. Change a
            # client assignment as well to require an invalid initial pool.
            if label=="rows":
                records[0]["slot"],records[1]["slot"]=records[1]["slot"],records[0]["slot"]
            with self.assertRaises(ValueError):
                guard.validate(bad)
            if label=="rows":
                records[0]["slot"],records[1]["slot"]=records[1]["slot"],records[0]["slot"]
            records[0],records[1]=records[1],records[0]
        run["reset"][0]["stop"]="eos"
        with self.assertRaises(ValueError):
            bundle.verify(self.stem,encode(bad),self.log,None,self.receipt)

    def test_rotation_and_proof(self):
        data=timing(self.body)
        stem=bundle.name("time3","q3")
        self.assertEqual(bundle.proof_id(stem),self.stem)
        self.assertEqual(bundle.command(stem),["qwen3-0.6b","--scenario","queue","--proof",
                                              "eight60-queue-q3.json","--rounds","3"])
        result=bundle.verify(stem,encode(data),bundle.replay(data),self.body,self.receipt)
        self.assertEqual(result["summary"],data["summary"])
        with self.assertRaises(ValueError):
            bundle.verify(stem,encode(data),bundle.replay(data),self.body+b"\n",self.receipt)
        with self.assertRaises(ValueError):
            bundle.verify(bundle.name("time6","q3"),encode(data),bundle.replay(data),self.body,self.receipt)
        first,second=table.order_splits(data["rounds"],"exact")
        self.assertIn("(2)",first)
        self.assertIn("(1)",second)

    def test_external_reference(self):
        for tag in ("q3","granite"):
            self.assertEqual(len(table.archived_pilot("queue",tag)),16)
            self.assertEqual(len(table.archived_pilot("widths",tag)),26)
        rows=self.doc["rounds"][0]["solo"]["rows"]
        self.assertEqual(table.compare(rows,rows),("16/16","184/184"))
        other=deepcopy(rows)
        other[0]["scores_sha256"][0]="0"*64
        self.assertEqual(table.compare(rows,other),("16/16","183/184"))
        other[0]["input_sha256"]="0"*64
        with self.assertRaises(ValueError):
            table.compare(rows,other)


if __name__=="__main__":
    unittest.main()
