"""Offline rejection tests for report identities, transcript pairing and publication tables."""
from copy import deepcopy
import unittest

import archive as ar
import report
from test_four import fixture, timed
import work as w


def streams(k,d):
    body=w.encode(d)+b"\n"
    lines=[ar.line(e) for e in d["launches"]]+[f"Verified {k}.json {w.sha(body)}"]
    return body,("\n".join(lines)+"\n").encode()


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score=fixture()
        m=cls.score["meta"]
        cls.identity=m["server_sha256"],m["sources"]
        cls.key="four64-q3-repack-auto-scores"
        cls.body,cls.log=streams(cls.key,cls.score)

    def test_identity(self):
        with self.assertRaises(ValueError):
            ar.verify(self.key,self.body,self.log,("1"*64,self.identity[1]),None)
        with self.assertRaises(ValueError):
            ar.verify("four64-q3-mapped-auto-scores",self.body,self.log,self.identity,None)
        with self.assertRaises(ValueError):
            ar.verify(self.key,self.body,self.log+b"extra\n",self.identity,None)

    def test_linked_clock(self):
        key="four64-q3-repack-auto-time6-512"
        doc=timed(self.score)
        doc["meta"]["proof_sha256"]=w.sha(self.body)
        s=ar.verify(self.key,self.body,self.log,self.identity,None)
        t=ar.verify(key,*streams(key,doc),self.identity,lambda k:(self.body,self.log))
        index={self.key:s,key:t}
        ar.coverage(index,False,False)
        self.assertIn(b"15/15",report.render(index))
        self.assertIn(b"6/6",report.render(index))
        bad=deepcopy(index)
        bad[key]["proof_sha256"]="2"*64
        with self.assertRaises(ValueError): ar.coverage(bad,False,False)
        with self.assertRaises(ValueError): ar.coverage(index,True,False)

    def test_paths(self):
        for k in ("../four64-q3-repack-auto-scores","four64-granite-packed-auto-scores",
                  "four64-q3-repack-auto-time6-128","four64-q3-repack-avx2-time5-512"):
            with self.assertRaises(ValueError): ar.label(k)


if __name__=="__main__":
    unittest.main()
