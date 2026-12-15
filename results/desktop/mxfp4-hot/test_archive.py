"""Offline changes that must be detected in native, synthetic and model evidence."""
from copy import deepcopy
import unittest

import admission
import archive
import audit
import fixtures
import report
import verify


class Tests(unittest.TestCase):
    def test_native(self):
        text=verify.native_log()
        cases=verify.native(text)
        self.assertEqual(sum(c["values"] for c in cases),2275200)
        for src,dst in [("slots=2 min=4","slots=1 min=4"),("checked=953280","checked=0"),
                        ("reused=990 busy=1","reused=989 busy=1"),("built=225","built=226"),
                        ("inactive=4","inactive=1"),("graphs=4 checked","graphs=44 checked")]:
            with self.assertRaises(ValueError):
                verify.native(text.replace(src,dst,1))
        # A competing writer may complete one more strip before the other threads.
        verify.native(text.replace("reused=448 busy=3","reused=449 busy=2"))

    def test_promotion(self):
        self.assertEqual(admission.counts([15]*4,2,4),(2,0,6))
        self.assertEqual(admission.counts([15]*5,2,4),(2,2,8))
        self.assertEqual(admission.counts([15]*4+[240]*8,2,4),(2,0,14))
        self.assertEqual(admission.counts([15]*4+[29],1,4),(1,1,4))
        # An absence removes a vote, so the fourth observation is too early.
        self.assertEqual(admission.counts([15,15,240,15,15],1,4)[0],0)
        self.assertEqual(admission.counts([15,15,240,15,15,15],1,4)[0],1)
        with self.assertRaises(ValueError):
            admission.counts([7],2,4)

    def test_trace(self):
        rows=[admission.counts(x,2,4) for x in admission.history()]
        self.assertEqual([3*sum(v) for v in zip(*rows,strict=True)][:2],[141,2847])

    def test_graph(self):
        meta=verify.build()
        d=audit.load(archive.RAW/"mxhot53-best.json")
        verify.synthetic(d,"best",meta)
        with self.assertRaises(ValueError):
            verify.synthetic(d,"drift",meta)
        for field,value in (("binary","1"*64),("steps",64),("summary",{})):
            with self.assertRaises(ValueError):
                verify.synthetic(dict(d,**{field:value}),"best",meta)
        for i in range(6):
            broken=deepcopy(d)
            broken["trials"][0]["pairs"][3][i]=0
            with self.assertRaises(ValueError):
                verify.synthetic(broken,"best",meta)

    def test_receipts(self):
        doc=fixtures.score("step")
        self.assertIn(b"Checking step upstream\n",archive.console("step",doc,b"{}"))
        with self.assertRaises(ValueError):
            verify.model({"step":doc},{},verify.build())
        text=report.service({"time":fixtures.timing()})
        self.assertTrue(any("remains unverified" in x for x in text))
        with self.assertRaises(ValueError):
            archive.decode(b'{"rounds":4,"rounds":8}')


if __name__=="__main__":
    unittest.main()
