"""Mutation checks for the historical four-report archive, without any model runs."""
from copy import deepcopy
import unittest

import results as r
import study


class Reports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records={p.stem:r.pair(p) for p in r.RAW.glob("*.json")}
        cls.label="retained54-mapped"
        cls.saved=study.load(r.RAW/(cls.label+".json"))
        cls.reference=r.reference(cls.label)

    def test_complete(self):
        r.check_native()
        complete=r.verify(self.records,True)
        self.assertEqual(len(complete),4)
        self.assertIn("41,290,200",r.table(complete).decode())

    def test_transcript(self):
        missing=dict(self.records)
        missing.pop(self.label)
        with self.assertRaises(ValueError):
            r.verify(missing,True)
        for which in (0,1):
            data=list(self.records[self.label])
            data[which]+=b"\n"
            with self.assertRaises(ValueError):
                r.verify({self.label:data},False)

    def test_reference(self):
        other=r.reference("retained54-repack")
        with self.assertRaises(ValueError):
            r.check_report(self.label,self.saved,other)
        for field in ("logits_sha256","prefill_sha256","prompt_sha256","prompt","greedy","repack"):
            altered=deepcopy(self.reference)
            altered["run"][field]=None
            with self.assertRaises(ValueError):
                r.check_report(self.label,self.saved,altered)

    def test_counters(self):
        for field in ("on","taken","worker_products","gates","cpu_ns","major"):
            d=deepcopy(self.saved)
            d["run"]["samples"][1][field]=None
            with self.assertRaises(ValueError):
                r.check_report(self.label,d,self.reference)
        for field in ("off_first","paired","paired_mad","wins","block_median"):
            d=deepcopy(self.saved)
            d["summary"]["wall_ns"][field]=-1
            with self.assertRaises(ValueError):
                r.check_report(self.label,d,self.reference)

    def test_unwind(self):
        c=study.load(r.HERE/"coff.json")
        x,p=bytes.fromhex(c["xdata"]),bytes.fromhex(c["pdata"])
        size=c["sections"][".text"]["bytes"]
        for i in (0,2,5,6,42,46):
            altered=bytearray(x)
            altered[i]^=1
            with self.assertRaises(ValueError):
                r.coff.unwind(altered,p,size)
        with self.assertRaises(ValueError):
            r.coff.unwind(x,p,size+1)


if __name__=="__main__":
    unittest.main()
