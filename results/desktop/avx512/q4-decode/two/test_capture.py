"""Replay synthetic pairs, strict gate boundaries and archived score evidence."""
from fractions import Fraction
import unittest

import capture as c


def fixture():
    records,log = [],[]
    for repeat in (False,True):
        for width in (1024,1536,2560,3072,8960,9728):
            n = -(-(64<<20)//(128*(width//256)*144))
            shape = (width,128,1,n) if repeat else (width,128,n,1)
            code = f"{len(log)+100:016x}"
            log.append("\t".join(map(str,(*shape,code))))
            for r,dual_first in enumerate((0,1,1,0,1,0,0,1)):
                for slot in (0,1):
                    arm = "dual" if dual_first!=slot else "x1"
                    ns = 80 if arm=="dual" else (96 if dual_first else 104)
                    records.append("\t".join(map(str,(*shape,r,slot,arm,ns,code))))
    return ("\n".join(records)+"\n").encode(),("\n".join(log)+"\nPASS\n").encode()


class Trial(unittest.TestCase):
    def test_work(self):
        raw,log = fixture()
        rows = c.stats(raw,c.scores(log))
        self.assertEqual(len(rows),12)
        self.assertEqual(rows[:6],rows[6:])
        self.assertEqual(rows[0]["a"],128*4*144*911/100)
        self.assertEqual(rows[0]["b"],128*4*144*911/80)
        self.assertEqual(c.aggregate(rows),(1.25,1.3,1.2,48,1.25,True))
        self.assertIn(b"48/48",c.report(rows,dict(processor="test",cpu=0)))
        # A tie awards no win, even when the surrounding pairs favor B.
        tied = raw.replace(b"\tx1\t104\t",b"\tx1\t80\t",1)
        self.assertEqual(c.aggregate(c.stats(tied,c.scores(log)))[3],47)

    def test_gate(self):
        raw,log = fixture()
        rows = c.stats(raw,c.scores(log))
        rows[0]["wins"]=rows[1]["wins"]=0
        rows[0]["paired"]=rows[-1]["paired"]=Fraction(97,100)
        self.assertTrue(c.aggregate(rows)[-1])
        for i,key,value in ((2,"wins",7),(0,"paired",Fraction(969,1000)),(-1,"paired",Fraction(969,1000))):
            altered = [r.copy() for r in rows]
            altered[i][key] = value
            self.assertFalse(c.aggregate(altered)[-1])
        for key,limit in (("paired",106),("ab",102),("ba",102)):
            exact = [r|{key:Fraction(limit,100)} for r in rows]
            self.assertFalse(c.aggregate(exact)[-1])
            exact[0][key] += Fraction(1,10**20)
            self.assertTrue(c.aggregate(exact)[-1])

    def test_records(self):
        raw,log = fixture()
        refs = c.scores(log)
        for bad in (raw[:-1],raw+raw,raw.replace(b"1024",b"2560",1),raw.replace(b"x1",b"dual",1),
                    raw.replace(b"\t80\t",b"\t0\t",1),raw.replace(b"\t80\t",b"\t080\t",1),
                    raw.replace(b"\t80\t",b"\t9223372036854775808\t",1),
                    raw.replace(b"0064\n",b"0066\n",1),raw.replace(b"0064\n",b"0066\n"),
                    raw.replace(b"\n",b"\r\n"),raw.replace(b"\t0\t0\tx1",b"\t1\t0\tx1",1)):
            with self.assertRaises(ValueError):
                c.stats(bad,refs)
        for bad in (log[:-1],log+log,log.replace(b"128",b"129",1),log.replace(b"PASS",b"FAIL"),
                    log.replace(b"0064",b"006G")):
            with self.assertRaises(ValueError):
                c.scores(bad)

    def test_receipt(self):
        raw,log = fixture()
        tools = {k:k.encode() for k in c.TOOLS}
        tools["sources.sha256"] = (c.HERE/"sources.sha256").read_bytes()
        data = tools|{"guard.log":c.GUARD,"check.log":log,"timings.tsv":raw}
        data["receipt.json"] = c.encoded(dict(base=c.BASE,processor="sample",cpu=0,
            compilers=["cc","c++","g++"],products={k:c.digest(k.encode()) for k in c.PRODUCTS},
            logs={k:c.digest(data[k]) for k in c.RAW},inputs=c.digest(c.ledger(tools))))
        self.assertIn(b"48/48",c.validate(data,False))
        for k in data:
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.validate(data|{k:data[k]+b"x"},False)

    @unittest.skipUnless((c.HERE/"receipt.json").exists(),"needs recorded sweep")
    def test_archive(self):
        data = {k:(c.HERE/k).read_bytes() for k in (*c.TOOLS,*c.RAW,"receipt.json")}
        self.assertEqual(c.validate(data,False),(c.HERE/"summary.md").read_bytes())


if __name__=="__main__":
    unittest.main()
