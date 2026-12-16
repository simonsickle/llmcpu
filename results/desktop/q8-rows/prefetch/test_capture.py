"""Check shape and order accounting, output evidence and qualification boundaries."""
from collections import Counter
from itertools import permutations
import unittest

import capture as c


def fixture():
    lines,checks = [],[]
    for i,(width,rows) in enumerate(c.SHAPES):
        n = -(-(64<<20)//(width//32*34*rows))
        strips,passes = (n,1) if i<6 else (1,n)
        fields = [width,rows,strips,passes]
        code = f"{100+i:016x}"
        checks.append("\t".join(map(str,[*fields,code])))
        for r in range(10):
            for j,arm in enumerate(c.order(r)):
                entry = [*fields,r,j,arm,100 if arm=="x8" else 80,code]
                lines.append("\t".join(map(str,entry)))
    return ("\n".join(lines)+"\n").encode(),("\n".join(checks)+"\nPASS\n").encode()


class Screening(unittest.TestCase):
    def test_balance(self):
        rounds = [c.order(i) for i in range(10)]
        for column in zip(*rounds,strict=True):
            self.assertEqual(Counter(column),Counter(c.ARMS*2))
        edges = Counter(edge for row in rounds for edge in zip(row,row[1:]))
        self.assertEqual(edges,Counter({p:2 for p in permutations(c.ARMS,2)}))

    def test_work(self):
        raw,log = fixture()
        codes = c.scores(log)
        for rows in c.stats(raw,codes).values():
            self.assertEqual(c.aggregate(rows),(1.25,60,1.25,1.25,1.25,1.25,True))
            self.assertEqual(rows[0]["a"],1088*128*482/100)
            self.assertEqual(rows[5]["a"],1088*151936/100)
            self.assertEqual(rows[-3],rows[0])
        self.assertIn(b"60/60",c.report(raw,codes))

    def test_gate(self):
        raw,log = fixture()
        rows = c.stats(raw,c.scores(log))["t0_8"]
        for r in rows[:4]:
            r["wins"]=5
        rows[0]["paired"]=.985
        rows[-1]["paired"]=.95
        self.assertTrue(c.aggregate(rows)[-1])
        for i,k,v in ((0,"paired",.98499),(-1,"paired",.94999),(0,"wins",4)):
            bad = [r.copy() for r in rows]
            bad[i][k]=v
            self.assertFalse(c.aggregate(bad)[-1])
        for k,v in (("paired",1.04),("base_first",1.02),("hint_first",1.02)):
            self.assertFalse(c.aggregate([r|{k:v} for r in rows])[-1])

    def test_records(self):
        raw,log = fixture()
        checks = c.scores(log)
        for bad in (raw[:-1],raw+raw,raw.replace(b"1024",b"2048",1),raw.replace(b"x8",b"t0_8",1),
                    raw.replace(b"\t100\t",b"\t0\t",1),raw.replace(b"0064\n",b"0065\n",1),
                    raw.replace(b"0064\n",b"0065\n"),raw.replace(b"0064\n",b"BAD\n")):
            with self.assertRaises(ValueError):
                c.stats(bad,checks)
        for bad in (log[:-1],log+log,log.replace(b"1024",b"2048",1),log.replace(b"PASS",b"FAIL")):
            with self.assertRaises(ValueError):
                c.scores(bad)

    @unittest.skipUnless((c.HERE/"receipt.json").is_file(),"needs recorded sweep")
    def test_archive(self):
        data = {k:(c.HERE/k).read_bytes() for k in (*c.TOOLS,*c.RAW,"receipt.json")}
        self.assertEqual(c.validate(data,False),(c.HERE/"summary.md").read_bytes())
        for k in (*c.RAW,"generate.py","bench.cpp","build.sh","sources.sha256"):
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.validate(data|{k:data[k]+b"x"},False)


if __name__=="__main__":
    unittest.main()
