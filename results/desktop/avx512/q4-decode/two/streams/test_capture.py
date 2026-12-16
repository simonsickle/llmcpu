"""Independent shape, Williams schedule, comparison and boundary tests."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import unittest

import capture as c

OBJECTS = None
CODES = ("1ffa902f31ab4aa6","38f8a6880e21d4b3","5fc3b17e48b1e752","7ad8ea97d386f29c",
         "4b92d0f7f242bf55","4435992e98c7f6f3","32d17664cccb6161","4435992e98c7f6f3",
         "6d602a212e6e85aa","5a9012985ab00153","1c0a46daa4f9236a","2dc3fcbfb3a24d45",
         "35621958b793a461","cfedf49dbeea68e5")


def fixture():
    records,log = [],[]
    widths = [1024,1536,2560,3072,8960,9728]
    counts = [911,607,365,304,105,96]
    for i,code in enumerate(CODES):
        k = (widths+widths[4:]+widths)[i]
        n = (counts+[209,192]+counts)[i]
        shape = (k,64 if i in (6,7) else 128,n if i<8 else 1,1 if i<8 else n)
        log.append("\t".join(map(str,(*shape,code))))
        for r in range(12):
            names = ["x1","dual","split","t0_2","t1_4","t1_6"]
            shifted = names[r%6:]+names[:r%6]
            arms = [shifted[j] for j in (0,1,-1,2,-2,3)]
            if r>=6:
                arms.reverse()
            early = arms.index("x1")<arms.index("split")
            ns = dict(x1=120,dual=160,split=80 if early else 120,t0_2=96,t1_4=120,t1_6=125)
            for slot,arm in enumerate(arms):
                records.append("\t".join(map(str,(*shape,r,slot,arm,ns[arm],code))))
    return ("\n".join(records)+"\n").encode(),("\n".join(log)+"\nPASS\n").encode()


class Trial(unittest.TestCase):
    def test_schedule(self):
        rounds = [c.order(r) for r in range(12)]
        for column in zip(*rounds,strict=True):
            self.assertEqual(Counter(column),Counter(c.ARMS*2))
        pairs = Counter(adj for row in rounds for adj in zip(row,row[1:]))
        self.assertEqual(pairs,Counter({p:2 for p in permutations(c.ARMS,2)}))
        for a,b in permutations(c.ARMS,2):
            self.assertEqual(sum(row.index(a)<row.index(b) for row in rounds),6)

    def test_pairs(self):
        raw,log = fixture()
        self.assertEqual(tuple(c.scores(log)),CODES)
        cases = c.stats(raw,c.scores(log))
        for rows in cases.values():
            self.assertEqual(rows[:6],rows[8:])
            self.assertEqual(rows[0]["a"],128*4*144*911/120)
            self.assertEqual(rows[6]["a"],64*35*144*209/120)
            self.assertEqual(rows[7],rows[5])
        self.assertEqual(c.aggregate(cases["split"]),(1.25,1.5,1.,36,1.25,False))
        self.assertEqual(c.aggregate(cases["t0_2"]),(1.25,1.25,1.25,72,1.25,True))
        self.assertEqual(c.aggregate(cases["t1_4"]),(1.,1.,1.,0,1.,False))
        self.assertEqual(cases["split"][0]["relative"],Fraction(5,3))
        self.assertEqual(cases["t0_2"][0]["relative"],Fraction(25,24))
        report = c.report(cases,dict(processor="test",cpu=1))
        self.assertIn(b"36/72",report)
        self.assertIn(b"72/72",report)
        self.assertEqual(report.count(b"| Yes |"),1)

    def test_gate(self):
        raw,log = fixture()
        rows = c.stats(raw,c.scores(log))["t0_2"]
        rows[0]["wins"]=rows[1]["wins"]=0
        for i in (0,6,13):
            rows[i]["paired"] = Fraction(97,100)
        self.assertTrue(c.aggregate(rows)[-1])
        for i,key,value in [(2,"wins",11)]+[(i,"paired",Fraction(969,1000)) for i in range(14)]:
            bad = deepcopy(rows)
            bad[i][key] = value
            self.assertFalse(c.aggregate(bad)[-1])
        for key,limit in (("paired",106),("ab",102),("ba",102)):
            exact = [r|{key:Fraction(limit,100)} for r in rows]
            self.assertFalse(c.aggregate(exact)[-1])
            exact[0][key] += Fraction(1,10**20)
            self.assertTrue(c.aggregate(exact)[-1])

    def test_records(self):
        raw,log = fixture()
        self.assertEqual(c.digest(log),c.FULL)
        for bad in (raw[:-1],raw+raw,raw.replace(b"1024",b"2560",1),raw.replace(b"x1",b"dual",1),
                    raw.replace(b"\t96\t",b"\t0\t",1),raw.replace(b"\t160\t",b"\t0160\t",1),
                    raw.replace(b"\t160\t",b"\t9223372036854775808\t",1),
                    raw.replace(b"4aa6\n",b"4aa4\n",1),raw.replace(b"4aa6\n",b"4aa4\n"),
                    raw.replace(b"\n",b"\r\n"),raw.replace(b"\t0\t0\tx1",b"\t1\t0\tx1",1)):
            with self.assertRaises(ValueError):
                c.stats(bad,CODES)
        for bad in (log[:-1],log+log,log.replace(b"128",b"129",1),log.replace(b"PASS",b"FAIL"),
                    log.replace(b"4aa6",b"4aa4"),log.replace(b"209",b"210"),log.replace(b"192",b"196")):
            with self.assertRaises(ValueError):
                c.scores(bad)

    def test_archive(self):
        if not (c.HERE/"receipt.json").is_file():
            self.skipTest("needs recorded sweep")
        data = {k:(c.HERE/k).read_bytes() for k in (*c.TOOLS,*c.RAW,"receipt.json")}
        self.assertEqual(c.validate(data,False),(c.HERE/"summary.md").read_bytes())
        for k in data:
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.validate(data|{k:data[k]+b"x"},False)

    def test_assembly(self):
        if OBJECTS is None:
            self.skipTest("supply --objects for live disassembly mutations")
        for name,touch in (("variants.o",False),("touch.o",True)):
            code = c.assembly(OBJECTS/name,c.ORIGINAL+c.EXTRA)
            c.traversal(code,touch)
            with self.assertRaises(ValueError):
                c.traversal(code,not touch)
            for prefix in ("cmp rcx,","je ","vmovdqu xmm6,","vextractps ","jmp ",
                           "cmp BYTE PTR" if touch else "prefetcht0"):
                bad = deepcopy(code)
                ops = bad[c.EXTRA[1]][2]
                i = next(i for i,(_,op) in enumerate(ops) if op.startswith(prefix))
                ops[i] = (ops[i][0],prefix+"0")
                with self.subTest(op=prefix),self.assertRaises(ValueError):
                    c.traversal(bad,touch)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--objects",type=Path)
    args,rest = cli.parse_known_args()
    OBJECTS = args.objects
    unittest.main(argv=[__file__,*rest])
