"""Synthetic clocks exercise the verifier without invoking any native code."""
from collections import Counter
from itertools import permutations
import unittest

import capture as c


def fixture():
    lines = []
    for i,(width,rows) in enumerate(c.SHAPES):
        n = -(-(128<<20)//(width*rows*9//16))
        strips,passes = (n,1) if i<6 else (1,n)
        for r in range(14):
            for j,arm in enumerate(c.order(r)):
                fields = [width,rows,strips,passes,r,j,arm,100 if arm=="baseline" else 80]
                lines.append("\t".join(map(str,fields)))
    return ("\n".join(lines)+"\n").encode()


class Timing(unittest.TestCase):
    def test_positions(self):
        rounds = [c.order(i) for i in range(14)]
        for column in zip(*rounds,strict=True):
            self.assertEqual(Counter(column),Counter(c.ARMS*2))
        edges = Counter(edge for row in rounds for edge in zip(row,row[1:]))
        self.assertEqual(edges,Counter({p:2 for p in permutations(c.ARMS,2)}))

    def test_counts(self):
        raw = fixture()
        for rows in c.stats(raw).values():
            self.assertEqual(c.aggregate(rows),(1.25,84,1.25,1.25,1.25,True))
            self.assertEqual(rows[0]["a"],1536*128*9//16*1214/100)
            rows[-1]["paired"] = .96
            self.assertFalse(c.aggregate(rows)[-1])
        self.assertIn(b"84/84",c.report(raw))

    def test_reject(self):
        raw = fixture()
        for bad in (raw[:-1],raw+raw,raw.replace(b"1536",b"2560",1),
                    raw.replace(b"baseline",b"t1_2",1),raw.replace(b"\t100\n",b"\t0\n",1)):
            with self.assertRaises(ValueError):
                c.stats(bad)


if __name__=="__main__":
    unittest.main()
