"""Offline tests of exact decisions and rejection of incomplete or altered data."""
from fractions import Fraction
import unittest
import capture as c


def fixture():
    h = [f"{i+1:016x}" for i in range(14)]
    h[7] = h[5]
    points = []
    checks = []
    for i,digest in enumerate(h):
        head = "\t".join(map(str,c.geometry(i)))
        checks.append(f"{head}\t{digest}")
        for r in range(12):
            for j,arm in enumerate(c.order(r)):
                ns = 108 if arm=="x1" else 100
                points.append(f"{head}\t{r}\t{j}\t{arm}\t{ns}\t{digest}")
    return ("\n".join(checks)+"\nPASS\n").encode(), ("\n".join(points)+"\n").encode()


class Four(unittest.TestCase):
    def test_paired(self):
        ref,times = fixture()
        rows = c.stats(times,c.scores(ref))["split"]
        self.assertEqual([r["paired"] for r in rows],[Fraction(27,25)]*14)
        self.assertEqual(c.two.aggregate(rows)[3:],(72,1.08,True))
        times = times.replace(b"\tx1\t108\t",b"\tx1\t100\t")
        self.assertEqual(c.two.aggregate(c.stats(times,c.scores(ref))["word"])[3:],(0,1.0,False))

    def test_gate(self):
        ref,times = fixture()
        rows = c.stats(times,c.scores(ref))["split"]
        self.assertTrue(c.two.aggregate(rows)[-1])
        for key,n in (("paired",106),("ab",102),("ba",102)):
            modified = [dict(r,**{key:Fraction(n,100)}) for r in rows]
            self.assertFalse(c.two.aggregate(modified)[-1])
        rows[-1]["paired"] = Fraction(97,100)
        self.assertTrue(c.two.aggregate(rows)[-1])
        rows[-1]["paired"] -= Fraction(1,10**9)
        self.assertFalse(c.two.aggregate(rows)[-1])
        for r in rows:
            r.update(paired=Fraction(107,100),wins=8)
        self.assertTrue(c.two.aggregate(rows)[-1])
        rows[0]["wins"] = 7
        self.assertFalse(c.two.aggregate(rows)[-1])

    def test_order(self):
        self.assertEqual(len(set(c.order(r) for r in range(6))),6)
        self.assertEqual([c.order(r) for r in range(6)],[c.order(r) for r in range(6,12)])
        ref,times = fixture()
        a = times.splitlines(keepends=True)
        for i in range(14):
            for j in range(12):
                order = c.order(j)
                n = 36*i+3*j+order.index("x1")
                self.assertIn(b"\tx1\t",a[n])
                rate = b"121" if order.index("x1")<order.index("split") else b"94"
                a[n] = a[n].replace(b"\t108\t",b"\t"+rate+b"\t")
        rows = c.stats(b"".join(a),c.scores(ref))["split"]
        for r in rows:
            self.assertEqual((r["ab"],r["ba"],r["paired"],r["wins"]),
                             (Fraction(121,100),Fraction(47,50),Fraction(43,40),6))
        self.assertFalse(c.two.aggregate(rows)[-1])

    def test_reject(self):
        ref,times = fixture()
        for bad in (ref[:-1],ref.replace(b"PASS",b""),ref.replace(b"1024",b"1023",1),
                    ref.replace(b"0000000000000006",b"7777777777777777",1)):
            with self.assertRaises(ValueError):
                c.scores(bad)
        faults = [(b"\tx1\t",b"\tsplit\t"),(b"\tx1\t",b"\tx2\t"),(b"1024",b"1025"),
                  (b"0000000000000001",b"1111111111111111"),(b"\t108\t",b"\t0\t"),
                  (b"\t108\t",b"\t01\t"),(b"\t108\t",b"\t9223372036854775808\t")]
        for bad in [times[:-1],times+times,times.split(b"\n",1)[1]]+[times.replace(a,b,1) for a,b in faults]:
            with self.assertRaises(ValueError):
                c.stats(bad,c.scores(ref))

    def test_history(self):
        raw = (c.HERE/"bench.cpp").read_bytes()
        c.controls(raw)
        with self.assertRaises(ValueError):
            c.controls(raw.replace(c.ANCHORS[0].encode(),b"1"*16))


if __name__=="__main__":
    unittest.main()
