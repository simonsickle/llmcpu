"""Synthetic parser controls. No model, native kernel or machine clock."""
import unittest
import report as r


def example():
    lines=r.HEAD.copy()
    for n,visible in r.CASES:
        for rotation in range(-1,24):
            for place,arm in enumerate(r.order(rotation)):
                value=(4-arm)*100
                lines.append(f"interval 0 {n} {visible} {rotation} {place} {arm} {value} {value}")
        lines.append(f"PASS {visible} visible rows, 8 layers, 24 permutations, all partials exact")
    return lines


class Check(unittest.TestCase):
    def test_every_order(self):
        cpu,cases=r.parse(example())
        self.assertEqual(cpu,0)
        self.assertEqual(len(cases),2)
        for rows in cases.values():
            s=r.comparison(rows,1,0,2)
            for name in ("median","total","first","second"):
                self.assertEqual(s[name],2.)
            self.assertEqual(s["wins"],24)
            self.assertEqual(s["mad"],0.)

    def test_missing_or_altered(self):
        clean=example()
        for i in (0,1,3,6,33,len(clean)-1):
            damaged=clean.copy()
            damaged.pop(i)
            with self.assertRaises(ValueError): r.parse(damaged)
        for field in range(1,9):
            damaged=clean.copy()
            row=damaged[6].split()
            row[field]="-7"
            damaged[6]=" ".join(row)
            with self.assertRaises(ValueError): r.parse(damaged)
        with self.assertRaises(ValueError): r.parse(clean+clean)


if __name__=="__main__":
    unittest.main()
