"""Offline regressions for the independent width-two multiplicity check."""
import unittest

import audit
import paired
import verify


def fixture():
    prefix = [[32]*4+[0]*28 for _ in range(23)] + [[1]*4+[0]*28]
    doc = dict(prefill=prefix, masks=[["0000000f"]*24, ["80000007"]*24], steps=2)
    lines = []
    for g in range(2):
        for layer in range(24):
            if g:
                counts, tokens = [2,2,2,1]+[0]*27+[1], 2
            else:
                counts, tokens = prefix[layer], 1 if layer==23 else 32
            for op in ("ugd" if layer%2 else "gud"):
                lines.append(audit.line(len(lines),layer,op,counts,tokens).encode())
    return doc, lines


class TestPairs(unittest.TestCase):
    def test_grouped(self):
        doc,lines = fixture()
        obs = verify.grouped_events(doc,b"".join(lines))
        self.assertEqual(obs["order"],["gu"*12]*2)
        self.assertEqual(obs["hints"],144)
        self.assertEqual(obs["hint_sha256"],verify.reconstruct(doc,obs["order"]))
        doc["masks"][1][1] = "40000007"
        self.assertNotEqual(obs["hint_sha256"],verify.reconstruct(doc,obs["order"]))

    def test_order(self):
        doc, lines = fixture()
        lines[73],lines[74] = lines[74], lines[73]
        with self.assertRaises(ValueError):
            verify.grouped_events(doc,b"".join(lines))

    def test_membership(self):
        doc, lines = fixture()
        # Keep the same histogram but move the last expert, in all three projections.
        for i in range(72,75):
            lines[i] = lines[i].replace(b"0001\n",b"0100\n")
        with self.assertRaises(ValueError):
            verify.grouped_events(doc,b"".join(lines))

    def test_neither_projection_nor_token_count_can_be_dropped(self):
        doc, lines = fixture()
        for change in (lines[:-1],lines+[lines[0]],
                       [s.replace(b" 4 2 ",b" 4 1 ") for s in lines]):
            with self.assertRaises(ValueError):
                verify.grouped_events(doc,b"".join(change))

    def test_lane_ambiguity(self):
        doc, lines = fixture()
        raw = b"".join(lines)
        a = verify.grouped_events(doc,raw)
        doc["masks"].reverse()
        # Aggregated counts cannot resolve lane swaps. The full score and input
        # order checks use the bound singleton document, not this histogram.
        self.assertEqual(verify.grouped_events(doc,raw),a)


if __name__=="__main__":
    unittest.main()
