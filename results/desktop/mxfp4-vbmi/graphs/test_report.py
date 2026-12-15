"""Audit controls only. No compiler, native binaries or model files required."""
import copy
import unittest

import graph
import report


def fixture(name="pair3"):
    cfg = report.config(name)
    rows = [graph.shape(cfg)]
    rows.extend(graph.counts(cfg, a, v) for a in (0, 1) for v in (0, 1))
    for i in range(cfg["rounds"]):
        for pos in (0, 1):
            arm = pos ^ int(i % 4 in (1, 2))
            rows.append(dict(kind="sample", pair=i+1, arm=arm,
                             scores=(cfg["reps"]+2)*rows[1]["scores"], ns=[20-arm*10]*cfg["reps"]))
    rows.extend(graph.counts(cfg, a, v) for a in (1, 0) for v in (0, 1))
    return cfg, rows, graph.markers(cfg)


class GraphTests(unittest.TestCase):
    def test_archive(self):
        report.verify()

    def test_expected_activity(self):
        cfg, rows, trace = fixture()
        self.assertEqual(rows[0]["distinct_bytes"], 1586304000)
        self.assertEqual(rows[1]["tiles"], [103680, 155520])
        self.assertEqual(rows[1]["panels"], [6480, 38880])
        self.assertEqual(graph.inspect(cfg, rows, trace)["paired"], 2)
        _, strip, _ = fixture("pair3-strip")
        self.assertEqual(strip[1]["panels"], [6480, 9720])
        _, single, _ = fixture("single")
        self.assertEqual(single[0]["distinct_bytes"], 1269043200)
        self.assertEqual(single[1]["panels"], [12960, 0])
        self.assertEqual(graph.inspect(*fixture("pair3-smoke")), {"checked_fp32":26542080})

    def test_reject_changed_tickets(self):
        cfg, rows, trace = fixture()
        for i, changed in ((0, dict(shared=2)), (1, dict(mask=5)), (1, dict(arm=1)),
                           (2, dict(panels=[6480,9720])), (4, dict(tiles=[155520,103680])),
                           (5, dict(ns=[0]*4)), (7, dict(pair=1)), (8, dict(scores=1)),
                           (-1, dict(variant=0))):
            data = copy.deepcopy(rows)
            data[i].update(changed)
            with self.subTest(i=i), self.assertRaises(ValueError):
                graph.inspect(cfg, data, trace)

    def test_reject_missing_or_extra_path(self):
        cfg, rows, trace = fixture()
        for changed in (trace[:1], trace+trace[:1], graph.markers(report.config("single"))):
            with self.assertRaises(ValueError):
                graph.inspect(cfg, rows, changed)
        with self.assertRaises(ValueError):
            graph.inspect(cfg, rows[:-1], trace)
        with self.assertRaises(ValueError):
            graph.unique([("arm", 0), ("arm", 1)])


if __name__ == "__main__":
    unittest.main()
