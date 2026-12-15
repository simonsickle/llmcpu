"""Analytic controls for divergence versus a fixed replay history."""
from copy import deepcopy
import unittest

import archive
import audit
import pair_diff
import test_pairs


class TestDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        single,lines = test_pairs.fixture()
        obs = pair_diff.actual(single,b"".join(lines))
        cls.single,cls.obs,cls.lines = single,obs,lines

    def test_masks(self):
        self.assertEqual(self.obs["occupied"],[["8000000f"]*24])
        self.assertEqual(self.obs["shared"],[["00000007"]*24])
        self.assertEqual(pair_diff.reconstruct(self.single,self.obs),audit.sha(b"".join(self.lines)))
        self.assertEqual(archive.event_bytes(self.single,self.obs),b"".join(self.lines))

    def test_bad_set(self):
        for key,bad in [("occupied","00000007"),("shared","00000017"),
                        ("shared","00000015"),("shared","00000001"),("occupied","8000000F")]:
            d = deepcopy(self.obs)
            d[key][0][0] = bad
            with self.assertRaises(ValueError):
                pair_diff.reconstruct(self.single,d)

    def test_changed_route(self):
        changed = self.lines.copy()
        for i in (72,73,74):
            changed[i] = changed[i].replace(b"0001\n",b"0100\n")
        doc = pair_diff.actual(self.single,b"".join(changed))
        run = dict(rows=[[1,"a"*64],[2,"b"*64]])
        doc["runs"] = {"upstream":run,"observed":run}
        summary = pair_diff.compare(dict(self.single,runs=doc["runs"]),doc)
        self.assertEqual(summary["route_changes"],[[0,0,"8000000f","00000007","4000000f","00000007"]])
        self.assertEqual(summary["histogram"],[0,0,0,24,0])

    def test_different_projection(self):
        bad = self.lines.copy()
        for i in (0,72):
            bad[i] = bad[i].replace(b"0001\n",b"0100\n").replace(b"2020",b"0020",1)
            with self.assertRaises(ValueError):
                pair_diff.actual(self.single,b"".join(bad))
            bad[i] = self.lines[i]

    def test_digest_and_winner_changes(self):
        old = [[0,"a"*64],[1,"b"*64],[2,"c"*64]]
        new = [old[0],[1,"d"*64],[3,"e"*64]]
        self.assertEqual(pair_diff.score_delta(dict(rows=old),dict(rows=new)),
                         dict(changed_scores=[1,2],changed_winners=[[2,2,3]]))

    def test_wrong_mode(self):
        orig = dict(binary_sha256="a"*64,rows=[[2,"c"*64],[3,"d"*64]],scores_sha256="e"*64)
        single = dict(steps=2,runs={"upstream":orig})
        observed = dict(orig,binary_sha256="b"*64,markers=[audit.MAPPED,"llmcpu replay 32 2",audit.RAW,audit.Q8])
        pair_diff.check_run(single,"observed",observed,False)
        with self.assertRaises(ValueError):
            pair_diff.check_run(single,"observed",observed,True)
        observed["markers"].append("llmcpu verification order 15")
        pair_diff.check_run(single,"observed",observed,True)
        with self.assertRaises(ValueError):
            pair_diff.check_run(single,"observed",observed,False)


if __name__=="__main__":
    unittest.main()
