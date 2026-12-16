"""Exercise the generated worker and report contracts without launching a model."""
import json
import unittest
from unittest.mock import patch

import multi as m


def transcript(ids, lineage, cpus, short, proof=None):
    checking = proof is None
    cfg = m.settings(cpus, short, checking)
    records, upstream = [], []
    events = {"plain": [], "wide": []}
    if checking:
        marker = m.r.MODELS[m.MODEL][-1]
        events = {"plain": [marker], "wide": [marker, m.r.GROUP]}
    tick = 1000000
    base = 0
    for n, op, arm, pair, place in m.schedule(cfg):
        top = list(range(17))
        digests = [m.r.sha(str((n, j)).encode()) for j in top]
        if op == "P":
            row = dict(prefix=n, seed=top[0], score=digests[0])
        elif op == "D":
            row = dict(prefix=n, base=base, scores=digests)
            if arm:
                base = n//256*256
                if checking:
                    upstream.append(m.reference(cfg, ids, n, top, "a"*64))
        else:
            row = dict(prefix=n, mode=arm, place=place, pair=pair, top=top, usage=[0]*4)
            if op == "T":
                # A-first pairs give a 3x ratio, B-first pairs give 2x.
                clocks = [100 if arm else (300 if place == 0 else 200)]*16
                row.update(hits=[], wall_ns=clocks, cpu_ns=clocks, window=[tick+1, tick+5001],
                           host=[tick, tick+5200], parked_ticks=0)
                tick += 8000
            else:
                hits = [[0, 0, arm*224*(n+j+1), arm*224*(n+j+1)] for j in range(16)]
                row.update(hits=hits, wall_ns=[], cpu_ns=[], window=[0, 0])
        records.append(row)
    return dict(settings=cfg, headers=m.headers(cfg, ids), events=events, records=records,
                upstream=upstream, build={**lineage, "executable": "3"*64},
                proof_sha256=m.r.sha(proof) if proof else None,
                summary=m.summarize(cfg, records))


class WorkerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ancestry = m.source()
        keep = patch.object(m, "source", return_value=cls.ancestry)
        keep.start()
        cls.addClassCleanup(keep.stop)

    def pair(self, cpus="0,2", short=False):
        checked = transcript(*self.ancestry, cpus, short)
        proof = json.dumps(checked).encode()
        return transcript(*self.ancestry, cpus, short, proof), proof

    def test_all_placements(self):
        for cpus in m.PLACEMENT:
            for short in (True, False):
                doc, proof = self.pair(cpus, short)
                refs = m.verify(doc, proof)
                self.assertEqual(len(refs), 2+int(short))
                for n in refs:
                    self.assertEqual(sum(m.order(cpus, n)), 4)
                    s = doc["summary"][str(n)]["wall_ns"]
                    self.assertEqual((s["default_first"], s["wide_first"], s["wins"]), (3, 2, 8))
                self.assertEqual(len(doc["records"]), 24*len(refs))
                self.assertEqual(m.r.read(proof)["summary"]["upstream_fp32"], 2430976*len(refs))

    def test_binding(self):
        doc, proof = self.pair()
        _, wrong = self.pair("0")
        doc["proof_sha256"] = m.r.sha(wrong)
        with self.assertRaisesRegex(ValueError, "proof settings"):
            m.verify(doc, wrong)
        doc, _ = self.pair()
        doc["headers"]["wide"]["mask"] = 1
        with self.assertRaisesRegex(ValueError, "placement"):
            m.verify(doc, proof)
        doc = m.r.read(proof)
        doc["upstream"][0]["env"]["LLMCPU_REPLAY_MASK"] = "0x15"
        with self.assertRaisesRegex(ValueError, "independent replay"):
            m.verify(doc)

    def test_proof_control(self):
        doc, proof = self.pair()
        doc["build"]["executable"] = "0"*64
        with self.assertRaisesRegex(ValueError, "proof executable"):
            m.verify(doc, proof)
        doc, _ = self.pair()
        for i in (4, 5):
            doc["records"][i]["scores"][7] = "7"*64
        with self.assertRaisesRegex(ValueError, "Scores differ"):
            m.verify(doc, proof)
        doc, _ = self.pair()
        doc["records"][3]["hits"][0][3] -= 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            m.verify(doc, proof)

    def test_clocks(self):
        doc, proof = self.pair()
        doc["records"][6]["parked_ticks"] = 2
        with self.assertRaisesRegex(ValueError, "idle"):
            m.verify(doc, proof)
        doc, _ = self.pair()
        doc["records"][7]["host"][0] = doc["records"][6]["host"][1]-1
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            m.verify(doc, proof)

    def test_pair_order(self):
        doc, proof = self.pair("0,2,3,4", True)
        doc["settings"]["first"]["2048"] = list(m.r.FIRST)
        with self.assertRaisesRegex(ValueError, "worker plan"):
            m.verify(doc, proof)
        doc, proof = self.pair()
        doc["records"][6]["place"] = 1
        with self.assertRaisesRegex(ValueError, "Dispatch order"):
            m.verify(doc, proof)


if __name__ == "__main__":
    unittest.main()
