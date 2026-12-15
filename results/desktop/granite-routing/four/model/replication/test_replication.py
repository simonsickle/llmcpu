"""Offline rejection cases and independent aggregate checks for the four-worker replication."""
import json
from statistics import median
import unittest

import check


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proofs = check.read(check.MODEL/"raw",check.SCORES)
        cls.replica = check.read(check.HERE/"raw")
        cls.series = check.load_series(cls.proofs,cls.replica)
        cls.name = check.TIMES[0]

    def test_aggregates(self):
        for report in self.series.values():
            trials = report["trials"]
            for group, interval, row, early, late in check.buckets(report):
                def elapsed(trial):
                    requests = trial["requests"]
                    if group=="Four warm":
                        requests = requests[1:]
                    elif group!="All five":
                        requests = [r for r in requests if r["case"]==group]
                    return sum(r["wall_ms"]-(r["ttft_ms"] if interval=="After first" else 0)
                               for r in requests)
                pairs = [trials[i:i+2] for i in range(0,len(trials),2)]
                limits = [{t["arm"]:elapsed(t) for t in p} for p in pairs]
                ratios = [p["prior"]/p["rows"] for p in limits]
                self.assertEqual(median(ratios),row["paired"])
                self.assertEqual(sum(r>1 for r in ratios),row["wins"])
                self.assertEqual((early,late),(median(ratios[:4]),median(ratios[4:])))
                for arm in ("prior","rows"):
                    self.assertEqual(median(p[arm] for p in limits),row[arm])
                    selected = [r for p,r in zip(pairs,ratios,strict=True) if p[0]["arm"]==arm]
                    self.assertEqual(len(selected),4)
                    self.assertEqual(median(selected),row[arm+"_first"])

    def test_reused_launch(self):
        with self.assertRaisesRegex(ValueError,"Repeated launch"):
            check.distinct(self.series,self.series)

    def test_layout_and_console(self):
        raw,log = self.replica[self.name]
        for replacement in ((raw,log+b" "), self.replica[check.TIMES[1]]):
            altered = dict(self.replica)
            altered[self.name] = replacement
            with self.assertRaises(ValueError):
                check.load_series(self.proofs,altered)
        with self.assertRaises(ValueError):
            check.load_series(self.proofs,{self.name:(raw,log)})

    def test_proof_bytes(self):
        proofs = dict(self.proofs)
        raw,log = proofs[check.SCORES[0]]
        proofs[check.SCORES[0]] = (raw+b" ",log)
        with self.assertRaisesRegex(ValueError,"Wrong original score"):
            check.load_series(proofs,self.replica)

    def test_mutations(self):
        changes = [(("proof_sha256",),"b"*64),(("rounds",),4),
                   (("identity","settings","threads"),3),(("identity","files","server"),"f"*64),
                   (("trials",1,"requests",0,"text_sha256"),"c"*64),
                   (("trials",1,"requests",0,"stream_ids",0),-1),(("trials",1,"arm"),"prior"),
                   (("trials",1,"kernels"),[]),(("trials",0,"requests",1,"ttft_ms"),-1),
                   (("summary",check.s.req.COLD,"wall_ms","paired"),-1)]
        raw,log = self.replica[self.name]
        for path,value in changes:
            doc = json.loads(raw)
            dst = doc
            for k in path[:-1]:
                dst = dst[k]
            dst[path[-1]] = value
            altered = dict(self.replica)
            altered[self.name] = (json.dumps(doc,allow_nan=False).encode(),log)
            with self.subTest(path=path), self.assertRaises(ValueError):
                check.load_series(self.proofs,altered)


if __name__=="__main__":
    unittest.main()
