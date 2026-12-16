"""Exercise the report and comparison logic without launching the model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from statistics import median

import collect as c


def fixture():
    times = {"schema":[6,8,9,4],"seed":[5,6,6,4],"medium":[3,4,3,4],"both":[2,2,2,4]}
    gaps = {"schema":[2,3,4,5],"seed":[4,5,6,7],"medium":[8,6,8,6],"both":[12,7,10,5]}
    rounds = []
    for i,order in enumerate(c.p.ORDER):
        runs = {arm:dict(rows=[dict(case=task,chunk_gap_max_ms=gaps[arm][i]) for task in c.p.TIMED])
                for arm in order}
        rounds.append(dict(order=order,runs=runs))
    summary = {}
    for case in (*c.p.TIMED,"total"):
        views = {}
        for k,v in times.items():
            s = [2*x for x in v] if case=="total" else v
            views[k] = dict(seconds=s,median_s=median(s),visible_s=0.5,
                            median_max_gap_ms=median(gaps[k]),worst_gap_ms=max(gaps[k]))
        summary[case] = dict(arms=views)
    return dict(rounds=rounds,summary=summary)


class Checks(TestCase):
    def test_paired_order(self):
        row = c.compare([6,8,9,4],[3,4,3,4],[True,False,False,True])
        self.assertEqual(row,dict(ratios=[2,2,3,1],median=2,wins=3,
                                  a_first=1.5,b_first=2.5,combined=27/14))
        with self.assertRaisesRegex(ValueError,"balanced"):
            c.compare([1,2,3,4],[1,2,3,4],[False]*4)

    def test_gaps(self):
        doc = fixture()
        values = c.midpoint(doc)
        for task in c.p.TIMED:
            self.assertEqual(values[task]["schema"]["median_gap_saved_ms"],-3.5)
            self.assertEqual(values[task]["both"]["shorter_gaps"],3)
            self.assertEqual(values[task]["both"]["median_gap_saved_ms"],1.5)
            self.assertEqual(values[task]["both"]["wins"],0)
            self.assertEqual(values[task]["schema"]["wins"],3)
        self.assertNotIn("median_gap_saved_ms",values["total"]["both"])
        text = c.summary({"q2-time":dict(midpoint=values,summary=doc["summary"])}).decode()
        self.assertIn("stream118-q2-time.json.gz",text)
        self.assertIn("| Early 31 | 3500.00 | 500.00 | 7.00 | 8.00 |",text)
        self.assertIn("| 3/4 | 1.50 |",text)

    def test_gaps_tampered(self):
        doc = fixture()
        doc["rounds"][0]["runs"]["medium"]["rows"][0]["chunk_gap_max_ms"] = 999
        with self.assertRaisesRegex(ValueError,"gap summary"):
            c.midpoint(doc)
        doc = fixture()
        doc["rounds"][0]["runs"]["seed"]["rows"].pop()
        self.assertRaises(ValueError,c.midpoint,doc)

    def test_dependencies(self):
        for key in ("q2-time","q3-avx2"):
            files = {c.name(key,e):b"unused" for e in ("json","log")}
            with self.assertRaisesRegex(ValueError,"Missing automatic"):
                c.replay(files,b"")
        with self.assertRaisesRegex(ValueError,"Incomplete or unknown"):
            c.replay({c.name("q3-proof","json"):b"unused"},b"")
        with TemporaryDirectory() as root:
            f = Path(root)/c.name("q3-proof","json")
            f.with_suffix(".rejected.json").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError,"Rejected capture"):
                c.archive.original(f)

    def test_reference_and_transcript(self):
        doc = dict(phase="proof",config=dict(model=c.archive.MODELS["q3"]),summary={})
        with patch.object(c.p,"validate",return_value=doc),patch.object(c.p,"console",return_value=b"ok\n"):
            with self.assertRaisesRegex(ValueError,"Wrong model or phase"):
                c.replay({c.name("q2-proof",e):b"ok\n" for e in ("json","log")},b"")
            with self.assertRaisesRegex(ValueError,"Different console"):
                c.replay({c.name("q3-proof",e):b"ok" for e in ("json","log")},b"")

    def test_pins(self):
        pins = c.p.expected_pins()
        c.manifest(pins)
        with self.assertRaisesRegex(ValueError,"Different Qwen"):
            c.manifest(pins+b"\n")

    def test_readback(self):
        # Mutating a table or a raw console must fail even on initial publication.
        with TemporaryDirectory() as tmp,patch.object(c.p,"approved",return_value=[]):
            root = Path(tmp)
            inputs = root/"original"
            inputs.mkdir()
            for key in c.archive.FIXED:
                (root/key).write_bytes(b"fixture")
            pins = inputs/c.archive.PINS
            pins.write_bytes(c.p.expected_pins())
            report = inputs/c.name("q2-proof","json")
            report.write_bytes(b"{}")
            report.with_suffix(".log").write_bytes(b"ok\n")
            doc = dict(phase="proof",config=dict(model=c.archive.MODELS["q2"]),summary={})
            with patch.object(c.p,"validate",return_value=doc),patch.object(c.p,"console",return_value=b"ok\n"):
                c.archive.main(["--add",str(report),"--pins",str(pins),"--compare",str(inputs),
                                "--require","q2-proof"],folder=root)
                c.archive.main([],folder=root)
                self.assertRaises(ValueError,c.archive.main,["--complete"],folder=root)
                report.with_suffix(".log").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError,"Changed original"):
                    c.archive.main(["--compare",str(inputs)],folder=root)
                (root/"summary.md").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"Changed archive"):
                    c.archive.main([],folder=root)


if __name__=="__main__":
    main()
