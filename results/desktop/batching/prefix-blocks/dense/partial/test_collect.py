"""Check evidence binding, partial imports and missing prerequisites without a model."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import collect as c


def synthetic(tag,phase):
    summary = dict(inputs=1000,cached=dict(blocks=512,partial=640),evaluated=dict(blocks=488,partial=360),
                   output_ids=12,fp32_per_arm=0 if phase=="time" else 12*151936,trajectory="example")
    if phase=="time":
        for name in ("queue_s","first_s","follow_s","prompt_ms"):
            summary[name] = dict(blocks=1,partial=2,paired=.5,combined=.5,ratios=[.5]*4,
                                 blocks_first=.5,partial_first=.5,wins=0)
    return dict(phase=phase,config=dict(context=2048,model=c.MODELS[tag]),summary=summary)


def body(tag,phase):
    return json.dumps(synthetic(tag,phase)).encode()


def console(doc):
    return f"{doc['phase']} {doc['config']['model']}\n".encode()


def raw(*phases,tag="q3"):
    return {c.name(f"{tag}-{phase}",ext):value for phase in phases
            for ext,value in (("json",body(tag,phase)),("log",console(synthetic(tag,phase))))}


class Archive(TestCase):
    def setUp(self):
        def validate(data,pins,proof=None,fallback=None):
            self.assertEqual(pins,b"pins")
            doc = json.loads(data)
            tag = next(k for k,v in c.MODELS.items() if v==doc["config"]["model"])
            if doc["phase"]=="time":
                self.assertEqual((proof,fallback),(body(tag,"check"),body(tag,"avx2")))
            else:
                self.assertIsNone(proof)
                self.assertIsNone(fallback)
            return doc

        self.enterContext(patch.object(c.t,"validate",side_effect=validate))
        self.enterContext(patch.object(c.t,"console",side_effect=console))

    def test_time_requires_both_controls_for_the_same_model(self):
        for phase in ("check","avx2"):
            with self.assertRaises(ValueError):
                c.replay(raw("time",phase)|raw("check","avx2",tag="q2"),b"pins")

    def test_loss_and_order(self):
        report = c.report(c.replay(raw("time","avx2","check"),b"pins")).decode()
        self.assertIn("0/4 | 0.5000× | 0.5000× | 0.5000×",report)
        self.assertIn("1,000.00 | 2,000.00",report)
        self.assertIn("1.00 | 2.00",report)
        self.assertIn("512 | 640 | 488 | 360",report)
        self.assertIn("trajectories matched.",report)

    def test_changed_evidence(self):
        other = raw("check",tag="q2")
        for extra in ({"partial116-q3-check.log":b"other\n"},
                      {k.replace("q2","q3"):v for k,v in other.items()},
                      {k.replace("avx2","check"):v for k,v in raw("avx2").items()},{"other":b"test"}):
            with self.assertRaises(ValueError):
                c.replay(raw("check")|extra,b"pins")

    def test_rejected_comparison(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for k,v in raw("check").items():
                (root/k).write_bytes(v)
            (root/"partial116-q3-check.rejected.json").write_text("rejected")
            with self.assertRaises(ValueError):
                c.pair(root/"partial116-q3-check.json")

    def test_append_and_readback(self):
        with TemporaryDirectory() as tmp, patch.object(c,"manifest",return_value={}):
            root = Path(tmp)
            dest = root/"archive"
            dest.mkdir()
            for k in c.TOOLS:
                (dest/k).write_bytes(b"test")
            inputs = []
            for k in c.INPUTS:
                (root/k).write_bytes(k.encode())
                inputs.extend(["--"+k,str(root/k)])
            for tag in c.MODELS:
                for k,v in raw("check","avx2","time",tag=tag).items():
                    (root/k).write_bytes(v)
            check = root/"partial116-q3-check.json"
            c.main([*inputs,"--add",str(check)],dest)
            with self.assertRaises(ValueError):
                c.main(["--add",str(root/"partial116-q3-time.json")],dest)
            c.main(["--add",str(root/"partial116-q3-avx2.json"),str(root/"partial116-q3-time.json")],dest)
            c.main(["--compare",str(root),"--require","q3-time"],dest)
            with self.assertRaises(ValueError):
                c.main(["--complete"],dest)
            c.main(["--complete","--add",*map(str,root.glob("partial116-q2-*.json"))],dest)
            packed = (dest/"raw"/(check.name+".gz")).read_bytes()
            self.assertEqual(gzip.decompress(packed),check.read_bytes())
            self.assertEqual(packed[4:8],bytes(4))
            check.write_bytes(b"conflict")
            with self.assertRaises(ValueError):
                c.main(["--add",str(check)],dest)
            with self.assertRaises(ValueError):
                c.main(["--compare",str(root)],dest)
            (dest/"summary.md").write_text("changed")
            with self.assertRaises(ValueError):
                c.main([],dest)


if __name__=="__main__":
    main()
