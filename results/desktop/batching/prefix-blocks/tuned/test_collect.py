"""Exercise the archive independently of the model-level comparisons in test_tuned.py."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import collect as c


def synthetic(ctx,phase):
    summary = dict(inputs=1000,cached=512,evaluated=488,output_ids=12,
                   fp32_per_arm=0 if phase=="time" else 12*151936,trajectory="example",
                   markers=[] if phase=="avx2" else ["products","transpose","masks"])
    if phase=="time":
        for name in ("queue_s","first_s","follow_s","prompt_ms"):
            summary[name] = dict(plain=1,tuned=2,paired=.5,combined=.5,ratios=[.5]*4,
                                 plain_first=.5,tuned_first=.5,wins=0)
    return dict(phase=phase,config=dict(context=ctx,model=c.MODELS[ctx]),summary=summary)


def body(ctx,phase):
    return json.dumps(synthetic(ctx,phase)).encode()


def console(doc):
    return f"{doc['phase']} {doc['config']['context']}\n".encode()


def raw(*phases,ctx=4096):
    return {c.name(f"{ctx}-{phase}",ext):value for phase in phases
            for ext,value in (("json",body(ctx,phase)),("log",console(synthetic(ctx,phase))))}


class Archive(TestCase):
    def setUp(self):
        def validate(data,pins,proof=None,fallback=None):
            self.assertEqual(pins,b"pins")
            doc = json.loads(data)
            ctx = doc["config"]["context"]
            if doc["phase"]=="time":
                self.assertEqual((proof,fallback),(body(ctx,"check"),body(ctx,"avx2")))
            else:
                self.assertIsNone(proof)
                self.assertIsNone(fallback)
            return doc

        self.enterContext(patch.object(c.t,"validate",side_effect=validate))
        self.enterContext(patch.object(c.t,"console",side_effect=console))

    def test_time_requires_both_controls_at_the_same_context(self):
        for phase in ("check","avx2"):
            with self.assertRaises(ValueError):
                c.replay(raw("time",phase)|raw("check","avx2",ctx=2048),b"pins")

    def test_loss_and_order(self):
        report = c.report(c.replay(raw("time","avx2","check"),b"pins")).decode()
        self.assertIn("0/4 | 0.5000× | 0.5000× | 0.5000×",report)
        self.assertIn("1,000.00 | 2,000.00",report)
        self.assertIn("1.00 | 2.00",report)

    def test_changed_evidence(self):
        for extra in ({"batch110-4096-check.log":b"other\n"},
                      {"batch110-4096-check.json":body(2048,"check")},
                      {"batch110-4096-check.json":body(4096,"avx2")},{"other":b"test"}):
            with self.assertRaises(ValueError):
                c.replay(raw("check")|extra,b"pins")

    def test_append_and_readback(self):
        with TemporaryDirectory() as tmp, patch.object(c,"manifest"):
            root = Path(tmp)
            dest = root/"archive"
            dest.mkdir()
            for k in c.TOOLS:
                (dest/k).write_bytes(b"test")
            inputs = []
            for k in ("pins","after","patch"):
                (root/k).write_bytes(k.encode())
                inputs.extend(["--"+k,str(root/k)])
            for k,v in raw("check","avx2","time").items():
                (root/k).write_bytes(v)
            check = root/"batch110-4096-check.json"
            c.main([*inputs,"--add",str(check)],dest)
            c.main(["--add",str(root/"batch110-4096-avx2.json"),str(root/"batch110-4096-time.json")],dest)
            c.main(["--compare",str(root),"--require","4096-time"],dest)
            with self.assertRaises(ValueError):
                c.main(["--complete"],dest)
            packed = (dest/"raw"/(check.name+".gz")).read_bytes()
            self.assertEqual(gzip.decompress(packed),check.read_bytes())
            self.assertEqual(packed[4:8],bytes(4))
            check.write_bytes(b"conflict")
            with self.assertRaises(ValueError):
                c.main(["--add",str(check)],dest)
            (dest/"summary.md").write_text("changed")
            with self.assertRaises(ValueError):
                c.main([],dest)


if __name__=="__main__":
    main()
