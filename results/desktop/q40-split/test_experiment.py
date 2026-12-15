"""Offline fixtures for experiment.py. No model, native build or timing needed."""
import unittest

import experiment as ex


def fixture():
    report = dict(**ex.META, lengths={}, archive_sha256={k:"a"*64 for k in ex.LIBS},
                  sha256={"model":ex.MODEL, "profile.cpp":ex.digest(ex.HERE/"profile.cpp"), "profile":"b"*64})
    for n in (128,256):
        rows = []
        for choice in "ABBABAAB":
            on = choice=="B"
            rows.append(dict(on=on, gates=81, split_x2_calls=(2916 if n==128 else 5832) if on else 0,
                             cpu_ns=240, wall_ns=100 if on else 120, runqueue_ns=None,
                             voluntary=0, involuntary=1, minor=0, major=0))
        report["lengths"][str(n)] = dict(n=n, context=256, batch=n, ubatch=n, pairs=4, poll=50,
            width=151936, top=311, input_sha256=ex.INPUTS[n], logits_sha256="d"*64,
            samples=rows, summary=ex.summarize(rows,n), evidence=sorted(ex.EVENTS))
    return report


class Report(unittest.TestCase):
    def test_pairing(self):
        doc = fixture()
        ex.validate(doc,4,50,[128,256])
        ex.compare(doc,fixture())
        s = doc["lengths"]["128"]["summary"]
        self.assertEqual(s["wall_ns"]["paired"],1.2)
        self.assertEqual(s["wall_ns"]["block_wins"],2)
        self.assertEqual(s["cpu_ns"]["wins"],0)
        self.assertIsNone(s["on"]["runqueue_ns"])

    def test_reject(self):
        for field,change in [
            ("source", lambda d,x,r: d["sha256"].update({"profile.cpp":"e"*64})),
            ("mask", lambda d,x,r: d.update(cpus=[1,3,5])),
            ("tokens", lambda d,x,r: x.update(input_sha256="f"*64)),
            ("batch", lambda d,x,r: x.update(ubatch=128)),
            ("trace", lambda d,x,r: x["evidence"].remove(ex.PREFIX+"split prompt x2 AVX-512 VNNI")),
            ("order", lambda d,x,r: r.insert(0,r.pop(1))),
            ("missing trial", lambda d,x,r: r.pop()),
            ("off ran", lambda d,x,r: r[0].update(split_x2_calls=1)),
            ("missed call", lambda d,x,r: r[1].update(split_x2_calls=5831)),
            ("clock", lambda d,x,r: r[1].update(cpu_ns=0)),
            ("summary", lambda d,x,r: x["summary"]["wall_ns"].update(paired=3.2)),
        ]:
            with self.subTest(field=field):
                d = fixture()
                x = d["lengths"]["256"]
                change(d,x,x["samples"])
                with self.assertRaises(ValueError):
                    ex.validate(d,4,50,[128,256])

    def test_reference(self):
        for key in ("input_sha256","logits_sha256","top"):
            ref = fixture()
            ref["lengths"]["128"][key] = 0 if key=="top" else "e"*64
            with self.assertRaisesRegex(ValueError,key):
                ex.compare(fixture(),ref)


if __name__=="__main__":
    unittest.main()
