"""Exercise original captures, transcript reconstruction and independent clock checks offline."""
from copy import deepcopy
import unittest

import archive as a


def fixture(model="qwen3-0.6b", kind="raw"):
    raw = kind == "raw"
    h = a.harness
    meta = (h.metadata(model, raw, False, a.PINS) if a.WINDOW else h.metadata(model, raw, False))
    answers = [dict(id=name, response=f"text {i}\nλ", stop="eos" if i%2 else "limit",
                    prompt_tokens=count, generated_tokens=3 if i%2 else 8)
               for i, (name, count) in enumerate(zip(a.NAMES, a.counts(model, kind), strict=True))]
    body = a.output(answers)
    runs = []
    for i, seconds in enumerate((12, 8, 5, 4, 4, 8, 8, 8)):
        args = (meta, a.ARM[a.ORDER[i]], i//2+1, body, seconds*10**9)
        # Two rows can become visible in a single read.
        seen = [(1 + j//2)*100000000 + i*1000000 for j in range(8)]
        runs.append(h.launch(*args, seen) if a.WINDOW else h.launch(*args))
    summary = h.summarize(meta, answers, runs) if a.WINDOW else h.summarize(answers, runs, False)
    return a.PREFIX + kind + "_" + model, dict(meta=meta, answers=answers, launches=runs, summary=summary)


class TestArchive(unittest.TestCase):
    def test_stored(self):
        keys = a.check()
        for model in a.MODELS:
            self.assertIn(a.PREFIX+"smoke_"+model, keys)
        if len(keys) < 6:
            with self.assertRaises(ValueError):
                a.check(True)
        else:
            self.assertEqual(a.check(True), keys)

    def test_smoke_integrity(self):
        for model in a.MODELS:
            label = a.PREFIX+"smoke_"+model
            raw = (a.HERE/"raw"/(label+".json")).read_bytes()
            log = (a.HERE/"raw"/(label+".log")).read_bytes()
            doc, stdout = a.verify_record(label, raw, log)
            self.assertTrue(stdout.endswith(b"\n"))
            self.assertIn(a.sha(stdout).encode(), log)
            self.assertIn(a.sha(raw).encode(), log)
            with self.assertRaises(ValueError):
                a.verify_record(label, raw, log+b"\n")
            with self.assertRaises(ValueError):
                a.verify_record(label, raw+b" ", log)
            with self.assertRaises(ValueError):
                a.independent(a.PREFIX+"chat_"+model, doc)

    def test_full_schedule(self):
        for model in a.MODELS:
            for kind in ("raw", "chat"):
                label, doc = fixture(model, kind)
                raw = a.encode(doc, False)
                lines = a.transcript(label, doc, raw)
                checked, data = a.verify_record(label, raw, lines)
                self.assertEqual(checked, doc)
                self.assertEqual(len(data.splitlines()), 8)
                self.assertEqual(len(lines.splitlines()), 9)
                self.assertIn(b"12.000s", lines.splitlines()[0])
                self.assertIn(a.sha(raw).encode(), lines.splitlines()[-1])
                clock = doc["summary"]["whole" if a.WINDOW else "timing"]
                self.assertEqual(clock["paired"], 1.25)
                self.assertEqual(clock["wins"], 2)
                self.assertEqual(clock["four_launch_ratios"], [16/13, 16/12])
                if a.WINDOW:
                    self.assertIn(b"first 0.100s total 12.000s", lines.splitlines()[0])
                    self.assertEqual(doc["summary"]["cumulative"][0], doc["summary"]["cumulative"][1])
                    self.assertNotEqual(doc["summary"]["cumulative"][0], doc["summary"]["cumulative"][7])

    def test_independent_rejections(self):
        key, sample = fixture()
        changes = [
            lambda d:d["meta"].update(server_sha256="a"*64),
            lambda d:d["meta"]["source_sha256"].update({"scripts/batch_prompts.py":"c"*64}),
            lambda d:d["answers"].reverse(),
            lambda d:d["answers"][0].update(prompt_tokens=600),
            lambda d:d["answers"][2].update(response="changed"),
            lambda d:d["launches"][1].update(stdout_sha256="b"*64),
            lambda d:d["launches"][3].update(stderr_bytes=1),
            lambda d:d["launches"][2].update(pair=4),
            lambda d:d["launches"][3].update(elapsed_ns=True),
            lambda d:d["launches"][1].update(elapsed_ns=15000000000),
            lambda d:d["launches"].reverse(),
            lambda d:d["summary"].update(generated_tokens=999),
            lambda d:d["summary"]["whole" if a.WINDOW else "timing"].update(paired=3.0),
        ]
        if a.WINDOW:
            changes += [lambda d:d["launches"][0]["arrivals_ns"].reverse(),
                        lambda d:d["launches"][1]["arrivals_ns"].__setitem__(-1, 10**14),
                        lambda d:d["launches"][2]["arrivals_ns"].__setitem__(0, 1),
                        lambda d:d["summary"]["cumulative"][1].update(wins=4)]
        else:
            changes.append(lambda d:d["meta"].update(profile="extended"))
        for i, edit in enumerate(changes):
            changed = deepcopy(sample)
            edit(changed)
            with self.subTest(case=i), self.assertRaises(ValueError):
                a.independent(key, changed)

    def test_replay_flags(self):
        for key, (model, kind) in a.LABELS.items():
            cmd = a.command(key)
            self.assertIn(f'"$study/run.py" {model}', cmd)
            self.assertIn('--server-sha "$server_sha"', cmd)
            self.assertEqual("--raw" in cmd, kind=="raw")
            self.assertEqual("--smoke" in cmd, kind=="smoke")
            if a.WINDOW:
                self.assertIn('../scores/questions.py', cmd)
                self.assertIn(a.WINDOW_SHA, cmd)
            else:
                self.assertIn("--profile reuse51", cmd)


if __name__ == "__main__":
    unittest.main()
