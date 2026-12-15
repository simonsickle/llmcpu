"""Offline input, command, response, arithmetic and mutation checks. No subprocess or model access."""
from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest

import run
import report
import validate as v


def answers(m):
    names = ["Amina", "Clara", "short", "repeat"] if m["smoke"] else v.PEOPLE
    fixture = []
    for i, name in enumerate(names):
        n = 1109
        if m["raw"]:
            n = [1189,1189,1189,1188,1190,1188,1188,1189][i] if m["model"] == "granite-moe" else [
                1089,1088,1088,1088,1089,1089,1089,1088][i]
        fixture.append(dict(id=name, response="Line\nλ"+str(i), stop="limit" if i%2 else "eos",
                            prompt_tokens=21 if name=="short" else n, generated_tokens=8 if i%2 else 3))
    if m["smoke"]:
        fixture[-1] = dict(fixture[0], id="repeat")
    return fixture


def fixture(smoke=False, raw=False):
    m = v.metadata("qwen3-0.6b", raw, smoke)
    rows = answers(m)
    blob = v.stdout(rows, m)
    # Ratios are 1.5, 0.8, 2.0 and 1.0 with a median of 1.25.
    times = (3, 2, 5, 4, 1, 2, 4, 4)
    launches = [v.launch(m, arm, i+1, blob, None if smoke else times[i*2+j]*10**9)
                for i, pair in enumerate(v.order(smoke)) for j, arm in enumerate(pair)]
    return dict(meta=m, answers=rows, launches=launches, summary=v.summarize(rows, launches, smoke))


class Test(unittest.TestCase):
    def test_pairs(self):
        d = fixture()
        m = v.verify(d)
        self.assertEqual([x["argv"][-1] for x in d["launches"]], [v.A,v.B,v.B,v.A,v.B,v.A,v.A,v.B])
        self.assertEqual(m["stops"], {"limit":4, "eos":4, "word":0})
        z = m["timing"]
        self.assertEqual(z["paired"], 1.25)
        self.assertEqual(z["wins"], 2)
        self.assertEqual(z["ratios"], [1.5, .8, 2., 1.])
        self.assertEqual(z["four_launch_ratios"], [1., 1.2])
        self.assertAlmostEqual(z["recompute_first"], 1.25)
        self.assertAlmostEqual(z["reuse_first"], 1.4)
        self.assertEqual(z["median_saved_s"], .5)
        s = fixture(smoke=True)
        self.assertNotIn("timing", v.verify(s))
        self.assertTrue(all(x["elapsed_ns"] is None for x in s["launches"]))
        for model in v.MODELS:
            meta = v.metadata(model, True, False)
            q = answers(meta)
            self.assertEqual(v.parse(v.stdout(q, meta), meta), q)

    def test_rebuild(self):
        d = fixture()
        d["meta"] = v.metadata("qwen3-0.6b", False, False, "a"*64, "extended")
        with self.assertRaises(ValueError):
            v.verify(d)
        v.verify(d, "a"*64, "extended")
        with self.assertRaises(ValueError):
            v.verify(d, "a"*64)
        with self.assertRaises(ValueError):
            v.metadata("granite-moe", True, True)
        with self.assertRaises(ValueError):
            v.metadata("granite-moe", False, False, "new server")

    def test_corruptions(self):
        for change in (
            lambda d: d["meta"].update(server_sha256="a"*64),
            lambda d: d["meta"].update(model_sha256="a"*64),
            lambda d: d["meta"].update(stdin_sha256="a"*64),
            lambda d: d["meta"]["source_sha256"].update({v.COMMAND:"f"*64}),
            lambda d: d["meta"]["source_sha256"].pop("scripts/prefix_cache.py"),
            lambda d: d["meta"].update(workers=[False,2,4]),
            lambda d: d["meta"].update(threads=3.),
            lambda d: d["launches"].pop(),
            lambda d: d["launches"][1].update(pair=0),
            lambda d: d["launches"][1].update(status=False),
            lambda d: d["launches"][3].update(elapsed_ns=True),
            lambda d: d["launches"][2].update(elapsed_ns=-1),
            lambda d: d["launches"][2].update(stdout_sha256="a"*64),
            lambda d: d["launches"][3].update(stderr_bytes=1),
            lambda d: d["launches"][4]["argv"].pop(),
            lambda d: d["answers"][4].update(response="changed"),
            lambda d: d["answers"].reverse(),
            lambda d: d["summary"].update(prompt_tokens=7),
            lambda d: d["summary"]["timing"].update(paired=2.),
        ):
            d = fixture()
            change(d)
            with self.assertRaises(ValueError):
                v.verify(d)
        d = fixture(smoke=True)
        d["launches"][0]["elapsed_ns"] = 1
        with self.assertRaises(ValueError):
            v.verify(d)

    def test_output(self):
        m = v.metadata("qwen3-0.6b", True, False)
        for update in (dict(generated_tokens=0), dict(generated_tokens=True), dict(generated_tokens=9),
                       dict(generated_tokens=4, stop="limit"), dict(prompt_tokens=1088),
                       dict(prompt_tokens=True), dict(prompt_tokens=2040), dict(stop="unknown"),
                       dict(response=None), dict(id="wrong"), dict(surprise="extra")):
            rows = answers(m)
            rows[0].update(update)
            with self.assertRaises(ValueError):
                v.stdout(rows, m)
        r = answers(m)
        r[0].update(stop="word", generated_tokens=1, response="")
        raw = v.stdout(r,m)
        for bad in (raw[:-1], raw+b"\n", raw.replace(b" ", b"  "), raw.replace(b"\n", b"\r\n"),
                    raw.replace(b'"id":', b'"id":"bad","id":'), raw+b"{}", b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                v.parse(bad,m)
        s = fixture(smoke=True)
        s["answers"][-1].update(response="bad")
        with self.assertRaises(ValueError):
            v.stdout(s["answers"], s["meta"])

    def test_guard(self):
        meta = v.metadata("qwen3-0.6b", False, False)
        expected = {"model":meta["model_sha256"], "server":meta["server_sha256"], **meta["source_sha256"]}
        ids = {k: (k,) for k in expected}
        old = run.snapshot, run.file_sha256
        try:
            run.snapshot = lambda *_: ids
            run.file_sha256 = expected.__getitem__
            run.check_launch(None, meta, ids)
            for key in expected:
                run.file_sha256 = lambda k: "a"*64 if k==key else expected[k]
                with self.assertRaises(ValueError):
                    run.check_launch(None, meta, ids)
            run.file_sha256 = expected.__getitem__
            run.snapshot = lambda *_: {}
            with self.assertRaises(ValueError):
                run.check_launch(None, meta, ids)
        finally:
            run.snapshot, run.file_sha256 = old

    def test_fake_cli(self):
        saved = run.questions, run.snapshot, run.check_launch, run.subprocess, run.time
        try:
            for raw, smoke in ((False, True), (False, False), (True, False)):
                m = v.metadata("qwen3-0.6b", raw, smoke)
                rows = answers(m)
                cmds = []
                checks = []
                run.questions = lambda *_: b"queue"
                run.snapshot = lambda *_: {"server":(1,)}
                run.check_launch = lambda *_: checks.append(1)
                ticks = iter(range(0 if smoke else 16))
                run.time = SimpleNamespace(perf_counter_ns=lambda: next(ticks))

                def fake(cmd, *, cwd, input, env, timeout, capture_output):
                    self.assertTrue(capture_output and timeout>0 and input == b"queue")
                    self.assertFalse(any(k.startswith(("GGML_", "LLAMA_", "LLMCPU_", "PYTHON")) for k in env))
                    self.assertEqual("--raw" in cmd, raw)
                    cmds.append(v.A if v.A in cmd else v.B)
                    return SimpleNamespace(returncode=0, stdout=v.stdout(rows,m), stderr=b"")

                run.subprocess = SimpleNamespace(run=fake)
                with redirect_stdout(StringIO()):
                    result = run.run(None,m)
                self.assertEqual(cmds, [x for pair in v.order(smoke) for x in pair])
                self.assertEqual(len(cmds), len(checks))
                v.verify(v.decode(json.dumps(result)))
        finally:
            run.questions, run.snapshot, run.check_launch, run.subprocess, run.time = saved

    def test_combined_summary(self):
        files = {}
        for model in v.MODELS:
            for kind in ("raw", "chat", "smoke"):
                doc = fixture(smoke=kind == "smoke", raw=kind == "raw")
                meta = doc["meta"] = v.metadata(model, kind == "raw", kind == "smoke")
                rows = doc["answers"] = answers(meta)
                if not meta["raw"]:
                    raw = answers(v.metadata(model, True, False))
                    for i, row in enumerate(rows):
                        if row["id"] != "short":
                            j = 0 if row["id"] == "repeat" else i
                            row["prompt_tokens"] = raw[j]["prompt_tokens"] + 26
                blob = v.stdout(rows, meta)
                for record in doc["launches"]:
                    record["argv"] = v.command(meta, v.A if v.A in record["argv"] else v.B)
                    record.update(stdout_sha256=v.digest(blob), stdout_bytes=len(blob))
                doc["summary"] = v.summarize(rows, doc["launches"], meta["smoke"])
                v.verify(doc)
                files[model, kind] = doc
        saved = v.load
        try:
            v.load = lambda path, *_: (v.digest(json.dumps(files[path]).encode()), files[path])
            whole = report.summarize(report.collect(files, complete=True))
            self.assertEqual(len(whole["records"]), 6)
            self.assertEqual(whole, report.summarize(report.collect(reversed(files))))
            text = report.render(whole)
            self.assertIn("1.250×", text)
            self.assertIn("Untimed chat checks", text)
            only = [("granite-moe", "smoke")]
            self.assertNotIn("Paired ratio", report.render(report.summarize(report.collect(only))))
            with self.assertRaises(ValueError):
                report.collect(only, complete=True)
            with self.assertRaises(ValueError):
                report.collect(only + only)
            files["granite-moe", "smoke"]["answers"][0]["response"] = "changed"
            with self.assertRaises(ValueError):
                report.collect(files)
        finally:
            v.load = saved


if __name__ == "__main__":
    unittest.main()
