"""Small deterministic checks with memory fixtures and pipes, without subprocesses or inference."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

import audit
import report
import run


def args():
    return SimpleNamespace(command_sha="a"*64, questions_sha=audit.FIXTURE, server_sha=audit.SERVER,
                           local_sha=audit.SHARED[audit.LOCAL], alias="qwen3-0.6b", smoke=False,
                           raw=False, repo=Path("."), questions=Path(__file__))


def example(smoke=False):
    m = audit.metadata("qwen3-0.6b", False, smoke, args())
    answers = [dict(id=name, response="line\nλ", stop="limit" if i%2 else "eos",
                    prompt_tokens=1100+i, generated_tokens=8 if i%2 else 3) for i, name in enumerate(audit.NAMES)]
    raw = audit.stdout(answers)
    trials = []
    for i, pair in enumerate(audit.order(m)):
        for j, arm in enumerate(pair):
            elapsed = None if smoke else (12, 8, 5, 4, 4, 8, 8, 8)[2*i+j]*10**9
            arrivals = None if smoke else [(q+1)*100000000 + 50000000*j for q in range(8)]
            trials.append(audit.launch(m, arm, i+1, raw, elapsed, arrivals))
    return dict(meta=m, answers=answers, launches=trials, summary=audit.summarize(m, answers, trials))


def pipes(content, response, error=b"", smoke=False):
    # Exercise real pipe readiness and EOF handling entirely in the caller.
    with ExitStack() as stack:
        def pipe():
            r, w = os.pipe()
            return (stack.enter_context(os.fdopen(r, "rb", buffering=0)),
                    stack.enter_context(os.fdopen(w, "wb", buffering=0)))
        reader, stdin = pipe()
        stdout, writer = pipe()
        stderr, logger = pipe()
        writer.write(response)
        writer.close()
        logger.write(error)
        logger.close()
        fake = SimpleNamespace(stdin=stdin, stdout=stdout, stderr=stderr, wait=lambda timeout: 0)
        start = None if smoke else time.perf_counter_ns()
        result = run.transfer(fake, content, start, time.monotonic()+2)
        assert reader.read() == content
        return result


class Test(unittest.TestCase):
    def test_pipe(self):
        out = b'{"value":"first"}\n{"value":"second"}\n'
        content = b"payload"
        data, elapsed, seen = pipes(content, out)
        self.assertEqual(data, out)
        self.assertTrue(len(seen) == 2 and 0 < seen[0] <= seen[1] <= elapsed)
        self.assertEqual(pipes(content, out, smoke=True), (out, None, None))
        with self.assertRaises(ValueError):
            pipes(content, out, b"diagnostic")

    def test_arithmetic(self):
        d = example()
        m = audit.verify(d, args())
        self.assertEqual([x["arm"] for x in d["launches"]],
                         ["input", "window", "window", "input", "window", "input", "input", "window"])
        w = m["whole"]
        self.assertEqual(w["paired"], 1.25)
        self.assertEqual(w["wins"], 2)
        self.assertEqual(w["ratios"], [1.5, .8, 2., 1.])
        self.assertEqual(w["four_launch_ratios"], [16/13, 16/12])
        self.assertEqual(m["cumulative"][0]["saved_s"], 0)
        self.assertEqual(m["cumulative"][0]["input_first"], 2/3)
        self.assertEqual(m["cumulative"][0]["window_first"], 1.5)
        self.assertNotIn("whole", audit.verify(example(True), args()))

    def test_corruptions(self):
        for change in (
            lambda d: d["meta"].update(server_sha256="1"*64),
            lambda d: d["meta"]["source_sha256"].pop("scripts/prepare_screen.py"),
            lambda d: d["meta"].update(workers=[False,2,4]),
            lambda d: d["meta"].update(steps=8.),
            lambda d: d["meta"].update(stdin_bytes=1234),
            lambda d: d["meta"].update(window=4),
            lambda d: d["meta"]["editions"].reverse(),
            lambda d: d["launches"].pop(),
            lambda d: d["launches"][1].update(elapsed_ns=True),
            lambda d: d["launches"][0].update(status=False),
            lambda d: d["launches"][0].update(stderr_bytes=5),
            lambda d: d["launches"][0].update(arm="window"),
            lambda d: d["launches"][2]["arrivals_ns"].pop(),
            lambda d: d["launches"][1]["arrivals_ns"].reverse(),
            lambda d: d["launches"][1]["arrivals_ns"].__setitem__(-1, 10**15),
            lambda d: d["launches"][0]["argv"].remove("--reuse-prefix"),
            lambda d: d["launches"][1]["argv"].remove("--prefix-window"),
            lambda d: d["launches"][0].update(stdout_sha256="e"*64),
            lambda d: d["answers"].reverse(),
            lambda d: d["answers"][1].update(response="different"),
            lambda d: d["summary"]["whole"].update(wins=4),
            lambda d: d["summary"]["cumulative"][0].update(saved_s=1),
        ):
            d = example()
            change(d)
            with self.assertRaises(ValueError):
                audit.verify(d, args())
        d = example(True)
        d["launches"][1].update(elapsed_ns=2)
        with self.assertRaises(ValueError):
            audit.verify(d, args())

    def test_outputs(self):
        for change in (dict(response=None), dict(stop="length"), dict(generated_tokens=0),
                       dict(generated_tokens=True), dict(prompt_tokens=False), dict(prompt_tokens=2047),
                       dict(generated_tokens=7, stop="limit"), dict(id="wrong"), dict(extra=True)):
            r = example()["answers"]
            r[0].update(change)
            with self.assertRaises(ValueError):
                audit.stdout(r)
        raw = audit.stdout(example()["answers"])
        self.assertEqual(audit.answers(raw), example()["answers"])
        for data in (raw+b"\n", raw[:-1], raw.replace(b": ", b":"), raw.replace(b'"id":',b'"id":3,"id":'),
                     b'{"x":NaN}', b'{"x":Infinity}'):
            with self.assertRaises(ValueError):
                audit.answers(data)

    def test_sources(self):
        a = args()
        m = audit.metadata(a.alias, True, False, a)
        files = {**m["source_sha256"], "model":m["model_sha256"], "server":m["server_sha256"]}
        snap = {k: (k,) for k in files}
        saved = run.snapshot, run.file_sha256
        try:
            run.snapshot = lambda *_: snap
            run.file_sha256 = files.__getitem__
            run.preflight(None, None, m, snap)
            for key in files:
                run.file_sha256 = lambda k: "b"*64 if k == key else files[k]
                with self.assertRaises(ValueError):
                    run.preflight(None, None, m, snap)
        finally:
            run.snapshot, run.file_sha256 = saved

    def test_summary(self):
        docs = [example(), example(True)]
        saved = audit.load
        try:
            audit.load = lambda k, _: (audit.digest(json.dumps(docs[k]).encode()), docs[k])
            result = report.collect([0, 1], args())
            self.assertEqual(result, report.collect([1, 0], args()))
            self.assertIn("1.250×", report.render(result))
            self.assertNotIn("Median ms added", report.render(report.collect([1], args())))
            docs[0]["launches"][0]["stdout_sha256"] = "f"*64
            with self.assertRaises(ValueError):
                report.collect([0, 1], args())
        finally:
            audit.load = saved

    def test_runner(self):
        names = ("stdin_data", "snapshot", "preflight", "execute")
        saved = {k:getattr(run,k) for k in names}
        try:
            for smoke, raw in ((True, False), (True, True), (False, True), (False, False)):
                a = args()
                a.smoke, a.raw = smoke, raw
                m = audit.metadata(a.alias, raw, smoke, a)
                output = audit.stdout(example()["answers"])
                calls, checks = [], []
                run.stdin_data = lambda *_: b"queue"
                run.snapshot = lambda *_: {}
                run.preflight = lambda *_: checks.append(1)
                def execute(cmd, root, env, data, is_smoke):
                    self.assertEqual(smoke, is_smoke)
                    self.assertFalse(any(k.startswith(("LLMCPU_", "LLAMA_", "GGML_", "PYTHON")) for k in env))
                    self.assertEqual(raw, "--raw" in cmd)
                    self.assertIn("--reuse-prefix", cmd)
                    calls.append("window" if "--prefix-window" in cmd else "input")
                    return (output, None, None) if smoke else (output, 100, [i+1 for i in range(8)])
                run.execute = execute
                with redirect_stdout(StringIO()):
                    d = run.run(a)
                self.assertEqual(len(checks), len(calls))
                self.assertEqual(calls, [arm for pair in audit.order(m) for arm in pair])
                audit.verify(audit.parse(json.dumps(d)), a)
        finally:
            for name, function in saved.items():
                setattr(run, name, function)


if __name__ == "__main__":
    unittest.main()
