"""Small deterministic server and sampler fixtures. No model or build required."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_draft_model as bench


def sent(*ids):
    return [f"llmcpu delivered {n}" for n in ids]


def check(width, reused, verdict, *ids):
    return [f"llmcpu verified batch {width}", f"llmcpu simple reused {reused}",
            f"llmcpu window {verdict} 1.000000 50 70", *sent(*ids)]


GREEDY = "llmcpu greedy AVX2"
READY = ["llmcpu persistent draft workers 3 3", "llmcpu simple tokenizer verified", GREEDY,
         "llmcpu verification order 15"]
IDS = [100, 101, 102, 103, 104, 105]
TRACES = [
    (0, 0, sent(*IDS)),
    (3, 2, sent(100) + check(2, "1 0", "1 0", 101) + check(2, "1 1", "1 1", 102, 103)
           + check(2, "1 1", "1 1", 104, 105)),
    (3, 3, sent(100) + check(3, "2 1", "2 2", 101, 102, 103) + check(2, "1 1", "1 1", 104, 105)),
]


class DraftBenchmark(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.args = SimpleNamespace(model=folder/"private target.gguf", draft_model=folder/"small.gguf",
            threads=3, mask="0x15", weights="mapped", rounds=3, steps=6, ctx=1024,
            caps=[1, 2], cases=["code", "prose", "copy"])
        self.server = folder/"server"
        for file in (self.server, self.args.model, self.args.draft_model):
            file.write_bytes(file.name.encode())
        self.enterContext(patch.object(bench.local, "runtime", return_value=self.server))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_each_event_and_verdict_must_agree(self):
        row = dict(case="code", ids=[1], tokens=IDS, wall_s=1, ttft_s=.1,
                   timings=dict(predicted_n=6, prompt_n=1, draft_n=3, draft_n_accepted=3))
        lines = READY + TRACES[2][2]
        self.assertEqual(bench.trace([row], lines, 2, 3)["code"]["checks"], 2)
        invalid = [lines[:i]+lines[i+1:] for i in range(len(lines))]
        for i, line in [(0, "llmcpu persistent draft workers 3 2"), (5, "llmcpu verified batch 2"),
                        (6, "llmcpu simple reused 2 0"), (7, "llmcpu window 2 3 1.000000 50 70"),
                        (8, "llmcpu delivered 102"), (11, "llmcpu verified batch 3")]:
            invalid.append(lines[:i]+[line]+lines[i+1:])
        for bad in [*invalid, lines+["llmcpu simple reused 1 1"], lines+["llmcpu suffix vote AVX2"]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.trace([row], bad, 2, 3)
        row["timings"]["draft_n_accepted"] -= 1
        with self.assertRaisesRegex(ValueError, "counts"):
            bench.trace([row], lines, 2, 3)

    def simulate(self, fault=None):
        launches = []

        @contextlib.contextmanager
        def running(model, backend, threads, ctx, **opts):
            cap = opts.get("draft_tokens", 0)
            self.assertEqual((backend, threads, opts["mask"]), ("cpu", 3, "0x15"))
            self.assertTrue(opts["record_ids"] and opts["bench"] and opts["one_shot"])
            self.assertNotIn("LLMCPU_SUFFIX", os.environ)
            if cap:
                self.assertEqual(opts["draft_model"], self.args.draft_model)
                self.assertNotIn("extra", opts)
            else:
                self.assertEqual(opts["extra"], bench.CONTROL)
            props = dict(total_slots=1, model_path=str(model), default_generation_settings=dict(n_ctx=ctx))
            ids = [1, 3 if cap and fault == "prompt" else 2]
            c = SimpleNamespace(cap=cap, evidence=READY.copy() if cap else [GREEDY], binary=self.server,
                setup=cap+1, weights="repack" if fault == "layout" else opts["weights"], ubatch_size=opts["ubatch_size"],
                checkpoints_disabled=fault != "prefix", calls=0, round=len(launches)//3,
                batch=bench.local.batch_options(model, backend, threads, opts["mask"], opts["batch_threads"], opts["batch_mask"]),
                json=lambda route, data=None: props if route == "/props" else dict(tokens=ids))
            if fault == "pool":
                c.batch["threads"] = 4
            launches.append(cap)
            yield c

        def measure(c, ids, steps, expected):
            c.calls += 1
            tokens = IDS.copy()
            offered, accepted, trace = TRACES[c.cap]
            if fault == "reset" and c.cap == 2 and c.calls == 5:
                offered = 4
                trace = sent(100) + check(3, "2 0", "2 1", 101, 102) + check(3, "2 1", "2 2", 103, 104, 105)
            if fault == "answer" and c.cap:
                tokens[-1] = 999
                trace = trace[:-1]+sent(999)
            c.evidence.extend(trace)
            wall = [(10, 5, 1), (2, 8, 1), (100, 10, 1)][c.round][c.cap]
            t = dict(predicted_n=steps, prompt_n=expected, draft_n=offered, draft_n_accepted=accepted,
                     cache_n=int(fault == "cache"))
            return dict(text="private answer", tokens=tokens, timings=t, wall_s=wall, ttft_s=.1)

        with patch.dict(os.environ, LLMCPU_SUFFIX="edit"), patch.object(bench.local, "running", running), \
                patch.object(bench.local, "measure", measure):
            return bench.run(self.args)

    def test_rotation_paired_medians_and_private_report(self):
        data = self.simulate()
        self.assertEqual([next(iter(g)) for g in data["rounds"]], ["direct", "draft1", "draft2"])
        self.assertEqual(data["summary"]["draft1"]["setup_s"], 2)
        row = data["summary"]["draft1"]["code"]
        self.assertEqual((row["paired_gain"], row["offered"], row["accepted"]), (2, 9, 6))
        for private in ("private", str(self.server.parent.name), json.dumps(IDS)):
            self.assertNotIn(private, json.dumps(data))

    def test_wrong_answers_reset_and_unmatched_settings(self):
        for fault in ("answer", "prompt", "cache", "reset", "layout", "prefix", "pool"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.simulate(fault)

    def test_invalid_comparison_never_launches(self):
        argv = ["bench", str(self.args.model), "--draft-model", str(self.args.draft_model),
                "--threads", "3", "--out", str(self.server.with_suffix(".json"))]
        with patch.object(bench, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            for flags in (["--caps", "1", "1"], ["--caps", "16"], ["--steps", "2"], ["--rounds", "0"],
                          ["--cases", "code", "code"], ["--mask", "3"], ["--out", str(self.server)],
                          ["--draft-model", str(self.args.model)]):
                with self.subTest(flags=flags), patch.object(sys, "argv", argv+flags), self.assertRaises((ValueError, SystemExit)):
                    bench.main()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
