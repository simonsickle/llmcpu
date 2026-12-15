"""Accounting tests for the long BF16 prompt comparison. No GGUF needed."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_qwen_prefill as bench


class PrefillTrials(unittest.TestCase):
    def test_final_input_belongs_to_decode(self):
        self.assertEqual(bench.workload(["2", "1"], [1, 2, 5]), "2 1\n2 1 2\n2 1 2 1 2 1\n")
        for lengths in ([], [0], [128, 128], [32768]):
            with self.assertRaises(ValueError):
                bench.workload(["1"], lengths)

    def test_measurements_require_greedy_and_equal_ids(self):
        row = dict(trial=1, prompt_tokens=129, generated=2, passes=2, streams=1, drafts=0,
                   accepted=0, hits=0, leaves=0, prefill_s=1., decode_s=.5, outputs=[[4, 7]])
        answers = {}
        def check(**changes):
            sample = dict(row, **changes)
            return bench.check(json.dumps(row) + "\n" + json.dumps(dict(sample, trial=2)), [128], 2, 2, answers)
        self.assertEqual(check(), [dict(positions=128, prefill_s=1., decode_s=.5)]*2)
        self.assertEqual(answers, {128: [4, 7]})
        for change in (dict(outputs=[[4, 8]]), dict(outputs=[[4, 7, 8]]), dict(outputs=[[4, 151936]]),
                       dict(passes=1), dict(accepted=1), dict(drafts=1), dict(prefill_s=float("nan")),
                       dict(decode_s=0), dict(prompt_tokens=128), dict(streams=2)):
            with self.assertRaises(ValueError):
                check(**change)
        with self.assertRaises(ValueError):
            bench.check(json.dumps(row), [128], 2, 2, {})

    def test_paired_gains_use_equal_work(self):
        def launch(t):
            return dict(setup_s=3., samples=[dict(positions=n, prefill_s=n*t, decode_s=2*t)
                                            for n in (8, 16, 8, 16)])
        trials = [dict(current=launch(t), llama=launch(s)) for t, s in ((1, 1), (2, 6), (4, 8))]
        summary = bench.summarize(trials, [8, 16], 10)
        self.assertEqual(summary["setup_s"], {"current": 3., "llama": 3.})
        self.assertEqual(summary["prefill"]["tokens_s"]["current"], .5)
        self.assertEqual(summary["decode"]["tokens_s"]["current"], 2.5)
        self.assertEqual(summary["decode"]["paired_current_over"]["llama"], 2.)
        self.assertEqual(summary["per_length"]["16"]["wins"]["llama"], 2)


if __name__ == "__main__":
    unittest.main()
