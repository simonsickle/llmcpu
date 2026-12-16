"""Offline replay and negative checks for the shared diagnostic settings."""
from hashlib import sha256
from unittest.mock import patch
import unittest

import history


def fixture(phase="check"):
    """Adapt two real diagnostic launches. No timing data or model is needed."""
    prior, _ = history.reference(phase)
    runs = prior["launches"][:2]
    for launch, arm in zip(runs, ("direct", "one"), strict=True):
        launch["arm"] = arm
    return dict(phase=phase, config=prior["config"], launches=runs)


def alter_score(line):
    return line.rsplit(" ", 1)[0] + " " + "f"*64


class History(unittest.TestCase):
    def test_replay_per_cpu(self):
        for phase in ("check", "avx2"):
            doc = fixture(phase)
            before = history.trace.encode(doc)
            result = history.compare(doc)
            self.assertEqual(history.trace.encode(doc), before)
            self.assertEqual(result["prior_sha256"], history.SUMS[f"raw/follow260-{phase}.json.gz"])
            self.assertEqual((result["outputs"], result["fp32"]), (227, 34_489_472))
            self.assertEqual((result["accepted"], result["offered"]), (91, 130))
            quality = result["quality"]
            self.assertTrue(quality["records"]["exact"])
            self.assertTrue(quality["translation"]["numbers"])
            self.assertFalse(quality["python"]["parsed"])
            self.assertEqual(quality["advice"]["endings"], 3)

    def test_inputs_and_phase(self):
        doc = fixture()
        for phase in ("time", "avx2"):
            with self.assertRaises(ValueError):
                history.compare(dict(doc, phase=phase))
        for change in (dict(avx2=True), dict(threads=2), dict(target={}), dict(draft={}), dict(timed=True)):
            with self.assertRaises(ValueError):
                history.compare(dict(doc, config=doc["config"] | change))
        runs = doc["launches"]
        for changed in (runs[:1], runs[::-1], runs + [runs[0]]):
            with self.assertRaises(ValueError):
                history.compare(dict(doc, launches=changed))
        runs[0]["controls"]["LLMCPU_AVX512"] = "0"
        with self.assertRaises(ValueError):
            history.compare(doc)

    def test_internal_agreement_is_insufficient(self):
        # Change both settings identically, including the text digest or
        # delivery event, so only the historical reference can catch drift.
        for field in ("text", "ids", "tokens"):
            doc = fixture()
            for run in doc["launches"]:
                row = run["rows"][1]
                if field == "text":
                    row["text"] += " "
                    row["text_sha256"] = sha256(row["text"].encode()).hexdigest()
                elif field == "ids":
                    row["ids"][4] += 1
                else:
                    tokens = row["tokens"]
                    line = run["trace"].index(f"llmcpu delivered {tokens[0]}")
                    tokens[0] += 1
                    run["trace"][line] = f"llmcpu delivered {tokens[0]}"
            with self.assertRaisesRegex(ValueError, "IDs or text changed"):
                history.compare(doc)

    def test_scores_and_rejected_branches(self):
        doc = fixture()
        events = doc["launches"][1]["trace"]
        # First warm-up proposal was rejected. Its bonus has no delivered ID.
        events[6] = alter_score(events[6])
        self.assertEqual(history.compare(doc)["outputs"], 227)
        # Bread advice starts with an accepted guess and a delivered bonus.
        events[16] = alter_score(events[16])
        with self.assertRaisesRegex(ValueError, "score drift"):
            history.compare(doc)

    def test_different_verdicts_with_unchanged_totals(self):
        doc = fixture()
        t = doc["launches"][1]["trace"]
        # Reconstruct the first two advice windows with a miss then a
        # hit. Keep the same committed scores, IDs and acceptance totals.
        t[17:28] = [*t[25:27], t[19], t[21].replace(" 34 ", " 33 "), t[22],
                    t[16], t[23], *t[17:19], t[20], t[27]]
        with self.assertRaisesRegex(ValueError, "Draft decisions changed"):
            history.compare(doc)

    def test_sealed_inputs(self):
        with patch.object(history.Path, "read_bytes", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "Modified chat reference"):
                history.reference("check")
            with self.assertRaisesRegex(ValueError, "Modified chat reference"):
                history.helper("trace")


if __name__ == "__main__":
    unittest.main()
