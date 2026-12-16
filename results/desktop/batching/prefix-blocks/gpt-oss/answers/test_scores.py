"""Model-free positive and negative checks using the three public arithmetic prompts."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch
import scores as s


class AnswerControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = {profile: s.reference(profile) for profile in s.PROFILES}
        cls.server = "3"*64
        cls.plans = {profile: s.document(profile, cls.server, *ref) for profile, ref in cls.refs.items()}

    def test_ordinary_and_continuation(self):
        chat, final = self.plans["chat"], self.plans["final"]
        self.assertEqual(chat["stdin_sha256"], final["stdin_sha256"])
        self.assertNotEqual(chat["reference_sha256"], final["reference_sha256"])
        self.assertEqual(chat["fp32_per_arm"], 10_858_752)
        self.assertEqual(final["fp32_per_arm"], 1_206_528)
        for profile, n_expected in (("chat", 18), ("final", 2)):
            doc = self.plans[profile]
            ar = doc["arms"]
            self.assertEqual(ar["recompute"]["stdout_sha256"], ar["reuse"]["stdout_sha256"])
            for mode in s.MODES:
                self.assertEqual("--answer-only" in ar[mode]["command"], profile == "final")
                self.assertEqual([r["cached"] for r in ar[mode]["rows"]],
                                 [0, 256, 256] if mode == "reuse" else [0]*3)
            for a, b in zip(ar["recompute"]["rows"], ar["reuse"]["rows"], strict=True):
                self.assertEqual(len(a["scores"]), n_expected)
                self.assertEqual(a["scores"], b["scores"])
                self.assertEqual(a["output_sha256"], b["output_sha256"])
                self.assertEqual(a["detokenized"], 1)

    def test_truncation_keeps_first_four_decisions(self):
        chat, short = self.plans["chat"], self.plans["short"]
        self.assertEqual(chat["reference_sha256"], short["reference_sha256"])
        self.assertEqual(short["fp32_per_arm"], 2_413_056)
        for mode in s.MODES:
            for a, b in zip(chat["arms"][mode]["rows"], short["arms"][mode]["rows"], strict=True):
                self.assertEqual(a["prompt_sha256"], b["prompt_sha256"])
                self.assertEqual(a["scores"][:4], b["scores"])
                self.assertEqual((b["generated"], b["detokenized"], b["stop"]), (4, 0, "limit"))
        records = [json.loads(line) for line in s.expected_stdout("short").splitlines()]
        self.assertEqual([(r["response"], r["answer_status"]) for r in records], [(None, "limit")]*3)

    def test_reject_mutations(self):
        for k, plan in self.plans.items():
            raw = s.encode(plan) + b"\n"
            with patch.object(s, "reference", return_value=self.refs[k]):
                self.assertEqual(s.inspect(raw, k, self.server), plan)
                with self.assertRaises(s.Invalid):
                    s.inspect(raw, k, "5"*64)
                for changed in (
                    lambda arm: arm.update(masks=[[0, 1, 2]]),
                    lambda arm: arm["controls"].pop("LLMCPU_TEST_IDS"),
                    lambda arm: arm["flags"].append("--swa-full"),
                    lambda arm: arm["rows"][0].update(cached=256),
                    lambda arm: arm["rows"][0]["scores"].pop(),
                    lambda arm: arm["rows"][0].update(output_sha256="a"*64),
                    lambda arm: arm["rows"][1].update(prompt_tokens=300),
                    lambda arm: arm["rows"][1].update(detokenized=2),
                    lambda arm: arm["rows"].reverse(),
                    lambda arm: arm.update(stdout_sha256="b"*64),
                    lambda arm: arm.update(extra=True),
                ):
                    other = deepcopy(plan)
                    changed(other["arms"]["reuse"])
                    with self.assertRaises(s.Invalid):
                        s.inspect(s.encode(other) + b"\n", k, self.server)

    def test_frame_shapes_and_content_policy(self):
        for profile in self.plans:
            replies = [json.loads(row) for row in s.expected_stdout(profile).splitlines()]
            self.assertEqual([r["id"] for r in replies], ["sum1","sum2","difference"])
            if profile != "short":
                self.assertEqual([r["response"] for r in replies], ["2", "5", "7"])
                self.assertEqual([r["answer_status"] for r in replies], ["complete"]*3)
            for i, reply in enumerate(replies):
                self.assertEqual(reply["generated_tokens"], s.PROFILES[profile][1])
                self.assertEqual(reply["prompt_tokens"], s.PROFILES[profile][0])
                need = self.plans[profile]["arms"]["reuse"]["rows"][i]
                self.assertEqual(need["evaluated"]+need["cached"], need["prompt_tokens"])
                self.assertFalse(set(need) & {"prompt", "tokens", "ids", "response", "content", "text"})


if __name__ == "__main__":
    unittest.main()
