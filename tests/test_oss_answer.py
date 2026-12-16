"""Synthetic GPT-OSS chat replies and raw completion behavior."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_prompts as bp
from oss_answer import FINAL, ROLE, FinalAnswer, FinalAnswerError, MARKERS, TAIL

PROBE = [dict(id=i, piece=s) for i, s in enumerate(MARKERS, 100)]
RETURN, CALL, START, CHANNEL, MESSAGE, END, *_ = range(100, 108)
TAIL_IDS = [START, 3, CHANNEL, 4, MESSAGE, END, START, 3, CHANNEL, 5, MESSAGE, 6]
PROMPT = [2] * (510 - len(TAIL_IDS)) + TAIL_IDS
PIECES = ("<|start|>", "assistant", "<|channel|>", "analysis", "<|message|>", "<|end|>",
          "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", " ")
CHAT_IDS = [dict(id=i, piece=p) for i, p in zip(TAIL_IDS, PIECES, strict=True)]
ANALYSIS, RESTART, ANSWER = TAIL_IDS[2:5], TAIL_IDS[5:8], TAIL_IDS[8:11]


def ordinary(*extra):
    c = Mock(think=False)
    c.json.side_effect = [dict(tokens=PROBE), dict(tokens=CHAT_IDS), *extra]
    return FinalAnswer(c, answer_only=False)


def open_channel(*extra):
    c = Mock(think=False)
    c.json.side_effect = [dict(tokens=PROBE), dict(tokens=TAIL_IDS), *extra]
    return FinalAnswer(c)


def reply(ids, text="ok", stop="eos", cache=0):
    n = len(ids)
    return dict(tokens=ids, tokens_predicted=n, stop_type=stop, content=text, id_slot=0, index=0, stop=True,
                truncated=False, timings=dict(prompt_n=len(PROMPT)-cache, cache_n=cache, predicted_n=n),
                generation_settings=dict(temperature=0, n_predict=4, ignore_eos=False, backend_sampling=False))


class AnswerOnly(unittest.TestCase):
    def test_byte_preservation(self):
        text = " é\n☃ "
        channel = open_channel(dict(content=text))
        self.assertEqual(channel.extract(reply([10, 11, RETURN], text)), (text, "complete"))
        channel.client.json.assert_called_with("/detokenize", dict(tokens=[10, 11]))

    def test_absence(self):
        channel = open_channel()
        for ids, stop, state in (([10], "limit", "limit"), ([10, CALL], "eos", "unexpected_stop"),
                                  ([10, 11], "word", "unexpected_stop"), ([RETURN], "eos", "empty"),
                                  ([10, CHANNEL, 11, RETURN], "eos", "unexpected_channel")):
            self.assertEqual(channel.extract(reply(ids, stop=stop)), (None, state))
        self.assertEqual(channel.client.json.call_count, 2)
        for text, state in (("\n ", "empty"), ("abc<|", "unexpected_channel"), ("|>abc", "unexpected_channel")):
            self.assertEqual(open_channel(dict(content=text)).extract(reply([10, RETURN], text)), (None, state))

    def test_malformed(self):
        channel = open_channel(dict(content="different"))
        for data in (dict(reply([10]), tokens=[]), reply([False]), reply([201088]), reply([10, RETURN])):
            with self.assertRaises(FinalAnswerError):
                channel.extract(data)
        for bad in (PROBE[:-1], [dict(PROBE[0], id=CALL), *PROBE[1:]], [dict(PROBE[0], id=False), *PROBE[1:]]):
            client = Mock(think=False)
            client.json.return_value = dict(tokens=bad)
            with self.assertRaises(FinalAnswerError):
                FinalAnswer(client)
        with self.assertRaises(FinalAnswerError):
            open_channel(dict(prompt="x")).prompt("x")
        with self.assertRaises(FinalAnswerError):
            open_channel(dict(prompt="x"+TAIL), dict(tokens=TAIL_IDS[:-1])).prompt("x")

    def test_ring_and_ordinal(self):
        # At prompt length 510, 3 generated IDs put 256 tokens after the
        # shared block. Four put 257 there and force the following miss.
        items = [bp.Request(i, "duplicate", "q", 4) for i in range(1, 5)]
        for reuse in (False, True):
            c = Mock(think=False)
            answers = [dict(tokens=PROBE), dict(tokens=TAIL_IDS)]
            for n, hit in ((3, 0), (4, 256), (2, 0), (4, 256)):
                ids = [10] * (n-1) + [RETURN]
                status = "limit" if n == 4 else "eos"
                answers.extend([dict(prompt="q"+TAIL), dict(tokens=PROMPT),
                                reply(ids if n != 4 else [10]*4, stop=status, cache=hit if reuse else 0)])
                if status == "eos":
                    answers.append(dict(content="ok"))
            c.json.side_effect = answers
            rows = list(bp.oss_prefix_queue(c, items, 2048, False, reuse, answer_only=True))
            self.assertEqual([r["id"] for r in rows], ["duplicate"] * 4)
            self.assertEqual([r["response"] for r in rows], ["ok", None, "ok", None])
            self.assertEqual([r["generated_tokens"] for r in rows], [3, 4, 2, 4])
            calls = [d for (route, d), _ in c.json.call_args_list if route == "/completion"]
            self.assertTrue(all(d["return_tokens"] and not d["ignore_eos"] for d in calls))
            self.assertEqual([d["cache_prompt"] for d in calls], [False, reuse, reuse, reuse])
            controls = [d for (route, d), _ in c.json.call_args_list if route == "/apply-template"]
            self.assertEqual(controls, [dict(messages=[dict(role="user", content="q"),
                                                        dict(role="assistant", content=" ")],
                                               add_generation_prompt=False, continue_final_message="content",
                                               reasoning_effort="none")] * 4)

    def test_raw(self):
        c = Mock(think=False)
        c.json.side_effect = [dict(tokens=PROMPT), reply([10, RETURN])]
        row, = bp.oss_prefix_queue(c, [bp.Request(1, 4, "q", 4)], 2048, True, True)
        self.assertEqual(row, dict(id=4, response="ok", stop="eos", prompt_tokens=510, generated_tokens=2))
        c.json.assert_called_with("/completion", dict(id_slot=0, prompt=PROMPT, n_predict=4, seed=1,
                                                      temperature=0, cache_prompt=False, ignore_eos=False))

    def test_ordinary_frames(self):
        text = " é\n☃ "
        for prefix in ([], ANALYSIS + RESTART, ANALYSIS + [8, 9] + RESTART):
            channel = ordinary(dict(content=text))
            ids = prefix + ANSWER + [10, 11, RETURN]
            wire = ("omitted" if prefix else "") + FINAL + text
            self.assertEqual(channel.extract(reply(ids, wire)), (text, "complete"))
            calls = [data for (route, data), _ in channel.client.json.call_args_list if route == "/detokenize"]
            self.assertEqual(calls, [dict(tokens=[10, 11])])

    def test_ordinary_declines(self):
        channel = ordinary()
        valid = ANSWER + [10, RETURN]
        for ids in ([10, RETURN], ANALYSIS + [9, RETURN], ANALYSIS + [9] + valid,
                    ANALYSIS + [CALL] + RESTART + valid, ANALYSIS + [END, START, 8] + valid,
                    ANALYSIS + RESTART + ANALYSIS + RESTART + valid, ANSWER + valid,
                    ANSWER + [200100, RETURN], ANSWER + [RETURN, 10, RETURN]):
            self.assertEqual(channel.extract(reply(ids, FINAL+"ok")), (None, "unexpected_channel"))
        self.assertEqual(channel.extract(reply(ANSWER + [RETURN])), (None, "empty"))
        self.assertEqual(channel.extract(reply(ANSWER + [CALL])), (None, "unexpected_stop"))
        for ids in (ANALYSIS + [9], ANALYSIS + [9] + RESTART + ANSWER + [10]):
            self.assertEqual(channel.extract(reply(ids, stop="limit")), (None, "limit"))
        self.assertEqual(channel.client.json.call_count, 2)
        with self.assertRaises(FinalAnswerError):
            ordinary(dict(content="different")).extract(reply(valid, FINAL+"ok"))
        with self.assertRaises(FinalAnswerError):
            ordinary(dict(prompt="x"+TAIL)).prompt("q")
        with self.assertRaises(FinalAnswerError):
            ordinary(dict(prompt="x"+ROLE), dict(tokens=TAIL_IDS)).prompt("q")

    def test_ordinary_queue(self):
        # All sampled tokens count towards the rewind, including framing.
        ids = [2] * 506 + TAIL_IDS[:2]
        asked = [bp.Request(i, "dup", "q", 8) for i in (1, 2, 3)]
        for reuse in (True, False):
            c = Mock(think=False)
            replies = [dict(tokens=PROBE), dict(tokens=CHAT_IDS)]
            for n, cached in ((5, 0), (6, 256), (8, 0)):
                body = ANSWER + [10] * (n-4) + [RETURN] if n < 8 else ANALYSIS + [9] * 5
                result = reply(body, FINAL+"ok" if n < 8 else "omitted",
                               "eos" if n < 8 else "limit", cached if reuse else 0)
                result["timings"]["prompt_n"] = len(ids) - result["timings"]["cache_n"]
                result["generation_settings"]["n_predict"] = 8
                replies.extend([dict(prompt="rendered"+ROLE), dict(tokens=ids), result])
                if n < 8:
                    replies.append(dict(content="ok"))
            c.json.side_effect = replies
            rows = list(bp.oss_prefix_queue(c, asked, 2048, False, reuse))
            self.assertEqual([r["response"] for r in rows], ["ok", "ok", None])
            self.assertEqual([r["answer_status"] for r in rows], ["complete", "complete", "limit"])
            self.assertEqual([r["generated_tokens"] for r in rows], [5, 6, 8])
            calls = [d for (route, d), _ in c.json.call_args_list if route == "/completion"]
            self.assertTrue(all(d["return_tokens"] and d["prompt"] == ids for d in calls))
            self.assertEqual([d["cache_prompt"] for d in calls], [False, reuse, reuse])
            templates = [d for (route, d), _ in c.json.call_args_list if route == "/apply-template"]
            self.assertEqual(templates, [dict(messages=[dict(role="user", content="q")],
                                              reasoning_effort="none")] * 3)

    def test_cli(self):
        with patch.object(bp, "run", return_value=[]) as run, redirect_stderr(StringIO()):
            for alias, flags in (("gpt-oss-20b", []), ("gpt-oss-20b", ["--raw", "--reuse-prefix"]),
                                 ("granite-moe", ["--recompute-prefix"]), ("qwen3-0.6b", ["--reuse-prefix"])):
                with patch.object(sys, "argv", ["batch_prompts", alias, "--answer-only", *flags]), \
                        self.assertRaises(SystemExit) as error:
                    bp.main()
                self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
            for mode in ("recompute", "reuse"):
                with patch.object(sys, "argv", ["batch_prompts", "gpt-oss-20b", "--answer-only", f"--{mode}-prefix"]):
                    bp.main()
                self.assertTrue(run.call_args.args[0].answer_only)
                self.assertEqual(run.call_args.kwargs["prefix_mode"], mode)


if __name__ == "__main__":
    unittest.main()
