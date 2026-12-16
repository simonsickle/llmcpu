"""Offline checks for prefix-bounded literal classification."""
import itertools
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import label_prompts as labels


def completion(request, text, stop="limit", n=1):
    return dict(id_slot=0, index=0, stop=True, stop_type=stop, truncated=False, content=text,
                tokens_predicted=n, timings=dict(prompt_n=3, predicted_n=n, cache_n=0),
                generation_settings=dict(temperature=0, n_predict=request["n_predict"], ignore_eos=False,
                                         backend_sampling=False, stream=False,
                                         grammar=request["grammar"], grammar_lazy=False))


class Labels(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(labels.limits(["Delivery", "Billing", "Returns"]), (1, 9))
        self.assertEqual(labels.limits(["Hi", "Help", "Hello"]), (4, 6))
        self.assertEqual(labels.limits(["x" * 128, "x" * 127]), (128, 129))
        self.assertEqual(labels.limits([str(i) for i in range(32)]), (2, 3))
        for bad in (None, 2, "AB", [], ["a"], ["a", "a"], ["x", 1], ["", "x"], ["x", "x "],
                    ["x", "new\nline"], ["x", "\0"], ["x", "café"], ["x", " space"], ["x", "y" * 129],
                    [str(i) for i in range(33)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                labels.limits(bad)

    def test_every_label_prefix(self):
        # Cover every nonempty tokenization of every label over two
        # letters through length three, with ties and short alternatives.
        words = ["".join(x) for n in (1, 2, 3) for x in itertools.product("AB", repeat=n)]
        for choices in itertools.combinations(words, 3):
            cap, full = labels.limits(list(choices))
            for word in choices:
                for breaks in itertools.product((0, 1), repeat=len(word) - 1):
                    ends = [i + 1 for i, b in enumerate(breaks) if b] + [len(word)]
                    self.assertLess(len(ends), full)
                    if len(ends) >= cap:
                        text, stop = word[:ends[cap - 1]], "limit"
                    else:
                        text, stop = word, "eos"
                    self.assertEqual(labels.choose(choices, text, stop, False), word)

    def test_no_guess(self):
        choices = ["Help", "Help desk", "Billing"]
        self.assertEqual(labels.choose(choices, "Help", "eos", False), "Help")
        self.assertEqual(labels.choose(choices, "Help d", "limit", False), "Help desk")
        for text, stop, full in [("Help", "limit", False), ("H", "limit", False), ("Help d", "eos", False),
                                 ("Other", "eos", True), ("B", "word", False), ("B", "limit", True),
                                 ("", "limit", False), (None, "limit", False)]:
            with self.assertRaises(ValueError):
                labels.choose(choices, text, stop, full)

    def test_line_identity(self):
        data = [' ', '{"prompt":"Hello","choices":["Hello","Goodbye"]}',
                '{"prompt":"Hola","choices":["Hola","Adios"],"id":"uno"}']
        items = list(labels.requests(data))
        self.assertEqual([item.key for item, *_ in items], [2, "uno"])
        self.assertTrue(items[0][0].prompt.startswith("Message: Hello\n"))
        for bad in ("[]", "{", "{}", '{"prompt":"old"}', '{"prompt":7,"choices":["a","b"]}',
                    '{"prompt":"p","choices":["a","b"],"id":false}',
                    '{"prompt":"p","choices":["a","b"],"steps":2}'):
            with self.assertRaisesRegex(ValueError, "Line 2"):
                list(labels.requests(["", bad]))

    def test_output_and_grammar(self):
        choices = ['A "quoted" item', "Back\\slash", "Other | word"]
        task = next(labels.requests([json.dumps(dict(prompt="a", choices=choices))]))
        for full in (False, True):
            def post(path, request):
                self.assertEqual(path, "/completion")
                self.assertFalse(request["cache_prompt"])
                self.assertEqual(request["grammar"], r'root ::= "A \"quoted\" item" | "Back\\slash" | "Other | word"')
                self.assertEqual(request["n_predict"], 16 if full else 1)
                return completion(request, choices[0], "eos", n=7) if full else completion(request, "A")
            with patch.object(labels.batch, "prompt_ids", return_value=[4, 5, 6]):
                value = labels.classify(Mock(json=post), *task, full=full)
            self.assertEqual(value, dict(id=1, label=choices[0], prompt_tokens=3, generated_tokens=7 if full else 1,
                                         stop="eos" if full else "limit", model_text=choices[0] if full else "A"))

    def test_bad_reply(self):
        task = next(labels.requests(['{"prompt":"a","choices":["A","B"]}']))
        for target, key, value in [("", "id_slot", 1), ("", "truncated", True), ("", "tokens_predicted", 2),
                                   ("generation_settings", "grammar", ""), ("generation_settings", "grammar_lazy", True),
                                   ("timings", "cache_n", 1), ("timings", "prompt_n", 2), ("", "content", "D")]:
            def post(path, request):
                result = completion(request, "A")
                (result[target] if target else result)[key] = value
                return result
            with patch.object(labels.batch, "prompt_ids", return_value=[1, 2, 3]), self.assertRaises(RuntimeError):
                labels.classify(Mock(json=post), *task, full=False)

    def test_empty_queue(self):
        with patch.object(labels.local, "running") as launch:
            self.assertEqual(list(labels.run(None, ["", "  "])), [])
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
