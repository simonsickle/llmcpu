"""Replay synthetic CLI records and reject inconsistent wall times, digests or order."""
import contextlib
from copy import deepcopy
import io
import json
import unittest

import commands as c


def record():
    replies = [dict(id=req.get("id", n), prompt_tokens=11, generated_tokens=3,
                    stop="eos", response="été") for n, req in enumerate(c.TASKS, 1)]
    digest = c.digest("".join(json.dumps(r) + "\n" for r in replies).encode())
    return dict(input_sha256=c.digest(c.payload()), responses=replies, ctx=256, model="test",
                launches=[dict(slots=s, elapsed_ns=100 // s, round=i, output_sha256=digest)
                          for i, order in enumerate(c.ORDERS, 1) for s in order])


class Commands(unittest.TestCase):
    def test_ordered(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c.summarize(record())
        self.assertIn("4.000x 6 of 6", buf.getvalue())

    def test_record_controls(self):
        for field, value in [("slots", 2), ("round", 2), ("output_sha256", "0"*64),
                             ("elapsed_ns", False), ("elapsed_ns", -1)]:
            trial = record()
            trial["launches"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                c.summarize(trial)
        for part in ("responses", "launches"):
            trial = record()
            trial[part].pop()
            with self.assertRaises(ValueError):
                c.summarize(trial)

    def test_answers(self):
        original = record()["responses"]
        c.verify_rows(original, 256)
        for field, value in (("stop", "limit"), ("response", "other"), ("id", True),
                             ("prompt_tokens", 241), ("generated_tokens", 39)):
            rows = deepcopy(original)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.verify_rows(rows, 256)
        trial = record()
        trial["responses"][4]["response"] += "…"
        with self.assertRaisesRegex(ValueError, "digest"):
            c.summarize(trial)


if __name__ == "__main__":
    unittest.main()
