"""Model-free corruption controls using the first published proof and timing pair."""
import gzip
import unittest
import archive as a
from provenance import HERE, apply, read, sha, unpack


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.inputs = a.protocol()
        raw = HERE / "raw"
        cls.proof_bytes = (raw/(a.FIRST+".json.gz")).read_bytes()
        cls.clock_bytes = (raw/(a.TIMER+".json.gz")).read_bytes()
        cls.log = (raw/(a.FIRST+".log")).read_bytes()
        cls.clock_log = (raw/(a.TIMER+".log")).read_bytes()

    def setUp(self):
        self.doc = read(gzip.decompress(self.proof_bytes))
        self.cfg = self.doc["config"]
        self.run = self.doc["runs"]["partial-probe"]
        self.hit = self.run["trials"][2]
        self.events = self.hit["events"]
        self.time = read(gzip.decompress(self.clock_bytes))

    def reject(self):
        with self.assertRaises(ValueError):
            self.p.proof_reference(self.doc, self.cfg)

    def reject_time(self):
        with self.assertRaises(ValueError):
            a.check_timing(self.p, self.cfg, self.time, self.doc, sha(self.proof_bytes))

    def test_known_evidence(self):
        refs, rows = self.p.proof_reference(self.doc, self.cfg)
        self.assertEqual(sha(self.proof_bytes), a.INITIAL[a.FIRST])
        self.assertEqual(sha(self.clock_bytes), a.INITIAL[a.TIMER])
        self.assertEqual(a.console(self.doc, sha(self.proof_bytes)), self.log)
        self.assertEqual(a.console(self.time, sha(self.clock_bytes)), self.clock_log)
        self.assertEqual(len(refs["fresh-direct"]["12-City"]["scores"]), 52)
        self.assertEqual([rows[k]["calls"] for k in ("fresh-direct","fresh-probe","partial-probe")],
                         [225,55,55])
        self.assertEqual([rows[k]["evaluated"] for k in ("fresh-direct","fresh-probe","partial-probe")],
                         [972,972,444])
        self.assertEqual([rows["partial-probe"][k] for k in ("values_ok","strict_ok","committed_fp32")],
                         [3,0,34185600])
        self.assertEqual(len(a.check_timing(self.p, self.cfg, self.time, self.doc, sha(self.proof_bytes))), 4)

    def test_partial_boundaries(self):
        for n, common, expected in ((243,194,176),(406,357,336),(63,60,32),(64,63,0),(257,256,256)):
            a_ids = [1]*n
            b_ids = [1]*common + [2]*(n-common)
            self.assertEqual(self.p.credit(a_ids,b_ids,"partial"), expected)
        self.assertEqual(self.p.credit([1]*63,[1]*64,"partial"), 0)

    def test_corrupt_source(self):
        base = read(unpack(HERE/"source/preimages.json.gz"))
        bundle = apply(base,unpack(HERE/"source/bundle83.patch.gz"))
        bundle["src/desktop/slots.hpp"] += "\n"
        with self.assertRaises(ValueError):
            apply(bundle,unpack(HERE/"source/overlay.patch.gz"))

    def test_wrong_console_even_with_correct_last_line(self):
        with self.assertRaises(ValueError):
            a.validate(self.p, self.inputs, a.FIRST, self.proof_bytes,
                       self.log.replace(b"12-Name",b"12-City",1), {})

    def test_duplicate_json(self):
        with self.assertRaises(ValueError):
            read(b'{"config":{},"config":{}}')

    def test_wrong_width_marker(self):
        self.run["slot"]["llmcpu_prefix_schema"] = 16
        self.reject()

    def test_unchecked_fallback(self):
        self.run["launch"]["env"].pop("LLMCPU_PREFIX_SCHEMA")
        self.reject()

    def test_prefix_miscredit(self):
        self.events[0] = "llmcpu prefix blocks 194 243 243 194"
        self.reject()

    def test_shifted_prompt_rows(self):
        self.events[1] = "llmcpu slots view 0 67 0 177 1 1 67"
        self.reject()

    def test_changed_prompt_with_rehashed_ids(self):
        self.hit["prompt_ids"][10] += 1
        self.hit["input_sha256"] = self.p.digest(self.hit["prompt_ids"])
        self.reject()

    def test_decision_digest(self):
        self.events[2] = self.events[2][:-64] + "0"*64
        self.reject()

    def test_delivery(self):
        self.events[3] = "llmcpu delivered 1"
        self.reject()

    def test_missing_trial(self):
        self.events.remove(next(e for e in self.events if e.startswith("llmcpu column probe ")))
        self.reject()

    def test_dropped_wrong_answer(self):
        self.run["trials"].pop(3)
        self.reject()

    def test_inline_grade(self):
        self.hit["grade"]["strict_ok"] = True
        self.reject()

    def test_reset(self):
        self.run["trials"][-1]["text"] = "Berlin"
        self.reject()

    def test_uncounted_columns(self):
        self.hit["timings"]["draft_n"] -= 1
        self.reject()

    def test_summary(self):
        self.doc["summary"]["partial-probe"]["calls"] = 54
        self.reject()

    def test_proof_dependency(self):
        self.time["proof_sha256"] = "f"*64
        self.reject_time()

    def test_omitted_round(self):
        self.time["pairs"].pop()
        self.reject_time()

    def test_arm_order(self):
        self.time["pairs"][0]["order"].reverse()
        self.reject_time()

    def test_timed_wrong_answer(self):
        self.time["pairs"][1]["runs"]["partial-probe"]["trials"][3]["text"] = "[]"
        self.reject_time()

    def test_hidden_timing_instrumentation(self):
        self.time["pairs"][0]["runs"]["fresh-probe"]["trials"][1]["events"].insert(0, self.events[1])
        self.reject_time()

    def test_median_ratio(self):
        self.time["summary"]["queue"]["ratio"] *= 1.01
        self.reject_time()


if __name__ == "__main__":
    unittest.main()
