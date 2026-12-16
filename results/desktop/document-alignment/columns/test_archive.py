"""Corruption controls for the column archive. No inference or network."""
import gzip
import unittest
import archive as a


def raw(name):
    return gzip.decompress((a.HERE / "raw" / (name + ".json.gz")).read_bytes())


class Proof(unittest.TestCase):
    def setUp(self):
        self.doc = a.load(raw(a.REFERENCE))
        self.run = self.doc["runs"]["probe"]
        self.row = self.run["trials"][3]
        self.events = self.run["events"]
        self.probe = next(i for i, s in enumerate(self.events) if s.startswith("llmcpu column probe "))

    def read(self):
        return a.proof(self.doc, "qwen3-0.6b", "12")

    def reject(self):
        with self.assertRaises(ValueError):
            self.read()

    def test_short_calls_and_both_grades(self):
        _, result = self.read()
        self.assertEqual([x["saved"] for x in result.values()], [5, 3, 5, 8])
        self.assertEqual(sum(x["values_ok"] for x in result.values()), 3)
        self.assertFalse(any(x["strict_ok"] for x in result.values()))
        self.assertEqual(sum(x["fp32_per_arm"] for x in result.values()), 34185600)
        self.assertEqual(sum(x["probe_unused"] for x in result.values()), 33)

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            a.load('{"rows":12,"rows":24}')

    def test_omitted_error_case(self):
        del self.run["trials"][5]
        self.reject()

    def test_forged_success(self):
        self.run["trials"][5]["values_ok"] = True
        self.reject()

    def test_inline_is_not_strict(self):
        self.row["strict_ok"] = True
        self.reject()

    def test_changed_text(self):
        self.row["text"] += " "
        self.reject()

    def test_prompt_id_even_with_updated_digest(self):
        self.row["prompt_ids"][2] += 1
        self.row["input_sha256"] = a.digest(self.row["prompt_ids"])
        self.reject()

    def test_delivery(self):
        i = next(j for j in range(self.probe, len(self.events)) if self.events[j].startswith("llmcpu delivered "))
        self.events[i] = "llmcpu delivered 7"
        self.reject()

    def test_selected_score(self):
        i = next(j for j in range(self.probe, len(self.events)) if self.events[j].startswith("llmcpu slots scores "))
        self.events[i] = self.events[i][:-64] + "f" * 64
        self.reject()

    def test_wrong_position(self):
        i = next(j for j in range(self.probe, len(self.events)) if self.events[j].startswith("llmcpu slots scores "))
        parts = self.events[i].split()
        parts[4] = str(int(parts[4]) + 1)
        self.events[i] = " ".join(parts)
        self.reject()

    def test_marker_is_not_acceptance(self):
        del self.events[self.probe + 1]
        self.reject()

    def test_rejected_column_still_needs_a_score(self):
        # In the first object, a rejection leaves score records for
        # uncommitted histories. Delete a score from a short delivery.
        for i, line in enumerate(self.events[:-1]):
            if not line.startswith("llmcpu slots scores ") or not self.events[i+1].startswith("llmcpu delivered "):
                continue
            end = i + 1
            while end < len(self.events) and self.events[end].startswith("llmcpu delivered "):
                end += 1
            if self.events[i - (end - i - 1)].startswith("llmcpu slots scores "):
                del self.events[i]
                self.reject()
                return
        self.fail("No discarded column found")

    def test_acceptance_counter(self):
        self.row["timings"]["draft_n_accepted"] += 1
        self.reject()

    def test_repeated_trial(self):
        self.events.insert(self.probe, self.events[self.probe])
        self.reject()

    def test_control_engine(self):
        self.doc["runs"]["schema"]["events"].insert(1, self.events[self.probe])
        self.reject()

    def test_false_summary(self):
        self.doc["checked"]["12-Desk"]["probe"]["accepted"] -= 1
        self.reject()


def timing_fixture(blob):
    # In-memory unit fixture for the protocol before timings are present.
    # Strip score diagnostics from a real proof and set unit cost per
    # request. This fixture never writes files or produces measurements.
    source = a.load(blob)
    proof, _ = a.proof(source, "qwen3-0.6b", "12")
    pairs = []
    keys = ["12-" + f for f in a.FIELDS]
    for i in range(4):
        order = ["schema", "probe"]
        tasks = keys[i//2:] + keys[:i//2]
        if i % 2:
            tasks.reverse()
            order.reverse()
        runs = {}
        for arm in order:
            run = source["runs"][arm]
            original = {r["name"]: r for r in run["trials"]}
            rows = []
            events = ["llmcpu checked grammar head qwen3-0.6b", "llmcpu verification order 15"]
            for name in ["plain", *tasks, "plain"]:
                rows.append(dict(original[name], wall_s=1.0, ttft_s=0.125))
                events.extend(proof[arm][name]["evidence"]["trace"])
            runs[arm] = dict(run, trials=rows, events=events)
        pairs.append(dict(order=order, round=i+1, cases=tasks, runs=runs))
    def unit(names):
        return dict(cases=names, schema_median_s=float(len(names)), probe_median_s=float(len(names)),
                    paired_ratios=[1.0]*4, median_ratio=1.0, faster_pairs=0)
    values = [k for k in keys if source["checked"][k]["values_ok"]]
    summary = dict(strict_ok=None, values_ok=unit(values),
                   per_case={k: unit([k]) if k in values else None for k in keys})
    return dict(phase="timing", pairs=pairs, rounds=4, summary=summary,
                proof_sha256=a.sha(blob), proof_checks=source["checked"])


class Timing(unittest.TestCase):
    def setUp(self):
        self.raw = raw(a.REFERENCE)
        self.doc = (a.load(raw(a.TIMING)) if (a.HERE / "raw" / (a.TIMING + ".json.gz")).is_file()
                    else timing_fixture(self.raw))
        self.pair = self.doc["pairs"][0]

    def test_schedule(self):
        result = a.timing(self.doc, a.load(self.raw), a.sha(self.raw))
        self.assertEqual(len(result["values_ok"]["paired_ratios"]), 4)
        self.assertIsNone(result["strict_ok"])

    def reject(self):
        with self.assertRaises(ValueError):
            a.timing(self.doc, a.load(self.raw), a.sha(self.raw))

    def test_wrong_proof(self):
        self.doc["proof_sha256"] = "0" * 64
        self.reject()

    def test_missing_round(self):
        self.doc["pairs"].pop()
        self.reject()

    def test_unbalanced(self):
        self.pair["order"].reverse()
        self.reject()

    def test_unchecked_timed_output(self):
        self.pair["runs"]["probe"]["trials"][1]["output_sha256"] = "f" * 64
        self.reject()

    def test_score_tracing_in_timer(self):
        self.pair["runs"]["probe"]["events"].insert(1, "llmcpu slots view 0 1 0 0 1 1 1")
        self.reject()

    def test_false_ratio(self):
        self.doc["summary"]["values_ok"]["median_ratio"] = 12.0
        self.reject()


if __name__ == "__main__":
    unittest.main()
