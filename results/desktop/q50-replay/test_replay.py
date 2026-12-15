"""Offline regression checks for the Q5_0 replay and its evidence."""
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

import replay
import replay_audit as audit


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = {isa: audit.read(audit.HERE / f"{isa}.json", published=True) for isa in audit.ARCHIVE}

    def test_archive_and_table(self):
        self.assertEqual(audit.table(self.raw.values()),
                         (audit.HERE / "MEASUREMENTS.md").read_text(encoding="utf-8"))
        for record in self.raw.values():
            self.assertEqual(len(record["trials"]), 12)
            self.assertEqual(record["affinity"], [0, 2, 4])
            self.assertEqual(record["signatures"], audit.SIGNATURES)

    def test_input_and_output_guards(self):
        short = dict(self.raw["vnni256"], rounds=2, trials=self.raw["vnni256"]["trials"][:2])
        audit.summarize(short)

        def enabled(d):
            return d["trials"][0]["new"]

        def answer(d):
            return enabled(d)["requests"][1]

        for change in (
            lambda d: d.update(steps=64),
            lambda d: d.update(mask="0x07"),
            lambda d: d.update(gpu_layers=False),
            lambda d: d.update(delivery_checked=False),
            lambda d: d.update(automatic_warmup=True),
            lambda d: d.update(context=8192),
            lambda d: d["model"].update(bytes=0),
            lambda d: d["signatures"]["7"].update(inputs=8),
            lambda d: d["signatures"]["128"].update(prefix16_sha256="0"*64),
            lambda d: d["trials"].reverse(),
            lambda d: d["trials"][1]["off"]["settings"].pop("Q50_PROMPT_256"),
            lambda d: enabled(d)["settings"].update(Q50_PROMPT_256="1"),
            lambda d: enabled(d)["settings"].update(AVX512="1"),
            lambda d: enabled(d)["products"].pop(),
            lambda d: enabled(d)["products"][1].__setitem__(0, 127),
            lambda d: enabled(d)["products"][0].__setitem__(0, 128),
            lambda d: enabled(d)["requests"].pop(),
            lambda d: answer(d).update(cache_n=1),
            lambda d: answer(d).update(draft_n=1),
            lambda d: answer(d).update(predicted_n=127),
            lambda d: answer(d).update(output_sha256="0"*64),
            lambda d: answer(d).update(text_sha256="0"*64),
            lambda d: answer(d).update(delivered_sha256="0"*64),
            lambda d: answer(d).update(ttft_ms=float("nan")),
            lambda d: answer(d).update(prompt_ms=-1),
            lambda d: answer(d).update(decode_tps=True),
            lambda d: answer(d).update(wall_ms=answer(d)["ttft_ms"]),
            lambda d: answer(d)["gaps_us"].pop(),
            lambda d: answer(d)["gaps_us"].__setitem__(12, -1),
        ):
            d = deepcopy(short)
            change(d)
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                audit.summarize(d)

    def test_child_controls(self):
        with patch.dict(os.environ, LLMCPU_STOCK="1", LLMCPU_AVX512="1", LLMCPU_Q50_PROMPT_256="1",
                        LLMCPU_RAW_Q50="0", GGML_CPU_TILED_MM="1"):
            for isa in audit.ARCHIVE:
                new = replay.environment(isa, "new")
                off = replay.environment(isa, "off")
                expected = {"LLMCPU_VNNI": "0"} if isa == "avx2" else {"LLMCPU_AVX512": "256"}
                self.assertEqual({k: v for k, v in new.items() if k.startswith(("LLMCPU_", "GGML_"))}, expected)
                self.assertEqual(off, dict(new, LLMCPU_Q50_PROMPT_256="0"))

    def test_cpu_combinations(self):
        for flags in [(1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 1), (1, 1, 0, 1)]:
            values = dict(zip(audit.FEATURES, flags))
            audit.check_features("avx2", values)
            if flags[-1]:
                audit.check_features("vnni256", values)
            else:
                with self.assertRaises(ValueError):
                    audit.check_features("vnni256", values)

    def test_paired_ratios_and_orders(self):
        off = [4, 6, 3, 9]
        new = [2, 2, 6, 9]
        result = audit.paired(off, new, rate=False)
        self.assertEqual(result["ratio"], 1.5)
        self.assertEqual(result["wins"], 2)
        self.assertEqual(result["off_first"], 1.25)
        self.assertEqual(result["new_first"], 2)
        self.assertEqual(audit.paired(new, off, rate=True)["ratio"], 1.5)
        with self.assertRaises(ValueError):
            audit.unique([("a", 1), ("a", 2)])


if __name__ == "__main__":
    unittest.main()
