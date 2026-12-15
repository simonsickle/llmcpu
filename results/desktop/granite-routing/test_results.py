"""Small offline controls for the single-token Granite study."""
import copy
import json
import unittest

from results import CASES, PILOT, RAW, check_run, console, pair, study, verify


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets = {k:pair(RAW/(k+".json")) for k in PILOT}
        cls.pilot = verify(cls.packets)["decode54-mapped"]

    def test_identity_and_transcript(self):
        for index in (0,1):
            data = self.packets.copy()
            row = list(data["decode54-mapped"])
            row[index] += b"\n"
            data["decode54-mapped"] = tuple(row)
            with self.assertRaises(ValueError):
                verify(data)
        with self.assertRaises(ValueError):
            verify(self.packets, complete=True)

    def test_invalid_trial(self):
        for key, value in (("worker_calls",[1,2,3]), ("taken",True), ("on",False),
                           ("rows",0), ("quantized",0), ("pieces",0), ("wall_ns",1)):
            d = copy.deepcopy(self.pilot)
            d["run"]["samples"][1][key] = value
            with self.assertRaises(ValueError):
                check_run("decode54-mapped", d)

    def test_identity(self):
        for key, value in (("gpu_layers",1), ("strict",1), ("cpus",[0,1,2])):
            d = copy.deepcopy(self.pilot)
            d["meta"][key] = value
            with self.assertRaises(ValueError):
                check_run("decode54-mapped", d)
        for field in ("events","sha256"):
            d = copy.deepcopy(self.pilot)
            if field=="events":
                d[field].remove("llmcpu Q6_K dot AVX-512 VNNI")
            else:
                d[field]["binary"] = "a"*64
            with self.assertRaises(ValueError):
                check_run("decode54-mapped", d)

    def test_subsets(self):
        # Reuse in-memory fixture clocks. Only dispatch and linkage are tested.
        counts = {"q4": (60, 294912, 264), "q6": (12, 98304, 120),
                  "gate": (48, 196608, 144), "down4": (12, 98304, 120)}
        for scope, (products,rows,quantized) in counts.items():
            name = "decode55-"+scope+"-mapped"
            d = copy.deepcopy(self.pilot)
            trial = d["run"]
            trial["scope"] = study.SCOPES[scope]
            for s in trial["samples"]:
                if s["on"]:
                    s.update(taken=48*products,pieces=160*products,rows=16*rows,quantized=16*quantized)
            def packets():
                return {**self.packets,name:(json.dumps(d).encode(),console(d))}
            verify(packets())
            trial["logits_sha256"] = "0"*64
            with self.assertRaises(ValueError):
                verify(packets())


if __name__ == "__main__":
    unittest.main()
