"""Model-free boundary counts, ABI generation, timings and tamper tests."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import boundary as b
import fresh

BASIS = list(range(128))
# Independent counts per enabled trial across the three workers and 27 layers.
EXPECTED = {
    15: (0,0,0), 16: (81,729,0), 17: (81,729,0), 24: (81,729,0), 31: (81,729,0),
    32: (81,0,729), 33: (81,0,729), 48: (81,729,729), 64: (81,0,1458),
}


def warm(n):
    gates, x1, x2 = EXPECTED[n]
    rows = []
    for letter in "ABBABAAB":
        on = letter=="B"
        rows.append(dict(on=on, projections=81, gates=gates, one_full=8*(x1//9)*on, one_tail=x1//9*on,
                         two_full=8*(x2//9)*on, two_tail=x2//9*on, wall_ns=100 if on else 110,
                         cpu_ns=250, runqueue_ns=None, voluntary=0, involuntary=1, minor=0, major=0))
    profile = dict(n=n, pairs=4, poll=50, context=256, batch=n, ubatch=n, width=151936, basis=BASIS,
                   input_sha256=b.workload_hash(BASIS[-n:]), logits_sha256="b"*64, top=11,
                   samples=rows, evidence=b.signals(n), summary=b.old.summarize(rows,n))
    build = dict(source=b.source_info(), compiler="14.2.0", profile="a"*64,
                 archives={name:"c"*64 for name in b.old.LIBS}, companions=b.release_binaries())
    return dict(meta=deepcopy(b.META), build=build, profile=profile)


def cold(n):
    data = fresh.metadata(n)
    data.update(timing_evidence=[],rounds_ns=[])
    markers = fresh.dispatch(n)
    for i in range(3):
        order = fresh.ARMS[i:]+fresh.ARMS[:i]
        data["timing_evidence"].append({k:markers[k] for k in order})
        data["rounds_ns"].append({k:dict(prompt=[n*1000000],decode=[8000000]) for k in order})
    for key in ("prompt", "decode"):
        data[key]=dict(median_tokens_s={k:1000.0 for k in fresh.ARMS},
                       median_paired_avx512_over={fresh.STOCK:1.0,fresh.OFF:1.0})
    return data


class TestBoundary(unittest.TestCase):
    def test_abi(self):
        cpp = b.source().decode()
        for name in b.WRAPS:
            self.assertIn("decltype(__wrap_"+name+")",cpp)
            self.assertIn("__real_"+name,cpp)
        self.assertIn("std::memcmp(row,reference.data(),out_width*sizeof(float))",cpp)
        self.assertIn(b.old.INPUTS[128],cpp)
        self.assertNotIn("split_x2_calls",cpp)

    @patch.dict(b.old.INPUTS,{128:b.workload_hash(BASIS)})
    def test_every_width(self):
        self.assertEqual(tuple(EXPECTED), b.LENGTHS)
        for n in EXPECTED:
            result = b.validate_record(warm(n),n,4,50,True)
            self.assertEqual(result["summary"]["wall_ns"]["paired"],1.1)
            self.assertEqual(result["summary"]["cpu_ns"]["wins"],0)
        self.assertFalse({b.X1,b.X2,b.RAW}&set(b.signals(15)))
        self.assertEqual({b.X1,b.X2}&set(b.signals(48)),{b.X1,b.X2})

    @patch.dict(b.old.INPUTS,{128:b.workload_hash(BASIS)})
    def test_reject(self):
        for key, value in (("on",False), ("one_full",0), ("two_tail",0), ("projections",80),
                           ("gates",True), ("wall_ns",0), ("runqueue_ns",-1)):
            record = warm(48)
            record["profile"]["samples"][1][key]=value
            with self.assertRaises(ValueError, msg=key):
                b.validate_record(record,48,4,50,True)
        for change in ("basis","build","summary","signal","order"):
            record = warm(15)
            p = record["profile"]
            if change=="basis":
                p["input_sha256"]="a"*64
            elif change=="build":
                record["build"]["companions"]["llama-bench"]="b"*64
            elif change=="summary":
                p["summary"]["wall_ns"]["paired"]=7
            elif change=="signal":
                p["evidence"].append(b.X1)
            else:
                p["samples"].reverse()
            with self.assertRaises(ValueError, msg=change):
                b.validate_record(record,15,4,50,True)

    def test_fresh(self):
        for n in fresh.LENGTHS:
            data = cold(n)
            results = fresh.verify(data,n)
            self.assertEqual(results["prompt"]["wins"],0)
            data["rounds_ns"][0][fresh.ON]["prompt"]=[-1]
            with self.assertRaises(ValueError):
                fresh.verify(data,n)
        for change in ("proof","split","rotation","rate"):
            d = cold(509)
            if change=="proof":
                d["parity"]["positions"]-=1
            elif change=="split":
                d["timing_evidence"][1][fresh.ON].remove(b.X1)
            elif change=="rotation":
                d["rounds_ns"].reverse()
            else:
                d["decode"]["median_tokens_s"][fresh.OFF]=1000.001
            with self.assertRaises(ValueError):
                fresh.verify(d,509)


if __name__=="__main__":
    unittest.main()
