"""Synthetic receipts only. No models, model binaries or logit captures required."""
from hashlib import sha256
import unittest

import scores as s


def fixture(model,mode,suite):
    doc = s.metadata(model,mode,suite,dict(s.KNOWN,candidate="b"*64))
    doc["results"] = []
    for kind,n in s.SUITES[suite]:
        row = s.fixed(model,kind,n)
        winners = list(range(row["positions"]))
        events = {}
        common = {s.MAPPED, f"llmcpu replay {row['prefix']} {row['positions']}"}
        for arm in ("reference","prior","off","on"):
            found = set(common)
            on = arm=="on" and n in (28,29,30,31)
            if arm=="reference":
                found.add(s.UPSTREAM)
            elif model==s.Q8:
                found.add(s.Q8_EVENT if on else "llmcpu Q8_0 " +
                          ("rows" if n<16 else "16-token prompt")+" AVX-512 VNNI")
            else:
                found.add(s.Q4_EVENT if on and mode in (1,3) else
                          "llmcpu Q4_0 raw "+("rows" if n<16 else "prompt")+" AVX-512 VNNI")
                if on and mode in (2,3):
                    found.add(s.SPLIT_EVENT)
                elif n in (16,27,28,29,30,31,60,63):
                    found.add("llmcpu Q4_0 split prompt x1 AVX-512 VNNI")
                if n in (32,44,47,60,63):
                    found.add("llmcpu Q4_0 split prompt x2 AVX-512 VNNI")
            events[arm] = sorted(found)
        row.update(top=winners,top_sha256=sha256(s.encode(winners)).hexdigest(),stream_sha256="c"*64,
                   logits_sha256="a"*64,evidence=events)
        doc["results"].append(row)
    doc["payload_sha256"] = s.fingerprint(doc)
    return doc


class TestReplay(unittest.TestCase):
    def test_archived_inputs(self):
        # Concatenated little-endian prompt IDs from q8tails54-main.json.
        ids = b"".join(s.workload(s.Q8,"all",n)[3][4:] for n in (11,12,13,14,15,16,27,28,29,30,31,32))
        self.assertEqual(sha256(ids).hexdigest(),"e87812ca54d93f2d2e7983e4ee86346ba8fb9b0e6da5016f839cb161ac3b0ee8")
        # Last 72 IDs in tails54-3/pp31.json's 128-token basis.
        self.assertEqual(sha256(s.encode(s.BASIS)).hexdigest(),
                         "26ce5e74541de79e5c8936c16aa9a4f5d4b8e0c827bc8cce73a8fb340e938ab6")

    def test_suites(self):
        for model,mode in ((s.Q4,1),(s.Q4,2),(s.Q4,3),(s.Q8,1)):
            for suite in s.SUITES:
                s.validate(fixture(model,mode,suite))

    def test_invalid(self):
        for mutate in (
            lambda d:d["results"].pop(),
            lambda d:d["results"][0].update(top=[]),
            lambda d:d["results"][0].update(prefix=28),
            lambda d:d["results"][0].update(input_sha256="c"*64),
            lambda d:d["results"][0]["evidence"]["on"].remove(s.SPLIT_EVENT),
            lambda d:d["results"][0]["evidence"]["off"].append(s.Q4_EVENT),
            lambda d:d["results"][0]["evidence"]["reference"].remove(s.UPSTREAM),
            lambda d:d["checker_sha256"].update(candidate=d["checker_sha256"]["prior"]),
            lambda d:d.update(model=s.Q8,mode=1),
        ):
            doc = fixture(s.Q4,3,"pilot")
            mutate(doc)
            doc["payload_sha256"] = s.fingerprint(doc)
            with self.assertRaises(ValueError):
                s.validate(doc)

    def test_packet(self):
        packet = s.encode([3,0x4c435055,s.WIDTH,1,22,7])+bytes(4*s.WIDTH)
        ids = s.encode([3,22])
        self.assertEqual(s.parse(packet,1,1,ids)["top"],[7])
        for bad in (packet[:-1],packet+b"\0",s.encode([2])+packet[4:]):
            with self.assertRaises(ValueError):
                s.parse(bad,1,1,ids)

    def test_repeated_fields(self):
        with self.assertRaises(ValueError):
            s.unique([("n",28),("n",29)])


if __name__=="__main__":
    unittest.main()
