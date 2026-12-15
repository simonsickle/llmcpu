"""Exercise retained controls, temporal ownership and timing linkage without launching a model."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from audit import ALL, RAW, files, record
from inputs import META
from proof import marker, match, validate


class TestArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.log = [(RAW/name).read_bytes() for name in files("quick")]
        cls.quick = record("quick", cls.raw, cls.log, META["server_sha256"])

    def test_protocol(self):
        for key, value in (("mask", "0x1"), ("slot_ctx", 512), ("server_sha256", "0"*64),
                           ("controls", ALL), ("steps_base", 7)):
            raw = (json.dumps({**self.quick, key:value}, indent=2)+"\n").encode()
            with self.assertRaises(ValueError):
                record("quick", raw, self.log, META["server_sha256"])
        with self.assertRaises(ValueError):
            record("quick", self.raw, self.log+b"\n", META["server_sha256"])

    def test_owner_order(self):
        for condition in ("reorder", "duplicate", "refill", "missing", "bad_digest"):
            doc = deepcopy(self.quick)
            run = doc["rounds"][0]["exact"]
            if condition == "reorder":
                # Same set of positions, wrong processing order.
                run["graphs"].reverse()
            elif condition == "duplicate":
                run["graphs"][1] = deepcopy(run["graphs"][0])
            elif condition == "refill":
                run["rows"].reverse()
            elif condition == "missing":
                run["graphs"][0]["attention"] -= 1
            else:
                run["rows"][0]["scores_sha256"][0] = "0"*64
            with self.assertRaises(ValueError):
                validate(doc)

    def test_changed_native_is_retained(self):
        doc = deepcopy(self.quick)
        group = doc["rounds"][0]
        serial = deepcopy(group["solo"])
        serial.update(slots=4, admission=[marker("serial", 4, 3)])
        for i, row in enumerate(serial["rows"]):
            row["slot"] = i%4
        native = deepcopy(group["exact"])
        native.update(graphs=[], admission=[], group_widths={}, different_ids=1, changed_requests=1,
                      different_vectors=2, different_vectors_same_input=1)
        first = native["rows"][0]
        first.update(output_sha256="1"*64, different_ids=[0], different_vectors=[0, 1])
        first["scores_sha256"][:2] = ["2"*64, "3"*64]
        doc.update(controls=ALL, rounds=[dict(solo=group["solo"], native=native,
                                             serial=serial, exact=group["exact"])])
        doc["exact_answer_ids"].update(native=False, serial=True)
        doc["summary"]["exact_fp32"].update(native=False, serial=True)
        validate(doc)
        native["different_vectors_same_input"] = 2
        with self.assertRaises(ValueError):
            validate(doc)

    def test_timing_link(self):
        # Exercise the byte link before any timing checks. Adding one newline
        # leaves parsed JSON unchanged but must invalidate a recorded proof.
        timed = dict(self.quick, logit_audit=False, proof_sha256=sha256(self.raw).hexdigest())
        with self.assertRaisesRegex(ValueError, "Score file changed"):
            match(self.quick, timed, self.raw + b"\n")


if __name__ == "__main__":
    unittest.main()
