"""Offline receipt, capture-order and independent build-recipe checks."""
import json
import subprocess
import unittest
from unittest.mock import patch

import archive as a
import fresh as f
from test_multi import transcript
from archive import m, r


class ArchiveChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ancestry = m.source()
        keep = patch.object(m, "source", return_value=cls.ancestry)
        keep.start()
        cls.addClassCleanup(keep.stop)

    def pair(self):
        # Synthetic transcripts exist only in memory, with deterministic clocks.
        pairs = {}
        proof = None
        for phase in ("check", "time"):
            doc = transcript(*self.ancestry, "0,2", False, proof)
            doc["build"]["executable"] = a.BINARY
            proof = json.dumps(doc).encode()
            pairs["kvmulti73-2-"+phase] = (proof, a.canonical_log(doc), a.packed(proof))
        return pairs

    def test_phase_dependencies(self):
        pairs = self.pair()
        _, summary, labels = a.validate(pairs)
        self.assertEqual(len(labels), 2)
        self.assertIn("2.5000×", a.report(summary).decode())
        with self.assertRaisesRegex(ValueError, "Missing captures"):
            a.add(pairs, [], True)
        del pairs["kvmulti73-2-check"]
        with self.assertRaisesRegex(ValueError, "without matching"):
            a.validate(pairs)

    def test_substitution(self):
        pairs = self.pair()
        pairs["kvmulti73-1-time"] = pairs["kvmulti73-2-time"]
        with self.assertRaises(ValueError):
            a.validate(pairs)
        pairs = self.pair()
        name = "kvmulti73-2-check"
        raw, log, zipped = pairs[name]
        pairs[name] = (raw, log+b"edited", zipped)
        with self.assertRaisesRegex(ValueError, "transcript"):
            a.validate(pairs)
        pairs[name] = (raw, log, a.packed(raw+b" "))
        with self.assertRaisesRegex(ValueError, "stored bytes"):
            a.validate(pairs)

    def test_new_build(self):
        historical = a.original()
        checker = "0"*64
        pins = {**historical["libraries"], f.CHECKER: checker, str(f.STAGE/"direct.cpp"): m.derive.PARENT}
        files = f.recipe(pins)
        self.assertEqual(r.sha(files["direct.cpp"]), m.derive.PARENT)
        self.assertEqual(r.sha(m.derive.make(files["direct.cpp"])), a.GENERATED)
        self.assertEqual(files["multi.py"].count(checker.encode()), 2)
        self.assertEqual(files["build.sh"].count(b'"$d/fresh.sha256"'), 2)
        self.assertIn(r.sha(files["fresh.sha256"]).encode(), files["multi.py"])
        self.assertIn(r.sha(files["build.sh"]).encode(), files["multi.py"])
        compile(files["multi.py"], "fresh/multi.py", "exec")
        subprocess.run(["bash", "-n"], input=files["build.sh"], check=True)


if __name__ == "__main__":
    unittest.main()
