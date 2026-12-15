"""Model-free negative controls for the partial-panel archive."""
import json
import unittest

import verify as v


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.files = v.archive()

    def log(self, name):
        return self.files["native/logs/" + name].decode()

    def test_complete(self):
        v.check_logs(self.files)

    def test_staged_patch(self):
        key = "release.patch.gz"
        blob = (v.HERE / key).read_bytes()
        spec = self.meta["artifacts"][key]
        with self.assertRaisesRegex(ValueError, "File changed"):
            v.unpack(key, blob[:-1], spec)
        with self.assertRaisesRegex(ValueError, "File changed"):
            v.unpack(key, blob, dict(spec, expanded=dict(spec["expanded"], sha256="0"*64)))
        raw = self.files[key]
        with self.assertRaisesRegex(ValueError, "Hunk size"):
            v.patches(raw.replace(b"@@ -798,6", b"@@ -798,7", 1))
        with self.assertRaisesRegex(ValueError, "Wrong patch path"):
            v.patches(raw + raw)

    def test_replay(self):
        patch = (b"diff --git a/foo b/foo\n--- a/foo\n+++ b/foo\n"
                 b"@@ -2,1 +2,2 @@ here\n-b\n+B\n+C\n@@ -4,1 +5,1 @@\n-d\n+D\n")
        entries = v.patches(patch)["foo"]
        start, end = b"a\nb\nc\nd\n", b"a\nB\nC\nc\nD\n"
        self.assertEqual(v.replay(start, entries), end)
        self.assertEqual(v.replay(end, entries, True), start)
        with self.assertRaisesRegex(ValueError, "context mismatch"):
            v.replay(start.upper(), entries)
        with self.assertRaisesRegex(ValueError, "offset mismatch"):
            v.replay(start, v.patches(patch.replace(b"+5,1", b"+4,1"))["foo"])

    def test_q4_dispatch_and_bounds(self):
        modes = [self.log(f"kq4-{i}.txt") for i in range(4)]
        guard = self.log("q4-guard.txt")
        for old, new in (("accepted=320", "accepted=319"), ("declines=333", "declines=0"),
                         ("mode=0", "mode=1"), ("scores=445088", "scores=445087")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                v.check_q4(modes, guard.replace(old, new, 1))
        for i, marker in ((1, v.Q4_TRACE), (2, v.SPLIT[1]), (3, v.SPLIT[0]), (3, "317168")):
            bad = modes.copy()
            bad[i] = bad[i].replace(marker, "absent")
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                v.check_q4(bad, guard)

    def test_q8_controls(self):
        cases = {k: r["text"] for k, r in json.loads(self.log("q8-cases.json")).items()}
        guard = self.log("q8-guard.txt")
        for old in (v.Q8_TRACE, "exact=353932", "matrix=36", "declines=519"):
            with self.subTest(old=old), self.assertRaises(ValueError):
                v.check_q8(dict(cases, candidate=cases["candidate"].replace(old, "missing")), guard)
        for key in v.Q8_OFF:
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.check_q8({**cases, key: cases["candidate"]}, guard)
        with self.assertRaises(ValueError):
            v.check_q8(cases, guard.replace(v.Q8_MISS + "\n", "", 1))
        del cases["malformed"]
        with self.assertRaises(ValueError):
            v.check_q8(cases, guard)

    def test_dispatch_separation(self):
        q8, legacy = self.log("kq8.txt.gz"), self.log("legacy.txt.gz")
        for left, right in ((q8, v.Q8_TRACE + "\n" + legacy), (q8.replace(v.Q8_TRACE, ""), legacy),
                            (q8[:-10], legacy), (v.Q4_TRACE + "\n" + q8, legacy), (q8, legacy[:-10])):
            with self.assertRaises(ValueError):
                v.check_kquants(left, right)


if __name__ == "__main__":
    unittest.main()
