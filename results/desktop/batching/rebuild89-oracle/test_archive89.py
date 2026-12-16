"""Negative tests for rebuild89 using its first corrected run and original rejection.

Run with Python 3.11+ and no model. In the published checkout use
python3 -BS results/desktop/batching/rebuild89-oracle/test_archive89.py
The coverage tests simulate label inventories only. They do not certify a
complete run. Use archive89.py --complete for the actual evidence.
"""
from argparse import Namespace
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
SIBLINGS = Path(__file__).resolve().parent.parent
STUDY = SIBLINGS / "rebuild89"
if not (STUDY / "archive89.py").is_file():
    STUDY = next(root / "results/desktop/batching/rebuild89" for root in SIBLINGS.parents
                 if (root / "results/desktop/batching/rebuild89/archive89.py").is_file())
sys.path.insert(0, str(STUDY))
import archive89 as a

NAME = "bundle89-q3-window-9"
FIRST = "ecba2f8b9690170f6703ad69b1e1c3dd160dea9bcdecac0ad02d104492f5c88b"
FIXED = [0, 3, 6, 2, 5, 1, 4, 7]
TAIL = [0, 3, 6, 1, 4, 7, 2, 5]


def different(h):
    return ("1" if h[0] == "0" else "0") + h[1:]


def package(doc):
    # Renew the terminal hash to exercise the inner checks rather than
    # triggering the ordinary transcript mismatch on every altered record.
    raw = a.encode(doc) + b"\n"
    return raw, a.base.console(doc, raw)


class Check(unittest.TestCase):
    @contextmanager
    def rejected(self, reason):
        with self.assertRaises((a.old.Invalid, a.c.Invalid)) as raised:
            yield
        self.assertIn(reason, str(raised.exception))


class Trial(Check):
    @classmethod
    def setUpClass(cls):
        if a.HERE != STUDY:
            raise RuntimeError("wrong archive import")
        a.seal()
        a.sources()
        a.correction()
        cls.packed = (a.RAW / (NAME + ".json.gz")).read_bytes()
        cls.raw = gzip.decompress(cls.packed)
        cls.log = (a.RAW / (NAME + ".log")).read_bytes()
        cls.doc = a.read(cls.raw)
        cls.previous = a.read(gzip.decompress((a.RAW / (a.BAD + ".rejected.json.gz")).read_bytes()))
        cls.result = a.inspect(NAME, cls.raw, cls.log)
        cls.stdin = a.metadata(cls.doc, NAME)

    def mutate(self, path, change, reason):
        doc = deepcopy(self.doc)
        obj = doc
        for k in path[:-1]:
            obj = obj[k]
        value = obj[path[-1]]
        obj[path[-1]] = change(value)
        self.assertNotEqual(value, obj[path[-1]])
        with self.rejected(reason):
            a.inspect(NAME, *package(doc))

    def test_accepted_reference_and_isolation(self):
        self.assertEqual(a.sha(self.raw), FIRST)
        self.assertEqual(package(self.doc), (self.raw, self.log))
        self.assertIs(a.base.verify.c, a.old)
        self.assertIs(a.queues.revised.c, a.old)
        self.assertIs(a.verify.c, a.c)
        self.assertIsNot(a.old, a.c)
        self.assertFalse(a.rejection()["admitted"])
        stats = self.result["arms"]
        self.assertEqual([stats[k]["evaluated"] for k in ("prior", "blocks", "partial")], [8708, 3332, 3332])
        self.assertEqual(stats["partial"]["order"], TAIL)
        self.assertEqual(self.result["fp32"], 9723904)

    def test_old_schedule_and_reuse_guard(self):
        # Use the previously rejected run with real cache counts and scores.
        with self.rejected("reduced reuse"):
            a.base.verify.audit(self.previous, self.stdin)
        doc = deepcopy(self.doc)
        doc["runs"][-1] = deepcopy(self.previous["runs"][-1])
        requests = [a.read(line) for line in self.stdin.splitlines()]
        doc["result"]["partial"] = a.base.verify.audit_run(
            doc["cfg"], "partial", doc["ids"], doc["runs"][-1], requests)
        self.assertEqual(doc["result"]["partial"]["evaluated"], 3588)
        with self.rejected("partial service order"):
            a.inspect(NAME, *package(doc))
        # Even with the former scheduling rule restored, the independent
        # aggregate safeguard must still reject the extra 256 evaluations.
        with patch.object(a.c, "route", a.old.route), self.rejected("reduced reuse"):
            a.verify.audit(doc, self.stdin)

    def test_strict_gain_remains_required(self):
        # Same step budget and inputs. This unit test bypasses profile
        # selection to exercise the stronger aggregate condition directly.
        doc = deepcopy(self.doc)
        doc["cfg"] = a.c.options(a.c.Q, "raw", 9, False)
        with self.rejected("no extended cut"):
            a.verify.audit(doc, self.stdin)

    def test_partial_credits_can_change_the_plan(self):
        # No full blocks exist. The first two families share one 16-ID
        # tile, and each family shares two. Each prompt has 63 IDs.
        ids = [[int(k == 3)] * 16 + [k] * 16 + [j + 100] * 31
               for j, k in enumerate((1, 2, 3, 1, 2, 3, 1, 2))]
        self.assertEqual(a.c.route(ids, "blocks", 9), list(range(8)))
        self.assertEqual(a.c.route(ids, "partial", 8), FIXED)
        self.assertEqual(a.old.route(ids, "partial", 9), FIXED)
        self.assertEqual(a.c.route(ids, "partial", 9), TAIL)
        def score(order):
            return sum(a.c.cut(ids[x], ids[y], True) for x, y in zip(order, order[1:]))
        self.assertEqual(score(TAIL) - score(FIXED), 16)
        self.assertEqual(set(TAIL[:TAIL.index(1)]), {0, 3, 6})

    def test_labels_and_profile_pins(self):
        for name in (a.BAD, "bundle89-q3-window-8", "bundle89-granite-window-9", "../" + NAME):
            with self.subTest(name=name), self.rejected("unrecognized corrected case"):
                a.inspect(name, self.raw, self.log)
        for name in (NAME + "-avx2", "bundle89-q3-chat-9"):
            with self.subTest(name=name), self.rejected("source, fixture, flags or launcher identity"):
                a.inspect(name, self.raw, self.log)
        for path in (("input",), ("fixture",), ("launcher_patch",), ("tail_patch",), ("model_sha",),
                     ("drivers", "contract.py"), ("drivers", "replay.py"), ("drivers", "observe.py"),
                     ("drivers", "verify.py"), ("binaries", "prior"), ("binaries", "bundle"),
                     ("sources", "bundle", "scripts/batch_prompts.py"),
                     ("sources", "bundle", "tests/test_partial_prefix.py"),
                     ("sources", "bundle", "src/desktop/kv512.inc")):
            with self.subTest(path=path):
                self.mutate(path, different, "source, fixture, flags or launcher identity")
        with self.rejected("capture fields"):
            a.inspect(NAME, *package(dict(self.doc, failed="reduced reuse")))

    def test_command_and_trace(self):
        cases = [
            (("argv",), lambda args: args[:-1], "CLI options"),
            (("controls", "LLMCPU_PREFIX_PARTIAL"), lambda _: "disabled", "controls"),
            (("masks",), lambda _: [[0]], "CPU placement"),
            (("slots", 0, "llmcpu_prefix_partial"), lambda _: 32, "slot capability"),
            (("flags", 0), lambda _: "--wrong", "launch flags"),
            (("operators",), lambda _: [], "missing greedy dispatch"),
            (("smoke",), different, "unmodified command output"),
            (("views",), lambda x: x[:-1], "missing graph"),
            (("delivery_count",), lambda n: n + 1, "delivery count"),
            (("prefix", 0, -1), lambda n: n + 16, "common-prefix evidence"),
            (("emitted", 1, 1), lambda x: 1 - x, "ordered output timing"),
            (("emitted", 1, 2), lambda n: n + 1, "ordered output timing"),
            (("rows", 0, "reuse"), lambda _: True, "cached"),
            (("rows", 1, "cache"), lambda n: n - 16, "cached"),
            (("rows", 0, "scores", 0), different, "FP32 mismatch prediction 0"),
            (("rows", 0, "scores", -1), different, "FP32 mismatch prediction 7"),
            (("rows", 0, "samples"), different, "different samples"),
            (("rows", 0, "response"), different, "different response"),
        ]
        for path, change, message in cases:
            with self.subTest(path=path):
                self.mutate(("runs", -1, *path), change, message)
        self.mutate(("ids", 0, 0), lambda _: -1, "prompt IDs 0")
        self.mutate(("result", "partial", "evaluated"), lambda n: n - 16, "capture counters")

    def test_all_arms_agree_on_forged_reference(self):
        # Internal agreement is insufficient. Changing all three arms in
        # lockstep must still disagree with the pinned pre-fix observations.
        for key in ("scores", "stdout"):
            doc = deepcopy(self.doc)
            for run in doc["runs"]:
                if key == "scores":
                    row = next(r for r in run["rows"] if r["i"] == 0)
                    row["scores"][0] = different(row["scores"][0])
                else:
                    run["stdout"] = different(run["stdout"])
                    if "smoke" in run:
                        run["smoke"] = run["stdout"]
            expected = "score_and_reply_sha256" if key == "scores" else "stdout"
            with self.subTest(key=key), self.rejected("changed reference " + expected):
                a.inspect(NAME, *package(doc))

    def test_canonical_json_and_console(self):
        with self.rejected("noncanonical capture"):
            a.inspect(NAME, b" " + self.raw, self.log)
        with self.rejected("duplicate field"):
            a.inspect(NAME, b'{"input":"x",' + self.raw[1:], self.log)
        with self.rejected("different command transcript"):
            a.inspect(NAME, self.raw, self.log + b"\n")

    @contextmanager
    def scratch(self):
        # Every write target, including the checksum file, is below this
        # disposable root. The rejection cache never crosses the boundary.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.multiple(a, HERE=root, INDEX=root / "captures.jsonl", TABLE=root / "summary.md",
                                RAW=root / "raw", META=root / "correction.json", SEAL=root / "SHA256SUMS"):
                a.RAW.mkdir()
                for ext in (".rejected.json.gz", ".log"):
                    file = a.BAD + ext
                    (a.RAW / file).write_bytes((STUDY / "raw" / file).read_bytes())
                a.INDEX.write_bytes(b"")
                a.TABLE.write_bytes(a.HEADER.encode())
                a.rejection.cache_clear()
                try:
                    with redirect_stdout(StringIO()):
                        yield root
                finally:
                    a.rejection.cache_clear()

    def test_resealed_ledger(self):
        with self.scratch():
            item = a.base.item(NAME, None, self.raw, self.packed, self.log, self.result)
            line = a.encode(item) + b"\n"
            table = (a.HEADER + a.display(NAME, self.result)).encode()
            (a.RAW / (NAME + ".json.gz")).write_bytes(self.packed)
            (a.RAW / (NAME + ".log")).write_bytes(self.log)
            a.INDEX.write_bytes(line)
            a.TABLE.write_bytes(table)
            self.assertEqual(a.available(), ({NAME: self.result}, a.sha(line)))
            stale = a.encode(dict(item, previous="0" * 64)) + b"\n"
            for ledger, report, reason in ((stale, table, "ledger"), (line + line, table, "duplicate capture"),
                                            (line, table + b"\n", "summary drift")):
                with self.subTest(reason=reason):
                    a.INDEX.write_bytes(ledger)
                    a.TABLE.write_bytes(report)
                    a.seal(write=True)
                    a.seal()
                    with self.rejected(reason):
                        a.available()

    def test_resealed_rejection(self):
        with self.scratch():
            (a.RAW / (a.BAD + ".log")).write_bytes(self.log)
            a.seal(write=True)
            a.seal()
            with self.rejected("changed rejection record"):
                a.rejection()

    def test_batch_rejects_duplicates_before_writing(self):
        with self.scratch() as root:
            capture = root / (NAME + ".json")
            capture.write_bytes(self.raw)
            capture.with_suffix(".log").write_bytes(self.log)
            a.seal(write=True)
            with self.rejected("duplicate, rejected or invalid capture"):
                a.add([capture, capture], {}, None)
            a.seal()
            self.assertEqual(a.available(), ({}, None))

    def test_different_release_source(self):
        with TemporaryDirectory() as folder:
            source = copytree(a.SOURCE, Path(folder) / "source")
            target = source / "overlay.patch.gz"
            data = gzip.decompress(target.read_bytes())
            target.write_bytes(gzip.compress(data + b"\n", mtime=0))
            with patch.object(a, "SOURCE", source), self.rejected("archived overlay.patch.gz"):
                a.sources()


class Selection(Check):
    """Test inventory rules separately from score verification with simulated names."""
    def selection(self, *, omit=(), earlier=(), require=(), complete=True, restricted=False):
        required = set(a.base.profiles())
        replaced = {a.label83(k) for k in a.AUTO}
        queues = {a.queues.label83(k) for k in a.queues.AUTO}
        old_names = (required - replaced - queues) | set(earlier)
        new_names = a.AUTO - set(omit)
        args = Namespace(complete=complete, require=require, require_restricted=restricted)
        # No scores are fabricated. These stubs supply inventory names only.
        # The overlap case below has an old result and NO new equivalent.
        with (patch.object(a.base, "available", return_value=(old_names, None)),
              patch.object(a.queues, "available", return_value=(a.queues.AUTO, None)),
              patch.object(a.base, "INDEX") as index, redirect_stdout(StringIO())):
            index.read_bytes.return_value = b""
            a.coverage(args, dict.fromkeys(new_names))

    def test_inventory_accepts_four_corrected_profiles(self):
        self.selection()
        self.selection(complete=False, require=[NAME])

    def test_every_corrected_tail_required(self):
        for case in sorted(a.AUTO):
            with self.subTest(case=case), self.rejected("missing corrected tails"):
                self.selection(omit=[case])

    def test_old_fields_success_cannot_fill_the_gap(self):
        with self.rejected("missing corrected tails"):
            self.selection(omit=["bundle89-q3-fields-9"], earlier=["bundle83-q3-fields-9"])

    def test_rejected_or_duplicate_label_cannot_count(self):
        for name in (a.BAD, "bundle83-q3-queue-1"):
            with self.subTest(name=name), self.rejected("duplicate or rejected result"):
                self.selection(earlier=[name])

    def test_no_implicit_restricted_results_or_aliases(self):
        with self.rejected("missing restricted tails"):
            self.selection(restricted=True)
        with self.rejected("missing actual labels"):
            self.selection(complete=False, require=[a.BAD])


if __name__ == "__main__":
    unittest.main()
