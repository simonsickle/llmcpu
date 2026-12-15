"""Exercise the public replay and offline checks using saved rows and no live services."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import permutations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import report
import run
from validate import ARMS, MODEL, ORDERS, SERVER, check, journal_bytes, load, unique

HERE = Path(__file__).resolve().parent
SAMPLE = load(HERE/"tiny.json")


def speeds(rows, pairs, phases):
    return {p+"_"+k: {tag:median(g[a][p][k]/g[b][p][k] for g in rows)
                      for tag,(a,b) in pairs.items()}
            for p in phases for k in ("ttft_s","wall_s")}


class Tests(unittest.TestCase):
    def test_schedule(self):
        for name, expected in ORDERS.items():
            orders = run.schedule(name)
            self.assertEqual(["".join(m[0].upper() for m in g) for g in orders], expected.split())
            self.assertEqual(set(map(tuple, orders)), set(permutations(ARMS)))
            for half in (orders[:3], orders[3:]):
                self.assertTrue(all(len(set(col)) == 3 for col in zip(*half)))

    def test_rows(self):
        check(SAMPLE, "tiny")
        for mutate in (
            lambda d,g,x: d.update(server_sha256="a"*64),
            lambda d,g,x: d.update(model_sha256="f"*64),
            lambda d,g,x: d.update(cpus=[0,1,2]),
            lambda d,g,x: d.update(threads=3.0),
            lambda d,g,x: d.update(drop_gguf=False),
            lambda d,g,x: d["rounds"].pop(),
            lambda d,g,x: d["order"].reverse(),
            lambda d,g,x: g.update(layer=g.pop("layer")),
            lambda d,g,x: x.update(prelaunch_resident_pages=1),
            lambda d,g,x: x.update(path="unexpected"),
            lambda d,g,x: x.update(dense_hint=1),
            lambda d,g,x: x.update(per_tensor_hint=True),
            lambda d,g,x: x["first"].update(output_sha256="f"*64),
            lambda d,g,x: x["repeat"].update(output_sha256="0"*64),
            lambda d,g,x: x["launch"].update(read_bytes=0),
            lambda d,g,x: x["priority"].update(moved=23),
            lambda d,g,x: x["layer_selected_bytes"].pop(),
            lambda d,g,x: x["layer_hint_bytes"].__setitem__(0, 1),
            lambda d,g,x: x["first_minus_repeat"].update(wall_s=0.0),
            lambda d,g,x: x["next_plane"][0].update(ready=200),
            lambda d,g,x: x["next_plane"][0].update(errors=1),
            lambda d,g,x: x["metadata_misses"][0].update(next=2),
            lambda d,g,x: x["next_plane"].pop(),
            lambda d,g,x: x["first"].update(wall_s=float("nan")),
            lambda d,g,x: d["median_paired_speedup_over_meta"]["launch_wall_s"].update(issue=3),
        ):
            d = deepcopy(SAMPLE)
            g = d["rounds"][0]
            mutate(d, g, g["issue"])
            with self.assertRaises(ValueError):
                check(d, "tiny")
        with self.assertRaises(ValueError):
            unique([("x", 1), ("x", 2)])

    def test_pairs(self):
        pairs = list(report.comparisons({"tiny": SAMPLE}))
        self.assertEqual(len(pairs), 18)
        chosen = report.pick(pairs, "meta", "issue")
        self.assertEqual(sum(p["earlier"] for p in chosen), 3)
        self.assertEqual(report.ratio(chosen, "launch_finish"), "1.103× (3/6)")
        self.assertEqual(report.ratio(chosen, "first_after"), "0.940× (2/6)")
        self.assertEqual(report.window_totals(SAMPLE["rounds"][0]["meta"]), (0,0,0))

    def test_mock_replay(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            dest = Path(tmp)/"tiny.json"
            binary = Path(tmp)/"llama-server"
            binary.touch()
            args = NS(binary=binary, out=dest, prompt="tiny", drop_gguf=True)
            expected = iter((arm, row) for g in SAMPLE["rounds"] for arm,row in g.items())

            def launch(a, arm, prepare):
                mode, row = next(expected)
                self.assertEqual((a.steps, a.mask, a.threads, a.route_metadata, a.next_plane, arm, prepare()),
                                 (8, "0x15", 3, True, "issue", mode, 0))
                self.assertEqual(fake.local.runtime("cpu", None, {}), binary.resolve())
                return row

            fake = NS(local=NS(runtime=None, resolve_model=lambda n:Path(n)),
                      weight_cache=NS(identity=lambda p:1, sha256=lambda p:SERVER),
                      fetch_desktop=NS(PACKAGES={"mock":(0,0,{"mock":MODEL})},
                                       SINGLE_FILE_BYTES={"mock":12_109_566_624}),
                      modes=lambda *a,**kw:ARMS, MODEL="mock", PROMPTS=ORDERS, CTX=2048,
                      owned_gguf=lambda *a:nullcontext(lambda:0), launch=launch, speedups=speeds)
            cpus = [0,2,4]
            run.replay(fake, args, cpus, lambda:cpus)
            self.assertEqual(dest.read_bytes(), (HERE/"tiny.json").read_bytes())
            journal = dest.with_suffix(".json.rows")
            self.assertEqual(journal.read_bytes(), journal_bytes(SAMPLE))
            report.generate(dest.parent, ("tiny",), journals=True)
            journal.write_bytes(journal.read_bytes()[:-4])
            with self.assertRaises(ValueError):
                report.generate(dest.parent, ("tiny",), journals=True)
            with self.assertRaises(ValueError):
                run.replay(fake, args, cpus, lambda:cpus)
            args.out = Path(tmp)/"failed.json"
            fake.launch = lambda *a: 1/0
            with self.assertRaises(ZeroDivisionError):
                run.replay(fake, args, cpus, lambda:cpus)
            self.assertFalse(args.out.exists())
            self.assertIn("ZeroDivisionError", args.out.with_suffix(".json.rows").read_text())
            with self.assertRaises(FileExistsError):
                run.replay(fake, args, cpus, lambda:cpus)


if __name__ == "__main__":
    unittest.main()
