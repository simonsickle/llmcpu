"""In-memory protocol tests. No GGUF, cache eviction or server required."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import itertools
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import archive
import audit
import protocol as p
import run


def meta(model, kind="decode", layout="stream-gguf", prompt="tiny"):
    scoring = kind != "timing"
    return dict(version="projection-v1", model=model, model_sha256=p.MODELS[model]["model_sha256"],
                checker_sha256="c"*64, server_sha256="b"*64, source_sha256=p.SOURCE, weights=layout,
                threads=3, cpus=[0,2,4], mask="0x15", drop_gguf=True, kind=kind,
                prompt=None if scoring else prompt,
                order=[list(p.ARMS)] if scoring else p.schedule(prompt, 6),
                steps=p.MODELS[model][kind]["positions"] if scoring else p.STEPS,
                proof_sha256=None if scoring else "d"*64)


def hint(model, arm, tensor=4096):
    tied = model == p.GRANITE
    end = tensor + (49155*840 if tied else 201088*3060)
    at = tensor if tied else (end - (128<<20) + 4095) & -4096
    start = at
    calls = size = 0
    if arm != "off":
        while at < end:
            n = min(end - at, (2<<20) - at%4096)
            size += n
            calls += 1
            at += n
    name = "tied" if tied else "separate"
    return (f"llmcpu output hint {arm} {name} tensor {tensor} end {end} start {start} "
            f"calls {calls} bytes {size} error 0 ns 40")


def fixture(h, arm):
    model = h["model"]
    scoring = h["kind"] != "timing"
    lines = (["llmcpu Q4_K raw GEMV AVX-512 VNNI"] if model == p.GRANITE else
             ["llmcpu MXFP4 rows AVX-512 VNNI", "llmcpu Q8_0 rows AVX-512 VNNI"])
    if scoring:
        lines.append("llmcpu checker repack disabled")
    if h["weights"] != "mapped":
        lines.append(p.STREAMING)
        n = len(p.CHUNKS) if h["kind"] == "full" else h["steps"] + 1 if scoring else 2 * h["steps"]
        lines.extend(f"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes {p.SINGLE[model]} "
                     "hint_bytes 2048 fallback 0" for _ in range(n))
    result = dict(prelaunch_resident_pages=0, hint=hint(model, arm), trace=lines)
    if scoring:
        result.update(scores=dict(p.MODELS[model][h["kind"]]))
    else:
        ctr = lambda n: {k:n for k in p.COUNTERS}
        speed = {"early":1., "off":2., "late":1.5}[arm]
        pair = lambda: dict(wall_s=speed, ttft_s=.5, output_sha256="e"*64, **ctr(2))
        result.update(first=pair(), repeat=pair(), launch=dict(wall_s=speed+1, ttft_s=1.5, **ctr(3)),
                      setup_s=.7, input_sha256="f"*64, delivery=["e"*64]*2, ready=ctr(1),
                      first_minus_repeat=dict(wall_s=0., ttft_s=0., **ctr(0)), through_repeat=ctr(5))
    return result


def report(h):
    groups = [{a:fixture(h,a) for a in order} for order in h["order"]]
    d = dict(header=h, rounds=groups, summary=audit.summarize(groups) if h["kind"]=="timing" else None)
    d["journal_sha256"] = sha256("".join(audit.serialize(r) for r in audit.journal_rows(d)).encode()).hexdigest()
    return d


class TestTrial(unittest.TestCase):
    def test_legacy(self):
        p.validate_sources()
        p.legacy()

    def test_all_alignments(self):
        for model, phase, pos in itertools.product(p.MODELS, p.ARMS, range(4096,8192,32)):
            p.check_hint(hint(model,phase,pos),model,phase)
        good = hint(p.GRANITE,"early")
        for broken in ("llmcpu head advice early tied 20 41290200 0",
                       good.replace("error 0","error 5"), good.replace("20 ","19 "),
                       good.replace("early","late"), good.replace("tied","separate"),
                       good.replace("start 4096","start 4100")):
            with self.assertRaises(ValueError):
                p.check_hint(broken,p.GRANITE,"early")

    def test_rotations(self):
        for prompt in p.PROMPTS:
            order = p.schedule(prompt,6)
            self.assertEqual(set(tuple(o) for o in order),set(itertools.permutations(p.ARMS)))
            for i in range(3):
                self.assertEqual(set(s[i] for s in order[:3]),set(p.ARMS))
                self.assertEqual(set(s[i] for s in order[3:]),set(p.ARMS))

    def test_coverage(self):
        for model, layout, kind in itertools.product(p.MODELS, ("mapped","stream-gguf"), ("decode","full")):
            d = report(meta(model,kind,layout))
            audit.verify(d)
            r = d["rounds"][0]["late"]
            r["scores"]["top_sha256"]="a"*64
            with self.assertRaises(ValueError):
                p.validate_row(d["header"],"late",r)
        h = meta(p.OSS)
        r = fixture(h,"early")
        for changes in (dict(trace=r["trace"][:-1]), dict(prelaunch_resident_pages=1),
                        dict(trace=r["trace"][:-1]+[r["trace"][-1].replace("fallback 0","fallback 1")]),
                        dict(trace=r["trace"][1:])):
            with self.assertRaises(ValueError):
                p.validate_row(h,"early",dict(r, **changes))

    def test_timing(self):
        g = meta(p.GRANITE)
        h = meta(p.GRANITE,"timing")
        data = json.dumps(report(g)).encode()
        proof = SimpleNamespace(read_bytes=lambda:data)
        h["proof_sha256"] = sha256(data).hexdigest()
        d = report(h)
        audit.verify(d,proof)
        self.assertEqual(d["summary"]["early_over_off"]["launch_wall_s"]["median"],1.5)
        for key in ("delivery","first","through_repeat","launch","ready","first_minus_repeat"):
            x = deepcopy(d["rounds"][1]["off"])
            if key == "delivery":
                x[key][0] = "0"*64
            elif key == "launch":
                x[key]["ttft_s"] *= 1.1
            else:
                x[key]["read_bytes"] -= 1
            with self.assertRaises(ValueError):
                p.validate_row(h,"off",x)
        for key, val in (("proof_sha256","5"*64),("server_sha256","1"*64),
                         ("weights","mapped"),("order",h["order"][1:])):
            with self.assertRaises(ValueError):
                audit.verify(dict(d,header=dict(h,**{key:val})),proof)
        d["summary"]["early_over_off"]["launch_wall_s"]["wins"] = 0
        with self.assertRaises(ValueError):
            audit.verify(d,proof)

    def test_diagnostic_filter(self):
        marker = hint(p.GRANITE,"early")
        self.assertEqual(run.evidence([marker, "some log"])["hint"],marker)
        for lines in ([],[marker,marker],[marker,"llmcpu next plane issue"],[marker,"llmcpu head advice"]):
            with self.assertRaises(ValueError):
                run.evidence(lines)

    def test_render(self):
        g = meta(p.GRANITE)
        h = meta(p.GRANITE,"timing")
        docs = {archive.label(g): report(g), archive.label(h): report(h)}
        text = archive.render(docs)
        self.assertIn("589,860", text)
        self.assertIn("1.500× (6/6)", text)
        self.assertIn("early vs off | 1.500× | 1.500× | +1000.0 | +1000.0 | +1000.0", text)
        docs[archive.label(h)]["header"]["server_sha256"] = "e" * 64
        with self.assertRaises(ValueError):
            archive.render(docs)

    def test_order_bias(self):
        for prompt in p.PROMPTS:
            d = report(meta(p.OSS, "timing", prompt=prompt))
            for group in d["rounds"]:
                for i, row in enumerate(group.values()):
                    row["launch"]["wall_s"] = 3.0 - i
            for pair in audit.summarize(d["rounds"]).values():
                split = pair["launch_wall_s"]
                self.assertEqual(split["wins"], 3)
                self.assertEqual(split["base_first"], 2.0)
                self.assertEqual(split["target_first"], .5)

    def test_journal(self):
        data = report(meta(p.OSS,"decode"))
        audit.verify(data)
        data["journal_sha256"] = "8"*64
        with self.assertRaises(ValueError):
            audit.verify(data)

    def test_model_free_collect(self):
        bins = dict(server="server", checker="checker")
        for kind in ("full", "decode", "timing"):
            data = meta(p.GRANITE, kind)
            row = fixture(data, "early")
            events = [row["hint"], *row["trace"]]
            a = SimpleNamespace(model=p.GRANITE, weights="stream-gguf", prompt="tiny",
                                drop_gguf=True, scores=None if kind=="timing" else kind)

            @contextmanager
            def client(*args, **kwargs):
                self.assertTrue(kwargs["bench"] and kwargs["record_ids"])
                self.assertEqual(os.environ["LLMCPU_HEAD_PREFETCH"], "early")
                yield SimpleNamespace(binary="server", weights="stream-gguf", checkpoints_disabled=True,
                                      evidence=events+["llmcpu delivered 14"]*16)

            def probe(exe, model, threads, steps, env, phase):
                self.assertEqual((exe, threads, phase), ("checker", 3, "early"))
                self.assertEqual(steps, 12 if kind=="decode" else None)
                self.assertEqual(env["LLMCPU_CHECK_ROW_MAJOR"],"1")
                return row["scores"], events

            fake = SimpleNamespace(environment=lambda reader: {}, CTX=2048, PROMPTS={"tiny":"The"},
                                   local=SimpleNamespace(runtime=None,running=client),
                                   weight_cache=SimpleNamespace(options=lambda *args:None), probe=probe,
                                   measure_pair=lambda *args:{k:v for k,v in row.items() if k not in
                                                              ("hint","trace","delivery","prelaunch_resident_pages")})
            aux = SimpleNamespace(digest=lambda ids:"e"*64 if ids==[14]*8 else None)
            with patch.dict(sys.modules,{"bench_desktop":aux}):
                actual=run.collect(a,fake,"model",bins,"early",lambda:0)
            self.assertEqual(actual,row)
            p.validate_row(data,"early",actual)


if __name__ == "__main__":
    unittest.main()
