"""Offline schedule, dispatch, delivery and reporting checks for the server experiment."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from itertools import permutations
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import os
import audit,run,report


def fixture(count=12):
    answers={}
    for case,id_hash in audit.INPUT.items():
        out,text=audit.REFERENCE[case]
        answers[case]=dict(inputs=int(case),outputs=4 if case=="4" else 16,
                           input_sha256=id_hash,output_sha256=out,text_sha256=text)
    rows=[]
    for n,arm in audit.schedule(count):
        prompt=800 if n>15 and arm=="on" else 1000
        rows.append(dict(input=n,arm=arm,first_id=311,delivered_sha256=answers[str(n)]["output_sha256"],
                         evidence=audit.events(n,arm),cache_n=0,prompt_n=n,predicted_n=16,draft_n=0,
                         draft_n_accepted=0,predicted_tps=30.0,prompt_ms=prompt,ttft_ms=prompt+1,
                         predicted_ms=500,wall_ms=prompt+502,tail_ms=501,setup_ms=200))
    return dict(**audit.META,pairs=count,smoke=count==1,answers=answers,trials=rows,
                summary={} if count==1 else audit.summary(rows))


class Tests(unittest.TestCase):
    def test_real_smoke(self):
        path=report.HERE/"raw/smoke.json"
        original=audit.load(path)
        self.assertEqual(report.hash_file(path),report.SMOKE)
        audit.verify(original,1)
        self.assertEqual(original["summary"],{})
        expected="f"*64
        local=deepcopy(original)
        local["sha256"]["server"]=expected
        with self.assertRaises(ValueError):
            audit.verify(local,1)
        audit.verify(local,1,expected)
        local["sha256"]["model"]="0"*64
        with self.assertRaises(ValueError):
            audit.verify(local,1,expected)
        audit.verify(original,1)
        for invalid in ("", "oops", "f"*63, "A"*64):
            with self.subTest(digest=invalid), self.assertRaises(ValueError):
                audit.metadata(invalid)

    def test_provenance(self):
        for change in (lambda d:d.update(gpu_layers=1),lambda d:d.update(checkpoints=True),
                       lambda d:d.update(smoke=1),lambda d:d.update(extra="unexpected"),
                       lambda d:d["answers"]["128"].update(text_sha256="b"*64),
                       lambda d:d["answers"]["15"].update(output_sha256="a"*64),
                       lambda d:d["trials"][0].update(first_id=123),
                       lambda d:d["trials"][3].update(input=128.0),
                       lambda d:d["trials"][3].update(ttft_ms=True),
                       lambda d:d["trials"][1].update(evidence=[])):
            d=deepcopy(fixture(1))
            change(d)
            with self.assertRaises(ValueError):
                audit.verify(d,1)
        with self.assertRaises(ValueError):
            audit.unique([("k",1),("k",2)])
        with self.assertRaises(ValueError):
            audit.reject_nonfinite("Infinity")

    def test_render(self):
        fake=fixture(24)
        audit.verify(fake,24)
        # In-memory examples only. The archive requires the original reports.
        periods=[tuple(s["input"] for s in fake["trials"][i:i+12:4]) for i in range(0,144,12)]
        self.assertEqual(periods[:6],periods[6:])
        self.assertEqual(set(periods),set(permutations((15,128,256))))
        prior=dict.fromkeys(("128","256","prompt","decode"),"example")
        rendered=report.render(fake,prior)
        self.assertIn("First ID | 15 | 1,001.0 → 1,001.0 | 1.000× (0/24)",rendered)
        self.assertIn("Server prompt | 256 | 1,000.0 → 800.0 | 1.250× (24/24)",rendered)
        self.assertIn("1.250× (12/12)",rendered)
        self.assertNotIn(str(report.HERE),rendered)
        self.assertIn("0.000 | 1.000–1.000 | +0.0",rendered)

    def test_clock_and_order(self):
        rows=[{"arm":arm,"t":value} for arm,value in
              zip(["off","on","on","off","on","off","off","on"],[12,10,11,8,20,10,25,10],strict=True)]
        s=audit.contrast(rows,"t")
        self.assertAlmostEqual(s["paired"],(8/11+12/10)/2)
        self.assertEqual((s["wins"],s["pairs"],s["block_wins"],s["blocks"]),(2,4,1,2))
        self.assertAlmostEqual(s["off_first"],(12/10+25/10)/2)
        self.assertAlmostEqual(s["on_first"],(8/11+10/20)/2)
        self.assertAlmostEqual(s["block_median"],(20/21+35/30)/2)

    def test_order(self):
        d=fixture()
        audit.verify(d,12)
        audit.verify(fixture(1),1)
        self.assertEqual(d["summary"]["15"]["prompt_ms"]["wins"],0)
        self.assertEqual(d["summary"]["128"]["prompt_ms"]["paired"],1.25)
        self.assertEqual(d["summary"]["256"]["predicted_ms"]["block_wins"],0)
        rows=d["trials"]
        for n in audit.META["inputs"]:
            self.assertEqual([s["arm"] for s in rows if s["input"]==n],
                             ["off","on","on","off","on","off","off","on"]*3)
        self.assertEqual(len({tuple(s["input"] for s in rows[i:i+12:4]) for i in range(0,72,12)}),6)
        p=argparse.ArgumentParser()
        audit.options(p)
        self.assertEqual(p.parse_args([]).pairs,24)
        self.assertEqual(p.parse_args(["--smoke"]).pairs,1)

    def test_reject(self):
        for change in (dict(cache_n=1),dict(first_id=3000),dict(draft_n_accepted=1),dict(arm="off"),
                       dict(delivered_sha256="f"*64),dict(predicted_tps=32.),dict(predicted_n=15),
                       dict(wall_ms=-1),dict(setup_ms=0),dict(prompt_n=15),dict(evidence=[])):
            with self.subTest(change=change):
                d=fixture(1)
                d["trials"][3].update(change)
                with self.assertRaises(ValueError):
                    audit.verify(d,1)
        d=fixture()
        d["summary"]["15"]["wall_ms"]["paired"]=2.
        with self.assertRaises(ValueError):
            audit.verify(d,12)

    def test_launch(self):
        sample=fixture(1)
        answers=sample["answers"]
        def request(client,case,count,answers,trace):
            trace.append(dict(case=case,timings=dict(predicted_n=count,prompt_n=int(case),cache_n=0,
                prompt_ms=1000,predicted_ms=500,predicted_per_second=30.0)))
            return {"wall_s":1.6,"ttft_s":1.05}
        def delivered(obj,lines,warm):
            for item in obj["trials"]:
                item["output_sha256"]=answers[item["case"]]["output_sha256"]
        api=SimpleNamespace(request=request,delivered=delivered)
        for n,arm in audit.schedule(1):
            tokens=["llmcpu delivered 311"]
            e=list(audit.BASE)+tokens*4
            if n>15:
                e.append(audit.PROMPT)
                if arm=="on":
                    e.append(audit.SPLIT)
            c=SimpleNamespace(setup=0.2,binary="server",weights="mapped",checkpoints_disabled=True,
                batch=audit.BATCH,screen_vocab=False,fast_prefill=False,evidence=e+tokens*16)
            def running(*args,**kw):
                self.assertEqual(kw,dict(mask="0x15",batch_threads=3,batch_mask="0x15",weights="mapped",
                                      bench=True,record_ids=True))
                self.assertEqual(os.environ.get("LLMCPU_Q40_LARGE"),"0" if arm=="off" else None)
                return nullcontext(c)
            local=SimpleNamespace(runtime=None,running=running)
            row=run.launch(api,local,"file","server",answers,n,arm)
            self.assertEqual(row["tail_ms"],550.0)
            self.assertEqual(row["evidence"],audit.events(n,arm))

    def test_dispatch(self):
        with patch.dict(os.environ,{"LLMCPU_Q40_LARGE":"0","LLMCPU_AVX512":"256","LLMCPU_GREEDY":"0"}):
            self.assertNotIn("LLMCPU_Q40_LARGE",run.environment("on"))
            self.assertEqual(run.environment("off")["LLMCPU_Q40_LARGE"],"0")
            self.assertEqual(run.environment("on")["LLMCPU_AVX512"],"1")
            self.assertNotIn("LLMCPU_GREEDY",run.environment("on"))
        ids=["llmcpu delivered 311"]
        warm=list(audit.BASE)+4*ids
        markers=[audit.PROMPT,audit.SPLIT]
        measured=16*ids
        self.assertEqual(run.products(warm+markers+measured,128,"on")[0],311)
        run.products(warm+measured,15,"on")
        for case,arm,lines in [(128,"off",warm+markers+measured),(15,"on",warm+markers+measured),
                               (256,"on",warm+measured),(256,"on",markers+warm+measured),
                               (128,"on",warm+markers+measured+ids),
                               (128,"on",warm+markers+measured[:-1]+["llmcpu delivered extra 300"]),
                               (128,"on",warm+markers+measured[:-1]+["llmcpu delivered 151936"]),
                               (256,"on",warm+ids+markers+measured[1:]),
                               (256,"on",warm+markers+markers+measured)]:
            with self.assertRaises(ValueError):
                run.products(lines,case,arm)


if __name__=="__main__":
    unittest.main()
