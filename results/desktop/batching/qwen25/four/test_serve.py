"""Exercise queue traces and CLI timing replay with synthetic IDs, answers and clocks."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import sys
import unittest

import serve as s


PINS = None


def graph_trace(rows,arm,group_limit=63):
    """Emit each whole prompt, then the overlapping continuation rows."""
    lines = []
    solo = arm=="solo"
    def emit(work):
        row,j = work[0]
        prompt = int(j==0)
        n = len(row["ids"]) if prompt else len(work)
        start = 0 if prompt else len(row["ids"])-1+j
        lines.append(f"llmcpu slots view {0 if solo else 2} {n} {row['slot']} {start} {prompt} {len(work)} {n*prompt}")
        if len(work)>1:
            lines.append(f"llmcpu slots order {len(work)} 3")
        for r,i in work:
            score = s.digest(s.encode([r["line"],i,r["tokens"][i]]))
            lines.append(f"llmcpu slots scores {r['slot']} {len(r['ids'])-1+i} {prompt} 151936 {score}")
        lines.extend(f"llmcpu delivered {r['tokens'][i]}" for r,i in work)

    width = s.slots(arm)
    for k in range(0,len(rows),width):
        group = rows[k:k+width]
        for row in group:
            emit([(row,0)])
        for j in range(1,max(len(r["tokens"]) for r in group)):
            work = []
            for r in group:
                if j<len(r["tokens"]):
                    # In the second four-slot group, two pairs resume first.
                    split = width==4 and k and j==1 and len(work)==2
                    if work and (split or j>group_limit or r["slot"]!=work[-1][0]["slot"]+1):
                        emit(work)
                        work = []
                    work.append((r,j))
            if work:
                emit(work)
    return lines


def responses(case,phase,arm):
    # Distinguish all three CPU controls so the timed reference matters.
    offset = 5000*s.CHECKS.index(phase)
    rows = []
    for i,ref in enumerate(s.REFERENCE[case]):
        n = ref["output_n"]
        tokens = [offset+100*i+j for j in range(n)]
        if ref["stop"]=="eos":
            tokens[-1] = 151645
        answer = dict(id=ref["case"],response=f"Sample {i} ({phase})",stop=ref["stop"],
                      prompt_tokens=ref["prompt_n"],generated_tokens=n)
        rows.append(dict(line=i+1,slot=i%s.slots(arm),answer=answer,tokens=tokens,
                         ids=[1000*i+j for j in range(ref["prompt_n"])]))
    return rows


def fixture(pins,phase="check",proof=None,fallback=None,vl=None):
    timed = phase in s.TIMED
    if timed and proof is fallback is vl is None:
        proof,fallback,vl = (s.encode(fixture(pins,k)) for k in s.CHECKS)
    refs = (proof,fallback,vl)
    doc = dict(phase=phase,config=s.config(phase,pins),launches=[])
    doc.update({k+"_sha256":s.digest(raw) if raw else None for k,raw in zip(("proof","fallback","vl"),refs,strict=True)})
    cpu = s.TIMED.get(phase,phase)
    for i,(pair,case,arm) in enumerate(s.schedule(phase)):
        rows = responses(case,cpu,arm)
        stdout = "".join(json.dumps(r["answer"])+"\n" for r in rows)
        e = dict(pair=pair,case=case,arm=arm,argv=s.command(arm),env=s.controls(phase),
                 exit=0,stdout=stdout,stderr=s.status(phase,arm))
        doc["launches"].append(e)
        if timed:
            start = (i+1)*10**11
            delay = (dict(solo=100,two=81,plain=75,tuned=60)[arm]+pair)*10**6
            clocks = [start+delay*(j+1) for j in range(len(rows))]
            e["clock_ns"] = [start,*clocks,clocks[-1]+10**7]
        else:
            isa = s.ISA[phase]
            kernels = ["llmcpu greedy AVX2",f"llmcpu Q4_K tiled {isa} 128x256 fma tail 2",
                       f"llmcpu Q4_K raw GEMV {isa}"]
            if phase=="vl":
                kernels.append("llmcpu VNNI encoding AVX-512VL")
            if arm!="solo":
                kernels.append("llmcpu independent rows 3")
                if phase=="check":
                    kernels.append("llmcpu Q4_K rows AVX-512 VNNI")
            if arm=="two" or arm=="tuned" and phase!="check":
                kernels.append(s.MARKERS[phase])
            if arm=="tuned" and phase=="check":
                kernels.append(s.FOUR)
                if case=="mixed":
                    kernels.append(s.MARKERS[phase])
            trace = graph_trace(rows,arm)
            e.update(launch=s.contract(phase,arm)|dict(exit_status=0),rows=rows,trace=trace,kernels=sorted(kernels),
                     metrics=dict(prompt_tokens_total=sum(len(r["ids"]) for r in rows),prompt_tokens_cached_total=0,
                         tokens_predicted_total=sum(len(r["tokens"]) for r in rows),spec_decode_num_draft_tokens_total=0,
                         n_decode_total=sum(x.startswith("llmcpu slots view ") for x in trace)))
    doc["summary"] = s.summary(doc,s.prerequisites(pins,phase,*refs) if timed else None)
    return doc


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = tuple(s.encode(fixture(PINS,k)) for k in s.CHECKS)
        cls.timings = tuple(s.encode(fixture(PINS,k,*cls.refs)) for k in s.TIMED)

    def reject(self,doc):
        refs = self.refs if doc["phase"] in s.TIMED else ()
        with self.assertRaises(ValueError):
            s.validate(s.encode(doc),PINS,*refs)

    def test_sources(self):
        paths = s.table(PINS)
        for k in (*s.BEFORE,s.DRIVER,s.CASE_DRIVER,"src/desktop/dispatch.cpp"):
            with self.subTest(key=k),self.assertRaises(ValueError):
                s.identity(s.ledger(paths|{k:s.BEFORE.get(k,"b"*64)}))

    def test_preflight_cli(self):
        with TemporaryDirectory() as work:
            manifest = Path(work)/"launch.sha256"
            argv = ["serve.py","preflight","--source",work,"--pins",str(manifest),"--server-sha","0"*64]
            with (patch.object(sys,"argv",argv), patch.object(s,"prepare",return_value=PINS),
                  patch.object(s,"preflight") as run, redirect_stdout(StringIO()) as log):
                manifest.write_bytes(PINS)
                s.main()
                self.assertEqual(log.getvalue().strip(),"PASS preflight "+s.digest(PINS))
                manifest.write_bytes(PINS+b"\n")
                with self.assertRaisesRegex(ValueError,"Different launch manifest"):
                    s.main()
                run.assert_called_once_with(Path(work).resolve(),PINS)

    def test_checks(self):
        for raw in self.refs:
            doc = s.validate(raw,PINS)
            self.assertEqual(len(s.console(doc).splitlines()),9)
            for case,expected in (("balanced",(4,307,256,0)),("mixed",(8,323,48,4))):
                info = doc["summary"][case]
                self.assertEqual(tuple(info[k] for k in ("requests","prompts","outputs","eos")),expected)
                self.assertEqual(info["fp32"],151936*expected[2])
                extra = int(doc["phase"]=="check" and case=="mixed")
                self.assertEqual(info["markers"],dict(solo=0,two=1,plain=0,tuned=1+extra))
                self.assertEqual(info["widths"]["solo"],[expected[2]-expected[0],0,0,0])
                self.assertGreater(info["widths"]["two"][1],0)
                if case=="balanced":
                    self.assertEqual(info["widths"]["two"],[0,126,0,0])
                    self.assertEqual(info["widths"]["plain"],[0,0,0,63])
                    self.assertEqual(info["widths"]["tuned"],[0,0,0,63])

    def test_timing(self):
        for raw in self.timings:
            doc = s.validate(raw,PINS,*self.refs)
            self.assertEqual(len(s.console(doc).splitlines()),65)
            for case in s.CASES:
                values = doc["summary"][case]["whole_ms"]["comparisons"]
                self.assertEqual(len(values),6)
                self.assertEqual(values["plain/tuned"]["wins"],8)
                self.assertEqual(doc["summary"][case]["observed"],dict(two=8,tuned=8))

    def test_balance(self):
        self.assertEqual(len(s.ORDER),8)
        self.assertEqual(s.ORDER,s.ORDER[::-1])
        self.assertEqual(Counter(link for order in s.ORDER for link in pairwise(order)),
                         Counter({(a,b):2 for a in s.ARMS for b in s.ARMS if a!=b}))
        for group in (s.ORDER[::2],s.ORDER[1::2]):
            for col in zip(*group):
                self.assertEqual(set(col),set(s.ARMS))

    def test_arm_flags(self):
        for raw in self.refs:
            doc = json.loads(raw)
            del doc["launches"][3]["launch"]["controls"]["LLMCPU_Q4_RAW_BATCH"]
            self.reject(doc)
            doc = json.loads(raw)
            doc["launches"][0]["launch"]["probes"].pop("LLMCPU_TEST_IDS")
            self.reject(doc)

    def test_wrong_slot(self):
        doc = json.loads(self.refs[0])
        doc["launches"][2]["rows"][0]["slot"] = 1
        self.reject(doc)

    def test_score_parity(self):
        for index in (1,2,3,5,6,7):
            doc = json.loads(self.refs[0])
            trace = doc["launches"][index]["trace"]
            i = next(j for j,v in enumerate(trace) if v.startswith("llmcpu slots order "))+1
            trace[i] = trace[i][:-64]+"d"*64
            self.reject(doc)

    def test_delivery_order(self):
        doc = json.loads(self.refs[0])
        trace = doc["launches"][2]["trace"]
        i = trace.index("llmcpu slots order 4 3")+5
        trace[i],trace[i+1] = trace[i+1],trace[i]
        self.reject(doc)

    def test_eos(self):
        doc = json.loads(self.refs[1])
        for e in doc["launches"][4:]:
            e["rows"][0]["tokens"][-1] = 120
            e["trace"] = graph_trace(e["rows"],e["arm"])
        self.reject(doc)

    def test_metrics(self):
        doc = json.loads(self.refs[0])
        doc["launches"][1]["metrics"]["n_decode_total"] += 1
        self.reject(doc)

    def test_marker(self):
        for raw in self.refs:
            doc = json.loads(raw)
            doc["launches"][3]["kernels"].remove(s.FOUR if doc["phase"]=="check" else s.MARKERS[doc["phase"]])
            self.reject(doc)

    def test_both_split_markers(self):
        doc = json.loads(self.refs[0])
        e = doc["launches"][-1]
        for name in (s.FOUR,s.MARKERS["check"]):
            old = e["kernels"].copy()
            e["kernels"].remove(name)
            with self.assertRaises(ValueError):
                s.summary(doc)
            e["kernels"] = sorted(old+[name])
            with self.assertRaises(ValueError):
                s.summary(doc)
            e["kernels"] = old

    def test_no_mixed_overlap(self):
        for raw in self.refs:
            doc = json.loads(raw)
            e = doc["launches"][-1]
            e["trace"] = graph_trace(e["rows"],e["arm"],0)
            e["metrics"]["n_decode_total"] = 48
            e["kernels"] = [k for k in e["kernels"] if k=="llmcpu greedy AVX2" or
                            k.startswith(("llmcpu Q4_K raw GEMV ","llmcpu Q4_K tiled ","llmcpu VNNI encoding "))]
            with self.assertRaises(ValueError):
                s.summary(doc)
            e["stderr"] = s.status(doc["phase"],"tuned",False)
            doc["summary"] = s.summary(doc)
            self.assertEqual(doc["summary"]["mixed"]["widths"]["tuned"],[40,0,0,0])
            s.validate(s.encode(doc),PINS)

    def test_timed_not_observed(self):
        doc = json.loads(self.timings[0])
        launch = next(e for e in doc["launches"] if e["case"]=="mixed" and e["arm"]=="tuned")
        launch["stderr"] = s.status(doc["phase"],"tuned",False)
        doc["summary"]["mixed"]["observed"]["tuned"] -= 1
        s.validate(s.encode(doc),PINS,*self.refs)
        for e in doc["launches"]:
            if (e["case"],e["arm"]) in (("balanced","tuned"),("mixed","two")):
                e["stderr"] = s.status(doc["phase"],e["arm"],False)
                self.reject(doc)
                e["stderr"] = s.status(doc["phase"],e["arm"])

    def test_minimum_four(self):
        doc = json.loads(self.refs[0])
        e = doc["launches"][3]
        for n in (48,47):
            e["trace"] = graph_trace(e["rows"],e["arm"],n)
            e["metrics"]["n_decode_total"] = 4+n+(63-n)*4
            if n==48:
                info = s.summary(doc)["balanced"]
                self.assertEqual(info["widths"]["tuned"],[60,0,0,48])
            else:
                with self.assertRaisesRegex(ValueError,"Too few four-input"):
                    s.summary(doc)

    def test_shorter_continuation(self):
        # All four current arms may stop early together. Historical answer
        # lengths are not required if the new score streams still agree.
        doc = json.loads(self.refs[0])
        for e in doc["launches"][:4]:
            row = e["rows"][-1]
            row["tokens"] = row["tokens"][:-4]+[151645]
            row["answer"].update(stop="eos",generated_tokens=len(row["tokens"]))
            outputs = [json.loads(line) for line in e["stdout"].splitlines()]
            outputs[-1].update(row["answer"])
            e["stdout"] = "".join(json.dumps(a)+"\n" for a in outputs)
            e["trace"] = graph_trace(e["rows"],e["arm"])
            e["metrics"].update(n_decode_total=sum(x.startswith("llmcpu slots view ") for x in e["trace"]),
                                tokens_predicted_total=253)
        self.assertEqual(s.summary(doc)["balanced"]["eos"],1)
        e["rows"][-1]["tokens"][-1] = 51
        with self.assertRaisesRegex(ValueError,"invalid token"):
            s.summary(doc)

    def test_wrong_projection_width(self):
        doc = json.loads(self.refs[0])
        trace = doc["launches"][3]["trace"]
        i = trace.index("llmcpu slots order 4 3")
        trace[i] = "llmcpu slots order 3 3"
        self.reject(doc)
        trace[i] = "llmcpu slots order 4 3"
        trace[i+4] = trace[i+4].replace("scores 3 ","scores 2 ")
        self.reject(doc)

    def test_dirty_launch(self):
        for index in (0,1,2):
            doc = json.loads(self.refs[0])
            doc["launches"][index]["launch"]["controls"]["LLMCPU_Q4_FOUR"] = "1"
            self.reject(doc)
        doc = json.loads(self.refs[0])
        doc["launches"][3]["kernels"].append(s.MARKERS["vl"])
        doc["launches"][3]["kernels"].sort()
        self.reject(doc)

    def test_ordered_jsonl(self):
        doc = json.loads(self.refs[1])
        e = doc["launches"][-1]
        e["stdout"] = "".join(reversed(e["stdout"].splitlines(keepends=True)))
        self.reject(doc)

    def test_untimed_probes_only(self):
        doc = json.loads(self.timings[0])
        doc["launches"][0]["trace"] = []
        self.reject(doc)

    def test_same_cpu(self):
        doc = json.loads(self.timings[0])
        doc["launches"][0]["stdout"] = json.loads(self.timings[1])["launches"][0]["stdout"]
        self.reject(doc)

    def test_no_overlap(self):
        doc = json.loads(self.timings[0])
        doc["launches"][1]["clock_ns"][0] = doc["launches"][0]["clock_ns"][-1]
        self.reject(doc)

    def test_missing_output(self):
        doc = json.loads(self.timings[1])
        doc["launches"][1]["clock_ns"].pop()
        self.reject(doc)

    def test_proofs(self):
        for raw in self.timings:
            with self.assertRaises(ValueError):
                s.validate(raw,PINS,*self.refs[:2])
            with self.assertRaises(ValueError):
                s.validate(raw,PINS,*self.refs[::-1])

    def test_timing_summary(self):
        doc = json.loads(self.timings[2])
        doc["summary"]["mixed"]["whole_ms"]["comparisons"]["plain/tuned"]["left_first"] += 1
        self.reject(doc)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
