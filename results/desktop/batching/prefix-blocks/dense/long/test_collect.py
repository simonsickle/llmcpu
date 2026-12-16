"""Exercise report selection, build checks, timing controls and archive byte replay."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch

import collect as c


def doc(tag,phase):
    model = c.MODELS[tag]
    arms = {"fresh":0,"recompute":0,"reuse":4096}
    if tag=="q3":
        arms.update(tuned=4096)
    timed = phase=="time"
    if timed:
        arms.pop("fresh")
        if tag=="q3":
            arms.pop("reuse")
    s = dict(inputs=6400,output_ids=12,cached=arms,trajectory="stable",
             features=c.t.features(dict(avx2=phase=="avx2"),"tuned" if tag=="q3" else "reuse"),
             fp32_per_arm=0 if timed else 1823232,evaluated={k:6400-v for k,v in arms.items()})
    if timed:
        for k in ("queue_s","first_s","follow_s","prompt_ms"):
            s[k] = dict(a=1.5,b=2,paired=.75,ratios=[.75]*4,wins=0,a_first=.75,b_first=.75,combined=.75)
    return dict(config=dict(model=model,context=4096),phase=phase,summary=s)


def log(report):
    return (report["phase"]+" "+report["config"]["model"]+"\n").encode()


def sample(tag,*modes):
    return {c.name(tag+"-"+p,e):v for p in modes for e,v in
            (("json",c.t.encode(doc(tag,p))),("log",log(doc(tag,p))))}


class Integration(TestCase):
    def test_driver_records(self):
        # Exercise both complete prerequisite chains without replacing the
        # protocol decoder. These are temporary, constructed test inputs.
        from test_longdense import report
        t = c.t
        identities = t.baseline() | {k:t.digest(k.encode()) for k in t.CHANGED}
        identities.update({t.BINARY:t.digest(b"test server"),t.DRIVER:t.digest(Path(t.__file__).read_bytes())})
        pins = t.ledger(identities)
        data = {}
        for tag,model in c.MODELS.items():
            refs = []
            for phase in ("check","avx2","time"):
                record = report(model,phase,pins,*(refs if phase=="time" else ()))
                body = t.encode(record)
                data[c.name(tag+"-"+phase,"json")] = body
                data[c.name(tag+"-"+phase,"log")] = t.console(record)
                refs.append(body)
        captures = c.replay(data,pins)
        self.assertEqual(set(captures),set(c.CASES))
        for tag in c.MODELS:
            self.assertEqual(captures[tag+"-time"]["summary"]["queue_s"]["wins"],4)
        key = c.name("q3-time","json")
        altered = json.loads(data[key])
        altered["summary"]["queue_s"]["wins"] = 2
        with self.assertRaises(ValueError):
            c.replay(data|{key:t.encode(altered)},pins)


class Verify(TestCase):
    def setUp(self):
        def validate(raw,pins,proof=None,fallback=None):
            self.assertEqual(pins,b"pins")
            report = json.loads(raw)
            if report["phase"]=="time":
                tag = next(k for k,m in c.MODELS.items() if m==report["config"]["model"])
                self.assertEqual(proof,c.t.encode(doc(tag,"check")))
                self.assertEqual(fallback,c.t.encode(doc(tag,"avx2")))
            else:
                self.assertIsNone(proof)
                self.assertIsNone(fallback)
            return report
        self.enterContext(patch.object(c.t,"validate",side_effect=validate))
        self.enterContext(patch.object(c.t,"console",side_effect=log))

    def test_paired_arms(self):
        captures = c.replay(sample("q2","check","avx2","time")|sample("q3","check","avx2","time"),b"pins")
        text = c.report(captures).decode()
        self.assertEqual(text.count("1,823,232"),4)
        self.assertEqual(text.count("| Complete queue | 1,500.00 | 2,000.00 | 0.7500× | 0/4 |"),2)
        self.assertEqual(text.count("combines two changes"),1)
        self.assertIn("B reuses full blocks.",text)

    def test_score_checks_required(self):
        for other in ("check","avx2"):
            with self.assertRaisesRegex(ValueError,"Missing"):
                c.replay(sample("q2",other,"time")|sample("q3","check","avx2"),b"pins")

    def test_transcript_and_unknown_case(self):
        raw = sample("q3","avx2")
        key = c.name("q3-avx2","log")
        for candidate in ({key:b"edited"},{key:raw[key],"wrong":b""}):
            with self.assertRaises(ValueError):
                c.replay(raw|candidate,b"pins")
        with self.assertRaises(ValueError):
            c.replay({k:v for k,v in raw.items() if k!=key},b"pins")

    def test_mislabeled_context_model_or_cpu(self):
        for key,value in (("context",2048),("model","qwen2.5-1.5b"),("phase","avx2")):
            record = doc("q3","check")
            dest = record if key=="phase" else record["config"]
            dest[key] = value
            data = sample("q3","check")|{c.name("q3-check","json"):c.t.encode(record)}
            with self.assertRaisesRegex(ValueError,"Model, context or phase"):
                c.replay(data,b"pins")

    def test_changed_work_or_features(self):
        s = doc("q3","check")["summary"]
        for key,value in (("output_ids",11),("fp32_per_arm",0),("evaluated",{}),("features",[])):
            with self.assertRaises(ValueError):
                c.check_work("q3","check",s|{key:value})
        for key,value in (("fresh",256),("reuse",4352),("tuned",4000)):
            altered = deepcopy(s)
            altered["cached"][key] = value
            altered["evaluated"][key] = altered["inputs"]-value
            with self.assertRaises(ValueError):
                c.check_work("q3","check",altered)
        with self.assertRaisesRegex(ValueError,"Changed comparison work"):
            c.check_work("q3","time",doc("q3","time")["summary"],s|{"inputs":6500})

    def test_rejected_result_is_not_evidence(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/c.name("q3-check","json")
            p.with_suffix(".rejected.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"rejected"):
                c.archive.pair(p)

    def test_add_compare_and_tamper(self):
        with TemporaryDirectory() as tmp, patch.object(c.archive,"manifest",return_value={}):
            root = Path(tmp)
            dst = root/"archive"
            dst.mkdir()
            for k in c.archive.TOOLS:
                (dst/k).write_bytes(b"tool")
            args = []
            for k in c.archive.INPUTS:
                (root/k).write_bytes(k.encode())
                args.extend(["--"+k,str(root/k)])
            for tag in c.MODELS:
                for k,v in sample(tag,"check","avx2","time").items():
                    (root/k).write_bytes(v)
            path = root/c.name("q2-check","json")
            c.main([*args,"--add",str(path),"--require","q2-check"],dst)
            with self.assertRaisesRegex(ValueError,"Missing checks"):
                c.main(["--complete"],dst)
            c.main(["--add",*map(str,sorted(root.glob("*.json"))),"--complete","--compare",str(root)],dst)
            original = (dst/"raw"/(path.name+".gz")).read_bytes()
            self.assertEqual(original[4:8],bytes(4))
            self.assertEqual(gzip.decompress(original),path.read_bytes())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Conflicting"):
                c.main(["--add",str(path)],dst)
            with self.assertRaisesRegex(ValueError,"Different local"):
                c.main(["--compare",str(root)],dst)
            (dst/"summary.md").write_text("edited")
            with self.assertRaisesRegex(ValueError,"Archive changed"):
                c.main([],dst)


if __name__=="__main__":
    main()
