"""Exercise the cold-reader audit on synthetic team events. No native code or GGUF."""
import gzip
import json
from pathlib import Path
import unittest

import team
import team_protocol as p


PINS = p.ledger({name:p.digest(name.encode()) for name in p.FILES})


def fixture(cfg, i, j, arm):
    case = cfg["case"]
    key = "code" if case=="smoke" else case
    score = case in p.SCORES
    stem = key if score else "compare-"+key
    ref = next(d/p.DATA for d in p.HERE.parents if (d/p.DATA).is_dir())
    data = json.loads(gzip.decompress((ref/("demand75-"+stem+".json.gz")).read_bytes()))["arms"]["layer"]
    result = data["scores"] if score else {k:data[k] for k in (
        "setup_s","input_sha256","first","ready","launch","repeat","through_repeat","first_minus_repeat")}
    lines = sorted(p.REQUIRED)
    if score:
        lines.append(p.CHECK_MARKER)
    for selected,(routes,logical),hints in zip(cfg["logical"],cfg["eligible"],
                                               data["summary"]["layer_hint_bytes"],strict=True):
        if arm=="team" and routes:
            windows = logical//p.EXPERT*9
            lines.append(f"llmcpu raw GGUF team routes {routes} windows {windows} helper_windows {2*routes} "
                         f"selected_bytes {logical} hint_bytes {min(logical,hints)} errors 0")
        lines.append(f"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes {selected} "
                     f"hint_bytes {hints} fallback 0")
    return dict(arm=arm,index=i,position=j,resident=0,controls=p.controls(case,arm),flags=p.flags(case),
                cpus=p.CPUS,pool=None if score else p.POOL,result=result,status=0,events=lines)


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = {}
        for case in p.CASES:
            cfg = p.config(case,PINS,cls.records)
            runs = [[fixture(cfg,i,j,arm) for j,arm in enumerate(arms)] for i,arms in enumerate(cfg["order"])]
            cls.records[case] = p.encode(dict(config=cfg,runs=runs,summary=p.metrics(cfg,runs)))

    def test_all_cases(self):
        for case in p.CASES:
            doc = p.validate(self.records,PINS,case)
            self.assertTrue(p.console(doc).endswith(f"PASS {case} cold GGUF comparison\n".encode()))
            if case in p.PROMPTS:
                for name in ("launch_ttft_s","launch_wall_s","repeat_wall_s"):
                    self.assertEqual(doc["summary"][name]["ratios"],[1.0]*4)
                    self.assertEqual(doc["summary"][name]["wins"],0)

    def reject(self, case, change):
        doc = json.loads(self.records[case])
        change(doc)
        with self.assertRaises(ValueError):
            p.validate(self.records|{case:p.encode(doc)},PINS,case)

    def test_proofs(self):
        self.reject("decode",lambda d:d["runs"][0][1]["result"].update(logits_sha256="0"*64))
        self.reject("full",lambda d:d["runs"][0][0]["result"].update(positions=455))
        self.reject("smoke",lambda d:d["runs"][0][0]["result"]["repeat"].update(output_sha256="1"*64))
        self.reject("code",lambda d:d["config"]["prior"].update(smoke="2"*64))
        self.reject("code",lambda d:d["config"]["build"].update(server="3"*64))
        self.reject("tiny",lambda d:d.update(summary={}))
        with self.assertRaises(ValueError):
            p.validate(self.records,PINS+PINS,"smoke")

    def test_launch(self):
        for field,value in dict(index=1,position=True,status=1,resident=1,flags=[],pool={},cpus=[0,2],
                                controls=p.controls("smoke","layer")).items():
            with self.subTest(field=field):
                self.reject("smoke",lambda d:d["runs"][0][1].update({field:value}))
        self.reject("short",lambda d:d["runs"][1].reverse())
        self.reject("code",lambda d:d["runs"].pop())

    def test_accounting(self):
        for kind,name in (("ready","read_bytes"),("through_repeat","minor_faults"),("first","ttft_s"),
                          ("repeat","wall_s"),("launch","major_faults")):
            with self.subTest(kind=kind,name=name):
                self.reject("smoke",lambda d:d["runs"][0][0]["result"][kind].update({name:-1}))

    def test_events(self):
        def mutate(old,new):
            def replace(doc):
                row = doc["runs"][0][1]
                lines = row["events"]
                row["events"] = [s.replace(old,new) for s in lines]
                self.assertNotEqual(row["events"],lines)
            return replace
        for old,new in (("errors 0","errors 1"),("fallback 0","fallback 1"),("routes 24","routes 23"),
                        ("routes 23","routes 22"),("helper_windows 46","helper_windows 45"),
                        ("projections 72","projections 71"),("VNNI","AVX2")):
            self.reject("smoke",mutate(old,new))
        self.reject("smoke",lambda d:d["runs"][0][1]["events"].reverse())
        self.reject("decode",lambda d:d["runs"][0][1]["events"].append("llmcpu raw GGUF team routes 1"))
        self.reject("tiny",lambda d:d["runs"][0][0]["events"].append("llmcpu route metadata cold 1"))

    def test_counters_and_console(self):
        doc = p.validate(self.records,PINS,"code")
        row = doc["runs"][0][1]
        stats = p.trace(doc["config"],row["arm"],row["events"])
        self.assertEqual(sum(stats["assisted"]),92)
        self.assertIn(b"team first 1.0000x",p.console(doc))

    def test_effective_command(self):
        src = Path("/mock")
        model = src/p.MODEL
        for case in p.CASES:
            for arm in ("layer","team"):
                flags = ["31122" if x=="PORT" else x for x in p.flags(case)]
                prefix = [src/p.CHECKER] if case in p.SCORES else [src/p.SERVER,"-m"]
                cmd = [*prefix,model,*flags]
                env = p.controls(case,arm)
                got = team.launch(case,arm,cmd,env|dict(PATH="unused"),src,model)
                self.assertEqual(got,dict(flags=p.flags(case),controls=env))
                with self.assertRaises(ValueError):
                    team.launch(case,arm,cmd,env|dict(LLMCPU_RAW_NEXT="issue"),src,model)
                with self.assertRaises(ValueError):
                    team.launch(case,arm,cmd+["--extra"],env,src,model)


if __name__=="__main__":
    unittest.main()
