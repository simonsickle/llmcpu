"""Offline checks for the four CPU launches, paired clocks and linked draft proofs."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager, ExitStack
from io import BytesIO
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import draft as r
import test_trace as examples


PINS = Path(__file__).with_name("launch.sha256")
ARMS = ("plain","x4","draft","split")
ROUNDS = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
ORDER = tuple(tuple(ARMS["ABCD".index(x)] for x in seq) for seq in ROUNDS)
TASKS = ("prose","code","copy")


def fixture(pins,phase="check",proof=None,fallback=None):
    if phase=="time" and proof is fallback is None:
        proof,fallback = (r.encode(fixture(pins,k)) for k in ("check","avx2"))
    m = r.config(pins,phase)
    doc = dict(phase=phase,config=m,proof_sha256=r.digest(proof) if proof else None,
               fallback_sha256=r.digest(fallback) if fallback else None,launches=[],summary={})
    for i,(n,place,arm) in enumerate(r.schedule(phase)):
        launch = examples.launch(m,arm,n,place,(i+1)*10**9)
        # Distinct queue and close delays keep client wall intervals separate
        # from the first-to-last span and the server's own decode estimate.
        for j,row in enumerate(launch["rows"]):
            if c:=row["clock"]:
                delay = (1+((i+3)*(j+2))%17)*10000
                times = c["arrivals_ns"]
                c["arrivals_ns"] = [t+delay+k*delay//len(times) for k,t in enumerate(times)]
                c["end_ns"] += 3*delay
        doc["launches"].append(launch)
    doc["summary"] = r.analyze(doc,pins,proof,fallback)
    return doc


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.refs = tuple(r.encode(fixture(cls.pins,phase)) for phase in ("check","avx2"))
        cls.timing = r.encode(fixture(cls.pins,"time",*cls.refs))

    def reject(self,doc):
        refs = self.refs if doc["phase"]=="time" else ()
        with self.assertRaises(ValueError):
            r.validate(r.encode(doc),self.pins,*refs)

    def test_prior_launch(self):
        self.assertEqual(self.pins,r.make_pins())
        files = r.table(self.pins)
        self.assertEqual(files[r.BINARY],"09e0066925780c7bfc69059dd7b47762f397b24040bf27d391f62ef7b9c96373")
        drivers = {"driver/"+n for n in ("draft.py","trace.py")}
        sources = {k:v for k,v in files.items() if k not in drivers|{r.BINARY}}
        self.assertEqual(len(sources),360)
        self.assertEqual(r.digest(r.ledger(sources)),"95a2e0cad10684fb27c94af29f967e58173782bc6922d1ec59d53f2744fe76ed")
        for key in (*drivers,r.BINARY,"scripts/local.py","src/desktop/q4rows_512.inc","extra"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.identity(r.ledger(files|{key:"a"*64}))
        with self.assertRaises(ValueError):
            r.identity(self.pins+self.pins.splitlines(keepends=True)[-1])

    def test_changed_files(self):
        read = Path.read_bytes
        for path in (r.PRIOR,*r.FILES.values()):
            def changed(key):
                return read(key)+(b" " if key==path else b"")
            with self.subTest(file=path.name),patch.object(Path,"read_bytes",changed),self.assertRaises(ValueError):
                r.identity(self.pins)
        root = Path("/offline")
        with patch.object(r.os,"access",return_value=True),patch.object(Path,"exists",return_value=True):
            with self.assertRaisesRegex(ValueError,"shadowed"):
                r.snapshot(root,self.pins)

    def test_draft_file(self):
        wrong = SimpleNamespace(open=lambda mode:BytesIO(b"other weights"))
        with patch.object(r,"snapshot"),patch.object(r,"proposal",return_value=wrong):
            with self.assertRaisesRegex(ValueError,"proposal weights"):
                r.prepare(Path("/offline"),None)
            with self.assertRaisesRegex(ValueError,"published"):
                r.prepare(Path("/offline"),None,"0"*64)

    def test_existing_evidence(self):
        out = Path(__file__).with_suffix(".json")
        for path in (out,out.with_suffix(".rejected.json")):
            with patch.object(os.path,"lexists",side_effect=lambda p:p==path),patch.object(r,"snapshot") as snapshot:
                with self.assertRaisesRegex(ValueError,"fresh report"):
                    r.collect(Path("/offline"),self.pins,"check",out,None)
                snapshot.assert_not_called()

    def test_balance(self):
        self.assertEqual(r.ARMS,dict(plain=0,x4=0,draft=1,split=1))
        for phase in ("check","avx2"):
            self.assertEqual(list(r.schedule(phase)),[(0,j,a) for j,a in enumerate(ARMS)])
        self.assertEqual(list(r.schedule("time")),[(i,j,a) for i,seq in enumerate(ORDER,1)
                                                  for j,a in enumerate(seq)])
        twice = Counter({a:2 for a in ARMS})
        for column in zip(*ORDER):
            self.assertEqual(Counter(column),twice)
        self.assertEqual(Counter(edge for seq in ORDER for edge in zip(seq,seq[1:])),
                         Counter({edge:2 for edge in permutations(ARMS,2)}))

    def test_reports(self):
        for phase,raw in zip(("check","avx2","time"),(*self.refs,self.timing)):
            doc = r.validate(raw,self.pins,*(self.refs if phase=="time" else ()))
            s = doc["summary"]
            self.assertEqual(doc["phase"],phase)
            self.assertEqual((s["requests"],s["prompts"],s["evaluated"],s["outputs"]),(5,127,144,156))
            self.assertEqual(s["fp32"],0 if phase=="time" else 151936*156)
            self.assertIn(r.digest(raw).encode(),r.console(doc))
            self.assertEqual(len(doc["launches"]),32 if phase=="time" else 4)
            for entry,stats in zip(doc["launches"],s["launches"],strict=True):
                self.assertEqual([x["name"] for x in entry["rows"]],["warm",*TASKS,"reset"])
                for k in ("round","place","arm"):
                    self.assertEqual(stats[k],entry[k])
                if phase!="time":
                    self.assertIsNone(stats["metrics"])

    def test_elapsed(self):
        doc = json.loads(self.timing)
        for e,report in zip(doc["launches"],doc["summary"]["launches"],strict=True):
            expected = {}
            for name,row,count in zip(TASKS,e["rows"][1:-1],report["counts"][1:-1],strict=True):
                clock = row["clock"]
                first,*_,last = clock["arrivals_ns"]
                expected[name] = dict(wall_ns=clock["end_ns"]-clock["start_ns"],
                    ttft_ns=first-clock["start_ns"],decode_ns=last-first,
                    outputs=48,continuations=47,offered=row["draft_n"],accepted=row["draft_n_accepted"],
                    views=48-row["draft_n_accepted"],draft_us=count["draft_us"],verify_us=count["verify_us"])
            expected["total"] = {k:sum(expected[name][k] for name in TASKS) for k in expected["code"]}
            self.assertEqual(report["metrics"],expected)

    def test_bound_proofs(self):
        for refs in ((),self.refs[::-1],self.refs[:1]*2,(self.refs[0],self.refs[1]+b" ")):
            with self.assertRaises(ValueError):
                r.validate(self.timing,self.pins,*refs)
        for key in ("proof_sha256","fallback_sha256"):
            doc = json.loads(self.timing)
            doc[key] = "0"*64
            self.reject(doc)
        with self.assertRaises(ValueError):
            r.validate(self.refs[0]+b" ",self.pins)

    def test_relinked_invalid_proof(self):
        for i,key in enumerate(("proof_sha256","fallback_sha256")):
            proof = json.loads(self.refs[i])
            proof["launches"][0]["rows"][2]["tokens"].pop()
            refs = list(self.refs)
            refs[i] = r.encode(proof)
            doc = json.loads(self.timing)
            doc[key] = r.digest(refs[i])
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.validate(r.encode(doc),self.pins,*refs)

    def test_matching_cpu(self):
        # Each CPU has its own score-checked baseline. Time uses the automatic one.
        for i,key in enumerate(("proof_sha256","fallback_sha256")):
            earlier = json.loads(self.refs[i])
            for e in earlier["launches"]:
                reply = e["rows"][1]
                reply["text"] += " changed"
                reply["text_sha256"] = r.digest(reply["text"].encode())
            refs = list(self.refs)
            refs[i] = r.encode(earlier)
            r.validate(refs[i],self.pins)
            doc = json.loads(self.timing)
            doc[key] = r.digest(refs[i])
            if i:
                r.validate(r.encode(doc),self.pins,*refs)
            else:
                with self.assertRaises(ValueError):
                    r.validate(r.encode(doc),self.pins,*refs)

    def test_changed_answers(self):
        # Change every timed arm together. Keep delivered tokens and text
        # digests internally consistent to exercise the pinned references.
        for key in ("text","tokens","ids"):
            doc = json.loads(self.timing)
            for e in doc["launches"]:
                reply = e["rows"][1]
                if key=="text":
                    reply[key] += " extra"
                    reply["text_sha256"] = r.digest(reply[key].encode())
                else:
                    if key=="tokens":
                        index = e["trace"].index(f"llmcpu delivered {reply[key][0]}")
                        e["trace"][index] = f"llmcpu delivered {reply[key][0]+1}"
                    reply[key][0] += 1
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.analyze(doc,self.pins,*self.refs)

    def test_corruption(self):
        for mode in ("order","round","place","missing","overlap","clock","length","extra",
                     "controls","threads","cap","cache","affinity","exit","model","metrics"):
            with self.subTest(mode=mode):
                doc = json.loads(self.timing)
                launches = doc["launches"]
                e = next(x for x in launches if x["arm"]=="split")
                row = e["rows"][1]
                if mode=="order": launches.reverse()
                if mode=="round": e["round"] += 1
                if mode=="place": e["place"] = 5
                if mode=="missing": launches.pop()
                if mode=="overlap":
                    e["rows"][0]["clock"] = launches[0]["rows"][0]["clock"]
                if mode=="clock": row["clock"]["arrivals_ns"].reverse()
                if mode=="length": row["tokens"].pop()
                if mode=="extra": row["clock"]["arrivals_ns"].append(row["clock"]["end_ns"])
                if mode=="controls": e["controls"]["LLMCPU_Q4_TWO"] = "t0_2"
                if mode=="threads": e["flags"][e["flags"].index("-t")+1] = "6"
                if mode=="cap": e["flags"][e["flags"].index("--spec-draft-n-max")+1] = "2"
                if mode=="cache": row["cache_n"] = 1
                if mode=="affinity": e["affinity"] = [0,1,2]
                if mode=="exit": e["exit_status"] = 1
                if mode=="model": doc["config"]["draft"]["sha256"] = "f"*64
                if mode=="metrics": doc["summary"]["launches"][1]["metrics"]["total"]["wall_ns"] += 1
                self.reject(doc)

    def mock_launch(self,phase,arm,change=None,capture=False):
        """Intercept the same Popen boundary used by preflight, with no model or server."""
        m = r.config(self.pins,phase)
        root = Path("/offline")
        models = dict(target=root/"target.gguf",draft=root/"draft.gguf")
        called = []
        spec = arm in ("draft","split")
        expected = examples.launch(m,arm) if capture else None
        inherited = dict(LLMCPU_PROFILE="1",LLMCPU_Q4_GEMV4="0",LLMCPU_Q4_TWO="t0_2",
                         LLMCPU_AVX512="0",LLMCPU_TEST_SLOT_LOGITS="1",GGML_NATIVE="1")

        @contextmanager
        def running(target,backend,threads,ctx,**options):
            called.append(arm)
            self.assertEqual((target,backend,threads,ctx),(models["target"],"cpu",3,2048))
            self.assertEqual([options[k] for k in ("weights","mask","batch_threads","batch_mask")],
                             ["mapped","0x15",3,"0x15"])
            self.assertEqual(options.get("draft_model"),models["draft"] if spec else None)
            self.assertEqual(options.get("draft_tokens"),1 if spec else None)
            self.assertTrue(options["record_ids"] and options["one_shot"] and options["bench"])
            self.assertEqual(options["ubatch_size"],512)
            for k in ("LLMCPU_PROFILE","GGML_NATIVE"):
                self.assertNotIn(k,os.environ)
            self.assertEqual([os.environ[k] for k in ("LLMCPU_STABLE","LLMCPU_GREEDY","LLMCPU_STARTUP_PROBE")],
                             ["15","1","1"])
            for k,enabled,value in (("LLMCPU_Q4_GEMV4",arm!="plain","1"),
                                    ("LLMCPU_Q4_TWO",arm=="split","split"),
                                    ("LLMCPU_AVX512",phase=="avx2","0"),
                                    ("LLMCPU_VNNI",phase=="avx2","0"),
                                    ("LLMCPU_TEST_SLOT_LOGITS",phase!="time","1")):
                self.assertEqual(os.environ.get(k),value if enabled else None)
            contract = r.trace.contract(m,arm)
            env = dict(contract["controls"],LLAMA_API_KEY="local-only")
            flags = list(contract["flags"])
            flags[flags.index("--port")+1] = "34567"
            if spec:
                flags[flags.index("--spec-draft-model")+1] = str(models["draft"])
            cmd = [str(root/r.BINARY),"-m",str(target),*flags]
            if change=="env": env["LLMCPU_PROFILE"] = "1"
            if change=="port": cmd[cmd.index("--port")+1] = "0"
            if change=="model": cmd[cmd.index("--spec-draft-model")+1] = str(target)
            if change=="flags": cmd.append("--mlock")
            if change=="binary": cmd[0] += "-profile"
            process = r.sp.Popen(cmd,env=env)
            self.assertTrue(capture)
            props = dict(total_slots=1,model_path=target,default_generation_settings={"n_ctx":2048})
            evidence = expected["kernels"]+expected["trace"]
            if change=="gpu": evidence.append("offloaded 3 layers")
            yield SimpleNamespace(pid=process.pid,binary=root/r.BINARY,weights="mapped",ubatch_size=512,
                                  checkpoints_disabled=True,evidence=evidence,
                                  json={"/props":props,"/slots":[expected["slot"]]}.__getitem__)

        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,inherited))
            popen = stack.enter_context(patch.object(r.sp,"Popen",return_value=SimpleNamespace(pid=37,returncode=0)))
            if capture:
                stack.enter_context(patch.object(Path,"samefile",return_value=True))
                stack.enter_context(patch.object(os,"sched_getaffinity",return_value={0,2,4}))
                requests = stack.enter_context(patch.object(r.trace,"request",side_effect=expected["rows"]))
            result = r.launch(root,SimpleNamespace(running=running),models,m,arm,dry=not capture)
            self.assertEqual(result,expected)
            if capture:
                self.assertEqual([call.args[2:] for call in requests.call_args_list],
                                 [(row["name"],phase=="time") for row in expected["rows"]])
            self.assertEqual(popen.call_count,int(capture))
            self.assertEqual({k:os.environ[k] for k in inherited},inherited)
        self.assertEqual(called,[arm])

    def test_launcher(self):
        for phase in ("check","avx2","time"):
            for arm in ARMS:
                with self.subTest(phase=phase,arm=arm):
                    self.mock_launch(phase,arm)
        for phase,arm in (("check","plain"),("avx2","draft"),("time","split")):
            self.mock_launch(phase,arm,capture=True)
        with self.assertRaisesRegex(ValueError,"GPU"):
            self.mock_launch("check","split","gpu",capture=True)
        for change in ("env","port","model","flags","binary"):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.mock_launch("check","split",change)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    args,rest = parser.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[__file__,*rest])
