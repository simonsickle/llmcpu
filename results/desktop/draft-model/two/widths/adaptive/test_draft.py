"""Offline checks for the adaptive Qwen3 launch protocol and timing evidence."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager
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
ARMS = ("direct","one","quad","adaptive")
TASKS = ("advice","python","records","translation")
WORDS = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
ORDER = tuple(tuple(ARMS["ABCD".index(c)] for c in word) for word in WORDS)


def fixture(pins,phase="check",proof=None,fallback=None):
    """Build the same synthetic diagnostic or timing document used by the collector."""
    if phase=="time" and proof is fallback is None:
        proof,fallback = (r.encode(fixture(pins,k)) for k in ("check","avx2"))
    m = r.config(pins,phase)
    doc = dict(phase=phase,config=m,proof_sha256=r.digest(proof) if proof else None,
               fallback_sha256=r.digest(fallback) if fallback else None,launches=[],summary={})
    for i,(n,place,arm) in enumerate(r.schedule(phase)):
        launch = examples.launch(m,arm,n,place,(i+1)*10**9)
        # Vary first-token, generation and completion intervals independently.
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
        cls.time = r.encode(fixture(cls.pins,"time",*cls.refs))

    def test_launch_manifest(self):
        files = r.table(self.pins)
        self.assertEqual(len(files),363)
        server = files[r.BINARY]
        self.assertEqual(self.pins,r.make_pins(PINS.parent,server))
        self.assertEqual(r.identity(self.pins)["source_sha256"],r.SOURCE)
        self.assertEqual(r.identity(self.pins)["server_sha256"],server)
        self.assertEqual(set(r.FILES),{"driver/draft.py","driver/trace.py"})
        for key in (*r.FILES,*r.BEFORE,"scripts/local.py","extra"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.identity(r.ledger(files|{key:"0"*64}))
        with self.assertRaises(ValueError):
            r.identity(self.pins+self.pins.splitlines(keepends=True)[-1])
        with self.assertRaises(ValueError):
            r.make_pins(PINS.parent,"not a digest")
        with self.assertRaises(ValueError):
            r.identity(r.ledger({k:v for k,v in files.items() if k!=r.BINARY}))
        # A fresh executable requires new diagnostics.
        new = r.make_pins(PINS.parent,r.digest(server.encode()))
        for raw in (*self.refs,self.time):
            with self.assertRaises(ValueError):
                r.validate(raw,new,*self.refs if raw==self.time else ())

    def test_changed_files(self):
        server = r.identity(self.pins)["server_sha256"]
        read = Path.read_bytes
        paths = [PINS.parent/(k+".sha256") for k in ("parent","source","after")]
        for path in (*paths,*r.FILES.values()):
            def changed(key):
                return read(key)+(b" " if key==path else b"")
            with self.subTest(path=path),patch.object(Path,"read_bytes",changed),self.assertRaises(ValueError):
                r.make_pins(PINS.parent,server)

    def test_fresh_output(self):
        out = Path(__file__).with_suffix(".json")
        for path in (out,out.with_suffix(".rejected.json")):
            with patch.object(os.path,"lexists",side_effect=lambda p:p==path),patch.object(r.base,"snapshot") as snap:
                with self.assertRaisesRegex(ValueError,"fresh report"):
                    r.collect(Path("/offline"),self.pins,"check",out,None)
                snap.assert_not_called()

    def test_schedule(self):
        self.assertEqual(r.ARMS,dict(direct=0,one=1,quad=3,adaptive=3))
        for phase in ("check","avx2"):
            self.assertEqual(r.schedule(phase),[(0,j,a) for j,a in enumerate(ARMS)])
        self.assertEqual(r.schedule("time"),[(i,j,a) for i,order in enumerate(ORDER,1) for j,a in enumerate(order)])
        edges = Counter((x,y) for row in ORDER for x,y in zip(row,row[1:]))
        self.assertEqual(edges,Counter({edge:2 for edge in permutations(ARMS,2)}))
        for column in zip(*ORDER):
            self.assertEqual(Counter(column),Counter({a:2 for a in ARMS}))
        for left,right in permutations(ARMS,2):
            self.assertEqual(sum(row.index(left)<row.index(right) for row in ORDER),4)
        for col in zip(*(r.names(n)[1:-1] for n in range(1,9))):
            self.assertEqual(Counter(col),Counter({k:2 for k in TASKS}))

    def test_natural_lengths(self):
        for phase,raw in zip(("check","avx2","time"),(*self.refs,self.time),strict=True):
            doc = r.validate(raw,self.pins,*(self.refs if phase=="time" else ()))
            s = doc["summary"]
            first = doc["launches"][0]["rows"]
            n = sum(len(row["tokens"]) for row in first)
            self.assertEqual((s["requests"],s["outputs"],s["evaluated"]),(6,n,n-4))
            self.assertLess(s["evaluated"],4*96)
            self.assertEqual(s["prompts"],sum(len(row["ids"]) for row in first))
            self.assertEqual(s["fp32"],0 if phase=="time" else 151936*n)
            self.assertIn(r.digest(raw).encode(),r.console(doc))
            self.assertEqual(len(doc["launches"]),32 if phase=="time" else 4)
            for e,stats in zip(doc["launches"],s["launches"],strict=True):
                shift = (e["round"]-1)%4 if e["round"] else 0
                self.assertEqual([x["name"] for x in e["rows"]],["warm",*TASKS[shift:],*TASKS[:shift],"reset"])
                self.assertEqual(stats["counts"][0]["decisions"],stats["counts"][-1]["decisions"])
                if phase!="time":
                    self.assertIsNone(stats["metrics"])
                if e["arm"]=="adaptive":
                    self.assertEqual({d[0] for c in stats["counts"][1:-1] for d in c["decisions"]},{1,3})

    def test_elapsed(self):
        doc = json.loads(self.time)
        for e,s in zip(doc["launches"],doc["summary"]["launches"],strict=True):
            expected = {}
            for row,c in zip(e["rows"][1:-1],s["counts"][1:-1],strict=True):
                clock = row["clock"]
                first,*_,last = clock["arrivals_ns"]
                n = len(row["tokens"])
                expected[row["name"]] = dict(wall_ns=clock["end_ns"]-clock["start_ns"],
                    ttft_ns=first-clock["start_ns"],decode_ns=last-first,outputs=n,continuations=n-1,
                    offered=row["draft_n"],accepted=row["draft_n_accepted"],
                    four=sum(w==3 for w,*_ in c["decisions"]),matched_eog=sum(v[-1] for v in c["decisions"]),
                    views=n-row["draft_n_accepted"]+c["bonuses"],bonuses=c["bonuses"],
                    draft_us=c["draft_us"],verify_us=c["verify_us"])
            expected["total"] = {k:sum(expected[t][k] for t in TASKS) for k in expected["python"]}
            self.assertEqual(s["metrics"],expected)

    def test_fresh_questions(self):
        """Exercise the shared request helper without reusing prior chat text."""
        m = r.config(self.pins,"check")
        for row in examples.launch(m,"adaptive")["rows"]:
            name = row["name"]
            question = r.QUESTIONS[name]
            chat = dict(messages=[dict(role="user",content=question)],reasoning_effort="none")
            rendered = "<|im_start|>user\n"+question+"<|im_end|>\n<|im_start|>assistant\n"
            def endpoint(path,data):
                if path=="/apply-template":
                    self.assertEqual(data,chat)
                    return dict(prompt=rendered)
                self.assertEqual(path,"/tokenize")
                self.assertEqual(data,dict(content=rendered,add_special=True,parse_special=True))
                return dict(tokens=row["ids"])
            def stream(client,path,data):
                self.assertEqual(path,"/completion")
                self.assertEqual(data,dict(id_slot=0,prompt=row["ids"],n_predict=row["cap"],seed=1,
                                           temperature=0,cache_prompt=False,ignore_eos=False,return_tokens=True))
                for token in row["tokens"]:
                    yield 0,dict(index=0,id_slot=0,tokens=[token],content="",stop=False)
                yield 0,dict(index=0,id_slot=0,tokens=[],content=row["text"],stop=True,truncated=False,
                    stop_type=row["stop"],generation_settings=dict(temperature=0,seed=1,backend_sampling=False,
                    n_predict=row["cap"],ignore_eos=False),timings={key:row[key] for key in
                    ("prompt_n","cache_n","predicted_n","draft_n","draft_n_accepted")})
            local = SimpleNamespace(events=stream,user_turn=lambda _,text:[dict(role="user",content=text)],
                                    chat_template=lambda _,turn,think:dict(messages=turn,reasoning_effort="none"))
            observed = r.trace.request(local,SimpleNamespace(json=endpoint),name,False)
            self.assertEqual(observed,row)

    def test_bound_proofs(self):
        for refs in ((),self.refs[::-1],self.refs[:1]*2,(self.refs[0],self.refs[1]+b" ")):
            with self.assertRaises(ValueError):
                r.validate(self.time,self.pins,*refs)
        # Even updated hashes cannot rescue a corrupt adaptive diagnostic.
        for i,key in enumerate(("proof_sha256","fallback_sha256")):
            a = json.loads(self.refs[i])
            trace = a["launches"][-1]["trace"]
            j = next(j for j,v in enumerate(trace) if v.startswith("llmcpu simple adapt "))
            trace[j] = "llmcpu simple adapt 3 3 3"
            refs = list(self.refs)
            refs[i] = r.encode(a)
            doc = json.loads(self.time)
            doc[key] = r.digest(refs[i])
            with self.assertRaises(ValueError):
                r.validate(r.encode(doc),self.pins,*refs)

    def test_matching_cpu(self):
        # The clocks use the automatic CPU path. Its own check must match.
        for i,key in enumerate(("proof_sha256","fallback_sha256")):
            a = json.loads(self.refs[i])
            for run in a["launches"]:
                row = run["rows"][1]
                row["text"] += " changed"
                row["text_sha256"] = r.digest(row["text"].encode())
            refs = list(self.refs)
            refs[i] = r.encode(a)
            r.validate(refs[i],self.pins)
            doc = json.loads(self.time)
            doc[key] = r.digest(refs[i])
            if i:
                r.validate(r.encode(doc),self.pins,*refs)
            else:
                with self.assertRaises(ValueError):
                    r.validate(r.encode(doc),self.pins,*refs)

    def test_corruption(self):
        for mode in ("order","round","rotation","place","missing","overlap","clock","length","controls","toggle",
                     "adaptive","hist","cap","cache","model","metrics","four","bonuses","evaluated","matched_eog"):
            doc = json.loads(self.time)
            launches = doc["launches"]
            e = next(x for x in launches if x["arm"]=="adaptive")
            row = e["rows"][1]
            if mode=="order": launches.reverse()
            if mode=="round": e["round"]+=1
            if mode=="rotation": e["rows"][1:5]=e["rows"][2:5]+[row]
            if mode=="place": e["place"]=5
            if mode=="missing": launches.pop()
            if mode=="overlap": e["rows"][0]["clock"]=launches[0]["rows"][0]["clock"]
            if mode=="clock": row["clock"]["arrivals_ns"].reverse()
            if mode=="length": row["tokens"].pop()
            if mode=="controls": e["controls"]["LLMCPU_Q4_TWO"]="t0_2"
            if mode=="toggle": del e["controls"]["LLMCPU_Q4_FOUR"]
            if mode=="adaptive": del e["controls"]["LLMCPU_SIMPLE_ADAPT"]
            if mode=="hist": e["trace"].remove("llmcpu simple adapt 0 0 1")
            if mode=="cap": e["flags"][e["flags"].index("--spec-draft-n-max")+1]="2"
            if mode=="cache": row["cache_n"]=1
            if mode=="model": doc["config"]["draft"]["sha256"]="a"*64
            if mode in ("four","matched_eog","bonuses"): doc["summary"]["launches"][2]["metrics"]["total"][mode]+=1
            if mode=="metrics": doc["summary"]["launches"][1]["metrics"]["total"]["wall_ns"]+=1
            if mode=="evaluated": doc["summary"]["evaluated"]=4*96
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                r.validate(r.encode(doc),self.pins,*self.refs)

    def mock_launch(self,phase,arm,round_id=0,change=None):
        """Capture calls at the private server boundary with no socket or model."""
        m=r.config(self.pins,phase)
        root=Path("/offline")
        models=dict(target=root/"target.gguf",draft=root/"draft.gguf")
        spec=arm!="direct"
        expected=examples.launch(m,arm,round_id)
        inherited=dict(LLMCPU_PROFILE="1",LLMCPU_Q4_GEMV4="0",LLMCPU_Q4_TWO="t0_2",LLMCPU_Q4_FOUR="1",
                       LLMCPU_SIMPLE_ADAPT="1",
                       LLMCPU_AVX512="0",LLMCPU_TEST_SLOT_LOGITS="1",LLMCPU_SIMPLE_PAIR="1",GGML_NATIVE="1")

        @contextmanager
        def running(target,backend,threads,ctx,**options):
            self.assertEqual((target,backend,threads,ctx),(models["target"],"cpu",3,2048))
            self.assertEqual([options[k] for k in ("weights","mask","batch_threads","batch_mask")],
                             ["mapped","0x15",3,"0x15"])
            self.assertEqual(options.get("draft_model"),models["draft"] if spec else None)
            self.assertEqual(options.get("draft_tokens"),r.ARMS[arm] if spec else None)
            self.assertTrue(options["record_ids"] and options["one_shot"] and options["bench"])
            self.assertEqual(options["ubatch_size"],512)
            self.assertNotIn("LLMCPU_PROFILE",os.environ)
            self.assertNotIn("GGML_NATIVE",os.environ)
            for k,enabled,value in (("LLMCPU_Q4_GEMV4",True,"1"),("LLMCPU_Q4_TWO",spec,"split"),
                                    ("LLMCPU_Q4_FOUR",arm in ("quad","adaptive"),"1"),
                                    ("LLMCPU_SIMPLE_ADAPT",arm=="adaptive","1"),("LLMCPU_SIMPLE_PAIR",False,"1"),
                                    ("LLMCPU_AVX512",phase=="avx2","0"),
                                    ("LLMCPU_VNNI",phase=="avx2","0"),("LLMCPU_TEST_SLOT_LOGITS",phase!="time","1")):
                self.assertEqual(os.environ.get(k),value if enabled else None)
            contract=r.trace.contract(m,arm)
            env=dict(contract["controls"],LLAMA_API_KEY="local-only")
            flags=list(contract["flags"])
            flags[flags.index("--port")+1]="34567"
            if spec:
                flags[flags.index("--spec-draft-model")+1]=str(models["draft"])
            cmd=[str(root/r.BINARY),"-m",str(target),*flags]
            if change=="env": env["LLMCPU_PROFILE"]="1"
            if change=="adaptive": env.pop("LLMCPU_SIMPLE_ADAPT")
            if change=="port": cmd[cmd.index("--port")+1]="0"
            if change=="model": cmd[cmd.index("--spec-draft-model")+1]=str(target)
            if change=="flags": cmd.append("--mlock")
            if change=="binary": cmd[0]+="-profile"
            process=r.base.sp.Popen(cmd,env=env)
            evidence=expected["kernels"]+expected["trace"]
            if change=="gpu": evidence.append("offloaded 3 layers")
            props=dict(total_slots=1,model_path=target,default_generation_settings={"n_ctx":2048})
            yield SimpleNamespace(pid=process.pid,binary=root/r.BINARY,weights="mapped",ubatch_size=512,
                                  checkpoints_disabled=True,evidence=evidence,
                                  json={"/props":props,"/slots":[expected["slot"]]}.__getitem__)

        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,inherited))
            stack.enter_context(patch.object(r.base.sp,"Popen",return_value=SimpleNamespace(pid=37,returncode=0)))
            stack.enter_context(patch.object(Path,"samefile",return_value=True))
            stack.enter_context(patch.object(os,"sched_getaffinity",return_value={0,2,4}))
            req=stack.enter_context(patch.object(r.trace,"request",side_effect=expected["rows"]))
            observed=r.launch(root,SimpleNamespace(running=running),models,m,arm,round_id)
            self.assertEqual(observed,expected)
            self.assertEqual([v.args[2:] for v in req.call_args_list],
                             [(row["name"],phase=="time") for row in expected["rows"]])
            self.assertEqual({k:os.environ[k] for k in inherited},inherited)
        self.assertIs(r.base.QUESTIONS,r.QUESTIONS)

    def test_launcher(self):
        for phase in ("check","avx2","time"):
            for arm in ARMS:
                for n in ((1,2,3,4,8) if phase=="time" else (0,)):
                    with self.subTest(phase=phase,arm=arm,round=n):
                        self.mock_launch(phase,arm,n)
        for change in ("env","port","model","flags","binary","gpu","adaptive"):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.mock_launch("check","adaptive",change=change)
            self.assertIs(r.base.QUESTIONS,r.QUESTIONS)


if __name__=="__main__":
    parser=ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    args,rest=parser.parse_known_args()
    PINS=args.pins
    unittest.main(argv=[__file__,*rest])
