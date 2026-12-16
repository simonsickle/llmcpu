"""Model-free tests for replaying full and partial chat command results."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import unittest

import chat as c

PINS = (c.PARENT/"launch.sha256").read_bytes()


def fixture(alias="qwen3-4b",words=c.ANSWERS,reason="eos"):
    doc = c.document(alias,PINS)
    for arm in c.ARMS:
        slot = dict(alias=alias,model=c.MODELS[alias][0],id=0,total=1,context=2048,width=256,
                    ubatch=256,weights="mapped",client_cpus=[0,2,4],server_cpus=[0,2,4],
                    batch=dict(threads=3,mask="0x15"))
        http,lines = [],[]
        def record(route,body,reply):
            http.append(dict(route=route,method="POST",request=json.dumps(body),reply=json.dumps(reply)))
        for i,((key,prompt),word) in enumerate(zip(c.questions(),words,strict=True)):
            text = "<user>"+prompt+"<assistant>"
            record("/apply-template",dict(messages=[dict(role="user",content=prompt)],reasoning_effort="none"),
                   dict(prompt=text))
            ids = [1,2,3] if i==2 else [9]*715+[7 if i==1 else 6]
            record("/tokenize",dict(content=text,add_special=True,parse_special=True),dict(tokens=ids))
            n = 16 if reason=="limit" else 2
            cached = (640 if arm=="partial" else 512) if i==1 else 0
            payload = dict(id_slot=0,prompt=ids,n_predict=16,seed=1,temperature=0,cache_prompt=i>0,ignore_eos=False)
            timings = dict(prompt_n=len(ids)-cached,predicted_n=n,cache_n=cached)
            settings = dict(temperature=0,n_predict=16,ignore_eos=False,backend_sampling=False)
            record("/completion",payload,dict(id_slot=0,index=0,stop=True,truncated=False,stop_type=reason,
                   content=word,tokens_predicted=n,timings=timings,generation_settings=settings,tokens=[]))
            lines.append(dict(id=key,response=word,stop=reason,prompt_tokens=len(ids),generated_tokens=n))
        argv = c.base.command(alias,"reuse")
        if arm=="partial":
            argv.append("--partial-prefix")
        obs = dict(argv=argv,server_exit=[0],slots=[slot],http=http)
        doc["runs"].append(dict(exit=0,stderr="",stdout=c.base.encode(lines),observer=obs))
    doc["summary"] = None
    doc["summary"] = c.analyze(doc,PINS)
    return doc


class Chat(unittest.TestCase):
    def test_questions(self):
        before = c.base.questions()
        after = c.questions()
        self.assertEqual(before[2],after[2])
        self.assertEqual(after[0][1],after[3][1])
        for i in (0,1,3):
            prompt = after[i][1]
            self.assertIn("Amina East;Paris;",prompt)
            self.assertIn("Clara East;Vancouver;",prompt)
            self.assertNotIn("Willem West;",prompt)
            self.assertEqual(before[i][1].count("\n"),prompt.count("\n")+2)

    def test_cuts(self):
        for a,b,n,cut in [(95,96,90,0),(96,96,32,32),(726,725,715,640),(726,725,639,608),
                          (769,770,730,512),(768,768,768,704),(512,512,512,448)]:
            first = [1]*a
            second = [1]*n+[2]*(b-n)
            self.assertEqual(c.credit(first,second),cut)
            self.assertEqual(c.credit(second,first),cut)

    def test_both_models(self):
        for model in c.MODELS:
            doc = fixture(model)
            self.assertEqual(c.validate(c.encode(doc),PINS),doc)
            s = doc["summary"]
            self.assertEqual(s["generated"],[2]*4)
            self.assertEqual(s["cached"],dict(blocks=[0,512,0,0],partial=[0,640,0,0]))
            self.assertEqual(s["verdict"],"pass")
            self.assertIn(b"PASS ",c.console(doc))

    def test_incorrect_and_clipped(self):
        for doc in [fixture(words=("Paris","Berlin","4","Paris")),fixture(reason="limit")]:
            self.assertEqual(c.validate(c.encode(doc),PINS)["summary"]["verdict"],"reject")
            self.assertIn(b"REJECT ",c.console(doc))

    def test_excess_and_missing_credit(self):
        for index,n in ((0,32),(1,512),(1,672),(2,32),(3,512)):
            doc = fixture()
            exchange = doc["runs"][1]["observer"]["http"][3*index+2]
            reply = json.loads(exchange["reply"])
            t = reply["timings"]
            t["prompt_n"] += t["cache_n"]-n
            t["cache_n"] = n
            exchange["reply"] = json.dumps(reply)
            with self.assertRaisesRegex(ValueError,"Cache credit"):
                c.validate(c.encode(doc),PINS)

    def test_changed_clara(self):
        doc = fixture()
        doc["runs"][1] = fixture(words=("Paris","Berlin","4","Paris"))["runs"][1]
        with self.assertRaisesRegex(ValueError,"Different prompts"):
            c.validate(c.encode(doc),PINS)

    def test_command_and_source(self):
        for bad in ("argv","batch","summary","stdout","driver"):
            doc = fixture()
            rec = doc["runs"][1]
            if bad=="argv":
                rec["observer"]["argv"].pop()
            elif bad=="batch":
                rec["observer"]["slots"][0]["batch"]["threads"] = 2
            elif bad=="summary":
                doc["summary"]["expected"][2] = False
            elif bad=="stdout":
                rec["stdout"] += "\n"
            else:
                doc["driver"] = "0"*64
            with self.assertRaises(ValueError):
                c.validate(c.encode(doc),PINS)
        with self.assertRaises(ValueError):
            c.validate(c.encode(fixture()),PINS+b"\n")


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
