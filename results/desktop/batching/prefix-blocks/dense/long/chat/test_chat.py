"""Model-free checks for the 4,096-position chat command and observer records."""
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
        slot = dict(alias=alias,model=c.MODELS[alias][0],id=0,total=1,context=4096,width=256,ubatch=256,
                    weights="mapped",client_cpus=[0,2,4],server_cpus=[0,2,4],batch=dict(threads=3,mask="0x15"))
        http,lines = [],[]
        def record(route,body,reply):
            http.append(dict(route=route,method="POST",request=json.dumps(body),reply=json.dumps(reply)))
        for i,((key,prompt),word) in enumerate(zip(c.questions(PINS),words,strict=True)):
            text = "<user>"+prompt+"<assistant>"
            record("/apply-template",dict(messages=[dict(role="user",content=prompt)],reasoning_effort="none"),
                   dict(prompt=text))
            ids = [9]*2112+[i+1]
            record("/tokenize",dict(content=text,add_special=True,parse_special=True),dict(tokens=ids))
            n = 16 if reason=="limit" else 2
            reuse = arm=="reuse" and i>0
            cached = 2048 if reuse else 0
            payload = dict(id_slot=0,prompt=ids,n_predict=16,seed=1,temperature=0,cache_prompt=reuse,ignore_eos=False)
            timings = dict(prompt_n=len(ids)-cached,predicted_n=n,cache_n=cached)
            settings = dict(temperature=0,n_predict=16,ignore_eos=False,backend_sampling=False)
            record("/completion",payload,dict(id_slot=0,index=0,stop=True,truncated=False,stop_type=reason,
                   content=word,tokens_predicted=n,timings=timings,generation_settings=settings,tokens=[]))
            lines.append(dict(id=key,response=word,stop=reason,prompt_tokens=len(ids),generated_tokens=n))
        use = c.tuned(alias,arm)
        obs = dict(argv=c.command(alias,arm),server_exit=[0],slots=[slot],http=http,
                   attention=sorted(c.p.FEATURES.values()) if use else [])
        doc["runs"].append(dict(exit=0,stderr=c.status(alias,arm),stdout=c.base.encode(lines),observer=obs))
    doc["summary"] = None
    doc["summary"] = c.analyze(doc,PINS)
    return doc


class Chat(unittest.TestCase):
    def test_questions(self):
        items = c.questions(PINS)
        self.assertEqual([key for key,_ in items],["Amina","Willem","Clara"])
        prefixes = {s.split("\n\n")[0] for _,s in items}
        self.assertEqual(len(prefixes),1)
        directory = prefixes.pop().splitlines()
        self.assertEqual(len(directory),146)
        self.assertIn("Amina East;Paris;Acorn;R110",directory)
        self.assertTrue(any(r.startswith("Willem Hill;") and r.endswith(";R201") for r in directory))
        self.assertTrue(any(r.startswith("Clara Lake;") and ";Kite;" in r for r in directory))
        self.assertTrue(all(s.endswith("?") for _,s in items))

    def test_both_models(self):
        for alias in c.MODELS:
            doc = fixture(alias)
            self.assertEqual(c.validate(c.encode(doc),PINS),doc)
            s = doc["summary"]
            self.assertEqual(s["generated"],[2]*3)
            self.assertEqual(s["cached"],dict(recompute=[0,0,0],reuse=[0,2048,2048]))
            self.assertEqual(s["expected"],[True]*3)
            self.assertTrue(s["natural"])
            self.assertEqual(len(s["attention"]),6 if alias=="qwen3-4b" else 0)
            self.assertEqual("--tuned-ops" in doc["runs"][1]["observer"]["argv"],alias=="qwen3-4b")
            self.assertIn(b"PASS parity ",c.console(doc))

    def test_incorrect_and_clipped(self):
        wrong = fixture(words=("Paris","R207","Kite"))
        self.assertEqual(c.validate(c.encode(wrong),PINS)["summary"]["expected"],[True,False,True])
        self.assertIn(b"2/3 exact fields",c.console(wrong))
        clipped = fixture(reason="limit")
        self.assertFalse(c.validate(c.encode(clipped),PINS)["summary"]["natural"])
        self.assertIn(b"0/3 EOS",c.console(clipped))

    def test_credit(self):
        for arm,index,n in ((0,1,2048),(1,0,2048),(1,1,0),(1,2,2080),(1,2,1792)):
            doc = fixture()
            exchange = doc["runs"][arm]["observer"]["http"][3*index+2]
            reply = json.loads(exchange["reply"])
            t = reply["timings"]
            t["prompt_n"] += t["cache_n"]-n
            t["cache_n"] = n
            exchange["reply"] = json.dumps(reply)
            with self.assertRaisesRegex(ValueError,"Cache credit"):
                c.validate(c.encode(doc),PINS)

    def test_changed_field(self):
        doc = fixture()
        doc["runs"][1] = fixture(words=("Paris","R201","Willow"))["runs"][1]
        with self.assertRaisesRegex(ValueError,"Different prompts"):
            c.validate(c.encode(doc),PINS)

    def test_command_and_source(self):
        for bad in ("argv","batch","summary","stdout","driver","stderr","slots","attention","request","mode"):
            doc = fixture()
            rec = doc["runs"][1]
            obs = rec["observer"]
            if bad=="argv":
                obs["argv"].pop()
            elif bad=="batch":
                obs["slots"][0]["batch"]["threads"] = 2
            elif bad=="slots":
                obs["slots"][0]["context"] = 2048
            elif bad=="summary":
                doc["summary"]["expected"][2] = False
            elif bad=="stdout":
                rec["stdout"] += "\n"
            elif bad=="stderr":
                rec["stderr"] = ""
            elif bad=="attention":
                obs["attention"].pop()
            elif bad=="request":
                obs["http"][2]["request"] = obs["http"][5]["request"]
            elif bad=="mode":
                doc["runs"][0]["observer"]["attention"] = obs["attention"]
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
