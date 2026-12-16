"""Offline fixture tests for observing and replaying the unmodified chat command."""
from http.client import HTTPConnection
from io import BytesIO
import json
import sys
import unittest

import check as c
import observe

H="a"*64
PINS=c.ledger({k:H for k in [c.CLI,c.SERVER,"scripts/local.py","scripts/cpu_cache.py",
                           "scripts/fetch_desktop.py","scripts/weight_cache.py","src/desktop/slots.hpp",
                           "src/desktop/slot_context.inc","src/desktop/prefix_blocks.cmake",
                           "tests/test_prefix_blocks.py"]})


class Sender:
    def _send_request(self,*args,**kwargs):
        pass  # Exercise HTTPConnection.request without opening a socket.


class Client:
    def request(self,route,data):
        HTTPConnection.request(Sender(),"POST",route,json.dumps(data).encode(),{"ignored":"value"})
        return BytesIO(b'{"answer": 123}\n')

    def json(self,route,data):
        return json.load(self.request(route,data))


def fixture(alias="qwen3-4b"):
    doc=dict(inputs=c.identity(alias,PINS,H),runs=[],
             stdin=c.encode(dict(id=k,prompt=p) for k,p in c.questions()))
    for mode in c.ORDER:
        info=dict(alias=alias,model=c.MODELS[alias][0],id=0,total=1,context=2048,width=256,
                  ubatch=256,weights="mapped",client_cpus=[0,2,4],server_cpus=[0,2,4],
                  batch=dict(threads=3,mask="0x15"))
        http,rows=[],[]
        def record(route,data,result):
            http.append(dict(route=route,method="POST",request=json.dumps(data),reply=json.dumps(result)))
        for i, ((key,prompt),word) in enumerate(zip(c.questions(),("Paris","Vancouver","4","Paris"),strict=True)):
            text="<user>"+prompt+"<assistant>"
            record("/apply-template",dict(messages=[dict(role="user",content=prompt)],reasoning_effort="none"),
                   dict(prompt=text))
            ids=[1,2,3] if i==2 else [4]*519+[6 if i==1 else 5]
            record("/tokenize",dict(content=text,add_special=True,parse_special=True),dict(tokens=ids))
            credit=512 if mode=="reuse" and i==1 else 0
            payload=dict(id_slot=0,prompt=ids,n_predict=c.STEPS,seed=1,temperature=0,
                         cache_prompt=mode=="reuse" and i>0,ignore_eos=False)
            timings=dict(prompt_n=len(ids)-credit,predicted_n=2,cache_n=credit)
            g=dict(temperature=0,n_predict=c.STEPS,ignore_eos=False,backend_sampling=False)
            record("/completion",payload,dict(id_slot=0,index=0,stop=True,truncated=False,stop_type="eos",
                   content=word,tokens_predicted=2,timings=timings,generation_settings=g,tokens=[]))
            rows.append(dict(id=key,response=word,stop="eos",prompt_tokens=len(ids),generated_tokens=2))
        obs=dict(argv=c.command(alias,mode),server_exit=[0],slots=[info],http=http)
        doc["runs"].append(dict(exit=0,stderr="",stdout=c.encode(rows),observer=obs))
    return doc


class Chat(unittest.TestCase):
    def test_observer(self):
        report={"http":[]}
        saved=sys.getprofile()
        try:
            sys.setprofile(observe.observe(report))
            client=Client()
            client.json("/health",{})
            result=client.json("/completion",{"prompt":[11,12]})
        finally:
            sys.setprofile(saved)
        self.assertEqual(result,{"answer":123})
        self.assertEqual(report["http"],[dict(route="/completion",method="POST",
                         request='{"prompt": [11, 12]}',reply='{"answer": 123}\n')])

    def test_final_token(self):
        for n,blocks in [(255,0),(256,0),(257,1),(512,1),(513,2)]:
            self.assertEqual(c.credit([3]*n,[3]*700),256*blocks)
            self.assertEqual(c.credit([3]*700,[3]*n),256*blocks)
        self.assertEqual(c.credit([3]*300+[4]*300,[3]*600),256)

    def test_valid(self):
        for model in c.MODELS:
            result=c.validate(fixture(model),PINS,H)
            self.assertEqual(result["credits"],[0,512,0,0])
            self.assertEqual(result["expected"],[True]*4)

    def test_credit(self):
        for i,fake in [(1,256),(2,512),(3,512)]:
            doc=fixture()
            rec=doc["runs"][1]["observer"]["http"][3*i+2]
            body=json.loads(rec["reply"])
            body["timings"]["cache_n"]=fake
            rec["reply"]=json.dumps(body)
            with self.assertRaisesRegex(ValueError,"Cache credit"):
                c.validate(doc,PINS,H)

    def test_response(self):
        doc=fixture()
        doc["runs"][0]["stdout"]+=" "
        with self.assertRaisesRegex(ValueError,"Output bytes"):
            c.validate(doc,PINS,H)

    def test_tokens(self):
        doc=fixture()
        rec=doc["runs"][1]["observer"]["http"][4]
        rec["reply"]=rec["reply"].replace("4, 4,","4, 5,",1)
        with self.assertRaisesRegex(ValueError,"completion request"):
            c.validate(doc,PINS,H)

    def test_flags(self):
        doc=fixture()
        doc["runs"][1]["observer"]["argv"].append("--raw")
        with self.assertRaisesRegex(ValueError,"Wrong CLI"):
            c.validate(doc,PINS,H)

    def test_model(self):
        doc=fixture()
        doc["inputs"]["model_bytes"]+=1
        with self.assertRaisesRegex(ValueError,"Deployment"):
            c.validate(doc,PINS,H)


if __name__=="__main__":
    unittest.main()
