"""Offline protocol tests with the historical prompts and artificial, non-measured clocks."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import reads as r


def inputs():
    data,_,_ = r.reference()
    old = r.a.parse((r.REF.parent/"integrated/raw/ossblocks58-chat.json").read_bytes())["inputs"]
    rows = [dict(date="2026-12-15",pieces=x["pieces"]) for x in old]
    expected = r.a.parse(data.splitlines()[1])["prompt"]
    parts = rows[0]["pieces"]
    # Only this short synthetic question has a stand-in vocabulary entry.
    start = next(i for i,p in enumerate(parts) if p["piece"]=="Answer")
    end = next(i for i,p in enumerate(parts[start:],start) if p["piece"]=="<|end|>")
    assert "".join(x["piece"] for x in parts[start:end])==expected
    new = parts[:start]+[dict(id=190001,piece=r.FIRST)]+parts[end:]
    return [dict(date=rows[0]["date"],pieces=new),*rows]


def fixture(timed=False):
    req = inputs()
    day,ids = r.prompts(req)
    phase = "time" if timed else "check"
    proof = r.encode(fixture()) if timed else None
    doc = dict(phase=phase,config=r.config(phase,PINS),launches=[],proof_sha256=r.digest(proof) if proof else None)
    for index,(arm,mode) in enumerate(r.ARMS[phase]):
        rows = []
        for i,prompt in enumerate(ids):
            ref = r.reference()[1][max(i-1,0)]
            hits = 256 if i>1 and mode=="reuse" else 0
            rows.append(dict(prompt_tokens=len(prompt),prompt_sha256=r.a.digest(prompt),generated=len(ref["tokens"]),
                             cached=hits,evaluated=len(prompt)-hits,output_sha256=r.a.digest(ref["tokens"]),
                             text_sha256=r.digest(ref["text"].encode()),answer=r.ANSWERS[i],stop="eos",
                             scores=[] if timed else ref["scores"][:]))
        entry = dict(arm=arm,mode=mode,resident=0 if timed else 10,metadata=r.metadata(arm,mode,timed),
                     date=day,prefix=r.prefix(ids,rows,mode)[0],inputs=None if timed else deepcopy(req),
                     dense=arm=="layer",reads=[],rows=rows,stdout=r.output(rows),clocks=None)
        if arm=="layer":
            for row in rows:
                for w,outputs in r.graphs(row):
                    layers = 23+outputs
                    size = (23*min(w,8)+outputs)*4*r.EXPERT
                    entry["reads"].append(f"llmcpu raw GGUF demand routes {layers} projections {layers*3} selected_bytes {size} "
                                          "hint_bytes 1024 fallback 0")
        if timed:
            unit = 10**8*[3,1,2,4,2,4,7,7][index]
            entry["clocks"] = dict(line_ns=[unit*i for i in (1,3,4,5)],whole_ns=6*unit,
                                   prompt_ms=[21.5]*4,predicted_ms=[40.7]*4)
        doc["launches"].append(entry)
    doc["summary"] = r.summary(doc)
    return doc


def field(keys,value):
    def mutate(obj):
        here = obj
        for key in keys[:-1]:
            here = here[key]
        here[keys[-1]] = value
    return mutate


class Trial(unittest.TestCase):
    def test_source_inventory(self):
        files = r.table(PINS)
        r.identity(PINS)
        for key in r.CSV_FILES:
            with self.subTest(key=key), self.assertRaises(ValueError):
                r.identity(r.ledger(files|{key:"0"*64}))
        swapped = files.copy()
        swapped["src/unexpected.cpp"] = swapped.pop("Makefile")
        missing = {k:h for k,h in files.items() if k not in r.CSV_FILES}
        for bad in (swapped,files|{"src/unexpected.cpp":"0"*64},missing):
            with self.assertRaises(ValueError):
                r.identity(r.ledger(bad))

    @classmethod
    def setUpClass(cls):
        cls.doc = fixture()
        cls.proof = r.encode(cls.doc)
        cls.time = fixture(True)

    def reject(self,mutator,timed=False):
        doc = deepcopy(self.time if timed else self.doc)
        mutator(doc)
        with self.assertRaises((ValueError,KeyError,TypeError)):
            r.validate(r.encode(doc),PINS,self.proof if timed else None)

    def test_original_template_reference(self):
        self.assertEqual(r.validate(self.proof,PINS),self.doc)
        self.assertEqual(self.doc["summary"]["historical"],54)
        self.assertEqual(self.doc["summary"]["cached"],[0,0,256,256])
        self.assertEqual(self.doc["summary"]["fp32"],72*201088)
        # One more prefill graph for the first 339-token directory request.
        self.assertEqual(self.doc["summary"]["graphs"],73)
        self.assertEqual(len(r.console(self.doc).splitlines()),5)
        self.assertEqual(r.validate(r.encode(self.time),PINS,self.proof),self.time)
        self.assertEqual(len(r.console(self.time).splitlines()),9)
        q = self.time["summary"]["metrics"]["first"]
        self.assertEqual(q["ratios"],[3,2,2,1])
        self.assertEqual(q["paired"],2)
        self.assertEqual(q["wins"],3)

    def test_date_is_part_of_history(self):
        req = inputs()
        for item in req:
            item["date"] = "2026-12-16"
            i = next(i for i,x in enumerate(item["pieces"]) if x["piece"]=="15")
            item["pieces"][i] = dict(piece="16",id=190002)
        day,ids = r.prompts(req)
        self.assertEqual(day,"2026-12-16")
        self.assertEqual(r.historical(ids,self.doc["launches"][0]["rows"]),0)
        for item in req:
            item["date"]="2027-01-01"
            # The year, month and day can all change, even on one overnight replay.
            p=item["pieces"]
            i=next(i for i,x in enumerate(p) if x["id"]==190002)
            p[i-4]=dict(id=190003,piece="7")
            p[i-2]=p[i]=dict(id=190004,piece="01")
        self.assertEqual(r.prompts(req)[0],"2027-01-01")
        req[1]["pieces"][-1]["id"]=190005
        with self.assertRaises(ValueError):
            r.prompts(req)
        self.reject(field(["launches",0,"date"],"2026-12-16"),True)
        self.reject(field(["launches",0,"inputs",2,"pieces",1,"id"],-1))

    def test_launcher_controls_proof(self):
        for tail,val in [(("resident",),-1),(("arm",),"mapped"),(("mode",),"reuse"),
                         (("metadata","controls","LLMCPU_RAW_META"),"1"),(("metadata","stderr"),""),
                         (("metadata","flags",0),"--help"),(("metadata","slot","llmcpu_prefix_reads"),"other"),
                         (("metadata","masks",0,0),1),(("metadata","weights",),"mapped"),
                         (("metadata","cells",1),2048),(("metadata","ops"),[]),(("stdout",),"")]:
            self.reject(field(["launches",1,*tail],val))
        self.reject(field(["config","model_bytes"],0))
        self.reject(field(["summary","historical"],0))

    def test_work_and_scores(self):
        for key,val in (("prompt_tokens",256),("generated",3),("stop","limit"),("scores",[]),
                        ("text_sha256","0"*64),("output_sha256","1"*64),("prompt_sha256","2"*64),
                        ("cached",0),("evaluated",339),("answer","other")):
            self.reject(field(["launches",3,"rows",3,key],val))
        self.reject(field(["launches",3,"rows",2,"scores",0],"0"*64))
        self.reject(field(["launches",3,"prefix",0],""))
        def forged_scores(doc):
            for launch in doc["launches"]:
                launch["rows"][1]["scores"][0]="0"*64
        self.reject(forged_scores)

    def test_reader_events(self):
        path = ["launches",1,"reads",0]
        line = self.time["launches"][1]["reads"][0]
        for old,new in [("24","23"),("72","71"),("fallback 0","fallback 1"),
                        ("hint_bytes 1024","hint_bytes 99999999999"),
                        (str(740*r.EXPERT),str(741*r.EXPERT))]:
            self.reject(field(path,line.replace(old,new)),True)
        self.reject(field(["launches",0,"reads"],[line]),True)
        self.reject(field(["launches",1,"reads"],[]),True)
        self.reject(field(["launches",1,"reads",1],line),True)

    def test_layer_crop(self):
        self.assertEqual(r.graphs(dict(evaluated=512,generated=2)),[(256,0),(256,1),(1,1)])
        self.assertEqual(r.graphs(dict(evaluated=257,generated=1)),[(256,0),(1,1)])
        self.assertEqual(r.graphs(dict(evaluated=256,generated=1)),[(256,1)])
        events=self.time["launches"][1]["reads"]
        self.assertEqual([i for i,line in enumerate(events) if "routes 23 " in line],[18])
        for i,bad in ((18,events[0]),(0,events[18]),(18,events[18].replace("69 selected","72 selected")),
                      (18,events[18].replace(str(736*r.EXPERT),str(737*r.EXPERT)))):
            self.reject(field(["launches",1,"reads",i],bad),True)

    def test_clock_controls(self):
        for tail,val in [(("resident",),1),(("clocks","whole_ns"),1),(("clocks","line_ns",2),1),
                         (("clocks","prompt_ms",0),1e6),(("clocks","predicted_ms",1),0),
                         (("metadata","controls","LLMCPU_TEST_IDS"),"1"),(("rows",0,"scores"),["e"*64])]:
            self.reject(field(["launches",0,*tail],val),True)
        self.reject(field(["proof_sha256"],"0"*64),True)
        self.reject(field(["summary","metrics","queue","mapped_first"],0),True)
        self.reject(lambda doc: doc["launches"].pop(),True)
        with self.assertRaises(ValueError):
            r.validate(r.encode(self.time),PINS)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pins",type=Path,required=True)
    opts,args = parser.parse_known_args()
    PINS = opts.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*args])
