"""Check pipe framing, gate evidence and benchmark rejection cases without weights."""
from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest

import pipes as p

PINS = None


def emitted():
    for i,(_,_,cap) in enumerate(p.questions()):
        final = i%2==0
        yield json.dumps(dict(id=p.wire()[1][i],response="réponse",stop="eos" if final else "limit",
                              prompt_tokens=15+i,generated_tokens=2 if final else cap))


def fixture(key="q3",phase="check",pins=None,proof=None,fallback=None):
    pins = pins or PINS
    entries = []
    for pair,arm in p.schedule(phase):
        probe = arm=="probe"
        markers = "llmcpu Q4_K routed "+("AVX2" if phase=="avx2" else "AVX-512 VNNI")
        stderr = ["next row","finished","kernels "+json.dumps([markers])] if probe else []
        events = [1,2] if probe else [1,100,200,300,400,401]
        stamps = [10] if probe else [10,110,120,130,210,220,230,240,310,320,410]
        rows = [[t,line] for t,line in zip(stamps,emitted())]
        finish = 1100+10*pair
        if arm=="live4":
            finish = 1200 if pair in (1,4) else 850
        elif arm=="live8":
            finish = 1150 if pair>=3 else 780
        entries.append(dict(pair=pair,arm=arm,command=p.command(key,arm),events=events,rows=rows,
                            exit_ns=finish,stderr=stderr,status=0))
    doc = dict(phase=phase,config=p.settings(key,phase,pins),launches=entries)
    doc["summary"] = p.analyze(doc,pins,proof,fallback)
    return p.encode(doc)


class PipeCheck(unittest.TestCase):
    def test_source_inventory(self):
        files = p.table(PINS)
        p.identity(PINS)
        for key in p.CSV_FILES:
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.identity(p.ledger(files|{key:"0"*64}))
        swapped = files.copy()
        swapped["src/unexpected.cpp"] = swapped.pop("Makefile")
        missing = {k:h for k,h in files.items() if k not in p.CSV_FILES}
        for bad in (swapped,files|{"src/unexpected.cpp":"0"*64},missing):
            with self.assertRaises(ValueError):
                p.identity(p.ledger(bad))

    def test_gate_over_real_pipes(self):
        # An ordinary line reader replies while the next UTF-8 character is incomplete.
        script = """
import json,sys
for i,raw in enumerate(sys.stdin,1):
    if raw.strip():
        item = json.loads(raw)
        print(json.dumps(item.get("id",i)),flush=True)
"""
        result = p.transfer([sys.executable,"-BS","-c",script],Path.cwd(),dict(os.environ),False)
        self.assertEqual([json.loads(row) for t,row in result["rows"]],p.wire()[1])
        self.assertEqual(6,len(result["events"]))
        for end,e in zip((1,4,8,10),result["events"][1:]):
            self.assertLess(result["rows"][end-1][0],e)

    def test_hold_and_close(self):
        script = """
import os,sys
first = next(sys.stdin)
os.write(2,b"finished\\nnext row\\n")
assert not sys.stdin.read()
print("done")
"""
        result = p.transfer([sys.executable,"-BS","-c",script],Path.cwd(),dict(os.environ),True)
        self.assertEqual(result["stderr"],["finished","next row"])
        self.assertEqual(result["rows"][0][1],"done")
        self.assertGreater(result["rows"][0][0],result["events"][-1])

    def test_eof_on_premature_reply(self):
        # The child exits only when the error path closes stdin.
        script = """
import os,sys
first = next(sys.stdin)
print("extra",flush=True)
os.write(2,b"next row\\nfinished\\n")
sys.stdin.read()
"""
        with self.assertRaisesRegex(ValueError,"before EOF"):
            p.transfer([sys.executable,"-BS","-c",script],Path.cwd(),dict(os.environ),True)

    def test_wire(self):
        chunks,ids = p.wire()
        self.assertEqual(len(set(ids)),11)
        self.assertEqual(ids[1],3)
        self.assertEqual(ids[7],10)
        all_data = b"".join(chunks)
        self.assertFalse(all_data.endswith(b"\n"))
        self.assertEqual(all_data.count(b"\r\n"),12)
        for n in range(1,len(chunks)):
            with self.assertRaises(UnicodeDecodeError):
                b"".join(chunks[:n]).decode()
        self.assertEqual([json.loads(row)["prompt"] for row in all_data.splitlines() if row.strip()],
                         [q[1] for q in p.questions()])

    def test_proof(self):
        for key in p.MODELS:
            for phase in ("check","avx2"):
                doc = p.validate(fixture(key,phase),PINS)
                for path,value in [((0,"stderr",0),"finished"),((0,"stderr",2),'kernels []'),
                                   ((0,"rows",0,0),2),((1,"status"),1),((2,"command",2),"--raw"),
                                   ((2,"events",1),8),((2,"events",4),251),((2,"rows",1,0),90),
                                   ((3,"rows",2,1),"{}"),((3,"rows",3,0),500),((3,"stderr"),["error"])]:
                    changed = deepcopy(doc)
                    item = changed["launches"]
                    for k in path[:-1]:
                        item = item[k]
                    item[path[-1]] = value
                    with self.assertRaises(ValueError):
                        p.analyze(changed,PINS)
                changed = deepcopy(doc)
                row = changed["launches"][2]["rows"][3]
                answer = json.loads(row[1])
                answer["response"] += "!"
                row[1] = json.dumps(answer)
                with self.assertRaisesRegex(ValueError,"Changed answer"):
                    p.analyze(changed,PINS)

    def test_comparison(self):
        a,b = fixture(),fixture(phase="avx2")
        raw = fixture(phase="time",proof=a,fallback=b)
        doc = p.validate(raw,PINS,a,b)
        self.assertEqual(doc["summary"]["times"]["live4"]["whole"]["wins"],4)
        self.assertEqual(doc["summary"]["times"]["live8"]["whole"]["wins"],3)
        for x,y in ((a,None),(b,a),(a,fixture("granite","avx2"))):
            with self.assertRaises(ValueError):
                p.validate(raw,PINS,x,y)
        doc["summary"]["times"]["live8"]["first"]["wins"] += 1
        with self.assertRaises(ValueError):
            p.validate(p.encode(doc),PINS,a,b)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--pins",type=Path,required=True)
    opts,left = parser.parse_known_args()
    PINS = opts.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*left])
