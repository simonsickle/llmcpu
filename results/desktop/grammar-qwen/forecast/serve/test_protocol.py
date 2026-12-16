"""Offline checks. These small transcripts are fabricated for unit tests only."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import schema_protocol as p


def fixture():
    lines=[p.VIEW+"0 9 0 0 1 1 9",p.SCORE+"0 8 1 151936 "+"a"*64,p.DELIVER+"5",
           p.VIEW+"0 1 0 9 0 1 0",p.SCORE+"0 9 0 151936 "+"b"*64,p.DELIVER+"8",
           p.SCHEMA+"seed 3",p.SCHEMA+"source 3",p.SCHEMA+"draft 3",
           p.VIEW+"0 4 0 10 0 4 0",p.BATCH+"4"]
    lines+=[p.SCORE+f"0 {10+i} 0 151936 "+h*64 for i,h in enumerate("cdef")]
    return lines+[p.DELIVER+"10",p.DELIVER+"1"]


class Probe(unittest.TestCase):
    def test_rejection(self):
        lines=fixture()
        hashes,batches=p.decisions(lines,9,[5,8,10,1])
        self.assertEqual(hashes,[h*64 for h in "abcd"])
        self.assertEqual(batches,{2:(4,1)})
        self.assertEqual(p.proposals(lines,"seed","list",batches),[[2,"seed",3,4]])
        self.assertRaises(ValueError,p.proposals,lines,"schema","list",batches)
        self.assertRaises(ValueError,p.proposals,lines,"seed","object",batches)
        self.assertRaises(ValueError,p.proposals,lines,"both","list",{2:(3,2)})
        self.assertRaises(ValueError,p.decisions,lines,9,[5,8,10,2])
        self.assertRaises(ValueError,p.decisions,lines,10,[5,8,10,1])

    def test_omitted_row(self):
        lines=fixture()
        del lines[-3]  # even a rejected row must have its own digest
        self.assertRaises(ValueError,p.decisions,lines,9,[5,8,10,1])

    def test_trace(self):
        lines=fixture()
        lines[7]=p.SCHEMA+"source 4"
        self.assertRaises(ValueError,p.proposals,lines,"seed","list",None)
        self.assertRaises(ValueError,p.proposals,fixture()+fixture(),"seed","list",None)
        self.assertRaises(ValueError,p.parse,b'{"same":1,"same":1}\n')
        self.assertRaises(ValueError,p.parse,b'{"value":NaN}\n')

    def test_wide(self):
        lines=[p.DELIVER+"7"]*18+[p.SCHEMA+"wide 63",p.SCHEMA+"source 63",p.SCHEMA+"draft 63",p.BATCH+"64"]
        result=[[18,"wide",63,64]]
        self.assertEqual(p.proposals(lines,"wide","list",None),result)
        self.assertEqual(p.proposals(lines,"both","list",None),result)
        for arm in ("direct","schema","seed"):
            self.assertRaises(ValueError,p.proposals,lines,arm,"list",None)
        lines[-1]=p.BATCH+"9"
        self.assertRaises(ValueError,p.proposals,lines,"wide","list",None)
        self.assertEqual(p.proposals(lines,"wide","clipped",None),[[18,"wide",63,9]])

    def test_order(self):
        arms=list(p.ORDER[0])
        for left in arms:
            self.assertEqual(sorted(row.index(left) for row in p.ORDER),list(range(4)))
            for right in arms:
                if left!=right:
                    self.assertEqual(sum(row.index(left)<row.index(right) for row in p.ORDER),2)
        groups=[]
        for order,names in p.schedule("time"):
            runs={}
            for arm in order:
                sec=2 if arm=="schema" else 1
                runs[arm]=dict(rows=[dict(case=k,wall_s=sec,visible_s=0.05,chunk_gap_max_ms=0.1) for k in names])
            groups.append(dict(order=order,runs=runs))
        result=p.times(groups,["list"])
        self.assertFalse(result["labels"]["eligible"])
        self.assertEqual(result["total"]["cases"],["list"])
        sample=result["list"]["arms"]["both"]
        for name in ("combined","median","schema_first","other_first"):
            self.assertEqual(sample[name],2)
        self.assertEqual(sample["wins"],4)

    def test_grades(self):
        text=p.encode(p.TASKS["list"][2]).decode()
        self.assertEqual(p.grade(dict(case="list",finish="stop",text=text)),(True,False))
        self.assertEqual(p.grade(dict(case="list",finish="stop",text=text.replace(",",",\n"))),(True,True))
        self.assertEqual(p.grade(dict(case="list",finish="length",text=text)),(False,False))
        self.assertEqual(p.grade(dict(case="object",finish="stop",text='{"city":"Zürich","count":19}')),
                         (True,True))

    def test_tampered_scores(self):
        reference=dict(identity={"prompt":[2],"output":[4]},proposal=dict(trace=[],offered=0,accepted=0),
                       selected=dict(wide=0,seed=0),strict=True,values=True,rows=["c"*64])
        records={arm:{"plain":deepcopy(reference)} for arm in p.ARMS}
        self.assertEqual(p.proof_results(records)["plain"]["fp32_per_arm"],151936)
        records["wide"]["plain"]["rows"]=["e"*64]
        self.assertRaises(ValueError,p.proof_results,records)

    def test_publication(self):
        from run import publish
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"trial.json"
            publish(path,b"original")
            self.assertRaises(FileExistsError,publish,path,b"new")
            self.assertEqual(path.read_bytes(),b"original")


if __name__=="__main__":
    unittest.main()
