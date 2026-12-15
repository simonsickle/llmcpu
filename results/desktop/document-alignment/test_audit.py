"""Archive regression checks. No model, server or third-party packages."""
from pathlib import Path
import unittest
from unittest.mock import patch

import audit
import slot_scores


class Evidence(unittest.TestCase):
    def report(self,name):
        return audit.load(Path(__file__).resolve().parent/"runs"/(name+".json"))

    def test_unchanged_scores_and_wrong_values(self):
        r=self.report("roster45-both-full")
        outcome=audit.audit(r)
        self.assertFalse(r["strict_pass"])
        self.assertEqual([g["correct"] for g in outcome],[4,0,0,0])
        self.assertTrue(all(g["scores"]=="equal" and g["ids"] and g["text"] for g in outcome))
        self.assertEqual(sum(g["columns"] for g in outcome),70_954_112)

    def test_changed_first_id_and_correct_values(self):
        r=self.report("roster45-both-baseline-name")
        result=audit.audit(r)[0]
        self.assertEqual((result["scores"],result["ids"],result["correct"]),("different",False,4))
        pair=r["groups"][0]["comparisons"]["direct / cache"]
        self.assertEqual((pair["first_different_score"],pair["score_positions"]),(0,1))
        with patch.dict(r,strict_pass=True), self.assertRaises(ValueError):
            audit.audit(r)

    def test_invalid_metadata_and_rejected_branch(self):
        r=self.report("roster45-both-full")
        g=r["groups"][1]["arms"]["combined"]
        s=g["scores"]
        unsampled=next(view for view in s["native_views"] if view.get("unused_columns"))
        rejected=unsampled["rows"][unsampled["unused_columns"][0]]
        for row,key,value in ((rejected,"sha256","0"*64), (g,"answer_ok",True),
                              (g,"output_sha256","0"*64), (g,"expected_sha256","1"*64),
                              (g,"accepted",g["accepted"]+1), (g,"cache_n",355),
                              (g["checkpoint"],"restored",False), (g,"preparation_ids",1)):
            with self.subTest(key=key), patch.dict(row,{key:value}), self.assertRaises(ValueError):
                audit.audit(r)

    def test_portable_view_parser(self):
        report=self.report("roster45-both-name")
        arm=report["groups"][0]["arms"]["combined"]
        for native,key in ((True,"native_views"),(False,"graphs")):
            expected=arm["scores"][key]
            events=[]
            for g in expected:
                n,pos,total=g["n"],g["start"],g["outputs"]
                if native:
                    pp=int(g["prompt"])
                    events.append(f"llmcpu slots view 0 {n} 0 {pos} {pp} {total} {n*pp}")
                else:
                    events.append(f'llmcpu staff graph {pos} {n} {total} {g["input_sha256"]}')
                for x in g["rows"]:
                    if native:
                        events.append(f'llmcpu slots scores 0 {x["position"]} {pp} 151936 {x["sha256"]}')
                    else:
                        events.append(f'llmcpu staff row {x["position"]} {x["token"]} 151936 {x["raw_top"]} '
                                      f'{x["raw_second"]} {x["top_score"].hex()} {x["second_score"].hex()} 0 {x["sha256"]}')
                events.extend(f"llmcpu delivered {token}" for token in g["delivered"])
            parsed=slot_scores.scores(events,native)
            self.assertEqual(parsed,[{k:v for k,v in g.items() if k!="unused_columns"} for g in expected])
            with self.assertRaises(ValueError):
                slot_scores.scores([s for s in events if " scores " not in s and " row " not in s],native)

    def test_fixture(self):
        tasks=list(slot_scores.tasks(24))
        report=self.report("roster45-both-full")
        self.assertEqual(len({doc for _,doc,_,_ in tasks}),1)
        for case,group in zip(tasks,report["groups"],strict=True):
            field,doc,question,expected=case
            self.assertEqual(field,group["field"])
            self.assertEqual(len(doc.splitlines()),25)
            self.assertIn(field,question)
            self.assertEqual(audit.digest(expected),group["arms"]["direct"]["expected_sha256"])


if __name__=="__main__":
    unittest.main()
