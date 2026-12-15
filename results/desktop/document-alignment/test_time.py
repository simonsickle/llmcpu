"""Offline checks of the selected timing cases and accounting, with synthetic clocks."""
import copy
import unittest

import time_audit as t


def fake(study):
    reference,signature=t.reference(study)
    runs=[]
    for i in range(4):
        group={}
        for j,field in enumerate(t.DETAILS[study][1]):
            arms=group[field]={}
            order="0132 1203 2310 3021".split()[(i+2*j)%4]
            for index in order:
                name=t.ARMS[int(index)]
                control=reference["groups"][j]["arms"][name]
                row=arms[name]={k:copy.deepcopy(v) for k,v in control.items() if k not in ("ids","scores")}
                saving=0.
                if row["checkpoint"]:
                    saving=.1 if j else 1.
                    row["checkpoint"]["wall_s"]=saving
                start=.2+saving
                row.update(setup_s=.2,launch_s=start+1,request_s=1,ttft_s=.2,visible_s=.21,
                           launch_ttft_s=start+.2,launch_visible_s=start+.21,after_first_s=.8)
        runs.append(group)
    return dict(format="staff-time-v1",study=study,reference_sha256=signature,rounds=runs,
                threads=3,mask="0x15",ctx=2048,steps=256,weights="mapped",model=t.MODEL,
                model_sha256=t.audit.MODELS[t.MODEL],batch=t.LAYOUT,
                server_sha256=next(k for k,v in t.audit.BUILDS.items() if v=="native-batch-view"))


class Timing(unittest.TestCase):
    def test_questions(self):
        for study in ("short","name24"):
            r=fake(study)
            t.validate(r)
            self.assertEqual(" | Total | " in t.summary(r),study=="short")

    def test_wrong_cache_or_completion(self):
        r=fake("short")
        ref,_=t.reference("short")
        row=r["rounds"][0]["City"]["combined"]
        expected=ref["groups"][1]["arms"]["combined"]
        for field,value in (("answer_ok",False),("cache_n",192),("preparation_ids",1),
                            ("text_sha256","a"*64),("output_sha256","b"*64),("accepted",0),
                            ("launch_s",1),("launch_visible_s",1),("after_first_s",.1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                t.check_row(dict(row,**{field:value}),expected)
        row["checkpoint"]["restored"]=False
        with self.assertRaises(ValueError):
            t.check_row(row,expected)


if __name__=="__main__":
    unittest.main()
