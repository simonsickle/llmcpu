"""Synthetic archive mutations. This test never launches a server or opens a model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import archive as a
import protocol as p
from test_records import fixture

ALIAS="granite-moe"
N=4096
LABEL=a.reference_name(ALIAS,N)
NARROW=LABEL.replace("scores","avx2")
TIME=LABEL.replace("scores","time")
SOURCES=dict(server="1"*64,scripts={s:"3"*64 for s in p.SCRIPTS})


def report(doc):
    return json.dumps(doc).encode(),a.transcript(doc)


class LongArchive(TestCase):
    def test_pins(self):
        self.assertEqual(set(a.pins()["scripts"]),set(p.SCRIPTS))
        for name in a.LABELS:
            cmd=a.command(name)
            self.assertIn("--ctx "+str(a.LABELS[name][1]),cmd)
            self.assertIn(f'--out "$out/{name}.json"',cmd)
            self.assertEqual("--avx2" in cmd,a.LABELS[name][-1]=="avx2")
            self.assertEqual("--proof" in cmd,a.LABELS[name][-1]=="time")

    def test_requirements(self):
        for names,phases in (([],()),([LABEL+"-extra"],()),([NARROW],()),([TIME],()),
                             ([LABEL],("scores",)),([LABEL,NARROW],("time",))):
            with self.subTest(captures=names), self.assertRaises(ValueError):
                a.requirements(names,phases)
        a.requirements(a.LABELS,a.PHASES)

    def test_changed_log(self):
        proof,_,raw=fixture()
        with self.assertRaisesRegex(ValueError,"Console"):
            a.inspect({LABEL:(raw,b"PASS\n")},SOURCES)
        with self.assertRaisesRegex(ValueError,"label"):
            a.inspect({a.reference_name("qwen3-0.6b",N):report(proof)},SOURCES)

    def test_cross_isa(self):
        proof,_,_=fixture()
        narrow,_,_=fixture(avx2=True)
        for arm,data in narrow["rounds"][0].items():
            data["rows"][1]["scores"][0]="4"*64
            data["trace"]=p.trace(data["rows"],narrow["meta"],arm,True)
        with self.assertRaisesRegex(ValueError,"Cross-ISA"):
            a.inspect({LABEL:report(proof),NARROW:report(narrow)},SOURCES)

    def test_changed_proof(self):
        proof,timed,raw=fixture()
        with self.assertRaisesRegex(ValueError,"proof bytes"):
            a.inspect({LABEL:(raw+b"\n",a.transcript(proof)),TIME:report(timed)},SOURCES)

    def test_order(self):
        proof,timed,_=fixture()
        timed["rounds"][1]=timed["rounds"][0]
        with self.assertRaisesRegex(ValueError,"order"):
            a.inspect({LABEL:report(proof),TIME:report(timed)},SOURCES)

    def test_append(self):
        proof,_,_=fixture()
        old=a.HERE
        try:
            with TemporaryDirectory() as location:
                a.HERE=Path(location)
                for name in a.INPUTS:
                    (a.HERE/name).write_bytes((old/name).read_bytes())
                path=a.HERE/(LABEL+".json")
                path.write_bytes(report(proof)[0])
                path.with_suffix(".log").write_bytes(report(proof)[1])
                first=a.append([path],SOURCES,())
                self.assertEqual(a.append([path],SOURCES,()),first)
                path.write_bytes(path.read_bytes()+b"\n")
                with self.assertRaisesRegex(ValueError,"replace"):
                    a.append([path],SOURCES,())
                self.assertEqual(a.check_saved(SOURCES)[0],first)
        finally:
            a.HERE=old

    def test_summary(self):
        proof,timed,_=fixture()
        summaries,control=a.inspect({LABEL:report(proof),TIME:report(timed)},SOURCES)
        self.assertEqual(set(control),{LABEL})
        md=a.render(summaries).decode()
        self.assertIn("1.500×",md)
        self.assertIn("3,539,160",md)
        self.assertIn("1,792 | 1,792 | 2,048 | 2,048",md)


if __name__=="__main__":
    main()
