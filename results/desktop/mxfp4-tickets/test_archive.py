"""In-memory integrity checks. No native backend, timer, GGUF or network."""
import json
from pathlib import Path
import unittest

import archive
import evidence as e
import measure
import report


def db_data():
    # Sparse expert IDs exercise the highest bit, changing overlap and the exact step choice.
    masks = [[f"{(1<<31)|(1<<29)|(1<<27)|(1<<((i+j)%23)):08x}" for j in range(24)] for i in range(64)]
    return json.dumps(dict(key="database",format=1,layout="mapped",quant="MXFP4",
        width=201088,steps=64,verify_width=1,experts=32,top_k=4,layers=24,masks=masks)).encode()


def encoded(obj):
    return (json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()


def example(name, build, source):
    spec = e.expected_spec(name,source)
    info = measure.shape(spec)
    count = 829440 * spec["inputs"]
    head = [dict(kind="masks",values=spec["masks"]),info]
    phases = [dict(kind="check",width=w,variant=v,mask=21,calls=216,
                   panels=measure.panels(info,w),scores=count)
              for w in measure.WIDTHS+measure.WIDTHS[::-1] for v in (0,1)]
    timed = name!="probe"
    samples = []
    if timed:
        for i in range(6):
            for k in measure.ORDER:
                w = measure.WIDTHS[(k+i)%6]
                ns = 40000 if w==0 else 20000 if w==64 else 10000
                samples.append(dict(kind="sample",round=i+1,width=w,scores=6*count,ns=[ns-10,ns,ns,ns+10]))
    data = dict(spec=spec,cpus=[0,2,4],rounds=6 if timed else 0,reps=4 if timed else 0,
                source=measure.sources(),build=dict(build),
                probe=dict(events=e.EVENTS,rows=head+phases),
                sweep=dict(events=e.EVENTS,rows=head+samples) if timed else None)
    data["summary"]=measure.check_run(data)
    return data


class Recorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = e.check_sources()
        cls.source = e.route_source(db_data())

    def fixture(self,label):
        return example(label,self.manifest["build"],self.source)

    def check(self,label,data):
        return e.validated(label,encoded(data),self.manifest,self.source)

    def test_two_references(self):
        item=self.check("pair3",self.fixture("pair3"))
        self.assertEqual(item["panels"][0],[6480,38880])
        self.assertEqual(item["panels"][64],[6480,9720])
        self.assertEqual(item["multiplicities"],["22211"]*24)
        self.assertEqual(report.change(item,0,160)["paired"],4.)
        self.assertEqual(report.change(item,64,160)["paired"],2.)
        self.assertEqual(report.change(item,64,0)["wins"],0)

    def test_rotation(self):
        a=e.layout(e.expected_spec("pair3-last"))
        b=e.layout(e.expected_spec("pair3-rotate"))
        self.assertEqual(a["multiplicities"],["11222"]*24)
        self.assertEqual(b["multiplicities"][:5],["22211","12221","11222","21122","22112"])
        self.assertEqual(a["panels"],b["panels"])
        for k in e.SYNTHETIC:
            spec=e.expected_spec(k)
            self.assertEqual(spec,measure.synthetic(spec["case"],spec["order"]))

    def test_fixed_study(self):
        for mutate in (
            lambda r:r["build"].update({"libggml.a":"9"*64}),
            lambda r:r["build"].update(sweep="a"*64),
            lambda r:r.update(rounds=12),
            lambda r:r.update(reps=2),
            lambda r:r["sweep"].update(extra=0),
            lambda r:r["sweep"]["rows"][5].update(width=1600),
            lambda r:r["sweep"]["rows"][7].update(ns=[1,2,3,False]),
            lambda r:r["summary"]["by_width"][2].update(baseline_first=1.),
            lambda r:r["probe"]["rows"][4].update(panels=[6480,38880]),
        ):
            d=self.fixture("pair3")
            mutate(d)
            with self.assertRaises(ValueError):
                self.check("pair3",d)
        with self.assertRaises(ValueError):
            self.check("pair3",self.fixture("pair3-last"))

    def test_real_layout_contract(self):
        with self.assertRaises(ValueError):
            e.database(db_data())  # Valid shape, wrong singleton capture.
        if archive.DB.is_file():
            source=e.database(archive.DB.read_bytes())
            shared=[e.layout(e.expected_spec(k,source))["shape"]["shared"] for k in e.OBSERVED]
            self.assertEqual(shared,[28,62,54,52,45,70,24,53])
        d=self.fixture("observed56")
        r=self.check("observed56",d)
        self.assertEqual(r["histogram"],[0,0,0,24,0])
        for change in (dict(step=0),dict(file_sha256="a"*64),dict(case="pair3")):
            modified=dict(d,spec=dict(d["spec"],**change))
            with self.assertRaises(ValueError):
                self.check("observed56",modified)
        d["spec"]["masks"][4].reverse()
        with self.assertRaises(ValueError):
            self.check("observed56",d)

    def test_order_split(self):
        # With no width effect and only a position penalty, the direction should flip.
        x=[{w:1000+i for i,w in enumerate(seq)} for seq in e.SQUARE]
        for baseline in (0,64):
            for w in (160,320,480,960):
                item=e.comparison(x,baseline,w)
                self.assertLess(item["control_first"],1)
                self.assertGreater(item["width_first"],1)
                self.assertEqual(item["wins"],3)

    def test_completion(self):
        cases=[self.check(k,self.fixture(k)) for k in e.LABELS]
        total=report.totals(cases)
        self.assertEqual(total["checked_fp32"],6519398400)
        self.assertEqual(total["timed_graphs"],2304)
        self.assertEqual(total["timed_fp32"],3702620160)
        self.assertEqual(total["probe_graphs"],408)
        self.assertEqual(len(report.pooled(cases)),30)
        with self.assertRaises(ValueError):
            archive.gather({"single":b""},[],True)
        with self.assertRaises(ValueError):
            e.label_for(Path("tickets53-observed1.json"))

    def test_incremental(self):
        class Input:
            name="tickets53-single.json"
            def is_file(self): return True
            def is_symlink(self): return False
            def read_bytes(self): return b"saved"
        p=Input()
        self.assertEqual(archive.gather({},[p],False),{"single":b"saved"})
        self.assertEqual(archive.gather({"single":b"saved"},[p],False),{"single":b"saved"})
        for old,files in (({},[p,p]),({"single":b"other"},[p])):
            with self.assertRaises(ValueError):
                archive.gather(old,files,False)
        with self.assertRaises(ValueError):
            e.decode(b'{"x":0,"x":1}')


if __name__=="__main__":
    unittest.main()
