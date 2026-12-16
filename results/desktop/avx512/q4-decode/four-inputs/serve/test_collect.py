"""Offline checks for native binding, slot ownership and all three sets of eight paired rounds."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
from math import nextafter
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_four as examples

r = c.r
PINS = c.HERE/"launch.sha256"


def metadata(folder):
    data = {}
    for name in c.archive.INPUTS.values():
        path = folder/name
        if name=="base.txt" and not path.is_file():
            path = folder/"base"
        if name=="release.patch.gz" and not path.is_file():
            data[name] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
        else:
            data[name] = path.read_bytes()
    return data


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.meta = metadata(PINS.parent)
        cls.docs,cls.raw = {},{}
        for k in c.CASES:
            refs = [cls.raw[c.name(t,"json")] for t in c.CHECKS] if k in c.TIMED else []
            doc = examples.fixture(cls.pins,k,*refs)
            cls.docs[k] = doc
            cls.raw[c.name(k,"json")] = r.encode(doc)
            cls.raw[c.name(k,"log")] = r.console(doc)

    def test_manifest(self):
        selections = c.manifest(self.meta,None)["selection"]
        self.assertEqual({k:v["selected"] for k,v in selections.items()},dict(check="split",avx2="group",vl="group"))
        for k in (r.DRIVER,r.BINARY):
            wrong = r.ledger(r.table(self.pins)|{k:"a"*64})
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":wrong},None)
        for k in ("source.sha256","base.txt","native.log","parent.sha256","before.sha256","after.sha256"):
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{k:b""},None)
        with self.assertRaises(ValueError):
            c.manifest(self.meta|{"release.patch.gz":gzip.compress(b"diff --git a/x b/x\n")},None)

    def test_build(self):
        original = json.loads(self.meta["build.json"])
        def reject(info):
            with self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(info)},None)
        for family,count in (("wide",4),("narrow",10),("quad",3)):
            functions = original["identity"][family]["functions"]
            self.assertEqual(len(functions),count)
            for name,details in functions.items():
                for field in details:
                    info = deepcopy(original)
                    info["identity"][family]["functions"][name][field] = None
                    with self.subTest(family=family,name=name,field=field):
                        reject(info)
        for k,v in (("source","0"*64),("options",{}),("units",{}),("checker",original["server"]),("tools",{})):
            reject(original|{k:v})

    def test_graphs(self):
        for phase in c.CHECKS:
            source = self.docs[phase]
            c.independent(source)
            for field in ("slot","tokens","ids","text"):
                doc = deepcopy(source)
                reply = doc["rows"][2]["replies"][0]
                reply[field] = 1 if field=="slot" else reply[field]+("!" if field=="text" else [1])
                with self.subTest(phase=phase,field=field),self.assertRaises(ValueError):
                    c.independent(doc)
            for prefix in ("llmcpu slots order ","llmcpu slots scores ","llmcpu delivered "):
                doc = deepcopy(source)
                trace = doc["launches"]["tuned"]["trace"]
                i = next(i for i,x in enumerate(trace) if x.startswith(prefix))
                trace[i] = trace[i][:-1]+("1" if trace[i][-1]=="0" else "0")
                with self.subTest(phase=phase,prefix=prefix),self.assertRaises(ValueError):
                    c.independent(doc)

    def test_dispatch(self):
        for phase,source in self.docs.items():
            doc = deepcopy(source)
            arm = doc["launches"]["tuned"]
            arm["kernels"].append("llmcpu Q4_K raw rows AVX2")
            with self.subTest(phase=phase),self.assertRaises(ValueError):
                c.independent(doc)
            for flag in ("LLMCPU_Q4_RAW_BATCH","LLMCPU_Q4_FOUR"):
                doc = deepcopy(source)
                doc["launches"]["plain"]["controls"][flag] = "1"
                with self.subTest(phase=phase,flag=flag),self.assertRaises(ValueError):
                    c.independent(doc)
        for phase in c.TIMED:
            doc = deepcopy(self.docs[phase])
            doc["summary"]["metrics"]["wall_ms"]["medians"]["tuned"] += 1
            with self.assertRaises(ValueError):
                c.verify_times(doc)

    def test_decode_deltas(self):
        for field in ("tokens_predicted_total","prompt_tokens_total","prompt_tokens_cached_total",
                      "n_decode_total","spec_decode_num_draft_tokens_total"):
            doc = deepcopy(self.docs["time"])
            doc["rows"][10]["metrics"][field] += 1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.independent(doc)

    def test_balance(self):
        self.assertEqual(c.ORDER,("AB","BA","BA","AB")*2)
        for order in ("AB","BA"):
            self.assertCountEqual([n for n,seq in zip(c.ROTATION,c.ORDER,strict=True) if seq==order],range(4))
        for subset in (c.ORDER[::2],c.ORDER[1::2]):
            for col in zip(*subset,strict=True):
                self.assertEqual(sorted(col),list("AABB"))
        samples = [{k:2 if k=="A" else 1 if s.index("A")<s.index("B") else 4 for k in s} for s in c.ORDER]
        stats = c.paired(samples,"A","B")
        self.assertEqual((stats["paired"],stats["wins"],stats["left_first"],stats["right_first"],
                          stats["overall"]),(1.25,4,2,.5,.8))

    def test_crossed_clocks(self):
        # The newsletter returns its first token later but finishes earlier.
        ms = 10**6
        def reply(name,start,arrivals,end):
            return dict(name=name,clocks=dict(start_ns=start*ms,arrival_ns=[v*ms for v in arrivals],end_ns=end*ms))
        cache = reply("cache",20,range(30,94),130)
        brief = reply("brief",25,[40+min(i,48) for i in range(64)],125)
        count = reply("count",29,[34+min(i,57) for i in range(64)],122)
        plan = reply("plan",26,[31+min(i,59) for i in range(64)],112)
        for replies in ([cache,brief,count,plan],[plan,count,brief,cache]):
            self.assertEqual(c.elapsed(dict(origin_ns=10*ms,replies=replies)),
                             dict(first_ms=30,body_ms=53,wall_ms=120,cache_ms=110,brief_ms=100,count_ms=93,plan_ms=86))

    def test_clocks(self):
        source = self.docs["time"]
        c.verify_times(source)
        for field in c.METRICS:
            for key in ("paired","wins","ratios","overall","left_first","right_first"):
                doc = deepcopy(source)
                doc["summary"]["metrics"][field]["comparisons"]["plain/tuned"][key] = None
                with self.subTest(interval=field,statistic=key),self.assertRaises(ValueError):
                    c.verify_times(doc)
        for field in ("calls","pair","place","n4_min"):
            doc = deepcopy(source)
            doc["rows"][4][field] += 1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.independent(doc)
        doc = deepcopy(source)
        doc["rows"][3]["replies"][0]["clocks"]["arrival_ns"][0] = 0
        with self.assertRaises(ValueError):
            c.verify_times(doc)

    def test_widths(self):
        source = self.docs["check"]
        for arm,row in zip(("solo","plain","tuned"),source["rows"],strict=True):
            trace = source["launches"][arm]["trace"]
            scores,widths = c.scores(row,trace)
            self.assertEqual([len(v) for v in scores.values()],[64]*4)
            self.assertEqual(set(scores),set(c.TASKS))
            self.assertEqual(widths,source["summary"]["widths"][arm])
        for calls in range(67,73):
            row = source["rows"][1]|dict(calls=calls,n4_min=264-3*calls)
            _,widths = c.scores(row,examples.graph_trace(row))
            self.assertGreaterEqual(widths[3],row["n4_min"])
            self.assertEqual(sum(widths),calls-4)
        for field in ("counts","widths"):
            doc = deepcopy(source)
            doc["summary"][field]["plain"][-1] += 1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.independent(doc)

    def test_owners(self):
        for width in (2,3,4):
            for col in range(width):
                for k in (0,width):
                    doc = deepcopy(self.docs["check"])
                    trace = doc["launches"]["plain"]["trace"]
                    i = trace.index(f"llmcpu slots order {width} 3")+1+k
                    j = (col+1)%width
                    trace[i+col],trace[i+j] = trace[i+j],trace[i+col]
                    with self.subTest(width=width,col=col,token=bool(k)),self.assertRaises(ValueError):
                        c.independent(doc)

    def test_work(self):
        for phase in c.TIMED:
            doc = deepcopy(self.docs[phase])
            # Replace both arms in one round with the preceding slot assignment.
            for i in (6,7):
                doc["rows"][i]["replies"] = doc["rows"][i-2]["replies"]
            with self.subTest(phase=phase),self.assertRaises(ValueError):
                c.independent(doc)
            for calls in (66,73):
                doc = deepcopy(self.docs[phase])
                row = doc["rows"][-1]
                row["metrics"]["n_decode_total"] += calls-row["calls"]
                row.update(calls=calls,n4_min=264-3*calls)
                doc["summary"]["counts"][row["arm"]][-1] = row["n4_min"]
                with self.subTest(phase=phase,calls=calls),self.assertRaises(ValueError):
                    c.independent(doc)

    def test_gate(self):
        metrics = deepcopy(self.docs["time"]["summary"]["metrics"])
        for key,limit in (("wall_ms",1.03),("body_ms",1.05)):
            d = metrics[key]["comparisons"]["plain/tuned"]
            d.update(paired=limit,wins=6,left_first=nextafter(1,2),right_first=nextafter(1,2),overall=nextafter(1,2))
            self.assertTrue(c.eligible(metrics))
            for field,value in (("wins",5),("paired",nextafter(limit,0)),("left_first",1),("right_first",1),
                                ("overall",1)):
                failed = deepcopy(metrics)
                failed[key]["comparisons"]["plain/tuned"][field] = value
                with self.subTest(interval=key,field=field):
                    self.assertFalse(c.eligible(failed))

    def test_report_slowdown(self):
        doc = deepcopy(self.docs["time"])
        for row in doc["rows"][2:]:
            if row["arm"]=="tuned":
                for item in row["replies"]:
                    t = item["clocks"]
                    t["arrival_ns"] = [2*x-t["start_ns"] for x in t["arrival_ns"]]
                    t["end_ns"] = 2*t["end_ns"]-t["start_ns"]
        doc["summary"] = r.summary(doc)
        raw = self.raw|{c.name("time","json"):r.encode(doc),c.name("time","log"):r.console(doc)}
        records = c.replay(raw,self.pins)
        self.assertFalse(records["time"]["evidence"]["eligible"])
        self.assertTrue(records["a2time"]["evidence"]["eligible"])
        self.assertIn(" | No |",c.report(records).decode())

    def test_replay(self):
        records = c.replay(self.raw,self.pins)
        self.assertEqual(tuple(records),c.CASES)
        self.assertIn("Combined tokens/s",c.report(records).decode())
        # These fixtures use a different trajectory for each CPU setting.
        self.assertEqual(len({records[k]["evidence"]["answers"] for k in c.CHECKS}),3)
        for timer,proof in c.TIMED.items():
            self.assertEqual(records[timer]["evidence"]["answers"],records[proof]["evidence"]["answers"])
        for k,v in self.raw.items():
            with self.subTest(missing=k),self.assertRaises(ValueError):
                c.replay({s:x for s,x in self.raw.items() if s!=k},self.pins)
            with self.subTest(altered=k),self.assertRaises(ValueError):
                c.replay(self.raw|{k:v+b" "},self.pins)
        for k in c.CHECKS:
            with self.subTest(missing=k),self.assertRaises(ValueError):
                c.replay({s:x for s,x in self.raw.items() if not s.startswith("quad233-"+k)},self.pins)

    def test_append(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root = Path(tmp)
            folder = root/"archive"
            folder.mkdir()
            for k in c.archive.TOOLS:
                (folder/k).write_bytes(k.encode())
            for name,body in self.raw.items():
                (root/name).write_bytes(body)
            opts = []
            for flag,name in c.archive.INPUTS.items():
                path = root/flag
                data = self.meta[name]
                path.write_bytes(gzip.decompress(data) if flag=="patch" else data)
                opts += ["--"+flag,str(path)]
            a,b,w,t,u,v = [str(root/c.name(k,"json")) for k in c.CASES]
            c.main(opts+["--add",a,"--require","check"],folder)
            for flags in (["--complete"],["--add",t],["--add",u],["--add",v]):
                with self.assertRaises(ValueError):
                    c.main(flags,folder)
            c.main(["--add",b,w,t,u,"--compare",str(root)],folder)
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)
            c.main(["--add",v,"--complete","--compare",str(root)],folder)
            c.main(["--complete"],folder)
            links = re.findall(r"\]\(([^)]+)\)",(folder/"summary.md").read_text())
            self.assertEqual({s for s in links if s.startswith("raw/")},{"raw/"+k+".gz" for k in self.raw})
            for link in links:
                self.assertTrue((folder/link).is_file(),link)
            Path(b).with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.main(["--compare",str(root)],folder)
            (folder/"summary.md").write_text("changed\n")
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
