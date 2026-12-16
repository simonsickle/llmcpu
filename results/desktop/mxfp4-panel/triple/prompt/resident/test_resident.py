"""Offline validation using pilot records and synthetic page and process observations."""
from copy import deepcopy
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import os
import unittest
import resident as r


def fixture():
    gb = 1<<30
    cg = dict.fromkeys(r.STATS+r.EVENTS,0)
    cg.update(current=15*gb,limit=16*gb,anon=gb,shmem=2*gb,file=14*gb,kernel=gb//8,slab_reclaimable=gb//16)
    doc = dict(config=r.configuration(),budget=r.budget(cg),loaded=r.PAGES,
               trial=deepcopy(r.ORIGINAL),observations=[])
    acc = {a:dict.fromkeys(r.COUNTERS,0) for a in r.p.ARMS}

    def sample(ns):
        return dict(ns=ns,resident=r.PAGES,cgroup=dict(cg),processes=deepcopy(acc))

    for i,row in enumerate(doc["trial"]["rows"]):
        o = {k:row[k] for k in ("n","pair","place","arm")}
        t = row["clocks"]
        start,end = 2*i+1,2*i+2
        if t:
            t["start_ns"] += 10**9
            start,end = t["start_ns"]-1,t["start_ns"]+t["wall_ns"]+1
        o["before"] = sample(start)
        for arm in acc:
            acc[arm]["ticks"] += 100 if arm==row["arm"] else row["parked_ticks"]
        o["after"] = sample(end)
        doc["observations"].append(o)
    doc["summary"] = r.summary(doc)
    return doc


class Tests(unittest.TestCase):
    def setUp(self):
        self.doc = fixture()
        self.obs = self.doc["observations"]

    def rejected(self):
        with self.assertRaises(ValueError):
            r.validate(r.encode(self.doc))

    def test_complete(self):
        doc = r.validate(r.encode(self.doc))
        self.assertEqual(len(doc["observations"]),30)
        self.assertTrue(doc["summary"]["full"])
        self.assertEqual(doc["summary"]["min_resident"],2956438)
        self.assertTrue(r.console(doc).startswith(r.p.console(doc["trial"])))
        self.assertIn(b"FULL observed",r.console(doc))

    def test_warmup_gap(self):
        self.obs[3]["before"]["resident"] -= 1
        self.rejected()
        self.doc["summary"] = r.summary(self.doc)
        doc = r.validate(r.encode(self.doc))
        self.assertFalse(doc["summary"]["full"])
        self.assertIn(b"PARTIAL observed",r.console(doc))

    def test_major_on_parked(self):
        last = self.obs[-1]
        parked = "plain" if last["arm"]=="triple" else "triple"
        last["after"]["processes"][parked].update(majflt=1,read_bytes=4096)
        self.rejected()
        self.doc["summary"] = r.summary(self.doc)
        s = r.validate(r.encode(self.doc))["summary"]
        self.assertEqual((s["full"],s["read_bytes"],s["majflt"]),(False,4096,1))

    def test_probe_overlap(self):
        self.obs[6]["before"]["ns"] += 1
        self.rejected()
        self.obs[6]["before"]["ns"] -= 1
        self.obs[6]["after"]["ns"] -= 1
        self.rejected()

    def test_incomplete(self):
        self.obs.pop()
        self.rejected()

    def test_untrusted_budget(self):
        self.doc["budget"]["available"] += 1
        self.rejected()
        self.doc["budget"] = r.budget(self.doc["budget"]["cgroup"]|dict(shmem=6<<30))
        self.assertFalse(self.doc["budget"]["open"])
        self.rejected()

    def test_reset(self):
        self.obs[0]["after"]["processes"]["plain"]["majflt"] = 1
        self.rejected()

    def test_missing_pages_after_hash(self):
        self.doc["loaded"] -= 1
        self.rejected()

    def test_idle_mismatch(self):
        i = next(i for i,row in enumerate(self.doc["trial"]["rows"]) if row["parked_ticks"])
        o = self.obs[i]
        other = "plain" if o["arm"]=="triple" else "triple"
        o["after"]["processes"][other]["ticks"] -= 1
        self.rejected()

    def test_wrong_launch(self):
        self.doc["trial"]["launches"]["plain"]["controls"]["LLMCPU_MX_TRIPLE"] = "1"
        self.rejected()

    def test_archive_seal(self):
        with patch.object(r,"ARCHIVE","0"*64), self.assertRaises(ValueError):
            r.archived()

    def test_wrong_answers(self):
        self.doc["trial"]["rows"][0]["output_sha256"] = "1"*64
        self.rejected()

    def test_capture(self):
        # Replay both hooks in memory, without any model, network or server.
        root = MagicMock()
        root.__truediv__.return_value = root
        root.stat.return_value = SimpleNamespace(st_size=r.p.SIZE,st_uid=os.geteuid(),st_dev=1,st_ino=1)
        hasher = MagicMock()
        hasher.return_value.hexdigest.return_value = r.p.GGUF
        server = SimpleNamespace(pid=2)
        def pilot(source,pins,phase,path,proof,fallback):
            self.assertEqual((source,pins,phase,proof,fallback),(root,r.PINS,"time",r.PROOF,r.FALLBACK))
            with patch.object(os,"fstat",return_value=root.stat.return_value):
                r.p.file_digest(MagicMock(),"sha256")
            for step in r.p.schedule(phase):
                self.assertEqual(r.p.send(server,server,step,phase),"sent")
            path.write_bytes(r.encode(self.doc["trial"]))
        samples = [o[k] for o in self.obs for k in ("before","after")]
        output = BytesIO()
        with (TemporaryDirectory() as tmp,patch.object(r,"preflight",return_value=self.doc["budget"]),
              patch.object(r,"resident",return_value=r.PAGES) as pages,
              patch.object(r,"sample",side_effect=samples),patch.object(r.p,"send",return_value="sent"),
              patch.object(r.p,"file_digest",hasher),patch.object(r.p,"collect",pilot),
              patch.object(r.sys,"stdout",SimpleNamespace(buffer=output))):
            path = Path(tmp)/"sample.json"
            r.collect(root,path)
            self.assertEqual(path.read_bytes(),r.encode(self.doc))
            self.assertEqual(path.with_suffix(".trial.json").read_bytes(),r.encode(self.doc["trial"]))
            self.assertEqual(output.getvalue(),r.footer(self.doc))
            with self.assertRaises(ValueError):
                r.collect(root,path)
            pages.return_value = r.PAGES-1
            with self.assertRaisesRegex(ValueError,"pages after hashing"):
                r.collect(root,Path(tmp)/"missing.json")
            bad = r.json.loads((Path(tmp)/"missing.rejected.json").read_bytes())
            self.assertEqual((bad["observations"],bad["loaded"]),([],r.PAGES-1))

    def test_real_mincore_and_counters(self):
        with os.fdopen(os.memfd_create("synthetic"),"w+b") as f:
            os.ftruncate(f.fileno(),r.PAGE+1)
            self.assertEqual(r.resident(f),0)
            os.pwrite(f.fileno(),b"x",r.PAGE)
            self.assertEqual(r.resident(f),1)
            os.pwrite(f.fileno(),b"x",0)
            self.assertEqual(r.resident(f),2)
            with patch.object(os,"geteuid",return_value=-1), self.assertRaises(ValueError):
                r.resident(f)
        r.counters(r.process(os.getpid()),r.COUNTERS)


if __name__=="__main__":
    unittest.main()
