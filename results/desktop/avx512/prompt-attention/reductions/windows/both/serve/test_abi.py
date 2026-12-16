"""Offline protocol tests with two historical, clock-free score trajectories."""
from copy import deepcopy
import gzip
import json
import unittest

import abi as a


def example(avx2):
    # Pure test data. Exercise both launcher slots with an archived wide trace.
    source_digest = json.loads((a.BUILD/"build.json").read_bytes())["source"]["manifest"]
    changed = a.m.base.manifest((a.BUILD.parent/"max/after.sha256").read_bytes())
    changed.update(a.m.base.manifest((a.BUILD/"after.sha256").read_bytes()))
    link = a.encode(dict(source=source_digest,changed=changed,
                         products=dict(control=a.CONTROL,normal="1"*64,external="2"*64)))
    source,sha,servers = a.inputs(link)
    raw = a.MATH/"raw"/("reduce102-mapped"+("-avx2" if avx2 else "")+"-check.json.gz")
    run = json.loads(gzip.decompress(raw.read_bytes()))
    run["server_sha256"] = servers
    run["sources"] = source
    run["launches"]["plain"] = deepcopy(run["launches"]["wide"])
    with a.driver(source) as (p,_,_):
        run["tools"] = p.tools()
    doc = dict(phase="avx2" if avx2 else "check",runs=run,sources_sha256=sha,
               link_sha256=a.digest(link),driver_sha256=a.digest(a.HERE.joinpath("abi.py").read_bytes()))
    doc["summary"] = a.summarize(doc,link)
    return doc,link


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.auto,cls.link = example(False)
        cls.avx2,_ = example(True)

    def bad(self,doc):
        with self.assertRaises(ValueError):
            a.validate(a.encode(doc),self.link)

    def test_data(self):
        for doc in (self.auto,self.avx2):
            self.assertEqual(a.validate(a.encode(doc),self.link),doc)
            summary = doc["summary"]
            self.assertEqual(summary["trajectory"],"ccf7d22f7cc5c8bf7d425a4800808fbca0a31c3c0e2bd2cfad67d66f41a79be3")
            self.assertEqual(summary["fp32_per_arm"],1_823_232)
            self.assertEqual((summary["prompt_ids"],summary["output_ids"]),(6656,12))
            self.assertEqual(len(summary["references"]),3 if doc is self.auto else 2)
            self.assertEqual(a.console(doc).splitlines()[-1],b"PASS "+a.digest(a.encode(doc)).encode())

    def test_identity(self):
        for k in ("normal","external"):
            doc = deepcopy(self.auto)
            doc["runs"]["server_sha256"][k] = "a"*64
            self.bad(doc)
        for key in ("driver_sha256","link_sha256","sources_sha256"):
            doc = deepcopy(self.auto)
            doc[key] = "a"*64
            self.bad(doc)
        changed = json.loads(self.link)
        changed["products"]["normal"] = changed["products"]["external"]
        with self.assertRaises(ValueError):
            a.inputs(a.encode(changed))
        with self.assertRaises(ValueError):
            a.validate(a.encode(self.auto)+b"\n",self.link)

    def test_switches(self):
        for arm in a.VARIANT:
            doc = deepcopy(self.auto)
            doc["runs"]["launches"][arm]["env"].pop("LLMCPU_FA512_SOFTMAX")
            self.bad(doc)
            doc = deepcopy(self.avx2)
            doc["runs"]["launches"][arm]["env"].pop("LLMCPU_AVX512")
            self.bad(doc)

    def test_markers(self):
        for arm in a.VARIANT:
            for marker in a.EXPECTED:
                doc = deepcopy(self.auto)
                doc["runs"]["launches"][arm]["events"].remove(marker)
                self.bad(doc)
            doc = deepcopy(self.avx2)
            doc["runs"]["launches"][arm]["events"].append(a.MAX)
            self.bad(doc)

    def test_trajectory(self):
        for change in (
            lambda d:d["summary"].update(fp32_per_arm=0),
            lambda d:d["runs"]["rows"][0].update(finish="eos"),
            lambda d:d["runs"]["rows"][2].update(input_sha256="1"*64),
            lambda d:d["runs"]["rows"][1]["tokens"].pop(),
            lambda d:d["runs"]["launches"]["wide"].update(exit_status=1),
            lambda d:d["runs"]["sources"].pop("src/desktop/fa512_external.h"),
        ):
            doc = deepcopy(self.auto)
            change(doc)
            self.bad(doc)

    def test_agreement_does_not_replace_reference(self):
        # Tamper with the same first decision in both traces and the report's
        # own score summary. A comparison of just these two processes would pass.
        doc = deepcopy(self.auto)
        run = doc["runs"]
        previous = run["summary"]["scores"]["512"][0]
        for arm in a.VARIANT:
            events = run["launches"][arm]["events"]
            index, = [i for i,event in enumerate(events) if event.endswith(previous)]
            events[index] = events[index].replace(previous,"a"*64)
        run["summary"]["scores"]["512"][0] = "a"*64
        with self.assertRaisesRegex(ValueError,"Changed work"):
            a.summarize(doc,self.link)


if __name__=="__main__":
    unittest.main()
