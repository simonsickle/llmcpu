"""Offline command timing and rejection tests. Does not load a model or start a server."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import chat

PINS = Path(__file__).resolve().parent/"after.sha256"


def document(ids,expected,proof=None):
    """Build a synthetic command pair or timing run using the archived answer."""
    doc = dict(phase="time" if proof is not None else "check",inputs=deepcopy(ids),
               proof_sha256=chat.sha256(proof).hexdigest() if proof is not None else None,runs=[])
    start = 1
    for pair in (chat.ORDER if proof is not None else ["AB"]):
        for arm in pair:
            tuned = arm=="B"
            seconds = 20 if tuned else 30
            prompt = [chat.clock.MASK,chat.clock.PACK,chat.clock.MARK] if tuned else []
            evidence = [chat.RAW,*prompt,*chat.FOUR.MARKERS]
            timing = dict(prompt_n=expected["prompt"],predicted_n=expected["predicted"],cache_n=0,
                          prompt_ms=(seconds-3)*1000)
            result = dict(text=expected["answer"],finish=expected["finish"],timings=timing,
                          ttft_s=seconds-3,visible_s=seconds-3,wall_s=seconds-2)
            report = dict(chat=result,evidence=evidence,batch=deepcopy(expected["batch"]),
                          weights="mapped",setup_s=1.0)
            end = start+seconds*10**9
            doc["runs"].append(dict(arm=arm,argv=chat.COMMANDS[arm].copy(),env=chat.ENV[arm].copy(),
                                     status=[chat.STATUS,chat.FOUR.ON] if tuned else [],
                                     stdout=result["text"]+"\n",exit=0,report=report,
                                     clock_ns=[start,end-10**9,end]))
            start = end+1
    doc["summary"] = chat.evaluate(doc,ids,expected,proof)
    return doc


class Commands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = chat.identities(SimpleNamespace(pins=PINS,server_sha=chat.BINARY))
        cls.expected = chat.reference()

    def setUp(self):
        self.check = document(self.ids,self.expected)
        self.proof = json.dumps(self.check).encode()
        self.doc = document(self.ids,self.expected,self.proof)

    def reject(self,fn):
        data = deepcopy(self.doc)
        fn(data["runs"])
        with self.assertRaises(ValueError):
            chat.validate(data,self.ids,self.expected,self.proof)

    def test_valid(self):
        chat.validate(self.check,self.ids,self.expected)
        chat.validate(self.doc,self.ids,self.expected,self.proof)
        self.assertEqual("".join(r["arm"] for r in self.doc["runs"]),"ABBABAAB")
        self.assertEqual(self.doc["summary"]["command_ms"]["ratios"],[1.5]*4)
        self.assertEqual(self.doc["summary"]["stdout_ms"]["wins"],4)
        self.assertEqual(self.expected["answer"],"oak, ash, birch")
        self.assertEqual(self.expected["finish"],"stop")

    def test_inputs(self):
        self.assertEqual(self.ids["files"][chat.SERVER],chat.BINARY)
        with TemporaryDirectory() as tmp:
            bad = Path(tmp)/"other"
            bad.write_bytes(PINS.read_bytes()+PINS.read_bytes())
            with self.assertRaises(ValueError):
                chat.identities(SimpleNamespace(pins=bad,server_sha=chat.BINARY))
            with self.assertRaises(ValueError):
                chat.identities(SimpleNamespace(pins=PINS,server_sha="0"*64))

    def test_controls(self):
        self.reject(lambda r:r[0]["env"].pop("LLMCPU_KV512_PREFETCH"))
        self.reject(lambda r:r[1]["env"].update(LLMCPU_FA512="1"))
        self.reject(lambda r:r[0]["argv"].pop())
        self.reject(lambda r:r[1]["argv"].append("--weights"))
        self.reject(lambda r:r[1]["status"].pop())
        self.reject(lambda r:r[0]["status"].append(chat.FOUR.ON))

    def test_dispatch(self):
        for i,markers in ((0,[chat.RAW,*chat.FOUR.MARKERS]),
                          (1,[chat.clock.MARK,chat.clock.MASK,chat.clock.PACK])):
            for marker in markers:
                with self.subTest(arm=i,trace=marker):
                    self.reject(lambda r:r[i]["report"]["evidence"].remove(marker))
        self.reject(lambda r:r[0]["report"]["evidence"].insert(0,chat.clock.MARK))
        self.reject(lambda r:r[1]["report"]["evidence"].insert(1,"llmcpu tiled attention max AVX-512"))
        self.reject(lambda r:r[0]["report"]["evidence"].append("llmcpu slots scores abc"))

    def test_work(self):
        self.reject(lambda r:r[1]["report"]["chat"]["timings"].update(cache_n=256))
        self.reject(lambda r:r[0]["report"]["chat"]["timings"].update(prompt_n=3263))
        self.reject(lambda r:r[0]["report"]["chat"].update(finish="length"))
        self.reject(lambda r:r[0]["report"].update(weights="repack"))
        self.reject(lambda r:r[1].update(stdout="oak, ash, birch"))
        self.reject(lambda r:r[1].update(exit=1))

    def test_prerequisite_and_time(self):
        with self.assertRaises(ValueError):
            chat.validate(self.doc,self.ids,self.expected,self.proof+b"\n")
        self.reject(lambda r:r[1].update(clock_ns=r[0]["clock_ns"]))
        self.reject(lambda r:r.reverse() or r[0].update(arm="B"))
        self.reject(lambda r:r[1]["report"]["chat"].update(wall_s=0))
        self.reject(lambda r:r[0]["report"]["chat"]["timings"].update(prompt_ms=float("nan")))
        self.doc["summary"]["command_ms"]["median"] = 7
        with self.assertRaises(ValueError):
            chat.validate(self.doc,self.ids,self.expected,self.proof)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--pins",type=Path,default=PINS)
    args,other = p.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*other])
