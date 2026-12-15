"""Offline controls. All fabricated prompts stay in memory and outside the archive."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import archive
from banks import Banks
import verify as v


def fake(label="cross54-smoke-q3"):
    meta = v.metadata(label, v.SERVER)
    qwen = meta["model"] == "qwen3-0.6b"
    group = {}
    for policy in ("fresh","adjacent","banks"):
        traces, rows = [], []
        three = policy == "banks"
        plan = Banks(3 if three else 1)
        history = {}
        for i,(key,n,b) in enumerate(v.shape(meta["scenario"])):
            if n is None:
                b = i % 3
                ids = [4 if b<2 else 5]*256 + [10+b]*768 + [i]
            else:
                ids = [b]*n
            slot, amount = plan.select(ids)
            if policy == "fresh":
                amount = 0
            elif slot in history:
                older = history[slot]
                stored = older["ids"]+older["tokens"][:-1]
                length = v.audit.lcp(stored, ids)
                traces.append(f"llmcpu prefix blocks {length} {len(older['ids'])} {len(ids)} {amount}")
            plan.commit(slot, ids)
            count = len(ids)-amount
            tokens = [i+42]*meta["steps"]
            hashes = [f"{100*i+j:064x}" for j in range(len(tokens))]
            row = dict(key=key, ids=ids, slot=slot, cache_n=amount, prompt_n=count, tokens=tokens,
                       text_sha256="a"*64, scores=hashes, wall_s=0.5, ttft_s=0.2)
            for j, token in enumerate(tokens):
                pos = len(ids)-1+j
                traces.append(f"llmcpu slots view {int(three)} {1 if j else count} {slot} "
                              f"{pos if j else amount} {int(not j)} 1 {0 if j else count}")
                traces.append(f"llmcpu slots scores {slot} {pos} {int(not j)} {meta['width']} {hashes[j]}")
                traces.append(f"llmcpu delivered {token}")
            history[slot] = row
            rows.append(row)
        ops = (["llmcpu Q8_0 16-token prompt AVX-512 VNNI", "llmcpu Q8_0 GEMV AVX-512 VNNI"]
               if qwen else ["llmcpu Q4_K raw GEMV AVX-512 VNNI"])
        group[policy] = dict(rows=rows, trace=traces, events=sorted([*ops,"llmcpu greedy AVX2"]),
                             setup_s=0.1, wall_s=10.0, bank_bytes=v.payload(meta["model"]) if three else 0,
                             initial_kib=dict(VmRSS=1000,VmHWM=1000), final_kib=dict(VmRSS=1200,VmHWM=1400))
    return dict(meta=meta,scores=True,proof_sha256=None,rounds=[group])


def timing(proof):
    oracle = json.loads(proof)
    template = oracle["rounds"][0]
    del template["fresh"]
    for run in template.values():
        for row in run["rows"]:
            del row["scores"]
        run["trace"] = [s for s in run["trace"] if not s.startswith("llmcpu slots ")]
    groups = []
    for i, secs in enumerate((5,8,10,20)):
        order = ("adjacent","banks") if i in (0,3) else ("banks","adjacent")
        group = {k:template[k].copy() for k in order}
        group["banks"]["wall_s"] = secs
        groups.append(group)
    return dict(meta=oracle["meta"], scores=False, proof_sha256=v.checksum(proof), rounds=groups)


class Checks(unittest.TestCase):
    def test_slots(self):
        for case in ("smoke","edges"):
            for key in v.MODELS:
                name = f"cross54-{case}-{key}"
                doc = fake(name)
                self.assertEqual(len(v.validate(name,doc)), 4 if case == "smoke" else 13)
        self.assertEqual(v.payload("qwen3-0.6b"), 224*2**20)
        self.assertEqual(v.payload("granite-moe"), 96*2**20)

    def test_independent_allocator(self):
        # IDs in old answers can extend raw matching but count for no cache credit.
        a = dict(ids=[1]*256, tokens=[1]*260)
        b = dict(ids=[2]*769, tokens=[2]*260)
        c = dict(ids=[3]*769, tokens=[3]*260)
        self.assertEqual(v.credits([(0,a)], [1]*512, "adjacent"),
                         (0,0,"llmcpu prefix blocks 512 256 512 0"))
        state = [(2,b),(1,c),(4,a)]
        self.assertEqual(v.credits(state,[2]*300+[9]*469,"banks")[:2],(2,0))
        self.assertEqual(v.credits(state,[2]*512,"banks")[:2],(0,256))
        state[2] = (4,b)
        self.assertEqual(v.credits(state,[4]*512,"banks")[:2],(1,0))
        self.assertEqual(v.credits(state,[2]*1024,"banks")[:2],(0,768))

    def test_malformed(self):
        label = "cross54-smoke-q3"
        doc = fake(label)
        g = doc["rounds"][0]["banks"]
        row = g["rows"][-1]
        for target,key,value in (
            (doc["meta"],"cpus",[0,1,2]), (doc["meta"],"avx2",0), (doc["meta"],"ctx",6144),
            (doc["meta"],"model_sha256","a"*64), (doc["meta"]["sources"],"run.py","1"*64),
            (doc,"proof_sha256","e"*64), (row,"key","1-0"), (row,"cache_n",True), (row,"slot",2),
            (row,"ttft_s",float("nan")), (row,"wall_s",0.01), (row,"text_sha256","b"*64),
            (row["tokens"],0,False), (row["ids"],0,99), (row["scores"],0,"0"*64),
            (g,"events",["llmcpu greedy AVX2"]), (g,"bank_bytes",96*2**20),
            (g,"setup_s",float("inf")), (g,"wall_s",1), (g["final_kib"],"VmHWM",995),
            (g["trace"],0,"llmcpu slots view 0 257 0 0 1 1 257"), (g["trace"],-1,"llmcpu delivered 74"),
        ):
            with self.subTest(key=key, value=value):
                old, target[key] = target[key], value
                with self.assertRaises(ValueError):
                    v.validate(label,doc)
                target[key] = old
        v.validate(label,doc)
        doc["rounds"][0] = dict(reversed(doc["rounds"][0].items()))
        with self.assertRaises(ValueError):
            v.validate(label,doc)

    def test_binding(self):
        label = "cross54-smoke-q3"
        doc = fake(label)
        data = archive.encode(doc)
        out = v.transcript(doc)
        self.assertEqual(archive.evaluate({label:(data,out)})[label]["fp32_per_arm"], 1823232)
        for bad in (out[:-1],out.replace(b"KiB ",b"KiB"),out.replace(b"256",b"255")):
            with self.assertRaises(ValueError):
                archive.evaluate({label:(data,bad)})
        with self.assertRaises(ValueError):
            archive.evaluate({label:(data,out)}, complete=True)
        with self.assertRaises(ValueError):
            v.audit.decode(b'{"meta":{},"meta":{}}')

    def test_timing(self):
        label = "cross54-time-q3"
        doc = fake("cross54-directory-q3")
        raw = json.dumps(doc).encode()
        sample = timing(raw)
        with self.assertRaises(ValueError):
            v.validate(label,sample,proof=raw+b" ")
        with self.assertRaises(ValueError):   # independent prompt IDs cannot be fabricated
            v.validate(label,sample,proof=raw)
        with patch.object(v,"input_check",return_value=None):
            self.assertEqual(len(v.validate(label,sample,proof=raw)),8)
            info = archive.describe(sample)
            self.assertEqual(info["timing"]["queue"]["ratios"],[2,1.25,1,0.5])
            self.assertEqual(info["timing"]["queue"]["wins"],2)
            self.assertEqual(info["timing"]["queue"]["paired"],1.125)
            swapped = deepcopy(sample)
            swapped["rounds"].reverse()
            swapped["rounds"][0] = dict(reversed(swapped["rounds"][0].items()))
            with self.assertRaises(ValueError):
                v.validate(label,swapped,proof=raw)
            sample["rounds"][0]["banks"]["rows"][0]["text_sha256"] = "c"*64
            with self.assertRaises(ValueError):
                v.validate(label,sample,proof=raw)


if __name__ == "__main__":
    unittest.main()
