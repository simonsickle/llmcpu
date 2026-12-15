"""Mutation checks for the dense study. No test fixtures are saved."""
import json
import unittest

import archive
import review as r

MODEL = "qwen2.5-1.5b"
SERVER = "a"*64
PROOF = "dense53-directory_" + MODEL
RAW = "dense53cli-raw_" + MODEL


def directory(model=MODEL):
    meta = dict(model=model, model_sha256=r.audit.MODELS[model][1], server_sha256=SERVER,
                workers=[0,2,4], weights="mapped", ubatch=256, context=2048, scenario="directory",
                steps=8, documents_sha256=r.transport.DOCS, avx2=False)
    group = {}
    for arm in ("fresh","blocks","automatic"):
        rows = []
        for n,name in enumerate(r.transport.PEOPLE):
            hit = 0 if not n or arm=="fresh" else (1024 if arm=="blocks" else 1025)
            rows.append(dict(name=name, ids=[55]*1025+[n], tokens=list(range(8)), text_sha256="2"*64,
                             prompt_n=1026-hit, cache_n=hit, prompt_ms=600., predicted_ms=500.,
                             wall_s=2., ttft_s=1., scores=["3"*64]*8))
        group[arm] = dict(rows=rows, setup_s=1., wall_s=17.,
                          trace=["llmcpu prefix blocks 1025 1026 1026 1024"]*7 if arm=="blocks" else [],
                          events=["llmcpu Q4_K raw GEMV AVX-512 VNNI","llmcpu greedy AVX2"])
    return dict(meta=meta, scores=True, proof_sha256=None, rounds=[group])


def pair(doc):
    return json.dumps(doc).encode(),r.release.transcript(doc)


def command(model, mode, raw=None):
    v = r.transport
    if mode == "raw":
        r.denseproof.bind_bytes(v, raw, model, SERVER)
    smoke = mode=="smoke"
    m = v.metadata(model, mode=="raw", smoke, SERVER)
    names = ["Amina","Clara","short","repeat"] if smoke else v.PEOPLE
    rows = [dict(id=k, response="a", stop="eos", prompt_tokens=4 if k=="short" else 1026,
                 generated_tokens=1) for k in names]
    out = v.stdout(rows,m)
    calls = [v.launch(m,arm,i,out,None if smoke else (2 if arm==v.A else 1)*10**9)
             for i,order in enumerate(v.order(smoke),1) for arm in order]
    return dict(meta=m, answers=rows, launches=calls, summary=v.summarize(rows,calls,smoke))


def cli_pair(doc):
    raw = json.dumps(doc).encode()
    return raw, r.command_console(doc,raw)


class Evidence(unittest.TestCase):
    def test_labels(self):
        item = directory()
        data,log = pair(item)
        ok = r.evaluate({PROOF:(data,log)},SERVER)
        self.assertEqual(ok["scores"][MODEL]["directory"]["totals"]["float_values"],9723904)
        for key in ("dense53-edges_"+MODEL,"dense53-avx2_"+MODEL,"dense53-directory_qwen3-4b"):
            with self.assertRaises(ValueError):
                r.evaluate({key:(data,log)},SERVER)
        with self.assertRaises(ValueError):
            r.evaluate({PROOF:(data,log[:-1])},SERVER)
        with self.assertRaises(ValueError):
            r.evaluate({PROOF:(data,log)},SERVER,True)
        with self.assertRaises(ValueError):
            r.evaluate({PROOF:(data,log)})

    def test_proof(self):
        doc = directory()
        run = doc["rounds"][0]
        with self.assertRaises(ValueError):
            r.audit.decode(b'{"scores":true,"scores":false}')
        for target,key,value in [(run["blocks"]["trace"],1,"llmcpu prefix blocks 1025 1026 1026 1025"),
                                 (run["blocks"]["rows"][3]["scores"],4,"4"*64),
                                 (run["automatic"]["rows"][1]["tokens"],3,7),
                                 (run["fresh"],"events",["llmcpu greedy AVX2"]),
                                 (doc["meta"],"workers",[0,1,2])]:
            old,target[key] = target[key],value
            with self.assertRaises(ValueError):
                r.evaluate({PROOF:pair(doc)},SERVER)
            target[key] = old

    def test_cli(self):
        for model in r.MODELS:
            for mode in ("smoke","chat"):
                doc = command(model,mode)
                label = f"dense53cli-{mode}_{model}"
                info = r.evaluate({label:cli_pair(doc)},SERVER)["commands"][model][mode]
                if mode=="smoke":
                    self.assertNotIn("timing",info)
                else:
                    self.assertEqual(info["timing"]["paired"],2)
                doc["launches"][-1]["status"] = 1
                with self.assertRaises(ValueError):
                    r.evaluate({label:cli_pair(doc)},SERVER)

    def test_timing(self):
        doc = directory()
        raw,log = pair(doc)
        timing = dict(doc, scores=False, proof_sha256=r.checksum(raw), rounds=[])
        for group in r.audit.ORDER:
            arms = {k:doc["rounds"][0][k] for k in group}
            for run in arms.values():
                for row in run["rows"]:
                    row.pop("scores",None)
            timing["rounds"].append(arms)
        label = "dense53-time_" + MODEL
        timed = pair(timing)
        result = r.evaluate({PROOF:(raw,log),label:timed},SERVER)
        self.assertIn(b"dense53-time_",archive.summary_text(result))
        with self.assertRaises(ValueError):
            r.evaluate({PROOF:(raw+b" ",log),label:timed},SERVER)

    def test_raw_link(self):
        raw,log = pair(directory())
        doc = command(MODEL,"raw",raw)
        cli = cli_pair(doc)
        for altered in (None,raw+b"\n"):
            records = {RAW:cli}
            if altered:
                records[PROOF] = altered,log
            with self.assertRaises(ValueError):
                r.evaluate(records,SERVER)
        summary = r.evaluate({PROOF:(raw,log),RAW:cli},SERVER)
        self.assertIn(b"dense53cli-raw_",archive.summary_text(summary))
        for target,key,value in [(doc["answers"][1],"prompt_tokens",1027),
                                 (doc["meta"],"raw_proof_sha256","b"*64),
                                 (doc["summary"]["timing"],"wins",2)]:
            old,target[key] = target[key],value
            with self.assertRaises(ValueError):
                r.evaluate({PROOF:(raw,log),RAW:cli_pair(doc)},SERVER)
            target[key] = old


if __name__ == "__main__":
    unittest.main()
