"""Model-free checks against the two earlier verified CLI captures."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chat


class Commands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = chat.reference()

    def example(self, pack=True, mask=True, proof=None):
        ids = dict(pack=pack, mask=mask)
        doc = dict(phase="time" if proof else "check", inputs=ids, runs=[],
                   proof_sha256=sha256(proof).hexdigest() if proof else None)
        for i, arm in enumerate("".join(chat.ORDER) if proof else "AB"):
            enabled = arm == "B"
            argv = chat.live.ARGS + (["--tuned-ops"] if enabled else [])
            trace = ["llmcpu Q8_0 GEMV AVX-512 VNNI"]
            status = []
            if enabled:
                trace += ([chat.PACK] if pack else []) + [chat.MARK] + ([chat.MASK] if mask else []) + chat.live.MARKERS
                label = "qwen3-0.6b Prompt attention used AVX-512"
                status = [chat.preset.MESSAGE, label + (", key transpose" if pack else "") +
                          (", uniform masks" if mask else "") + "."]
            start, ms = 1+i*12000000000, (5000 if enabled else 10000)
            timing = dict(prompt_n=5242, predicted_n=4, prompt_ms=ms*.6)
            reply = dict(text="50%", finish="stop", ttft_s=.1, visible_s=.2, wall_s=ms/1200, timings=timing)
            record = dict(batch=self.expected["batch"], weights="mapped", chat=reply, setup_s=.2, evidence=trace)
            doc["runs"].append(dict(arm=arm, argv=argv, report=record, stdout="50%\n", status=status,
                                    clock_ns=[start,start+ms*700000,start+ms*1000000], exit=0))
        doc["summary"] = chat.evaluate(doc, ids, self.expected, proof)
        return doc

    def test_dispatch(self):
        for pack in (True, False):
            for mask in (True, False):
                doc = self.example(pack,mask)
                trace = doc["runs"][1]["report"]["evidence"]
                if mask:
                    trace.remove(chat.MASK)
                    trace.insert(0, chat.MASK)
                chat.validate(doc,doc["inputs"],self.expected)

    def test_conditions(self):
        doc = self.example()
        for mutate in (
            lambda r:r.update(exit=1), lambda r:r.update(stdout="50%"),
            lambda r:r["argv"].append("--draft"), lambda r:r["status"].pop(),
            lambda r:r["report"]["evidence"].append(chat.PACK),
            lambda r:r["report"]["evidence"].remove(chat.MARK),
            lambda r:r["report"]["evidence"].append("llmcpu slots scores 0"),
            lambda r:r["report"]["chat"]["timings"].update(cache_n=256),
            lambda r:r["report"]["chat"]["timings"].update(prompt_ms=float("nan")),
            lambda r:r["report"]["chat"].update(finish="length"),
            lambda r:r["report"]["chat"].update(ttft_s=2), lambda r:r.update(clock_ns=[3,2,1])):
            copy = deepcopy(doc)
            mutate(copy["runs"][1])
            with self.assertRaises(ValueError):
                chat.validate(copy,doc["inputs"],self.expected)

    def test_pairs(self):
        proof = json.dumps(self.example()).encode()
        doc = self.example(proof=proof)
        ids = doc["inputs"]
        chat.validate(doc,ids,self.expected,proof)
        self.assertEqual(doc["summary"]["command_ms"]["ratios"], [2]*4)
        self.assertEqual(doc["summary"]["stdout_ms"]["wins"], 4)
        for invalid in (None, proof+b" "):
            with self.assertRaises(ValueError):
                chat.validate(doc,ids,self.expected,invalid)
        doc["runs"][4]["arm"] = "A"
        with self.assertRaises(ValueError):
            chat.validate(doc,ids,self.expected,proof)

    def test_pipe(self):
        record = self.example()["runs"][1]
        def spawn(argv, cwd, stderr, env, **kwargs):
            self.assertEqual(argv[2:], record["argv"])
            self.assertEqual([k for k in env if k.startswith("LLMCPU_")], ["LLMCPU_REPORT_COMMAND"])
            stderr.write(("\n".join(record["status"])+"\nLLMCPU_RESULT "+json.dumps(record["report"])).encode())
            read, write = os.pipe()
            with os.fdopen(write,"wb") as f:
                f.write(b"50%\n")
            reader = os.fdopen(read,"rb",buffering=0)
            def done(timeout):
                with reader:
                    return reader.read(), None
            return SimpleNamespace(stdout=reader, returncode=0, poll=lambda:0, communicate=done)
        row = dict(arm="B", argv=record["argv"])
        with patch.object(chat.sp,"Popen",spawn):
            chat.launch(Path("."),row)
        self.assertEqual(row["stdout"],"50%\n")
        self.assertEqual(row["report"],record["report"])
        self.assertEqual(row["status"],record["status"])
        self.assertEqual(row["clock_ns"],sorted(row["clock_ns"]))

    def test_failure(self):
        def failure(source,row):
            row.update(exit=7,stdout="")
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            args = SimpleNamespace(action="check",source=source,out=source/"failed.json")
            with patch.object(chat.os,"sched_getaffinity",return_value=set(chat.CPU)), \
                    patch.object(chat,"inspect"), patch.object(chat,"launch",failure):
                with self.assertRaises(ValueError):
                    chat.collect(args,{},self.expected,None)
                saved = (source/"failed.rejected.json").read_bytes()
                self.assertEqual(json.loads(saved)["runs"][0]["exit"],7)
                self.assertFalse(args.out.exists())
                with self.assertRaises(ValueError):
                    chat.collect(args,{},self.expected,None)
                self.assertEqual((source/"failed.rejected.json").read_bytes(),saved)

    def test_manifest(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            args = SimpleNamespace(pins=source/"after.sha256",server_sha="1"*64,pack=False,uniform_mask=False)
            line = "2"*64+"  scripts/local.py\n"
            args.pins.write_text(line)
            self.assertEqual(chat.identities(args)["files"]["scripts/local.py"],"2"*64)
            for invalid in (line+line, line.replace("local","../local"), line.replace("local","unknown")):
                args.pins.write_text(invalid)
                with self.assertRaises(ValueError):
                    chat.identities(args)


if __name__ == "__main__":
    unittest.main()
