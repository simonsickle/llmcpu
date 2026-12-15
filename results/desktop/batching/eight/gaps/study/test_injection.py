"""Check the Popen environment boundary without opening a server or invoking a model."""
from contextlib import contextmanager,redirect_stdout
import io
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cases as c
import run
import verify as v
from test_gap import fixture


class Launch(unittest.TestCase):
    def test_injection_after_scrub(self):
        doc=fixture("rows")
        args=SimpleNamespace(variant="rows",profile="smoke",alias="qwen3-0.6b",avx2=False,
                             binary=Path("FAKE_SERVER"),model=Path("FAKE_GGUF"))
        ref=doc.pop("launches")
        doc["launches"]=[]
        sent=[]
        for arm,expected in zip(c.ARMS,ref):
            token_map={text:doc["tokenization"][key] for key,text in c.texts("smoke").items()}
            seen={r["case"]:r for r in expected["rows"]}
            events=expected["trace"]+[f"llmcpu delivered {i}" for i in expected["delivered"]]
            if expected["ordered"]: events.append("llmcpu independent rows 3")
            client=SimpleNamespace(evidence=events,json=lambda path,payload:dict(tokens=token_map[payload["content"]]))

            def stub(argv,**kwargs):
                sent.append(kwargs["env"].copy())

            @contextmanager
            def server(opts,n,binary,mode):
                self.assertEqual((n,mode),(1,"solo") if arm=="solo" else (8,"pool8"))
                cmd=[binary,"-m",opts.model,*v.flags(arm)]
                cmd[cmd.index("--port")+1]="12345"
                env=v.controls(mode,False)
                self.assertNotIn("LLMCPU_SLOT_GAPS",env)
                subprocess.Popen(cmd,env=env)
                yield client

            def fake_wave(http,conn,jobs,ids,serial):
                return [seen[job[0]] for job in jobs]

            m=expected["metrics"]
            end=dict(n_decode_total=float(m["calls"]),prompt_tokens_total=float(m["prompt"]),
                     tokens_predicted_total=float(m["tokens"]))
            start=dict.fromkeys(end,0.)
            replies=iter((start,end))
            helper=SimpleNamespace(server=server,counters=lambda client:next(replies),
                                   check_trace=lambda *a:expected["kernels"])
            with patch.object(subprocess,"Popen",stub),patch.object(run,"run_wave",fake_wave),redirect_stdout(io.StringIO()):
                run.launch(args,helper,doc,arm)
        self.assertEqual(sent,[v.controls(arm,False) for arm in c.ARMS])
        self.assertTrue(v.evaluate(doc)["passed"])


if __name__=="__main__":
    unittest.main()
