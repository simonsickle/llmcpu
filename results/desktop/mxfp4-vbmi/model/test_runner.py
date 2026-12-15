"""Exercise the live launcher's input and delivery protocol entirely in memory."""
from contextlib import contextmanager,redirect_stdout
import io
import os
from types import SimpleNamespace
from unittest.mock import patch

import audit
import fixtures
import run


def step():
    plan = audit.PLAN["step"]
    args = SimpleNamespace(case="step",meta=fixtures.META,
                           paths=dict(reference="ref",checker="new",model="gguf"))
    expected=fixtures.score("step")

    def fake_stream(f,n,on_row):
        assert not f.read() and n==16
        control=expected["runs"]["upstream"]
        for i,w in zip(control["inputs"],control["winners"]):
            on_row(i,w,b"")
        return control["scores"],list(zip(control["winners"],[bytes.fromhex("a"*64)]*n))

    args.check = SimpleNamespace(read_stream=fake_stream)
    args.verify = lambda:None

    @contextmanager
    def fake_process(cmd,env,stdin,stdout,stderr):
        assert cmd[1:]==["gguf","3","3","1","32","16"]
        assert stdin.read()==b""
        arm = "upstream" if cmd[0]=="ref" else "candidate" if "LLMCPU_MX_VBMI" in env else "mapped"
        assert cmd[0]==("ref" if arm=="upstream" else "new")
        assert env.get("LLMCPU_MX_VBMI")==("1" if arm=="candidate" else None)
        assert env["LLMCPU_CHECK_ROW_MAJOR"]==env["LLMCPU_DEMAND"]=="1"
        assert "LLMCPU_NO_MXFP4" not in env
        lines = fixtures.markers(arm,plan)
        stderr.write(("\n".join("..." + s if s.startswith("llmcpu ") else s for s in lines)+"\n").encode())
        yield SimpleNamespace(stdout=io.BytesIO(run.struct.pack("<32i",*range(32))),wait=lambda timeout:0)

    log = []
    with (patch.object(run.subprocess,"Popen",fake_process),
          patch.object(run.tempfile,"TemporaryFile",io.BytesIO),
          patch.dict(os.environ,LLMCPU_NO_MXFP4="1"),redirect_stdout(io.StringIO())):
        report=run.scores(args,log.append)
    assert [row["arm"] for row in log[1:]]==list(audit.EXACT)
    assert audit.score_report(report)["winners"]==list(range(33,49))


def timing():
    template=fixtures.timing()
    settings=template["settings"]
    prompt=template["prompt"]
    args = SimpleNamespace(meta=template["meta"],paths=dict(model="never-open",server="new"),
                           resident=lambda:17,reads=None)
    snap = template["rounds"][0]["mapped"]["requests"][0]["before"]

    def measure(client,ids,n,expected):
        assert ids==prompt and n==8 and expected==32
        return dict(tokens=list(range(32,40)),text="one",ttft_s=.25,wall_s=.5,
                    timings=dict(cache_n=0,draft_n=0,prompt_n=32,predicted_n=8,
                                 prompt_ms=200.,predicted_ms=300.))

    corrupt = False
    diagnostic = False
    @contextmanager
    def running(model,backend,count,ctx,**kw):
        assert (model,backend,count,ctx)==("never-open","cpu",3,2048)
        assert kw["mask"]==kw["batch_mask"]=="0x15" and kw["record_ids"] and kw["bench"]
        assert "--no-warmup" in kw["extra"] and os.environ["LLMCPU_STARTUP_PROBE"]=="0"
        assert kw["weights"]=="mapped"
        arm="candidate" if "LLMCPU_MX_VBMI" in os.environ else "mapped"
        assert os.environ.get("LLMCPU_MX_VBMI")==("1" if arm=="candidate" else None)
        assert "LLMCPU_CHECK_ROW_MAJOR" not in os.environ
        c = SimpleNamespace(binary=args.local.runtime(),weights=kw["weights"],
            pid=0,setup=1.,started=0.,fast_prefill=False,screen_vocab=False,checkpoints_disabled=True,
            batch=dict(threads=count,mask="0x15",strict=False,min_tokens=2,
                       expert_rows=0,expert_strip=0,matrix_rows=0))
        yield c
        ids = list(range(32,40))*(1 if diagnostic else 2)
        if corrupt:
            ids[-1]=93
        raw = [*fixtures.markers(arm,[32]+[1]*7 if diagnostic else None,server=True),*(f"llmcpu delivered {t}" for t in ids)]
        c.evidence=args.local.trace_evidence("\n".join(raw).encode())
    args.local=SimpleNamespace(trace_evidence=lambda b:b.decode().splitlines(),
                               measure=measure,running=running,runtime=lambda:None)

    def exercise(arm,inspect=False):
        nonlocal diagnostic
        diagnostic=inspect
        times=(2.,2.5,4.) if inspect else (2.,2.5,3.,3.5,4.)
        with (patch.object(run,"snapshots",return_value=snap),
              patch.object(run.time,"perf_counter",side_effect=times)):
            record=run.server(args,arm,prompt,settings,inspect=inspect)
            assert audit.launch_check(record,arm,settings,inspect=inspect)[0]==list(range(32,40))

    for arm in audit.COMPARE:
        exercise(arm)
    exercise("candidate",inspect=True)
    corrupt=True
    fixtures.reject(exercise,"candidate")


if __name__=="__main__":
    step()
    timing()
    print("Live protocol mocks passed for all three checker arms, two server arms and a failed delivery.")
