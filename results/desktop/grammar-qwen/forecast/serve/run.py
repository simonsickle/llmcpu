"""Compare early and wider source drafts on one bundled Linux server build."""
from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
from hashlib import file_digest
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import schema_protocol as p
from schema_protocol import need

HERE=Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def manifest(s):
    need(not (s/"build/desktop/bin/llama-server").exists(),"Shadowed CPU runtime")
    files={k:s/k for k in (p.BINARY,)}
    files.update({str(path.relative_to(s)):path for pattern in ("src/desktop/*","scripts/*.py")
                  for path in s.glob(pattern) if path.is_file()})
    files.update({"driver/"+k:HERE/k for k in ("run.py","schema_protocol.py")})
    return "".join(sha(path)+"  "+name+"\n" for name,path in sorted(files.items())).encode()


def publish(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
        os.link(out.name,path)


def stamp(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_ctime_ns,st.st_mtime_ns


@contextmanager
def inputs(s,model,cfg,pins):
    affinity=set(p.CPUS)
    need(sys.platform=="linux" and os.sched_getaffinity(0)==affinity,"Run on Linux CPUs 0,2,4")
    need(model.name==cfg["filename"] and model.is_file(),"Wrong GGUF file")
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        st=os.fstat(f.fileno())
        identity=stamp(st)
        need(st.st_size==cfg["size"] and file_digest(f,"sha256").hexdigest()==cfg["model_sha256"],"GGUF digest")
        def check():
            need(stamp(model.stat())==stamp(os.fstat(f.fileno()))==identity and
                 os.sched_getaffinity(0)==affinity,"Model or affinity changed")
        check()
        yield check
        check()
        need(pins==manifest(s),"Source or server changed")


def launch(local,model,cfg,phase,arm,names):
    seed,wide,limit=p.ARMS[arm]
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(LLMCPU_SOURCE="1",LLMCPU_SCHEMA_SOURCE="1",LLMCPU_ROW_PROBE="1",LLMCPU_STABLE="15",
               LLMCPU_SCHEMA_SEED=str(seed),LLMCPU_SCHEMA_WIDE=str(wide))
    if phase!="time":
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if phase=="avx2":
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    rows=[]
    draft=None if arm=="direct" else "schema"
    with patch.dict(os.environ,env,clear=True),local.running(
            model,"cpu",len(p.CPUS),p.CTX,weights="mapped",mask=p.MASK,batch_mask=p.MASK,
            batch_threads=len(p.CPUS),ubatch_size=512,bench=True,record_ids=True,
            draft=draft,draft_tokens=limit,extra=("-lv","4")) as client:
        need(client.binary.samefile(local.ROOT/p.BINARY) and client.weights=="mapped" and
             client.checkpoints_disabled and client.ubatch_size==512,"Server setup")
        need(client.json("/props")["default_generation_settings"]["n_ctx"]==p.CTX,"Wrong context")
        for key in ["plain",*names,"plain"]:
            text,schema,_,steps=p.TASKS[key]
            reply=local.chat(client,local.user_turn([],text),steps,cache=False,display=False,
                             schema=schema,record_limit=True)
            rows.append(dict(case=key,**reply))
        # Keep diagnostic HTTP requests out of the timed sequence.
        for row in rows:
            text,schema,_,_=p.TASKS[row["case"]]
            data=local.chat_template(client,local.user_turn([],text),False,schema)
            rendered=client.json("/apply-template",data)["prompt"]
            row["prompt"]=client.json("/tokenize",dict(content=rendered,add_special=True,parse_special=True))["tokens"]
    keep=("llmcpu checked grammar head ","llmcpu verification order ","llmcpu grammar ",
          "llmcpu schema rows ","using device CUDA")
    signals=[k for k in client.evidence if k.startswith(keep) or
             (k.startswith("llmcpu ") and any(t in k for t in ("AVX2","AVX-512","VNNI")))]
    return dict(arm=arm,threads=client.batch["threads"],mask=client.batch["mask"],seed=seed,wide=wide,
                limit=limit,signals=signals,events=[k for k in client.evidence if k.startswith(p.TRACE)],rows=rows)


def live(args,pins,proof):
    phase=args.action
    s=args.source.resolve(strict=True)
    need(manifest(s)==pins,"Server, controller or sources differ from launch manifest")
    cfg=p.config(args.model,pins)
    if proof:
        parent=p.validate(proof,pins)
        need(parent["config"]==cfg and parent["phase"]=="proof","Wrong reference")
        if phase=="time":
            need(p.approved(parent["summary"]),"No qualified timed workload")
    sys.path.insert(0,str(s/"scripts"))
    import local
    need(local.ROOT==s,"Wrong launcher")
    model=local.resolve_model(args.model)
    data=dict(config=cfg,phase=phase,rounds=[],proof_sha256=p.digest(proof) if proof else None)
    rejected=args.out.with_suffix(".rejected.json")
    need(not os.path.lexists(args.out) and not os.path.lexists(rejected),"Choose a fresh output path")
    try:
        with inputs(s,model,cfg,pins) as check:
            for order,names in p.schedule(phase):
                group=dict(order=order,cases=names,runs={})
                data["rounds"].append(group)
                for arm in order:
                    check()
                    run=launch(local,model,cfg,phase,arm,names)
                    group["runs"][arm]=run
                    p.audit_run(cfg,phase,arm,run,names)
                    check()
        data["summary"],_=p.analyze(data,pins,proof)
        raw=p.encode(data)
        p.validate(raw,pins,proof)
        publish(args.out,raw)
    except BaseException:
        if data["rounds"]:
            publish(rejected,p.encode(data))
        raise


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","proof","avx2","time","audit"))
    cli.add_argument("--source",type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--pins",type=Path,required=True)
    cli.add_argument("--model",choices=tuple(p.MODELS))
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    os.umask(0o077)
    if args.action in ("prepare","preflight"):
        need(args.source and not args.out and not args.proof,"Source only")
        pins=manifest(args.source.resolve(strict=True))
        cfg=p.config(next(iter(p.MODELS)),pins)
        if args.action=="prepare":
            need(args.server_sha==cfg["server_sha256"],"New server hash")
            publish(args.pins,pins)
        need(pins==args.pins.read_bytes(),"Different inputs")
        print("PASS launch manifest",p.digest(pins))
        return
    need(args.out,"Supply a record")
    pins=args.pins.read_bytes()
    proof=args.proof.read_bytes() if args.proof else None
    if args.action!="audit":
        need(args.source and args.model and (args.action!="proof")==bool(proof),"Model, source and proof")
        live(args,pins,proof)
    doc=p.validate(args.out.read_bytes(),pins,proof)
    need(not args.model or doc["config"]["model"]==args.model,"Model label")
    sys.stdout.buffer.write(p.console(doc))


if __name__=="__main__":
    main()
