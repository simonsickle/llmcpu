"""Exercise a production binary and a new launcher bundle over the same exact inputs."""
from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

import contract as c
from contract import G,Q,O,D,HERE,eq,need,read,digest,sha
import verify

ROOT=next(x for x in HERE.parents if (x/"results/desktop/batching/prefix-blocks/scenarios.py").is_file())
PREFIX=ROOT/"results/desktop/batching/prefix-blocks"
BASE=ROOT/"local-runs/index-check"
NATIVE={
    "kv512.inc":"1654fd0bea9a9455230b3dc0b97078da7f24940db28ae4004bc7563c45f1651e",
    "grouped_attention.inc":"592d0420127704888420e45fbe06cc71fbc0d2de8e109039dcc0dddf9f8cd82e",
    "slot_proof.hpp":"2f3f614c6654f654610b810a6b072dedac80e4a56a17371bfd0ff834d001017b",
}
POLICY={
    "prior":{
        "prefix_blocks.cmake":"b745ff6766a231d3aeaf7b36ca7ebc3cd211008e1ebd0781d9c27c935c063b10",
        "prefix_blocks.hpp":"e1187552eeab2b6ede37faf128058eb70d324b40198bc3f73fc7086751b386aa",
        "slot_context.inc":"4472248ce43509a7dc1cc558df22e42b4b013864f338d53229ca219812607811",
        "slot_order.inc":"bf0ccdd6db3a0f10727e8a0f9f3bc14ff1c7978a41441858ebb36287dbcc92d9",
        "slots.cmake":"088f5cc7bec92046c4491904bea8651242aad8af03354e6362948992966aade9",
        "slots.hpp":"5eb37f7218ad2de1cd8d0ef5a0e9b4663ae45fc3d77f6a9fd0a83f3badf49bc8",
    },
    "bundle":{
        "prefix_blocks.cmake":"2a152bd9f93e2ca47d2ff485bbe2a87ee4a013f076c4e8d447da5fd995ed4fd6",
        "prefix_blocks.hpp":"aea4c46ab9db294d5561bcd09cce32fbf52211a051e304bc1456ed6458555858",
        "prefix_oss.inc":"16f53e43eac923f392a6099c18911750bc25742676f74ceac1bdfabbf1b35f6c",
        "slot_context.inc":"b75a63c80f5ef0ea4221b525c6b89be4f52131b19630e304c26e4947be4564d9",
        "slot_order.inc":"414796791e92d20ec466462d23fcb03f42eaa7bbbc6e69c4b73a30c68aeb1372",
        "slots.cmake":"ced04a053351eb07b14de3309a17784e5add8221f450c118af5c5fb3848fba8b",
        "slots.hpp":"df48b095f956777de2d8916cafc267e25c9b5f3eb228ff7b1b6d1491450af035",
    },
}


def scripts(role):
    return {"scripts/"+k+".py":v for k,v in c.SCRIPTS[role].items()}


def pins(role):
    fixtures=(c.CHAT_TESTS|c.TAIL_TESTS) if role=="bundle" else {}
    return scripts(role)|{"src/desktop/"+k:v for k,v in (NATIVE|POLICY[role]).items()}|fixtures


def tools():
    return {n:sha((HERE/n).read_bytes()) for n in ("contract.py","observe.py","replay.py","verify.py")}


def run_child(command,cwd,env,data,label):
    # No raw console forwarding, including a server's diagnostic body.
    with subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,start_new_session=True) as child:
        try:
            out,err=child.communicate(data,timeout=1800)
        except BaseException:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            raise
    need(child.returncode==0 and not err,
         f"{label} status {child.returncode} stderr {len(err)} bytes {sha(err)}")
    return out


def fixture(cfg):
    case=cfg["case"]
    env=dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",PYTHONDONTWRITEBYTECODE="1")
    py=[sys.executable,"-BS","-X","utf8"]
    if case in ("smoke","fields","raw","chat"):
        path=PREFIX/"partial/qwen/cli/example.py"
        cmd=[*py,str(path),"raw" if case=="smoke" else case]
        if cfg["window"]>1:
            cmd.append("--window")
        data=run_child(cmd,ROOT,env,b"","example")
        if case=="smoke":
            data=b"".join(data.splitlines(keepends=True)[:2])
    elif case=="window":
        path=PREFIX/"window/commands/archive.py"
        data=run_child([*py,str(path),"--stdin"],ROOT,env,b"","window fixture")
        need(sha(data)=="4b2e883187c7e1cdbaf0b41b11090729a6ffbfc145d427388532797e9ae3834b","window stdin")
    elif case=="queue":
        path=PREFIX.parent/"eight/release/guard.py"
        data=run_child([*py,"-c","import sys,guard;sys.stdout.buffer.write(guard.payload())"],
                       path.parent,env,b"","queue fixture")
    elif case.startswith("long"):
        path=PREFIX/"long/requests/protocol.py"
        src="import json,protocol;[print(json.dumps(dict(id=k,prompt=s))) for k,s in protocol.documents(%d)]"%cfg["ctx"]
        data=run_child([*py,"-c",src],path.parent,env,b"","long fixture")
    elif case=="directory":
        path=PREFIX/"gpt-oss/integrated/cases.py"
        src=("import cases,sys,json; from pathlib import Path; "
             "[print(json.dumps(dict(id=i,prompt=s))) for i,s in enumerate(cases.texts('directory',Path(sys.argv[1])))]")
        staff=ROOT/"results/desktop/document-alignment/staff.csv"
        data=run_child([*py,"-c",src,str(staff)],path.parent,env,b"","directory fixture")
    else:
        path=HERE/"pickup.jsonl"
        data=path.read_bytes()
    need(data and data.endswith(b"\n"),"empty fixture")
    return data,sha(path.read_bytes())


def profile(cfg,inputs,fixture_sha,server_sha,prior_sha):
    need(c.valid(server_sha) and c.valid(prior_sha),"supply both binary hashes")
    return dict(cfg=cfg,input=sha(inputs),fixture=fixture_sha,drivers=tools(),
                launcher_patch=c.CHAT_PATCH,tail_patch=c.TAIL_PATCH,
                binaries=dict(bundle=server_sha,prior=prior_sha),model_sha=c.MODELS[cfg["model"]][-1],
                sources={role:pins(role) for role in ("prior","bundle")})


def stamp(path):
    st=path.stat()
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def launch(root,role,arm,doc,model,server,stdin,ids):
    cfg=doc["cfg"]
    env=dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",HOME=str(root),
             TMPDIR=os.environ.get("TMPDIR","/dev/shm"),PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1")
    if cfg["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    # Independent queues must discard inherited attention and cache selectors.
    if role=="bundle":
        env.update(LLMCPU_KV512="1",LLMCPU_PREFIX_PARTIAL="invalid",LLMCPU_PREFIX_OSS="invalid")
    spec=dict(cfg=cfg,arm=arm,server=str(server),model=str(model),stdin=stdin.decode(),ids=ids)
    py=[sys.executable,"-BS","-X","utf8"]
    raw=run_child([*py,str(HERE/"observe.py")],root,env,c.encode(spec),arm+" score observer")
    response=read(raw)
    need("failed" not in response,arm+" "+str(response.get("failed"))+" "+str(response.get("location")))
    observed=response["result"]
    if role=="bundle":
        # Exact public entry point, standard input, no monkeypatches or score flags.
        output=run_child([*py,str(root/"scripts/batch_prompts.py"),*c.argv(cfg,arm)],root,env,stdin,arm+" CLI")
        observed["smoke"]=sha(output)
    return observed,response["ids"]


def collect(args,doc,stdin):
    cfg=doc["cfg"]
    filename,size,_,gguf=c.MODELS[cfg["model"]]
    model=(args.model or ROOT/"models"/cfg["model"]/filename).resolve(strict=True)
    need(model.name==filename and model.stat().st_size==size,"wrong model path or size")
    repos=dict(prior=args.prior_repo.resolve(strict=True),bundle=args.repo.resolve(strict=True))
    servers=dict(prior=args.prior_server.resolve(strict=True),bundle=args.server.resolve(strict=True))
    need(not servers["bundle"].samefile(servers["prior"]),"expected two different binaries")
    files={model:gguf}
    for role in repos:
        files[servers[role]]=doc["binaries"][role]
        for path,h in pins(role).items():
            files[repos[role]/path]=h
    for name,h in doc["drivers"].items():
        files[HERE/name]=h
    arms=cfg["arms"][:]
    if c.direct(cfg,"prior"):
        arms[0],arms[1]=arms[1],arms[0]
    doc["runs"]=[]
    doc["ids"]=None
    with ExitStack() as stack:
        lock=stack.enter_context(model.open("rb"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(lock.fileno()),model.stat()),"weight lock")
        work=Path(stack.enter_context(TemporaryDirectory(prefix="bundle-check-",dir=os.environ.get("TMPDIR","/dev/shm"))))
        roots={}
        for role,source in repos.items():
            root=roots[role]=work/role
            (root/"models").mkdir(parents=True)
            (root/"models"/filename).symlink_to(model)
            (root/"build/linux/bin").mkdir(parents=True)
            (root/"build/linux/bin/llama-server").symlink_to(servers[role])
            (root/"scripts").mkdir()
            for name,h in scripts(role).items():
                data=(source/name).read_bytes()
                need(sha(data)==h,"changed "+role+" "+name)
                (root/name).write_bytes(data)
                files[root/name]=h
        initial={p:stamp(p) for p in files}
        def check(hashes=False):
            need(sorted(os.sched_getaffinity(0))==c.CPUS,"use taskset -c 0,2,4")
            for role,root in roots.items():
                need((root/"models"/filename).samefile(model) and
                     (root/"build/linux/bin/llama-server").samefile(servers[role]),"runtime links changed")
            for p,h in files.items():
                if hashes:
                    need(file_hash(p)==h,"input SHA-256 "+p.name)
                need(stamp(p)==initial[p],"changed file "+p.name)
        check(True)
        for arm in arms:
            role="prior" if arm=="prior" else "bundle"
            run,ids=launch(roots[role],role,arm,doc,model,servers[role],stdin,doc["ids"])
            check()
            if doc["ids"] is None:
                doc["ids"]=ids
            eq(doc["ids"],ids,arm+" input drift")
            doc["runs"].append(run)
            info=verify.audit_run(cfg,arm,ids,run,[read(s) for s in stdin.splitlines()])
            if len(doc["runs"])>1:
                verify.compare(cfg,doc["runs"][0],run)
            print("MATCH" if len(doc["runs"])>1 else "REFERENCE",arm,info["evaluated"],info["fp32"],
                  info["widths"],flush=True)
        doc["runs"].sort(key=lambda x:cfg["arms"].index(x["arm"]))
        check(True)
    doc["result"]=verify.audit(doc,stdin)


def validate(doc,stdin,fixture_sha):
    need("failed" not in doc,"rejected capture")
    metadata=profile(doc["cfg"],stdin,fixture_sha,doc["binaries"]["bundle"],doc["binaries"]["prior"])
    eq({k:v for k,v in doc.items() if k not in ("ids","runs","result")},metadata,"driver or source identity")
    eq(verify.audit(doc,stdin),doc["result"],"result")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("run","check","preflight"))
    p.add_argument("alias",choices=c.MODELS)
    p.add_argument("--case",choices=c.CASES,required=True)
    p.add_argument("--window",type=int,default=1)
    p.add_argument("--avx2",action="store_true")
    p.add_argument("--repo",type=Path,default=BASE/"bundle89")
    p.add_argument("--server",type=Path,default=ROOT/"build/bundle76/llama-server")
    p.add_argument("--server-sha")
    p.add_argument("--prior-repo",type=Path,default=BASE/"kvrelease69")
    p.add_argument("--prior-server",type=Path,default=ROOT/"build/kvserver68/llama-server")
    p.add_argument("--prior-sha",default=c.PRIOR)
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    cfg=c.options(a.alias,a.case,a.window,a.avx2)
    need(a.alias==Q and a.window==9 and a.case in ("window","raw","chat","fields"),"expected a Qwen3 EOF test")
    stdin,fixture_sha=fixture(cfg)
    if a.mode=="preflight":
        for role,source in (("prior",a.prior_repo),("bundle",a.repo)):
            for path,h in pins(role).items():
                need(file_hash(source/path)==h,"source "+role+" "+path)
        print("PREFLIGHT",a.alias,a.case,a.window,len(stdin.splitlines()),sha(stdin))
        return
    need(a.out is not None,"--out required")
    if a.mode=="run":
        need(a.server is not None,"--server required")
        reject=a.out.with_suffix(".rejected.json")
        need(not a.out.exists() and not reject.exists(),"existing output")
        doc=profile(cfg,stdin,fixture_sha,a.server_sha,a.prior_sha)
        try:
            collect(a,doc,stdin)
            validate(doc,stdin,fixture_sha)
        except BaseException as exc:
            doc["failed"]=str(exc) if isinstance(exc,c.Invalid) else type(exc).__name__
            with reject.open("xb") as f:f.write(c.encode(doc)+b"\n")
            raise
        with a.out.open("xb") as f:f.write(c.encode(doc)+b"\n")
    data=a.out.read_bytes()
    doc=read(data)
    eq(doc["cfg"],cfg,"case")
    if a.server_sha:
        eq(doc["binaries"]["bundle"],a.server_sha,"candidate SHA")
    eq(doc["binaries"]["prior"],a.prior_sha,"production SHA")
    validate(doc,stdin,fixture_sha)
    print("PASS",sha(data),json.dumps(doc["result"],sort_keys=True))


if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        if isinstance(exc,SystemExit):
            raise
        stack=traceback.extract_tb(exc.__traceback__)
        lines=[Path(f.filename).name+"@"+str(f.lineno) for f in stack[-4:]]
        print("REJECT",str(exc) if isinstance(exc,c.Invalid) else type(exc).__name__,lines,file=sys.stderr)
        sys.exit(2)
