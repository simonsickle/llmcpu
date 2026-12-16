"""Drive the complete JSON Lines client with the 32 shared chat questions."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import file_digest, sha256
import fcntl
import gzip
import json
import os
from pathlib import Path
import selectors
import signal
from statistics import median
import subprocess
import sys
from tempfile import TemporaryFile
import time

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/eight/gaps/command")
PARENT = next(p/REL for p in HERE.parents if (p/REL/"gaps.py").is_file())
PINS = (PARENT/"launch.sha256").read_bytes()
sys.path.insert(0,str(PARENT))
import gaps

need, equal, encode = gaps.need, gaps.equal, gaps.encode
QUESTIONS = gaps.q.QUESTIONS
LABELS = gaps.MODELS
ORDER = ("AB","BA","BA","AB")
ARM = {"A":"pool8","B":"gaps"}
TIMEOUT = 300
SCRIPT = "scripts/batch_prompts.py"


def digest(data):
    return sha256(data).hexdigest()


def questions():
    return b"".join(encode(dict(id=k,prompt=text,steps=n)) for k,text,n in QUESTIONS)


@lru_cache(maxsize=2)
def reference(tag):
    """Bind the exact launcher, server and every response to the scored deployment."""
    m = gaps.config(tag,PINS,"check")
    proof = gzip.decompress((PARENT/"raw"/f"gap123-{tag}-check.json.gz").read_bytes())
    scored = gaps.validate(proof,PINS)
    equal(scored["config"],m,"Wrong deployment check")
    need(scored["phase"]=="check" and len(QUESTIONS)==32,"Expected the 32-chat score check")
    rows = scored["launches"][0]
    need(rows["arm"]=="solo","Missing serial reference")
    return m,digest(proof),{row["case"]:row for row in rows["rows"]}


def config(tag):
    m,h,_ = reference(tag)
    return dict(key=tag,model=m["model"],model_sha256=m["model_sha256"],model_bytes=m["model_bytes"],
                pins_sha256=digest(PINS),proof_sha256=h,driver_sha256=digest(Path(__file__).read_bytes()),
                server_sha256=m["server_sha256"],input_sha256=digest(questions()),cpus=m["cpus"],
                threads=3,context=256,weights="repack",clock="perf_counter_ns")


def argv(tag,arm):
    return ["-B",SCRIPT,*gaps.command(reference(tag)[0],arm)]


def schedule(phase):
    if phase=="check":
        return [(0,arm) for arm in ("solo","pool8","gaps")]
    need(phase=="time","Unknown capture phase")
    return [(n,ARM[a]) for n,pair in enumerate(ORDER,1) for a in pair]


def output(raw,gold):
    """Validate complete output bytes and the ordered IDs, lengths and stops."""
    lines = raw.split(b"\n")
    need(len(lines)==len(QUESTIONS)+1 and not lines[-1],"Partial or missing answer")
    prompt = generated = eos = 0
    for (k,_,_),line in zip(QUESTIONS,lines[:-1],strict=True):
        row = gaps.v.read(line)
        ref = gold[k]
        text = row["response"]
        need(type(text) is str and digest(text.encode())==ref["text_sha256"],"Different text for "+k)
        expected = dict(id=k,response=text,stop=ref["stop"],prompt_tokens=ref["prompt_n"],
                        generated_tokens=ref["output_n"])
        need(json.dumps(expected,allow_nan=False).encode()==line,"Changed output row "+k)
        prompt += ref["prompt_n"]
        generated += ref["output_n"]
        eos += ref["stop"]=="eos"
    need(0<eos<len(QUESTIONS),"Expected both EOS and length stops")
    return dict(prompt=prompt,generated=generated,eos=eos,output_sha256=digest(raw))


def verify(entry,tag,pair,arm):
    need(set(entry)=={"pair","arm","argv","code","stdout","stderr","line_ns","wall_ns"},"Launch fields")
    equal([entry["pair"],entry["arm"],entry["argv"],entry["code"]],
          [pair,arm,argv(tag,arm),0],"Launch order, arguments or exit")
    marker = LABELS[tag]+" Indexed slot attention ran.\n" if arm=="gaps" else ""
    need(entry["stderr"]==marker,"Missing or unexpected dispatch")
    wall,clocks = entry["wall_ns"],entry["line_ns"]
    need(type(wall) is int and 0<wall<TIMEOUT*10**9 and type(clocks) is list and
         len(clocks)==len(QUESTIONS) and all(type(t) is int and 0<t<=wall for t in clocks) and
         clocks==sorted(clocks),"Output line clocks")
    return output(entry["stdout"].encode(),reference(tag)[2])


def compare(values):
    """Each pair is A divided by B even when B ran first."""
    need(len(values)==2*len(ORDER),"Missing paired clock")
    groups = [dict(zip(order,values[2*i:2*i+2],strict=True)) for i,order in enumerate(ORDER)]
    a,b = ([g[k] for g in groups] for k in "AB")
    ratios = [x/y for x,y in zip(a,b)]
    return dict(a_ns=median(a),b_ns=median(b),wins=sum(x>y for x,y in zip(a,b)),
                paired=median(ratios),overall=sum(a)/sum(b),ratios=ratios,
                **{order:median(v for v,k in zip(ratios,ORDER) if k==order) for order in set(ORDER)})


def summary(tag,phase,entries):
    for entry,(pair,arm) in zip(entries,schedule(phase),strict=True):
        counts = verify(entry,tag,pair,arm)
        need(entry["stdout"]==entries[0]["stdout"],"Different JSON Lines output")
    if phase=="time":
        counts.update(first=compare([e["line_ns"][0] for e in entries]),
                      last=compare([e["line_ns"][-1] for e in entries]),
                      whole=compare([e["wall_ns"] for e in entries]))
    return counts


def validate(raw,proof=None):
    doc = gaps.v.read(raw)
    tag,phase = doc["config"]["key"],doc["phase"]
    need(set(doc)=={"config","phase","check","launches","summary"} and encode(doc)==raw,
         "Invalid capture structure")
    equal(doc["config"],config(tag),"Model, workload or deployment")
    need(phase==("time" if proof else "check"),"Invalid check dependency")
    if proof:
        checked = validate(proof)
        need(checked["config"]==doc["config"] and doc["check"]==digest(proof) and
             checked["launches"][0]["stdout"]==doc["launches"][0]["stdout"],"Different CLI check")
    else:
        need(doc["check"] is None,"Unexpected dependency")
    equal(doc["summary"],summary(tag,phase,doc["launches"]),"Different results")
    return doc


def console(doc):
    s = doc["summary"]
    tag = doc["config"]["key"]
    phase = doc["phase"]
    return (f"{tag} 32 ordered answers, {s['prompt']} prompt IDs, {s['generated']} output IDs, "
            f"{s['eos']} EOS, output {s['output_sha256']}\n"
            f"PASS cli140-{tag}-{phase} {digest(encode(doc))}\n").encode()


def launch(root,entry,tag,pair,arm):
    # A real CLI child, with the same bytes supplied to stdin on each run.
    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1")
    if "HOME" in os.environ:
        env["HOME"] = os.environ["HOME"]
    entry.update(pair=pair,arm=arm,argv=argv(tag,arm),line_ns=[])
    chunks = []
    with TemporaryFile() as stream, TemporaryFile() as errors, selectors.DefaultSelector() as selector:
        stream.write(questions())
        stream.seek(0)
        start = time.perf_counter_ns()
        proc = subprocess.Popen([sys.executable,*entry["argv"]],cwd=root,env=env,stdin=stream,
                                stdout=subprocess.PIPE,stderr=errors,start_new_session=True)
        try:
            selector.register(proc.stdout,selectors.EVENT_READ)
            while True:
                budget = TIMEOUT - (time.perf_counter_ns()-start)/1e9
                need(budget>0 and selector.select(budget),"CLI output timed out")
                data = os.read(proc.stdout.fileno(),65536)
                elapsed = time.perf_counter_ns()-start
                if not data:
                    break
                chunks.append(data)
                entry["line_ns"].extend([elapsed]*data.count(b"\n"))
            entry["code"] = proc.wait(timeout=TIMEOUT-(time.perf_counter_ns()-start)/1e9)
            entry["wall_ns"] = time.perf_counter_ns()-start
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            proc.stdout.close()
            errors.seek(0)
            entry.update(stdout=b"".join(chunks).decode(),stderr=errors.read().decode())


def model(root,m):
    if str(root/"scripts") not in sys.path:
        sys.path.insert(0,str(root/"scripts"))
    import local
    need(local.ROOT==root and local.runtime("cpu",None,{})==root/gaps.BINARY,"Deployment")
    path = local.resolve_model(m["model"])
    need(path.stat().st_size==m["model_bytes"],"Unexpected GGUF size")
    return path


def run(root,tag,phase,path,proof):
    rejected = path.with_suffix(".rejected.json")
    need(path.parent.is_dir() and not any(os.path.lexists(p) for p in (path,rejected)),"Use a fresh path")
    m = config(tag)
    if proof:
        equal(validate(proof)["config"],m,"Different command proof")
    doc = dict(config=m,phase=phase,check=digest(proof) if proof else None,launches=[])
    gguf = model(root,m)
    files = [gguf,Path(__file__),*(root/k for k in gaps.table(PINS) if k!=gaps.DRIVER)]

    def state():
        need(sorted(os.sched_getaffinity(0))==m["cpus"],"Use CPUs 0, 2 and 4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,files)]

    before = state()
    try:
        with gguf.open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            need(file_digest(f,"sha256").hexdigest()==m["model_sha256"],"GGUF changed")
            for pair,arm in schedule(phase):
                need(before==state(),"Changed input before command")
                entry = {}
                doc["launches"].append(entry)
                launch(root,entry,tag,pair,arm)
                need(before==state(),"Changed input after command")
                verify(entry,tag,pair,arm)
        doc["summary"] = summary(tag,phase,doc["launches"])
        raw = encode(doc)
        validate(raw,proof)
    except BaseException:
        with rejected.open("xb") as out:
            out.write(encode(doc))
        raise
    with path.open("xb") as out:
        out.write(raw)
    return doc


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("questions")
    for action in ("preflight","check","time","audit"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            cmd.add_argument("--source",type=Path,required=True)
        if action!="preflight":
            cmd.add_argument("--out",type=Path,required=True)
        if action in ("time","audit"):
            cmd.add_argument("--proof",type=Path,required=action=="time")
        if action in ("time","check"):
            cmd.add_argument("--model",choices=[*LABELS,*LABELS.values()],required=True)
    args = cli.parse_args()
    if args.action=="questions":
        sys.stdout.buffer.write(questions())
        return
    need(PINS==args.pins.read_bytes(),"Expected the same build as the slot check")
    proof = args.proof.read_bytes() if getattr(args,"proof",None) else None
    if args.action=="audit":
        doc = validate(args.out.read_bytes(),proof)
    else:
        root = args.source.resolve(strict=True)
        gaps.snapshot(root,PINS)
        if args.action=="preflight":
            for key in LABELS:
                model(root,config(key))
            print("PASS ordinary CLI controls and slot score references")
            return
        tag = next(k for k,v in LABELS.items() if args.model in (k,v))
        doc = run(root,tag,args.action,args.out,proof)
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
