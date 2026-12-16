"""Compare complete chat queues through the merged dense-prefix command and replay their observations."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
TABLE = "results/desktop/document-alignment/staff.csv"
STAFF = next(p/TABLE for p in HERE.parents if (p/TABLE).is_file())
STAFF_SHA = "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
SERVER = "build/linux/bin/llama-server"
CLI = "scripts/batch_prompts.py"
MODELS = {
    "qwen2.5-1.5b":("qwen2.5-1.5b-instruct-q4_k_m.gguf",1117320736,
                    "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3-4b":("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",2497281120,
                "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
}
ORDER = ("recompute","reuse")
CPUS = [0,2,4]
STEPS = 16


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(body):
    return sha256(body).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def ledger(pins):
    return "".join(v+"  "+k+"\n" for k,v in sorted(pins.items())).encode()


def source(root):
    need(not (root/"build/desktop/bin/llama-server").is_file() and
         os.access(root/SERVER,os.X_OK),"Use the bundled Linux server")
    inputs = [root/SERVER,root/"tests/test_prefix_blocks.py",*(root/"scripts").glob("*.py"),
              *(root/"src/desktop").glob("*")]
    return ledger({str(p.relative_to(root)):sha(p) for p in inputs if p.is_file()})


def identity(alias,pins,server):
    files = {}
    for line in pins.decode().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9_./-]+)",line)
        need(m and m[2] not in files and not m[2].startswith("/") and ".." not in Path(m[2]).parts
             and str(Path(m[2]))==m[2],"Manifest entry")
        files[m[2]]=m[1]
    need(ledger(files)==pins and files[SERVER]==server,"Server hash or manifest")
    need({CLI,"scripts/local.py","scripts/cpu_cache.py","scripts/fetch_desktop.py",
          "scripts/weight_cache.py","src/desktop/slots.hpp","src/desktop/slot_context.inc",
          "src/desktop/prefix_blocks.cmake","tests/test_prefix_blocks.py"}<=files.keys(),"Incomplete source")
    name,size,h = MODELS[alias]
    return dict(alias=alias, model=name, model_bytes=size, model_sha256=h, cpus=CPUS, server=server,
                source=digest(pins), table=STAFF_SHA, driver=sha(HERE/"check.py"), observer=sha(HERE/"observe.py"))


def questions():
    need(sha(STAFF)==STAFF_SHA,"Different staff table")
    lines = STAFF.read_text(encoding="utf-8").splitlines()
    rows = [line.split(";") for line in lines[1:]]
    # Use the same two branches and field rotation as the fixed-length dense score test.
    directory = [lines[0]]
    for b,area in enumerate(("East","West")):
        for i,row in enumerate(rows):
            directory.append(";".join([row[0]+" "+area]+[rows[(i+k*b)%len(rows)][k] for k in (1,2,3)]))
    prefix = ("Use this staff directory. Match both the name and the branch. Answer with just the city name."
              "\n"+"\n".join(directory)+"\n\nWhat is the city for ")
    first = prefix+"Amina East?"
    return [("Amina",first),("Clara",prefix+"Clara East?"),
            ("short","What is 2 plus 2? Answer with one number."),("repeat",first)]


def encode(rows):
    return "".join(json.dumps(row,allow_nan=False)+"\n" for row in rows)


def command(alias,mode):
    return [CLI,alias,"--threads","3","--mask","0x15","--steps",str(STEPS),
            "--slots","1","--ctx","2048","--weights","mapped","--"+mode+"-prefix"]


def credit(previous,current):
    # Count the leading equal IDs, clipping before either prompt's last ID.
    end = min(len(previous),len(current))
    mismatch = next((i for i in range(end) if previous[i]!=current[i]),end)
    return max(0,min(mismatch,end-1))//256*256


def exchange(record,route,body):
    need(set(record)=={"request","reply","method","route"} and record["route"]==route and
         record["method"]=="POST" and record["request"]==json.dumps(body),"Wrong "+route+" request")
    return json.loads(record["reply"])


def valid(ids):
    return type(ids) is list and all(type(i) is int and 0<=i<151936 for i in ids)


def audit_run(run,alias,mode,items):
    need(run["exit"]==0 and run["stderr"]=="","CLI failure or diagnostic")
    obs=run["observer"]
    need(obs["argv"]==command(alias,mode) and obs["server_exit"] in ([0],[-15]),"Wrong CLI or server exit")
    slot, = obs["slots"]
    need(slot["alias"]==alias and slot["model"]==MODELS[alias][0] and slot["id"]==0 and slot["total"]==1
         and slot["context"]==2048 and slot["width"]==slot["ubatch"]==256 and slot["weights"]=="mapped",
         "Wrong slot, layout or model")
    need(slot["client_cpus"]==CPUS and slot["server_cpus"] and set(slot["server_cpus"])<=set(CPUS) and
         slot["batch"]["mask"]=="0x15" and slot["batch"]["threads"]==3,"Worker settings")
    http = obs["http"]
    need(len(http)==3*len(items),"Missing or extra JSON requests")
    rows,matched,cached = [],[],[]
    last = []
    for i,(key,prompt) in enumerate(items):
        template,tokenize,complete = http[3*i:3*i+3]
        chat = dict(messages=[dict(role="user",content=prompt)],reasoning_effort="none")
        text = exchange(template,"/apply-template",chat)["prompt"]
        need(prompt in text and text!=prompt,"Chat template")
        ids = exchange(tokenize,"/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
        need(valid(ids) and 0<len(ids)<=2048-STEPS-2,"Invalid prompt IDs")
        need(len(ids)<256 if key=="short" else len(ids)>512,"Directory or short control length")
        reuse = mode=="reuse" and i!=0
        payload = dict(id_slot=0,prompt=ids,n_predict=STEPS,seed=1,
                       temperature=0,cache_prompt=reuse,ignore_eos=False)
        reply=exchange(complete,"/completion",payload)
        t,g = reply["timings"],reply["generation_settings"]
        n,stop = reply["tokens_predicted"],reply["stop_type"]
        need(reply["id_slot"]==reply["index"]==0 and reply["stop"] is True and not reply["truncated"]
             and type(n) is int and 1<=n<=STEPS and n==t["predicted_n"] and stop in ("eos","word","limit")
             and (stop!="limit" or n==STEPS) and not t.get("draft_n",0) and g["temperature"]==0
             and g["n_predict"]==STEPS and not g["ignore_eos"] and not g["backend_sampling"],
             "Completion policy")
        expected = credit(last,ids) if reuse else 0
        need(type(t["cache_n"]) is int and t["cache_n"]==expected and type(t["prompt_n"]) is int
             and t["prompt_n"]==len(ids)-expected,"Cache credit or evaluated IDs")
        cached.append(expected)
        last = ids
        tokens = reply.get("tokens",[])
        need(valid(tokens) and (not tokens or len(tokens)==n),"Returned generation IDs")
        need(type(reply["content"]) is str and reply["content"].strip(),"Empty answer")
        row = dict(id=key,response=reply["content"],stop=stop,prompt_tokens=len(ids),generated_tokens=n)
        rows.append(row)
        matched.append(dict(chat=text,ids=ids,tokens=tokens,answer={k:v for k,v in row.items() if k!="id"}))
    need(run["stdout"]==encode(rows),"Output bytes, order or fields differ")
    need(matched[0]==matched[-1] and matched[0]["ids"]!=matched[1]["ids"],"Repeat or question separation")
    need(cached[0]==cached[2]==cached[3]==0 and (cached[1]>=512 if mode=="reuse" else cached[1]==0),
         "Missing positive credit or credit crossed an unrelated request")
    return matched,cached,slot["batch"]


def validate(doc,pins,server):
    alias=doc["inputs"]["alias"]
    need(doc["inputs"]==identity(alias,pins,server),"Deployment or fixture changed")
    items=questions()
    need(doc["stdin"]==encode(dict(id=k,prompt=p) for k,p in items),"Different input queue")
    arms=doc["runs"]
    a,_,batch = audit_run(arms[0],alias,ORDER[0],items)
    b,credits,new_batch = audit_run(arms[1],alias,ORDER[1],items)
    need(len(arms)==2 and a==b and batch==new_batch and arms[0]["stdout"]==arms[1]["stdout"],
         "Different prompts, answers or settings")
    outputs = [r["answer"]["response"] for r in a]
    return dict(alias=alias,prompt=[len(r["ids"]) for r in a],credits=credits,
                stop=[r["answer"]["stop"] for r in a],text=outputs,
                expected=[x.strip()==y for x,y in zip(outputs,("Paris","Vancouver","4","Paris"),strict=True)],
                stdout=digest(arms[0]["stdout"].encode()),generated_ids=[len(r["tokens"]) for r in a])


def show(doc,pins,server):
    print("PASS both chat commands",json.dumps(validate(doc,pins,server),sort_keys=True))


def model_path(root,alias):
    name,size,_=MODELS[alias]
    paths={p.resolve(strict=True) for base in (root/"models",Path.home()/".lmstudio/models")
           for p in base.rglob(name) if p.is_file()}
    need(len(paths)==1,"Expected one "+name)
    path=paths.pop()
    need(path.name==name and path.stat().st_size==size,"Unexpected model size")
    return path


def launch(root,doc,pins,server):
    alias=doc["inputs"]["alias"]
    path=model_path(root,alias)

    def stamp():
        st=path.stat()
        return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns

    def check():
        need(sorted(os.sched_getaffinity(0))==CPUS,"Use CPUs 0,2,4")
        need(source(root)==pins and model_path(root,alias)==path and stamp()==original,"Input changed")
        need(identity(alias,pins,server)==doc["inputs"],"Controller changed")

    original=stamp()
    check()
    need(sha(path)==MODELS[alias][2],"Different GGUF")
    for mode in ORDER:
        check()
        with TemporaryDirectory() as tmp:
            trace=Path(tmp)/"trace.json"
            args=[sys.executable,"-BS","-X","utf8",str(HERE/"observe.py"),str(trace),*command(alias,mode)[1:]]
            env=dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1")
            proc=sp.run(args,cwd=root,input=doc["stdin"].encode(),capture_output=True,env=env)
            need(proc.returncode==0,"Batch client failed "+proc.stderr.decode(errors="replace")[-1500:])
            record=dict(stdout=proc.stdout.decode(),stderr=proc.stderr.decode(),exit=proc.returncode,
                        observer=json.loads(trace.read_bytes()))
            doc["runs"].append(record)
            audit_run(record,alias,mode,questions())
        check()


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","run","audit"))
    cli.add_argument("model",nargs="?",choices=MODELS)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--server-sha",required=True)
    cli.add_argument("--pins",required=True,type=Path)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if args.action=="prepare":
        pins=source(args.source.resolve())
        identity(next(iter(MODELS)),pins,args.server_sha)
        with args.pins.open("xb") as stream:
            stream.write(pins)
        print("PASS launch files",digest(pins))
        return
    pins=args.pins.read_bytes()
    if args.action=="run":
        rejected=args.out.with_suffix(".rejected.json")
        need(not any(p.exists() or p.is_symlink() for p in (args.out,rejected)),"Use fresh report paths")
        doc=dict(inputs=identity(args.model,pins,args.server_sha),runs=[],
                 stdin=encode(dict(id=k,prompt=p) for k,p in questions()))
        try:
            launch(args.source.resolve(),doc,pins,args.server_sha)
            validate(doc,pins,args.server_sha)
            data=(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()
        except Exception as exc:
            with rejected.open("x") as out:
                json.dump(dict(doc,error=str(exc)),out,allow_nan=False)
            raise
        with args.out.open("xb") as out:
            out.write(data)
    doc=json.loads(args.out.read_bytes())
    need(doc["inputs"]["alias"]==args.model,"Different model")
    show(doc,pins,args.server_sha)


if __name__=="__main__":
    main()
