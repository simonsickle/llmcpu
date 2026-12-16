"""Compare Linux and Microsoft ABI prompt kernels on real, uncached Qwen3 prompts."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/avx512/prompt-attention")
BASE = next(r/REL for r in HERE.parents if (r/REL/"variants/source.sha256").is_file())
MATH = BASE/"reductions/both/serve"
WIN = BASE/"windows/serve"
BUILD = BASE/"reductions/windows/both"
SERVER = "build/linux/bin/llama-server"
CONTROL = "b16a9a56c9cf64bbf06283fd81c5a985f199777c36a4fa2b82c5ed6da146d561"
VARIANT = {"plain":"normal","wide":"external"}
ARCHIVES = {
    "reduce102-mapped-check.json.gz":"82f7df6aea75073617a9645e6e465454ddf521a174b1dd82463a8cb012c4fc0c",
    "reduce102-mapped-avx2-check.json.gz":"7dd7dc97928ab8b0ddca18d961d689bf2d471530ddb67f3d76c177175ed1b05a",
    "win100-normal-check.json.gz":"a270425dd0f2c41db41509d9b16a066128c41325c3f149859f8c8c947ad71a6a",
    "win100-external-check.json.gz":"abf6285f5f0cae9585455fa2533e8e42ccca8f8fbc1843e077f5aa3bc47f08ed",
    "win100-restricted-check.json.gz":"6e51c4a9a961ebf4cdb290c8f97e1cd71a8da62da512c0b9be8635f4ff2c55b3",
}


def digest(raw):
    return sha256(raw).hexdigest()


def pinned(path,pin):
    raw = path.read_bytes()
    if digest(raw)!=pin:
        raise ValueError("Changed dependency "+str(path))
    return raw


def module(path,h):
    obj = ModuleType("abi_"+path.stem)
    obj.__file__ = str(path)
    exec(compile(pinned(path,h),str(path),"exec"),obj.__dict__)
    return obj


m = module(MATH/"mathrows.py","c534507df4964ea82cafb4e3da11bf514a4181ae56586e76550ff0c6d7acb33d")
w = module(WIN/"windows.py","a87f60e4ff4779e98a91f0ebd5933e07fdf8ff004799cdbde98373ddb3a0941c")
with patch.dict(sys.modules,{"windows":w}):
    history = module(WIN/"collect.py","683bb87fa583db2b8b053e0604c4750a68ae40f44dae67f1a354ff1e2fdc8bee")
need = m.need
PACK,MARK,MASK,MAX,SOFTMAX = EXPECTED = (m.PACK,m.MARK,m.MASK,m.MAX,m.SOFTMAX)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def inputs(link):
    before = pinned(BASE/"variants/source.sha256","fadfe908272666e1afbf0cccc92724d5f0e3d61594e508da15176adb518f4177")
    source = {k:h for h,k in (s.split("  ",1) for s in before.decode().splitlines())}
    changed = m.base.manifest((BUILD.parent/"max/after.sha256").read_bytes()) | m.base.manifest(
        (BUILD/"after.sha256").read_bytes())
    native = json.loads(pinned(BUILD/"build.json","20d14e4f3c1efca82b9d9d002628cc2ffddcf675def1cc5f3e1cbbe51a368e3b"))
    data = json.loads(link)
    source.update(changed)
    sha = digest("".join(v+"  "+k+"\n" for k,v in sorted(source.items())).encode())
    need(len(source)==351 and len(changed)==6 and changed==data["changed"]
         and sha==data["source"]==native["source"]["manifest"],"Different Windows build or source")
    servers = {key:data["products"][key] for key in VARIANT.values()}
    need(data["products"]["control"]==CONTROL and len(set(servers.values()))==2 and
         all(len(h)==64 and bytes.fromhex(h).hex()==h for h in servers.values()),"Expected distinct servers")
    return source,sha,servers


def references(avx2):
    """Replay every predecessor at the same ISA with its unmodified verifier."""
    pins = {}
    def read(folder,name):
        pins[name] = ARCHIVES[name]
        return json.loads(gzip.decompress(pinned(folder/"raw"/name,pins[name])))
    doc = read(MATH,"reduce102-mapped"+("-avx2" if avx2 else "")+"-check.json.gz")
    with m.driver(m.read_pins(MATH/"after.sha256")) as (p,_,_,anchors):
        m.verify(p,doc,json.loads((MATH.parent/"build.json").read_bytes())["binary"],"check",anchors,avx2=avx2)
    original = history.trajectory(doc)
    for key in (["restricted"] if avx2 else ["normal","external"]):
        windows = read(WIN,f"win100-{key}-check.json.gz")
        w.verify(windows,w.PINS,w.SERVERS[key])
        need(history.trajectory(windows)==original,"Published trajectories disagree")
    return pins,original


@contextmanager
def driver(source,binaries=None):
    """Reuse the paired protocol. Its plain and wide slots now name two different builds."""
    live = m.adapter()
    launch = live.launch
    def select(p,stack,rr,args,cfg,arm,receipt):
        binary = binaries[VARIANT[arm]]
        resolve = rr.local.runtime
        def runtime(backend,server,env):
            need(backend=="cpu" and server is None,"Bundled CPU launcher required")
            return resolve(backend,binary,env)
        # Both slots request all five features. The original Popen observer
        # checks the executable, mapped GGUF, complete flags and exact environment.
        with patch.object(rr.local,"runtime",runtime):
            client,proc = launch(p,stack,rr,SimpleNamespace(binary=binary,model=args.model),
                                 cfg,"wide",receipt)
        need(binary.samefile(f"/proc/{proc.pid}/exe"),"Unexpected live executable")
        return client,proc
    live.launch = select
    original = {k:source[k] for k in m.CHANGED}
    with patch.object(m.base,"adapter",lambda:live), m.driver(original) as (p,serve,_,anchors):
        controls,trace,tools = p.controls,p.check_trace,p.tools
        p.PINS,p.SOURCES = source,tuple(source)
        p.controls = lambda cfg,arm: controls(cfg,"wide")
        p.check_trace = lambda cfg,arm,events,entries: trace(cfg,"wide",events,entries)
        p.tools = lambda: tools() | {"abi.py":p.digest(Path(__file__))}
        yield p,serve,anchors


def observe(src,link):
    source,_,servers = inputs(link)
    paths = {k:(src/k/"src").resolve(strict=True) for k in servers}
    binaries = {k:(root/SERVER).resolve(strict=True) for k,root in paths.items()}
    with driver(source) as (p,_,_):
        for key,root in paths.items():
            need(p.digest(binaries[key])==servers[key] and p.source(root)==source,"Source or server drift "+key)
    return paths,binaries


def dry(src,link):
    class Intercepted(Exception):
        pass
    paths,binaries = observe(src,link)
    source,_,_ = inputs(link)
    root = paths["normal"]
    with driver(source,binaries) as (p,serve,_),patch.object(sys,"path",[str(root/"tests"),*sys.path]):
        import slot_replay as rr
        need(rr.ROOT==root and rr.local.ROOT==root,"Wrong launcher")
        args = SimpleNamespace(model=Path("/unused")/p.FILENAME)
        for avx2 in (False,True):
            cfg = p.config("check","mapped",avx2)
            for arm in VARIANT:
                info = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",side_effect=Intercepted) as proc:
                    try:
                        serve.start(stack,rr,args,cfg,arm,info)
                    except Intercepted:
                        pass
                    else:
                        raise ValueError("Unobserved launch")
                need(proc.call_count==1 and Path(proc.call_args.args[0][0])==binaries[VARIANT[arm]],"Wrong variant")
                p.eq(info["env"],p.controls(cfg,arm),"Wrong switches")
            references(avx2)
    print("PASS four intercepted launches and both historical score controls")


def summarize(doc,link):
    source,sha,servers = inputs(link)
    phase = doc["phase"]
    need(phase in ("check","avx2") and doc["link_sha256"]==digest(link) and
         doc["driver_sha256"]==digest(Path(__file__).read_bytes()) and doc["sources_sha256"]==sha,
         "Wrong phase, link, driver or sources")
    run = doc["runs"]
    need(run["server_sha256"]==servers,"Wrong normal or external executable")
    avx2 = phase=="avx2"
    with driver(source) as (p,_,anchors):
        # The original verifier has one identity field. Bind both verified
        # executables together there and retain their individual hashes on disk.
        pair = digest(encode(servers))
        m.verify(p,run | {"server_sha256":pair},pair,"check",anchors,avx2=avx2)
    pins,original = references(avx2)
    need(history.trajectory(run)==original,"Changed work, output, or score vector")
    count = run["summary"]["compared_fp32"]
    need(count==1_823_232 and run["summary"]["vectors_per_arm"]==12,"Score count")
    markers = {key:[s for s in run["launches"][arm]["events"] if s in EXPECTED] for arm,key in VARIANT.items()}
    return dict(fp32_per_arm=count,prompt_ids=sum(m.LENGTHS),output_ids=12,markers=markers,
                trajectory=digest(original),references=pins)


def validate(raw,link):
    doc = json.loads(raw)
    need(encode(doc)==raw and set(doc)=={"phase","link_sha256","driver_sha256","sources_sha256","runs","summary"},
         "Unexpected document")
    need(encode(doc["summary"])==encode(summarize(doc,link)),"Changed summary")
    return doc


def console(doc):
    info = doc["summary"]
    lines = [f"Qwen3 0.6B mapped {doc['phase']} {info['fp32_per_arm']} FP32 values per build"]
    for key in VARIANT.values():
        lines.append(f"{key} {doc['runs']['server_sha256'][key]} {len(info['markers'][key])} prompt markers")
    lines.extend(["Trajectory "+info["trajectory"],"PASS "+digest(encode(doc))])
    return ("\n".join(lines)+"\n").encode()


def capture(src,link,out,avx2):
    rejected = out.with_suffix(".rejected.json")
    need(out.parent.is_dir() and not any(f.exists() or f.is_symlink() for f in (out,rejected)),"Fresh paths required")
    source,sha,servers = inputs(link)
    paths,binaries = observe(src,link)
    args = SimpleNamespace(repo=paths["normal"],binary=binaries["normal"],server_sha=servers["normal"],
                           action="check",weights="mapped",avx2=avx2)
    doc = dict(phase="avx2" if avx2 else "check",link_sha256=digest(link),
               driver_sha256=digest(Path(__file__).read_bytes()),sources_sha256=sha)
    try:
        with driver(source,binaries) as (p,serve,_):
            run = doc["runs"] = serve.capture(args,None)
            need(run["server_sha256"]==servers["normal"],"Wrong primary executable")
            run["server_sha256"] = servers
            run["summary"] = p.evaluate(run | {"server_sha256":digest(encode(servers))})
        need(observe(src,link)==(paths,binaries),"Changed inputs after capture")
        doc["summary"] = summarize(doc,link)
        raw = encode(doc)
        validate(raw,link)
    except Exception:
        with rejected.open("xb") as f:
            f.write(encode(doc))
        raise
    with out.open("xb") as f:
        f.write(raw)
    return doc


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","audit","preflight"))
    cli.add_argument("--source",type=Path)
    cli.add_argument("--link",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--avx2",action="store_true")
    args = cli.parse_args()
    link = args.link.read_bytes()
    if args.action=="preflight":
        need(args.source and not args.out and not args.avx2,"Specify the two exports and build record")
        dry(args.source,link)
    else:
        need(args.out,"Supply --out")
        if args.action=="check":
            need(args.source,"Supply the parent of both exported builds")
            doc = capture(args.source,link,args.out,args.avx2)
        else:
            need(not args.source and not args.avx2,"Supply only the report and build record")
            doc = validate(args.out.read_bytes(),link)
        sys.stdout.buffer.write(console(doc))
