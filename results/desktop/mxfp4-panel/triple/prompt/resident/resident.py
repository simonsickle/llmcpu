"""Repeat mx205 with Linux page-cache and process accounting outside request clocks."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from types import ModuleType
from unittest.mock import patch
import ctypes
import gzip
import json
import mmap
import os
import sys

HERE = Path(__file__).resolve()
BASE = Path("results/desktop/mxfp4-panel/triple/prompt")
PILOT = next(d/BASE for d in HERE.parents if (d/BASE/"prompt.py").is_file())
ARCHIVE = "df1fb8e544ce3aada7f32c71ac3ff0c3b7edc09dd23f254d1c0c4cc6fac0bb80"


def archived():
    ledger = (PILOT/"SHA256SUMS").read_bytes()
    if sha256(ledger).hexdigest()!=ARCHIVE:
        raise ValueError("Different pilot manifest")
    files = {}
    for line in ledger.decode().splitlines():
        h,name = line.split("  ",1)
        files[name] = (PILOT/name).read_bytes()
        if sha256(files[name]).hexdigest()!=h:
            raise ValueError("Pilot changed at "+name)
    module = ModuleType("pilot_prompt")
    module.__file__ = str(PILOT/"prompt.py")
    exec(compile(files["prompt.py"],module.__file__,"exec"),module.__dict__)
    pins = files["launch.sha256"]
    def read(phase,ext):
        return gzip.decompress(files[f"raw/mx205-{phase}.{ext}.gz"])
    proof,fallback,original = [read(phase,"json") for phase in module.PHASES]
    for phase,raw in zip(module.PHASES,(proof,fallback,original),strict=True):
        args = (proof,fallback) if phase=="time" else ()
        doc = module.validate(raw,pins,*args)
        module.need(doc["phase"]==phase and module.console(doc)==read(phase,"log"),"Pilot transcript")
    return module,pins,proof,fallback,doc


p,PINS,PROOF,FALLBACK,ORIGINAL = archived()
digest,need,eq,encode = p.digest,p.need,p.eq,p.encode
PAGE = 4096
PAGES = (p.SIZE+PAGE-1)//PAGE
RESERVE = 576*1024**2
CGROUP = Path("/sys/fs/cgroup")
STATS = "anon shmem kernel slab_reclaimable file pgmajfault pgscan pgsteal workingset_refault_file".split()
EVENTS = "high max oom oom_kill".split()
COUNTERS = "minflt majflt read_bytes ticks".split()


def configuration():
    return dict(driver_sha256=digest(HERE.read_bytes()),pilot_sha256=ARCHIVE,
                original_sha256=digest(encode(ORIGINAL)),pages=PAGES,page_bytes=PAGE,reserve=RESERVE)


def cgroup():
    def fields(file,keys):
        values = dict(line.split() for line in (CGROUP/file).read_text().splitlines())
        return {k:int(values[k]) for k in keys}
    return dict(current=int((CGROUP/"memory.current").read_text()),limit=int((CGROUP/"memory.max").read_text()),
                **fields("memory.stat",STATS),**fields("memory.events",EVENTS))


def counters(record,keys):
    need(type(record) is dict and set(record)==set(keys) and
         all(type(n) is int and n>=0 for n in record.values()),"Missing or negative counters")


def check_cgroup(cg):
    counters(cg,["current","limit",*STATS,*EVENTS])
    need(cg["limit"]>0 and cg["current"]>0 and cg["file"]>=cg["shmem"],"Cgroup accounting")


def budget(cg):
    check_cgroup(cg)
    available = cg["limit"]-cg["shmem"]-cg["anon"]-max(0,cg["kernel"]-cg["slab_reclaimable"])
    required = PAGES*PAGE+RESERVE
    return dict(cgroup=cg,available=available,required=required,open=available>=required)


def resident(f):
    # Linux can mask mincore as all ones on files the caller doesn't own.
    # ACCESS_COPY is private and is never written or dereferenced here.
    st = os.fstat(f.fileno())
    need(st.st_uid==os.geteuid() and os.sysconf("SC_PAGE_SIZE")==PAGE,"Require owned GGUF and 4 KiB pages")
    libc = ctypes.CDLL(None,use_errno=True)
    libc.mincore.argtypes = (ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte))
    parity = bytes(i & 1 for i in range(256))
    count = 0
    chunk = 64*1024**2
    for offset in range(0,st.st_size,chunk):
        length = min(chunk,st.st_size-offset)
        vector = (ctypes.c_ubyte*((length+PAGE-1)//PAGE))()
        with mmap.mmap(f.fileno(),length,offset=offset,access=mmap.ACCESS_COPY) as region:
            address = ctypes.addressof(ctypes.c_ubyte.from_buffer(region))
            if libc.mincore(address,length,vector)!=0:
                code = ctypes.get_errno()
                raise OSError(code,os.strerror(code))
            count += bytes(vector).translate(parity).count(b"\x01")
    return count


def process(pid):
    proc = Path("/proc")/str(pid)
    fields = (proc/"stat").read_text().rsplit(")",1)[1].split()
    need(fields[0] not in {"Z","X"},"Exited server")
    io = dict(line.split(": ") for line in (proc/"io").read_text().splitlines())
    return dict(minflt=int(fields[7]),majflt=int(fields[9]),read_bytes=int(io["read_bytes"]),
                ticks=int(fields[11])+int(fields[12]))


def sample(f,pids):
    return dict(resident=resident(f),cgroup=cgroup(),processes={k:process(pid) for k,pid in pids.items()},
                ns=perf_counter_ns())


def summary(doc):
    rows = doc["trial"]["rows"]
    observations = doc["observations"]
    need(type(observations) is list and type(doc["loaded"]) is int and doc["loaded"]==PAGES,
         "Require complete cache after model hash")
    counts = [doc["loaded"]]
    previous = None
    for row,o in zip(rows,observations,strict=True):
        keys = ("arm","n","pair","place")
        need(set(o)=={*keys,"before","after"},"Observation fields")
        eq([o[k] for k in keys],[row[k] for k in keys],"Request order")
        before,after = o["before"],o["after"]
        for s in (before,after):
            need(set(s)=={"ns","resident","processes","cgroup"} and set(s["processes"])==set(p.ARMS),
                 "Sample fields")
            need(type(s["resident"]) is int and 0<=s["resident"]<=PAGES and type(s["ns"]) is int and
                 s["ns"]>(previous["ns"] if previous else 0),"Residency count or clock")
            counts.append(s["resident"])
            cg = s["cgroup"]
            check_cgroup(cg)
            need(cg["limit"]==doc["budget"]["cgroup"]["limit"],"Memory limit changed")
            if previous:
                need(all(cg[k]>=previous["cgroup"][k] for k in EVENTS+["pgmajfault"]),"Cgroup counters reset")
            for arm,values in s["processes"].items():
                counters(values,COUNTERS)
                if previous:
                    need(all(values[k]>=previous["processes"][arm][k] for k in COUNTERS),"Server counters reset")
            previous = s
        clocks = row["clocks"]
        if clocks:
            start = clocks["start_ns"]
            need(before["ns"]<start and start+clocks["wall_ns"]<after["ns"],"Probe inside request clock")
        other = "plain" if row["arm"]=="triple" else "triple"
        need(after["processes"][other]["ticks"]-before["processes"][other]["ticks"]>=row["parked_ticks"],
             "Inconsistent idle accounting")
    first,last = observations[0]["before"],observations[-1]["after"]
    def delta(key):
        return sum(last["processes"][a][key]-first["processes"][a][key] for a in p.ARMS)
    faults = delta("majflt")
    return dict(full=min(counts)==PAGES and faults==0,min_resident=min(counts),max_resident=max(counts),
                majflt=faults,read_bytes=delta("read_bytes"),parked_ticks=sum(r["parked_ticks"] for r in rows),
                cgroup_majflt=last["cgroup"]["pgmajfault"]-first["cgroup"]["pgmajfault"])


def validate(raw):
    doc = json.loads(raw)
    need(encode(doc)==raw and set(doc)=={"config","budget","loaded","trial","observations","summary"},
         "Wrapper encoding or fields")
    eq(doc["config"],configuration(),"Driver or archive")
    eq(doc["budget"],budget(doc["budget"]["cgroup"]),"Memory budget")
    need(doc["budget"]["open"],"Insufficient headroom")
    p.validate(encode(doc["trial"]),PINS,PROOF,FALLBACK)
    eq(doc["summary"],summary(doc),"Residency summary")
    return doc


def footer(doc):
    s = doc["summary"]
    status = "FULL" if s["full"] else "PARTIAL"
    return (f"{status} observed min {s['min_resident']}/{PAGES} pages, "
            f"{s['majflt']} server major faults, {s['read_bytes']} bytes read\n"
            f"PASS audit {digest(encode(doc))}\n").encode()


def console(doc):
    return p.console(doc["trial"])+footer(doc)


def preflight(root):
    need(sys.platform=="linux" and os.sysconf("SC_PAGE_SIZE")==PAGE,"Require Linux with 4 KiB pages")
    p.snapshot(root,PINS)
    return budget(cgroup())


def collect(root,out):
    trial = out.with_suffix(".trial.json")
    bad = out.with_suffix(".rejected.json")
    paths = [out,trial,bad,trial.with_suffix(".rejected.json")]
    need(out.suffix==".json" and out.parent.is_dir() and not any(os.path.lexists(path) for path in paths),
         "Use fresh output paths")
    doc = dict(config=configuration(),observations=[])
    original_hash,original_send = p.file_digest,p.send
    model = None

    def hash_model(f,algo):
        nonlocal model
        st = os.fstat(f.fileno())
        need(model is None and algo=="sha256" and st.st_size==p.SIZE and st.st_uid==os.geteuid() and
             os.path.samestat(st,(root/"models"/p.MODEL/p.FILE).stat()),"Require original owned file")
        model = f
        hashed = original_hash(f,algo)
        need(hashed.hexdigest()==p.GGUF,"Unexpected model")
        doc["loaded"] = resident(f)
        need(doc["loaded"]==PAGES,f"Only {doc['loaded']}/{PAGES} pages after hashing")
        return hashed

    def observe(client,parked,step,phase):
        n,pair,place,arm = step
        pids = {arm:client.pid,("plain" if arm=="triple" else "triple"):parked.pid}
        record = dict(arm=arm,n=n,pair=pair,place=place)
        doc["observations"].append(record)
        record["before"] = sample(model,pids)
        try:
            return original_send(client,parked,step,phase)
        finally:
            record["after"] = sample(model,pids)

    try:
        doc["budget"] = preflight(root)
        need(doc["budget"]["open"],"Insufficient headroom. See rejected report")
        with patch.object(p,"file_digest",hash_model),patch.object(p,"send",observe):
            p.collect(root,PINS,"time",trial,PROOF,FALLBACK)
        doc["trial"] = p.validate(trial.read_bytes(),PINS,PROOF,FALLBACK)
        doc["summary"] = summary(doc)
        raw = encode(doc)
        validate(raw)
        with out.open("xb") as dest:
            dest.write(raw)
        need(out.read_bytes()==raw,"Capture changed on disk")
    except BaseException as exc:
        with bad.open("xb") as dest:
            dest.write(encode(doc|dict(error=type(exc).__name__)))
        raise
    sys.stdout.buffer.write(footer(doc))


def main():
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action",required=True)
    for name in ("preflight","time","audit"):
        cmd = actions.add_parser(name)
        if name!="audit":
            cmd.add_argument("--source",type=Path,required=True)
        if name!="preflight":
            cmd.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes())))
    elif args.action=="preflight":
        sys.stdout.buffer.write(encode(preflight(args.source.resolve(strict=True))))
    else:
        collect(args.source.resolve(strict=True),args.out)


if __name__=="__main__":
    main()
