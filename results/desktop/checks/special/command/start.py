"""Time short Qwen chat with identical automatic settings and an optional BPE special-token index."""
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve()
PATH = Path("results/desktop/kv-wide/pages/command")
PRIOR = next(d/PATH for d in HERE.parents if (d/PATH/"quick.py").is_file())
PARENT = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
SOURCE = "150877d1cbf0bb9f0e5e87320f3840d771936f9f4597c582092c1d71d284626a"
DRIVER = "driver/start.py"
MARK = "llmcpu indexed BPE specials"
OPTION = "LLMCPU_SPECIAL_INDEX"
ARMS = {"A":"plain","B":"index"}
CASE = "short4096"


def read(name,expected):
    data = (PRIOR/name).read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError("Different historical input "+name)
    return data


# Keep the pinned caller, process clocks, CPU probes and full-vocabulary trace
# comparison. Its file identity and mutation checks must point to this driver.
source = read("quick.py","483700cf3b9e94b3e74922659f0e0ad54039aef7386b28c24fb54227c2fb4ca9")
previous = json.loads(read("captures.json","234d9490fefb40e2cf758a36183d586905e6736a55abbd1dedcd9d8206965e2f"))
q = ModuleType("short_chat")
q.__file__ = str(HERE)
exec(compile(source,str(PRIOR/"quick.py"),"exec"),q.__dict__)
digest,encode,ledger,table,need,same = q.digest,q.encode,q.ledger,q.table,q.need,q.same
pages,chat,BINARY,WIDTH,console = q.pages,q.chat,q.BINARY,q.WIDTH,q.console
MODELS = {k:q.MODELS[k] for k in ("small","q2","q3")}
CONTEXTS,QUESTIONS,STEPS = {CASE:4096},{CASE:q.QUESTIONS[CASE]},{CASE:48}
q.MODELS,q.CONTEXTS,q.QUESTIONS,q.STEPS,q.DRIVER = MODELS,CONTEXTS,QUESTIONS,STEPS,DRIVER
base_request,base_diagnostic,base_check,base_timed = q.request,q.diagnostic,q.check_diagnostic,q.q4.timed


def identity(pins):
    items = table(pins)
    need({DRIVER,BINARY}<=items.keys(),"Missing driver or server")
    driver,server = items.pop(DRIVER),items.pop(BINARY)
    need(len(items)==358 and digest(ledger(items))==SOURCE and driver==digest(HERE.read_bytes()),
         "Different tested source or controller")
    return dict(driver_sha256=driver,server_sha256=server,pins_sha256=digest(pins),source_sha256=SOURCE)


def prepare(root,folder,server):
    old,src,after = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(old))==PARENT and set(after)=={"src/desktop/CMakeLists.txt","src/desktop/vocab.hpp"}
         and old|after==src,"Different special-token patch")
    pins = ledger(src|{DRIVER:digest(HERE.read_bytes()),BINARY:server})
    snapshot(root,pins)
    return pins


@lru_cache(None)
def historical(tag,phase):
    key = tag+"-"+phase
    record = previous["captures"][key]
    name = "quick174-"+key+".json"
    body = gzip.decompress((PRIOR/"raw"/(name+".gz")).read_bytes())
    need(digest(body)==record["originals"][name],"Historical diagnostic changed")
    doc = json.loads(body)
    row, = [x for x in doc["launches"] if x["case"]==CASE and x["arm"]=="pages"]
    expected = {k:v for k,v in record["summary"][CASE].items() if k!="vmhwm_kib"}
    same(base_check(row,doc["config"]),expected,"Original score check")
    ids = [int(v.split()[-1]) for v in row["evidence"] if v.startswith("llmcpu delivered ")]
    need(ids==[59604,151645] and row["stdout"]=="Paris\n" and row["turns"][0]["finish"]=="stop",
         "Expected Paris and an end token")
    return row,expected


def schedule(phase):
    for pair,order in enumerate(pages.ORDER*2 if phase=="time" else ("AB",),int(phase=="time")):
        for label in order:
            yield pair,CASE,ARMS[label]


def request(m,pair,case,arm):
    return dict(base_request(m,pair,case,"pages"),arm=arm)


def control(arm):
    return {OPTION:"0"} if arm=="plain" else {}


def contract(m,arm):
    spec = q.contract(m,CASE,"pages")
    spec["controls"].update(control(arm))
    return spec


def markers(lines):
    return sorted(s for s in lines if not s.startswith(q.g.TAGS))


def expected_markers(m,arm):
    prior,_ = historical(m["key"],"avx2" if m["avx2"] else "check")
    return markers(prior["evidence"]+([MARK] if arm=="index" else []))


def check_diagnostic(row,m):
    prior,reference = historical(m["key"],"avx2" if m["avx2"] else "check")
    arm = row["arm"]
    lines = row["evidence"]
    same(markers(lines),expected_markers(m,arm),"Index or kernel evidence")
    same([s for s in lines if s.startswith(q.g.TAGS)],[s for s in prior["evidence"] if s.startswith(q.g.TAGS)],
         "Generated IDs, positions or vocabulary scores changed")
    # The earlier Q4 dispatch validator rejects any unrecognized indexed
    # kernel. Remove only the already verified vocabulary marker.
    controls = {k:v for k,v in row["controls"].items() if k!=OPTION}
    checked = base_check(dict(row,arm="pages",controls=controls,evidence=[s for s in lines if s!=MARK]),m)
    same(checked,reference,"Different answer, work, score digests or finish")
    return checked


def diagnostic(root,local,model,m,row,dry=False):
    # Change only the environment handed to the child after the launcher
    # selects attention, weights and KV pages. Preserve the caller's clean env.
    switch = control(row["arm"])
    probes = chat.probes(m)
    saved = dict(row,arm="pages")
    actual = {}
    spawn = sp.Popen

    class Stop(BaseException):
        pass

    def confirm(args,**opts):
        # This observer runs after the inherited diagnostic adds its probes.
        need(not actual,"Duplicate server")
        actual.update({k:v for k,v in opts["env"].items() if k.startswith(("LLMCPU_","GGML_","LLAMA_"))
                       and k!="LLAMA_API_KEY"})
        same(actual,contract(m,row["arm"])["controls"]|probes,"Final diagnostic environment")
        if dry:
            raise Stop
        return spawn(args,**opts)

    with patch.object(chat,"probes",lambda _m:probes|switch),patch.object(sp,"Popen",confirm):
        try:
            base_diagnostic(root,local,model,m,saved)
        except Stop:
            need(dry,"Unexpected dry run")
    saved["arm"] = row["arm"]
    saved["controls"] = {k:v for k,v in actual.items() if k not in probes}
    saved["probes"] = probes
    row.update(saved)


def metric(values,field):
    pairs = {"plain":values["plain"],"pages":values["index"]}
    return {k.replace("pages","index"):v for k,v in pages.metric(pairs,field).items()}


def analyze(doc,pins,proof=None,fallback=None):
    phase,m = doc["phase"],doc["config"]
    timed = phase=="time"
    same(m,config(m["key"],pins,phase),"Configuration")
    need(set(doc)=={"phase","config","launches","summary"}|({"proofs"} if timed else set()),"Report fields")
    if timed:
        need(proof and fallback,"Both diagnostics required")
        a,b = [validate(data,pins) for data in (proof,fallback)]
        need(a["phase"]=="check" and b["phase"]=="avx2" and a["config"]==m
             and b["config"]==dict(m,avx2=True),"Wrong diagnostic profiles")
        same(doc["proofs"],dict(check=digest(proof),avx2=digest(fallback)),"Diagnostic hashes")
        expected = a["summary"][CASE]["turns"][0]
    else:
        need(proof is None and fallback is None,"Unexpected prerequisites")
    values = {arm:[] for arm in ARMS.values()}
    result,end = dict(vmhwm_kib={}),0
    for row,(pair,case,arm) in zip(doc["launches"],schedule(phase),strict=True):
        spec = request(m,pair,case,arm)|contract(m,arm)
        same({k:row[k] for k in spec},spec,"Launch configuration or order")
        if timed:
            same(row["markers"],expected_markers(m,arm),"Timed index or kernel evidence")
            command = {k:v for k,v in row.items() if k not in ("markers","controls","flags")}
            elapsed,end = q.clocks(command,m,expected,end)
            values[arm].append(elapsed)
        else:
            result["vmhwm_kib"][arm] = row["vmhwm_kib"]
            for k,value in check_diagnostic(row,m).items():
                same(result.setdefault(k,value),value,"Diagnostic mismatch")
    if timed:
        result = {field:metric(values,field) for field in values["plain"][0]}
    return {CASE:result}


# One identical child wrapper per setting keeps Popen and marker inspection
# inside the measured Python process. Stop before Popen for a dry launch.
WRAPPER = r'''
import json, subprocess, sys
from pathlib import Path

arm,dry = sys.argv[1:3]
sys.argv = sys.argv[3:]
sys.path.insert(0,str(Path("scripts").resolve()))
import local
spawn,trace = subprocess.Popen,local.trace_evidence
record = {}


def start(args,**opts):
    model = (local.ROOT/"models"/sys.argv[1]/local.MODEL_FILES[sys.argv[1]]).resolve()
    if record or args[:3]!=[str(local.ROOT/"build/linux/bin/llama-server"),"-m",str(model)]:
        raise ValueError("Unexpected server or model")
    flags = args[3:]
    flags[flags.index("--port")+1] = "PORT"
    env = opts["env"]
    if "LLMCPU_SPECIAL_INDEX" in env:
        raise ValueError("Unexpected vocabulary override")
    if arm=="plain":
        env["LLMCPU_SPECIAL_INDEX"] = "0"
    controls = {k:v for k,v in env.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_")) and k!="LLAMA_API_KEY"}
    record.update(flags=flags,controls=controls)
    if dry=="dry":
        print(json.dumps(record))
        raise SystemExit
    return spawn(args,**opts)


def observe(data):
    lines = trace(data)
    if "markers" in record:
        raise ValueError("Multiple traces")
    record.update(markers=sorted(lines))
    return lines


subprocess.Popen = start
local.trace_evidence = observe
local.main()
print("PROFILE "+json.dumps(record),file=sys.stderr)
'''


def wrapper(row,dry):
    return ["-c",WRAPPER,row["arm"],"dry" if dry else "run",*row["argv"]]


def timed(root,row):
    result = dict(argv=wrapper(row,False))
    base_timed(root,result)
    line = result["stderr"].splitlines(keepends=True)[-1]
    need(line.startswith("PROFILE "),"Missing server receipt")
    summary = json.loads(line.removeprefix("PROFILE "))
    need(set(summary)=={"controls","flags","markers"},"Unexpected timing receipt")
    result.pop("argv")
    result["stderr"] = result["stderr"].removesuffix(line)
    row.update(result,**summary)


def preflight(root,pins):
    local = q.g.operators(root)
    for key in MODELS:
        for phase in ("check","avx2"):
            historical(key,phase)
            m = config(key,pins,phase)
            model = q.q4.resolve(local,root,m)
            for pair,case,arm in schedule(phase):
                row = request(m,pair,case,arm)
                diagnostic(root,local,model,m,row,dry=True)
                same({k:row[k] for k in ("controls","flags")},contract(m,arm),"Diagnostic switches")
                if phase=="check":
                    dry = sp.check_output([sys.executable,"-B",*wrapper(row,True)],cwd=root,env=chat.clean())
                    same(json.loads(dry),contract(m,arm),"Timed launch profile")


# The historical live runner hashes the GGUF under an exclusive file lock,
# verifies affinity and checks all launch inputs before and after each call.
q.prepare,q.identity,q.preflight = prepare,identity,preflight
q.schedule,q.request,q.diagnostic = schedule,request,diagnostic
q.q4.timed,q.analyze,q.check_diagnostic = timed,analyze,check_diagnostic
snapshot,config,validate = q.snapshot,q.config,q.validate


if __name__=="__main__":
    q.main()
