"""Check Qwen3 scores in three resident processes, then time paired KV with and without prefetch."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/serve.py").is_file())
WIDE = ROOT/"results/desktop/kv-wide"
SERVER = "8ede59bc35b7cf2e7b9bf225af154582b540094c5ac1288fedb6712afa41a199"
TREE = "293befc11f19a086f2a6e54ea605b891b06787465f669f9b0dc9326ffbea9474"
HISTORY = {
    "server": {
        "archive.py":"2d7490f179991ed8e0096dd722a7d51d04de9b1a2ce402d88c1452e215566097",
        "buildproof.py":"efb12796115c9705e12600fab4c1e62f701919039b0b5155a54856a6a82f1016",
        "build.json":"28bd22ae1ae97a3104a1680976e11ac1f6396a88577e3aa7203f73c6aae064ad",
        "captures.json":"22455fa8337331f8c16bc6e05656407096d7deefc9d16eaa3246fa7855417d2e",
        "protocol.py":"5d8080d23411e6fa4ae16aaf516f659a76933ade8f796ce37f8955db3e237e1f",
        "serve.py":"43867299aaa152c176218a0c908069cf060d5fae8473f9c561f0ccb6836409ce",
    },
    "spread": {
        "archive.py":"478e4480cd25819af770178f450835d99ac3a485d77546b449896e066999ca05",
        "buildproof.py":"5371032c35d9c88cf3d9ead225769b9cdc08aa818ff679bb5e8e7f03ea29536d",
        "build.json":"99786cee3e48d0c9edbd22f490196c3cc20f11c72ac4472e327fd1515001bff2",
        "prepare.py":"b445c34088e2f9bf0cc26b37f90e830c56af0d0b784e8b7a6550a028d453a077",
    },
}
# All unlisted source pins come from the verified kvspread80 build.
CHANGES = {
    "scripts/local.py":"80afc43765a4f777fb9489c6d0398cb26928763b9a5db77757da891b730579a5",
    "scripts/batch_prompts.py":"617f464dda255f98babe41840a6849f3765a72fe312856a132c4da89a3d1b8c6",
    "scripts/oss_answer.py":"508bf722769ea0a5877e62edfc73680405aa458dd43a32d68a4e2a8ade4eeab3",
    "src/desktop/slot_context.inc":"b75a63c80f5ef0ea4221b525c6b89be4f52131b19630e304c26e4947be4564d9",
    "src/desktop/slot_order.inc":"414796791e92d20ec466462d23fcb03f42eaa7bbbc6e69c4b73a30c68aeb1372",
    "src/desktop/slots.cmake":"ced04a053351eb07b14de3309a17784e5add8221f450c118af5c5fb3848fba8b",
    "src/desktop/slots.hpp":"df48b095f956777de2d8916cafc267e25c9b5f3eb228ff7b1b6d1491450af035",
    "src/desktop/prefix_blocks.cmake":"2a152bd9f93e2ca47d2ff485bbe2a87ee4a013f076c4e8d447da5fd995ed4fd6",
    "src/desktop/prefix_blocks.hpp":"aea4c46ab9db294d5561bcd09cce32fbf52211a051e304bc1456ed6458555858",
    "src/desktop/prefix_oss.inc":"16f53e43eac923f392a6099c18911750bc25742676f74ceac1bdfabbf1b35f6c",
    "src/desktop/grouped_attention.inc":"34f2eb0ec938064cb64094d1806d3d2c6d93e0c21df41405bfcd06daee014a4b",
    "src/desktop/kv512.inc":"0abf799dbc69a554be12047b9cf2ad23f39256e995d0bf4f3c343b4652b33880",
    "tests/paired_attention.inc":"df4bd76f997eab29808609530f3107a0caae78603f048e705c22585e2ea45db2",
    "tests/prefetch_attention.inc":"c9f4c84cfce7d22de5ee34902e4d3bfc51eb71f8f74916d53090e0e2c820b4ac",
}
PUBLISHED = {
    "1-mapped-check":"3430ca21883cbcbd98f3db8c3d9fe08138faa71b32ad296b23f72cbdc2a6e256",
    "2-mapped-check":"f39eb9187960d4c473ec8692439780fd04bf302a9872b1cba039578bb7f6c4c5",
    "4-mapped-check":"982ff8bd44b907f09fb1ebff311d32a80e794661d6bba6e5ccdcb0d3976a4b2b",
}
HINT = "llmcpu paired KV prefetch AVX-512"


def need(ok, label):
    if not ok:
        raise ValueError(label)


@contextmanager
def archive(name):
    folder = WIDE/name
    for file, pin in HISTORY[name].items():
        need(sha256((folder/file).read_bytes()).hexdigest() == pin, "Different "+name+"/"+file)
    # Both archives use the same module names and different build receipts.
    with patch.object(sys,"path",[str(folder),*sys.path]), patch.dict(sys.modules):
        for key in ("archive","buildproof","protocol","serve","native","trees"):
            sys.modules.pop(key,None)
        import archive as a
        need(Path(a.__file__).resolve() == folder/"archive.py","Incorrect archive")
        yield a


def control(n, weights, avx2, spread, meta, groups):
    suffix = weights+("-avx2" if avx2 else "")
    # The frozen three-worker references remain stable as the spread archive grows.
    if n == 3 and suffix in ("mapped","mapped-avx2","repack"):
        with archive("server") as a:
            key = "check-"+suffix
            index = a.p.read(a.INDEX.read_bytes())
            prior = a.capture(a.p.read((a.HERE/"build.json").read_bytes()),index,key)
            return prior, "server/"+key, index[key]
    key = f"{n}-{suffix}-check"
    index = json.loads(spread.INDEX.read_bytes())
    need(key in index,"No published score control for "+key)
    item = index[key]
    need(item["args"] == spread.spec(key), "Mismatched run label")
    raw = []
    for ext in ("json","log"):
        file = spread.RAW/(spread.label(key)+"."+ext+".gz")
        data, stamp = spread.pair(key,ext,file.read_bytes())
        need(stamp == item[ext],"Changed reference "+file.name)
        raw.append(data)
    if key in PUBLISHED:
        need(item["json"]["sha256"] == PUBLISHED[key],"Changed original score control")
    with spread.b.runtime({n:groups[n]},meta["sources"]) as runtime:
        prior = spread.evaluate(meta,runtime,key,*raw,None)
    return prior, "spread/"+key, item


def edit(text, old, new):
    need(text.count(old)==1,"Unexpected frozen controller near "+old[:80])
    return text.replace(old,new)


def extend(files):
    """Apply narrow, single-match edits to the reconstructed spread controller."""
    p, s = (files[key].decode() for key in ("protocol.py","serve.py"))
    p = edit(p, "SOURCES=tuple(PINS)", f"PINS.update({json.dumps(CHANGES,sort_keys=True)})\nSOURCES=tuple(PINS)")
    p = edit(p, 'ARMS=("plain","wide")', f'''HINT={HINT!r}
TIMED=("wide","hint")
CHECK=("plain",*TIMED)
def arms(kind):
    return TIMED if kind=="time" else CHECK''')
    # The two original controls keep their exact row IDs and order in each check.
    p = edit(p, 'place,ARMS[place^(j%2)]',
             'place,CHECK[place^(j%2)]\n            yield n,cached,-1 if cached else -2,2,"hint"')
    p = edit(p, "place,ARMS[place^first]", "place,TIMED[place^first]")
    p = edit(p, '''    if arm=="wide":
        env["LLMCPU_KV512"]="1"''','''    if arm in TIMED:
        env["LLMCPU_KV512"]="1"
    if arm=="hint":
        env["LLMCPU_KV512_PREFETCH"]="1"''')
    p = edit(p, 'and arm=="wide" and not cfg["avx2"]','and arm in TIMED and not cfg["avx2"]')
    p = edit(p, '    trace=[x for x in events if x.startswith(','''    hinted=active and arm=="hint"
    need(events.count(HINT)==int(hinted),"Wrong prefetch selection")
    if hinted:
        need(MARK in events and events.index(HINT)==events.index(MARK)+1,"Prefetch trace out of sequence")
    trace=[x for x in events if x!=HINT and x.startswith(''')
    p = edit(p, "for arm in ARMS)", "for arm in TIMED)")
    p = edit(p, "plain_ms=median(a),wide_ms=median(b)", "wide_ms=median(a),hint_ms=median(b)")
    p = edit(p, "wide_first=median", "hint_first=median")
    p = edit(p, "plain_first=median", "wide_first=median")
    p = edit(p, 'set(doc["launches"])==set(ARMS)', 'set(doc["launches"])==set(arms(kind))')
    p = edit(p, "    for arm in ARMS:", "    for arm in arms(kind):")
    p = edit(p, '''        need(set(launch)==set("flags env events masks counts".split()),"Launch schema")''',
             '''        need(set(launch)==set("flags env events masks counts exit_status".split()),"Launch schema")
        need(type(launch["exit_status"]) is int and launch["exit_status"] in (0,-15),"Unexpected server status")''')
    need(p.count("len(plan)//2")==3 and "ARMS" not in p,"Unexpected number of arms")
    p = p.replace("len(plan)//2","len(plan)//len(CHECK)")
    s = edit(s, '''        need("LLMCPU_KV512" not in env,"Inherited kernel switch")
        if arm=="wide":
            env["LLMCPU_KV512"]="1"''','''        need("LLMCPU_KV512" not in env and "LLMCPU_KV512_PREFETCH" not in env,"Inherited kernel switch")
        if arm in p.TIMED:
            env["LLMCPU_KV512"]="1"
        if arm=="hint":
            env["LLMCPU_KV512_PREFETCH"]="1"''')
    s = edit(s, "def ticks(proc):", '''def ticks(proc):
    if isinstance(proc,tuple):
        return sum(ticks(other) for other in proc)''')
    s = edit(s, "for arm in p.ARMS}", "for arm in p.arms(args.action)}")
    s = edit(s, '''            other="wide" if arm=="plain" else "plain"
            row=send(rr,clients[arm],processes[other],case,cases[n])''',
             '''            parked=tuple(proc for key,proc in processes.items() if key!=arm)
            row=send(rr,clients[arm],parked,case,cases[n])''')
    s = edit(s, '            launch["masks"]=cpu_masks(processes[arm].pid)',
             '''            launch["masks"]=cpu_masks(processes[arm].pid)
            need(processes[arm].poll() is None,"Server stopped before teardown")''')
    s = edit(s, '        doc["launches"][arm]["events"]=client.evidence',
             '''        doc["launches"][arm]["events"]=client.evidence
        doc["launches"][arm]["exit_status"]=processes[arm].returncode''')
    s = edit(s, '        for arm in p.ARMS:', '        for arm in p.arms(cfg["kind"]):')
    return {"protocol.py":p.encode(),"serve.py":s.encode()}


@contextmanager
def driver(n, weights, avx2):
    with archive("spread") as spread:
        meta, groups = spread.b.check()
        prior, key, item = control(n,weights,avx2,spread,meta,groups)
        scripts = extend(groups[n])
        with spread.b.runtime({n:scripts},meta["sources"] | CHANGES) as runtime:
            p, serve = runtime[n]
            tools = p.tools
            p.tools = lambda: tools() | {
                "hint.py":p.digest(Path(__file__)),
                "candidate/tree":TREE,
                "control/"+key+".json":item["json"]["sha256"],
                "control/"+key+".log":item["log"]["sha256"],
                "control/server":prior["server_sha256"],
            }
            expected = p.config("check",weights,avx2)
            if key.startswith("server/"):
                del expected["supported"]
            p.eq(prior["settings"],expected,"Different reference placement, layout or dispatch")
            yield p, serve, prior, key


def compare(p, prior, doc):
    """Historical score bytes and delivered answers must match for every check request."""
    p.eq(doc["bank"],prior["bank"],"Changed input IDs")
    p.eq(doc["summary"],prior["summary"],"Changed FP32 scores")
    for arm in p.CHECK:
        original = "wide" if arm=="hint" else arm
        launch = doc["launches"][arm]
        old = prior["launches"][original]
        for name in ("flags","counts"):
            p.eq(launch[name],old[name],"Changed "+name)
        def trace(data):
            return [s for s in data["events"] if s!=HINT and
                    s.startswith(("llmcpu slots ","llmcpu delivered ","llmcpu paired KV"))]
        p.eq(trace(launch),trace(old),"Changed score position, KV dispatch or delivered ID")
        fresh = [r for r in doc["rows"] if r["case"]["arm"]==arm]
        previous = [r for r in prior["rows"] if r["case"]["arm"]==original]
        for a,b in zip(fresh,previous,strict=True):
            for field in ("length","cached","pair"):
                p.eq(a["case"][field],b["case"][field],"Changed "+field)
            for field in ("input_sha256","tokens","text"):
                p.eq(a[field],b[field],"Changed "+field)
            for field in ("prompt_n","cache_n","predicted_n"):
                p.eq(a["timings"][field],b["timings"][field],"Changed "+field)


def verified(p, prior, doc, server_sha, cfg, proof=None):
    p.verify(doc,proof)
    p.eq(server_sha,SERVER,"Expected pinned candidate")
    p.eq(doc["server_sha256"],server_sha,"Unexpected server digest")
    p.eq(doc["settings"],cfg,"Wrong run label")
    if proof is None:
        compare(p,prior,doc)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","time","audit"))
    cli.add_argument("--repo",type=Path,default=ROOT/"local-runs/index-check/kvhint87")
    cli.add_argument("--binary",type=Path,default=ROOT/"build/kvhint87/llama-server")
    cli.add_argument("--server-sha",required=True)
    cli.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    cli.add_argument("--weights",choices=("mapped","repack"),default="mapped")
    cli.add_argument("--avx2",action="store_true")
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    audit = args.action=="audit"
    if audit:
        args.action = "time" if args.proof else "check"
    need((args.action=="time")==bool(args.proof),"Only timing requires --proof")
    need(not args.avx2 or args.action=="check","Cannot time a fallback")
    if not audit:
        need(args.out.parent.is_dir() and not args.out.exists() and not args.out.is_symlink(),"Require a fresh report path")
    with driver(args.workers,args.weights,args.avx2) as (p,serve,prior,key):
        need(args.server_sha==SERVER and args.server_sha!=prior["server_sha256"],"Pin the candidate executable")
        cfg = p.config(args.action,args.weights,args.avx2)
        proof = args.proof.read_bytes() if args.proof else None
        if args.proof:
            verified(p,prior,p.read(proof),args.server_sha,dict(cfg,kind="check"))
        if audit:
            raw = args.out.read_bytes()
            doc = p.read(raw)
        else:
            doc = serve.capture(args,proof)
            doc["summary"] = p.evaluate(doc,proof)
            raw = (json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
        verified(p,prior,doc,args.server_sha,cfg,proof)
        if not audit:
            with args.out.open("xb") as out:
                out.write(raw)
        print("Control",key,"CPUs",cfg["cpus"],"server",args.server_sha)
        for arm, launch in doc["launches"].items():
            print(arm,"status",launch["exit_status"],"KV",launch["events"].count(p.MARK),
                  "prefetch",launch["events"].count(HINT))
        serve.show(doc,raw)


if __name__=="__main__":
    main()
