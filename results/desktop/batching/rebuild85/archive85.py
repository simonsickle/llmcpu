"""Verify the corrected HTTP-thread expectation and combine queue proofs with rebuild83."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

HERE=Path(__file__).resolve().parent
PARENT=next(d for d in [HERE.parent/"rebuild83",*(p/"results/desktop/batching/rebuild83" for p in HERE.parents)]
            if (d/"archive.py").is_file())
FILES={
    "archive.py":"a8cc5bf55bab2c9d242120620e793519e4971bab2c764efd0f96d16802589516",
    "provenance.py":"ea360a3a1d9e68e48a9b3f4f43588b9fd97addb6bc27e7180db4a4eb87179e4d",
    "build.json":"9a73cc87ab37e4cdf8744649e33f26040dd7c31515f1ff695fe4d760c2086b84",
    "fixtures.json":"61820774724e58ba056643f39569a42ac7ff86782f1b41f5429b0cc27d7be422",
}
for name,h in FILES.items():
    if sha256((PARENT/name).read_bytes()).hexdigest()!=h:
        raise ValueError("Changed parent source "+name)
sys.path.insert(0,str(PARENT))
import archive as parent
from provenance import c,eq,need,sha,read,encode,put,zipped
need(parent.HERE==PARENT,"wrong base archive")
OLD="991a205f964ed762b793580500f085c8f9a9eadf64c2209563c76f70bef7d545"
NEW="afc5729f3a09c836def9911d91b7f99aa703e79498ca48d8ef8cf8da548da6de"
EXPECTED="eight launch flags at 28, expected ['16']"
TERMINAL="REJECT "+EXPECTED+" ['verify.py@100', 'verify.py@54', 'contract.py@78', 'contract.py@50']"
REJECTIONS={
    "bundle83-q3-queue-1":("45945f106a5cb66ed65335c898c9f35b0cb0a3a82d213514b9c3160420f6adfe",
                           "d7d05b06e6bd4dca888c82a2fab66d03ea5719ae4649ef1372e767e2c1476956"),
    "bundle83-granite-queue-1":("501af16c770ee1a2184afbbea80cc25c16913febc6f4796a3855c5b7160f3220",
                               "cd51c91614da287c4bf76351b94033dc4945d8cb0130bf6812d9aca5b1cdd0b0"),
}
AUTO={name.replace("bundle83-","bundle85-",1) for name in REJECTIONS}
RESTRICTED={name+"-avx2" for name in AUTO}
RAW=HERE/"raw"
INDEX=HERE/"captures.jsonl"
TABLE=HERE/"summary.md"
BUILD=HERE/"correction.json"
SEAL=HERE/"SHA256SUMS"
HEADER="""# Eight-slot command checks after correcting the verifier

[Reproduction](README.md) · [Change and rejected attempts](correction.json) · [New evidence](captures.jsonl)

Each new run uses the same CPU model, launcher, binary, input and three inference workers as its control.
CLI counts include the single-slot, four-slot and eight-slot candidate commands. The old binary
provides the one-slot reference. Every width lists observed graph counts on the eight-slot server.
The counts include single-row prompts. Configuring eight slots does not guarantee eight simultaneous
decode rows. The two original rejections are excluded.

| Model | CPU dispatch | Replies | IDs | FP32 per arm | CLI | HTTP threads for 1 / 4 / 8 | Rows × calls | Output SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
"""


def corrected_verifier():
    initial=(PARENT/"driver/verify.py").read_bytes()
    updated=(HERE/"verify.py").read_bytes()
    old=b"--threads-http {n*2} --slots"
    new=b"--threads-http {min(8, 2 * n)} --slots"
    need(sha(initial)==OLD and sha(updated)==NEW and initial.count(old)==1 and
         updated==initial.replace(old,new),"not exactly the one-line checker edit")
    spec=importlib.util.spec_from_file_location("_queue_verifier",HERE/"verify.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(module.c is c,"changed common contract")
    return module


revised=corrected_verifier()


def label83(name):
    need(name in AUTO|RESTRICTED,"unsupported corrected name "+name)
    return name.replace("bundle85-","bundle83-",1)


def check_flags(old_name):
    cfg=parent.config(old_name)
    need(cfg["arms"]==["prior","single","four","eight"] and cfg["case"]=="queue","changed job")
    for arm in cfg["arms"]:
        old=parent.verify.flags(cfg,arm)
        fresh=revised.flags(cfg,arm)
        http=old.index("--threads-http")+1
        need(http==28 and old[http]==str(c.slots(arm)*2),"unexpected prior flags")
        old[http]=str(min(8,c.slots(arm)*2))
        eq(old,fresh,"different server options "+arm)
    return cfg


def metadata(doc,name,legacy):
    expected=parent.expected_meta(name if legacy else label83(name))
    need(expected["drivers"]["verify.py"]==OLD,"prior driver identity")
    if not legacy:
        expected["drivers"]["verify.py"]=NEW
    fields={"ids","runs","failed" if legacy else "result"}
    eq({k:v for k,v in doc.items() if k not in fields},expected,"changed input, decoder or launcher "+name)
    need(set(doc)==set(expected)|fields,"unexpected record fields "+name)


def rejected(name,raw,log):
    eq([sha(raw),sha(log)],list(REJECTIONS[name]),"changed original failure "+name)
    doc=read(raw)
    need(raw==encode(doc)+b"\n" and doc["failed"]==EXPECTED,"unexpected rejection")
    metadata(doc,name,True)
    cfg=check_flags(name)
    stdin=parent.fixtures()[name][0]
    requests=[read(r) for r in stdin.splitlines()]
    lines=[]
    for i,(arm,run) in enumerate(zip(cfg["arms"],doc["runs"],strict=True)):
        if arm=="eight":
            eq(run["flags"],revised.flags(cfg,arm),"recorded eight-slot flags")
            need(run["flags"][28]=="8","observed HTTP thread cap")
            try:
                parent.verify.audit_run(cfg,arm,doc["ids"],run,requests)
            except c.Invalid as exc:
                need(str(exc)==EXPECTED,"different rejection")
            else:
                raise c.Invalid("old verifier accepted rejected run")
            lines.append(TERMINAL)
        else:
            info=parent.verify.audit_run(cfg,arm,doc["ids"],run,requests)
            parent.verify.compare(cfg,doc["runs"][0],run)
            lines.append(f'{"MATCH" if i else "REFERENCE"} {arm} {info["evaluated"]} {info["fp32"]} {info["widths"]}')
    need(("\n".join(lines)+"\n").encode()==log,"changed rejection console")
    return dict(json_sha256=sha(raw),console_sha256=sha(log),expected=16,observed=8,flag="--threads-http",
                argument_index=28,verdict=EXPECTED,admitted=False)


def correction(root=None):
    source=parent.p.source()[1][2]
    need(source["scripts/local.py"].count('"--threads-http", str(min(8, 2 * parallel)), "--slots"')==1,
         "launcher no longer matches the observed HTTP limit")
    rejected_rows={}
    for name in sorted(REJECTIONS):
        json_file=RAW/(name+".rejected.json.gz")
        log_file=RAW/(name+".log")
        if root:
            raw=(root/(name+".rejected.json")).read_bytes()
            log=(root/(name+".log")).read_bytes()
            rejected(name,raw,log)
            put(json_file,zipped(raw))
            put(log_file,log)
        compressed=json_file.read_bytes()
        rejected_rows[name]=dict(rejected(name,decompress(compressed),log_file.read_bytes()),
                                  gzip_sha256=sha(compressed))
    for name in sorted(AUTO|RESTRICTED):
        check_flags(label83(name))
    record=dict(server=parent.SERVER,production=c.PRIOR,launcher=c.SCRIPTS["bundle"]["local"],
                parent=FILES,old_verify=OLD,new_verify=NEW,other_drivers={k:h for k,h in
                parent.DRIVERS.items() if k!="verify.py"},rejections=rejected_rows)
    if root:
        put(BUILD,(json.dumps(record,sort_keys=True,indent=2)+"\n").encode())
    eq(read(BUILD.read_bytes()),record,"change record")


def inspect(name,data,log):
    old=label83(name)
    doc=read(data)
    need(data==encode(doc)+b"\n","noncanonical capture")
    metadata(doc,name,False)
    stdin=parent.fixtures()[old.removesuffix("-avx2")][0]
    result=revised.audit(doc,stdin)
    eq(doc["result"],result,"capture summary")
    need(parent.console(doc,data)==log,"console digest or transcript")
    outputs=set()
    proofs=set()
    controls=[]
    for run in doc["runs"]:
        outputs.add(run["stdout"])
        if run["arm"]!="prior":
            eq(run["smoke"],run["stdout"],"unmodified command output")
            controls.append(int(run["flags"][28]))
        ordered=sorted(run["rows"],key=lambda row:row["i"])
        proofs.add(c.digest([[row[k] for k in ("samples","scores","response","stop","count")] for row in ordered]))
    need(len(outputs)==1 and len(proofs)==1 and controls==[2,8,8],"command or score mismatch")
    return dict(model=doc["cfg"]["model"],avx2=doc["cfg"]["avx2"],input_sha256=doc["input"],
                prompt_ids_sha256=c.digest(doc["ids"]),requests=len(doc["ids"]),cli=3,
                outputs=result["prior"]["outputs"],fp32=result["prior"]["fp32"],http=controls,
                stdout=outputs.pop(),score_and_reply_sha256=proofs.pop(),
                widths={arm:row["widths"] for arm,row in result.items()})


def display(name,result):
    widths=", ".join(f"{n} × {hits}" for n,hits in result["widths"]["eight"].items())
    isa="AVX2 restriction" if result["avx2"] else "Automatic"
    return (f'| [{result["model"]}](raw/{name}.json.gz) | {isa} | {result["requests"]} | {result["outputs"]} | '
            f'{result["fp32"]:,} | {result["cli"]} | 2 / 8 / 8 | {widths} | '
            f'[{result["stdout"][:12]}](raw/{name}.log) |\n')


def available():
    table=HEADER
    names=set()
    prior=None
    for line in INDEX.read_bytes().splitlines(keepends=True):
        rec=read(line)
        name=rec["name"]
        label83(name)
        need(name not in names,"duplicate ledger item")
        packed=(RAW/(name+".json.gz")).read_bytes()
        raw=decompress(packed)
        log=(RAW/(name+".log")).read_bytes()
        result=inspect(name,raw,log)
        need(line==encode(parent.item(name,prior,raw,packed,log,result))+b"\n","ledger "+name)
        table+=display(name,result)
        prior=sha(line)
        names.add(name)
        print("VERIFIED",name,sha(raw))
    need(TABLE.read_bytes()==table.encode(),"summary drift")
    expected={n+ext for n in names for ext in (".json.gz",".log")}
    expected|={n+ext for n in REJECTIONS for ext in (".rejected.json.gz",".log")}
    need({path.name for path in RAW.iterdir()}==expected,"file inventory")
    return names,prior


def add(paths,names,prior):
    writes=[]
    for path in paths:
        name=path.stem
        label83(name)
        need(name not in names and path.suffix==".json" and not path.with_suffix(".rejected.json").exists(),
             "existing or invalid report")
        data=path.read_bytes()
        log=path.with_suffix(".log").read_bytes()
        result=inspect(name,data,log)
        packed=zipped(data)
        line=encode(parent.item(name,prior,data,packed,log,result))+b"\n"
        writes.append((name,packed,log,line,display(name,result).encode()))
        names.add(name)
        prior=sha(line)
    for name,packed,log,line,row in writes:
        put(RAW/(name+".json.gz"),packed)
        put(RAW/(name+".log"),log)
        with INDEX.open("ab") as f:f.write(line)
        with TABLE.open("ab") as f:f.write(row)
        print("ADDED",name,sha(line))


def seal(write=False):
    files=sorted(path for path in HERE.rglob("*") if path.is_file() and path!=SEAL and "__pycache__" not in path.parts)
    need(all(not p.is_symlink() for p in files),"unexpected symlink")
    data="".join(f"{sha(f.read_bytes())}  {f.relative_to(HERE)}\n" for f in files).encode()
    if write:
        with NamedTemporaryFile("wb",dir=HERE,delete=False) as f:
            f.write(data)
        Path(f.name).replace(SEAL)
    need(data==SEAL.read_bytes(),"queue checksums")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--initialize",type=Path,help="Original capture directory containing both rejection records")
    parser.add_argument("--add",nargs="+",type=Path,help="New accepted queue captures with matching console files")
    parser.add_argument("--complete",action="store_true",help="Require 22 automatic profiles across both archives")
    parser.add_argument("--require-restricted",action="store_true",help="Require both restricted queue captures")
    parser.add_argument("--require",nargs="+",help="Require these actual, unmodified capture names")
    parser.add_argument("--history",type=Path)
    parser.add_argument("--recreate-fixtures",action="store_true")
    parser.add_argument("--extract",type=Path)
    args=parser.parse_args()
    parent.seal()
    _,trees,_=parent.p.source()
    parent.fixtures()
    if args.history:
        parent.p.history(args.history,trees)
    if args.recreate_fixtures:
        parent.regenerate()
    if args.initialize:
        need(not SEAL.exists() and not INDEX.exists(),"already initialized")
        correction(args.initialize)
        put(TABLE,HEADER.encode())
        put(INDEX,b"")
        seal(write=True)
    seal()
    correction()
    names,prior=available()
    if args.add:
        add(args.add,names,prior)
        names,prior=available()
        seal(write=True)
    if args.extract:
        args.extract.mkdir()
        for path in RAW.iterdir():
            if path.name.endswith(".gz"):
                put(args.extract/path.name[:-3],decompress(path.read_bytes()))
            else:
                put(args.extract/path.name,path.read_bytes())
    if args.complete or args.require:
        older,_=parent.available()
    else:
        older={read(row)["name"] for row in parent.INDEX.read_bytes().splitlines()}
    need(not (set(REJECTIONS)|{k+"-avx2" for k in REJECTIONS})&older,
         "cannot double-count the two corrected queue profiles")
    coverage=older|{label83(k) for k in names}
    present=set(parent.profiles())&coverage
    if args.complete:
        need(present==set(parent.profiles()),"missing automatic profiles "+str(sorted(set(parent.profiles())-present)))
    if args.require_restricted:
        need(RESTRICTED<=names,"missing restricted queues "+str(sorted(RESTRICTED-names)))
    if args.require:
        need(set(args.require)<=older|names,"missing labels "+str(sorted(set(args.require)-(older|names))))
    print("REJECTIONS",len(REJECTIONS),"accepted new",len(names),"combined automatic",len(present),
          "of 22","restricted queues",len(RESTRICTED&names),"of 2","ledger",prior)


if __name__=="__main__":
    try:
        main()
    except c.Invalid as exc:
        sys.exit("INVALID "+str(exc))
