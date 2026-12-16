"""Reconstruct the two reductions from their independent archives and check the joint build."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("single_reductions", HERE.parent/"verify.py")
single = module_from_spec(spec)
spec.loader.exec_module(single)
from check import digest, encode, files, hashes, ledger, need
from relink import CPU, GGML, OBJECT, SERVER, sha

GRAPH = single.load(HERE/"graph.py")
NAMES = ("max","softmax")
SEAL = ("README.md","verify.py","record.py","graph.py","release.patch.gz","continuation.patch.gz",
        "after.sha256","build.json","native.json.gz")


def sums():
    return ledger({name:sha(HERE/name) for name in SEAL})


def sources(delta, changed, stage):
    # The standalone records carry the original operator files and the two tested edits.
    base = single.parent.verify()["sources"]
    before = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in NAMES:
            record = single.verify(name)
            folder = HERE.parent/name
            original = json.loads(gzip.decompress((folder/"native.json.gz").read_bytes()))["before"]
            if not before:
                before = original
                for key,body in before.items():
                    (root/key).parent.mkdir(parents=True,exist_ok=True)
                    (root/key).write_bytes(body.encode())
            need(before==original,"Different starting operator")
            patch = gzip.decompress((folder/"release.patch.gz").read_bytes())
            need(digest(patch)==record["patch"],"Reduction patch")
            if name=="softmax":
                # The other edit touches context lines in the canonical diff.
                # Prove that using narrower context still produces the original files.
                patch = gzip.decompress((HERE/"continuation.patch.gz").read_bytes())
                need(single.parent.apply(before,patch)==hashes((folder/"after.sha256").read_text()),
                     "Different softmax change")
            sp.run(["patch","-p1","-F0","--no-backup-if-mismatch","--forward","--batch","-s"],
                   input=patch,cwd=root,check=True)
        result = {str(p.relative_to(root)):sha(p) for p in root.rglob("*") if p.is_file()}
    for name in NAMES:
        key = "src/desktop/fa512_"+name+".inc"
        need(result[key]==hashes((HERE.parent/name/"after.sha256").read_text())[key],"Changed "+name+" arithmetic")
    need(len(result)==4 and ledger(result)==changed and result==single.parent.apply(before,delta),
         "Joint patch differs from applying both patches")
    pins = base | result
    need(all(item in stage for item in (digest(delta),changed.decode(),
         f"PASS {len(pins)} {digest(ledger(pins))}","PASS combined reduction sources")),"Export transcript")
    return pins


def graphs(raw, mode, link, physical):
    proof = json.loads(raw["graphs"][mode])
    wide = mode=="normal"
    need(proof["wide"]==wide and proof["pack"] is True,"Graph variant")
    log = StringIO()
    with redirect_stdout(log):
        GRAPH.audit(proof,physical)
    rows = proof["cases"]
    checks = [f"PASS {r['test']['name']} {r['test']['values']}" for r in rows]
    need(checks+log.getvalue().splitlines()==raw["console"][mode].splitlines(),"Graph transcript")
    for key,side in (("previous","control"),("candidate","candidate")):
        libs = {Path(k).name:h for k,h in proof["links"][key]["files"].items()}
        need(all(libs[Path(k).name]==link[side][k] for k in GGML),"Graph libraries")
    markers = (GRAPH.guard.GEMM,GRAPH.guard.PACK,GRAPH.guard.MASK,GRAPH.MAX,GRAPH.SOFTMAX)
    counts = tuple(sum(r["candidate"]["trace"].count(m) for r in rows) for m in markers)
    need(counts==((40,36,24,28,24) if wide else (0,0,0,0,0)),"Dispatch counts")
    return dict(pairs=len(rows),elements=sum(r["test"]["values"] for r in rows),
                products=counts[0],transpose=counts[1],mask=counts[2],maximum=counts[3],softmax=counts[4])


def inspect(raw, delta, changed, physical=False):
    pins = sources(delta,changed,raw["stage"])
    prior = json.loads(gzip.decompress((single.BASE/"mask/rows/native.json.gz").read_bytes()))["links"]
    builds = {}
    for mode in single.MODES:
        link = json.loads(raw["links"][mode])
        for k in ("control","compile","link","restricted","pack","members","products"):
            need(link[k]==prior[mode][k],"Changed link inputs or products "+k)
        new = link["candidate"]
        need(set(new)=={SERVER,OBJECT,"desktop-ops.cpp",*GGML} and
             all(new[k]==link["control"][k] for k in GGML-{CPU}),"Library changes")
        sites = link["evex_sites"]
        need((sites>0 if mode=="normal" else sites==0) and
             f"PASS {new[SERVER]} EVEX {sites} " in raw["link_log"],"Instruction check")
        builds[mode] = graphs(raw,mode,link,physical) | dict(server=new[SERVER],operator=new[OBJECT],
                                                             cpu=new[CPU],evex=sites)
    need(list(hashes(raw["servers"]).values())==[builds[k]["server"] for k in single.MODES],"Server identities")
    direct = {}
    for name in NAMES:
        probe = raw["direct"][name]
        direct[name] = single.direct(HERE.parent/name,probe,pins,prior["normal"]["control"])
        need(probe["run.log"] in raw["link_log"],"Missing direct comparison "+name)
    need("PASS combined regular and restricted builds" in raw["link_log"],"Incomplete native run")
    return dict(binary=builds["normal"]["server"],builds=builds,direct=direct,parent=single.PARENT,
                patches=single.PATCH,patch=digest(delta),sources_sha256=digest(ledger(pins)),records=digest(encode(raw)))


def verify():
    need((HERE/"SHA256SUMS").read_bytes()==sums(),"Combined archive hashes")
    raw = json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes()))
    result = inspect(raw,gzip.decompress((HERE/"release.patch.gz").read_bytes()),(HERE/"after.sha256").read_bytes())
    need(encode(result)==(HERE/"build.json").read_bytes(),"Combined summary")
    return result


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    args = cli.parse_args()
    result = verify()
    if args.source:
        need(digest(ledger(files(args.source)))==result["sources_sha256"],"Changed source export")
    print("PASS both reductions, two direct probes, 156 graph pairs and two server links",result["binary"])
