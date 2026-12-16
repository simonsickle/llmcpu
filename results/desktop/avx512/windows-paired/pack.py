"""Collect the original Windows portability checks from their private build directories."""
from pathlib import Path
import gzip
import re
import check as a

def text(p):
    return p.read_bytes().decode()


def collect():
    run=a.ROOT/"local-runs/slot94"
    src=a.ROOT/"local-runs/index-check"
    work=Path("/dev/shm/win94")
    old=src/"long91"
    new=src/"coff94"
    before={k:text(old/k) for k in a.hashes(text(a.D/"before.sha256"))}
    logs={key:text(run/(key+".log")) for key in ("prepare","leaf","baseline","oldbaseline","consumer-OFF",
          "consumer-ON","cmake-OFF","cmake-ON","cross-check","dispatch1","relink2")}
    logs.update({name:text(run/"coff94"/name) for name in ("base","tree")})
    guards={}
    for mode in a.MODES:
        path=work/"dispatch1"/("proof-"+mode)
        group={p.name:text(p) for p in path.iterdir() if p.suffix in (".sha256",".log")}
        for k,h in a.hashes(group["linked.sha256"]).items():
            a.need(a.digest(Path(k).read_bytes())==h,k)
        guards[mode]=group
    for name in ("relink2","dispatch1"):
        for h,k in re.findall(r"^([0-9a-f]{64}) (/.*)$",logs[name],re.M):
            a.need(a.digest(Path(k).read_bytes())==h,k)
    for name,h in a.LINKS.items():
        a.need(a.digest((work/"relink2"/name/"bin/llama-server").read_bytes())==h,name)
    for k in a.FILES:
        if k.startswith("probe/") or k.endswith((".sh",".sha256")) or (k.endswith(".py") and k not in ("pack.py","check.py")):
            orig=run/k if k!="before.sha256" else run/"candidate"/k
            a.need(orig.read_bytes()==(a.D/k).read_bytes(),"Changed source "+k)
    data=dict(logs=logs,before=before,guards=guards)
    patch=(run/"coff94/release.patch").read_bytes()
    manifest=a.inspect(data,patch)
    a.need(a.digest(a.ledger(a.parent.files(new)))==manifest["sources_sha256"],"Unexpected source edits")
    obj=manifest["objects"]
    for path,h in (("OFF/kv512_external.obj",obj["cmake"]["coff_sha256"]),
                   ("direct/external.obj",obj["standalone"]["coff_sha256"]),
                   ("direct/external.o",obj["standalone"]["elf_sha256"])):
        a.need(a.digest((work/path).read_bytes())==h,path)
    for mode,record in obj["consumers"].items():
        a.need(a.digest((work/mode/"desktop-ops-consumer.obj").read_bytes())==record["sha256"],mode)
    for k,v in [("release.patch.gz",gzip.compress(patch,mtime=0)),
                ("native.json.gz",gzip.compress(a.encode(data),mtime=0)),("build.json",a.encode(manifest))]:
        with (a.D/k).open("xb") as f:
            f.write(v)
    with (a.D/"SHA256SUMS").open("xb") as f:
        f.write(a.sums())
    a.verify()
    print("PASS native archive and server digests",a.LINKS)


if __name__=="__main__":
    collect()
