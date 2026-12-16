"""Record the private replay after verifying each linked artifact."""
import gzip
from pathlib import Path
import re
import check as a

def read(path):
    return path.read_bytes().decode()


def main():
    run=a.ROOT/"local-runs/slot96"
    c=run/"tile96"
    w=Path("/dev/shm/tile96")
    a.need((c/"checked").is_file(),"Native run unfinished")
    a.need(read(a.D/"guard.sh")==read(run/"tiles/guard.sh"),"Guard script")
    groups={}
    for mode in a.parent.MODES:
        groups[mode]={}
        for phase in ("base","check","test"):
            data={p.name:read(p) for p in (w/(phase+"-"+mode)).iterdir() if p.suffix in (".log",".sha256")}
            for name,h in a.hashes(data["linked.sha256"]).items():
                a.need(a.digest(Path(name).read_bytes())==h,name)
            groups[mode][phase]=data
    raw=dict(tree=read(c/"tree").strip(),base=read(c/"base").strip(),guards=groups,
             original=read(a.ROOT/"local-runs/index-check/four95"/a.FILE),
             build=read(run/"tilebuild.log")+read(run/"tileresume.log"),
             link=read(c/"link.log"),server=read(c/"server.sha256").split()[0])
    patch=(c/"release.patch").read_bytes()
    info=a.inspect(raw,patch)
    a.source(w/"src",info)
    for key in ("build","link"):
        for h,path in re.findall(r"^([0-9a-f]{64}) (/.*)$",raw[key],re.M):
            a.need(a.digest(Path(path).read_bytes())==h,path)
    for name,h in info["servers"].items():
        a.need(a.digest((w/"link"/name/"bin/llama-server").read_bytes())==h,name)
    a.need(a.digest((w/"src/build/linux/bin/llama-server").read_bytes())==info["binary"],"Launcher link")
    for k,v in [("release.patch.gz",gzip.compress(patch,mtime=0)),
                ("native.json.gz",gzip.compress(a.encode(raw),mtime=0)),("build.json",a.encode(info))]:
        with (a.D/k).open("xb") as f:
            f.write(v)
    with (a.D/"SHA256SUMS").open("xb") as f:
        f.write(a.sums())
    a.verify()
    print("PASS checked interleaved build",info["binary"])


if __name__=="__main__":
    main()
