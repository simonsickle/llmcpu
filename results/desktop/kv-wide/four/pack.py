"""Archive the original native runs after byte checking inputs and outputs."""
import gzip
from pathlib import Path
import re
import check as a

def read(path):
    return path.read_bytes().decode()


def main():
    root=a.ROOT
    run=root/"local-runs/slot95"
    f=run/"four95"
    c=root/"local-runs/index-check"
    d=a.HERE
    work=Path("/dev/shm/four95")
    a.need((f/"checked").is_file(),"Native checks incomplete")
    for file in ("before.sha256","after.sha256","guard.sh","partial.cpp"):
        src=(f if file.endswith("sha256") else run/"guard")/file
        a.need(src.read_bytes()==(d/file).read_bytes(),file)
    def controls(k):
        data={}
        for mode in a.MODES:
            path=work/(k+"-"+mode)
            group={p.name:read(p) for p in path.iterdir() if p.suffix in (".log",".sha256")}
            for path,sha in a.hashes(group["linked.sha256"]).items():
                a.need(a.digest(Path(path).read_bytes())==sha,path)
            data[mode]=group
        return data
    before=a.hashes(read(d/"before.sha256"))
    data=dict(prepare=read(run/"prepare.log"),compile=read(run/"build.log"),link=read(f/"link.log"),
              base_tree=read(f/"base").strip(),tree=read(f/"tree").strip(),server=read(f/"server.sha256").split()[0],
              checks=controls("check"),base=controls("base"),
              originals={k:read(c/"coff94"/k) for k in before})
    patch=(f/"release.patch").read_bytes()
    info=a.inspect(data,patch)
    for k in ("compile","link"):
        for sha,path in re.findall(r"^([a-f0-9]{64}) (/.*)$",data[k],re.M):
            a.need(sha==a.digest(Path(path).read_bytes()),path)
    for k,sha in info["servers"].items():
        a.need(a.digest((work/"link"/k/"bin/llama-server").read_bytes())==sha,k)
    a.need(a.digest((c/"four95/build/linux/bin/llama-server").read_bytes())==info["binary"],"Staged server")
    a.need(a.digest(a.ledger(a.files(c/"four95")))==info["sources_sha256"],"Source snapshot")
    for name,raw in [("release.patch.gz",gzip.compress(patch,mtime=0)),
                     ("native.json.gz",gzip.compress(a.encode(data),mtime=0)),("build.json",a.encode(info))]:
        with (d/name).open("xb") as file:
            file.write(raw)
    with (d/"SHA256SUMS").open("xb") as file:
        file.write(a.sums())
    a.verify()
    print("PASS native source and receipts",info["binary"])


if __name__=="__main__":
    main()
