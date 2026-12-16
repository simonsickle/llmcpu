"""Recompute deterministic page probes and check the recorded native fixture."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp

import prepare

HERE=Path(__file__).resolve().parent
TRACE="results/desktop/mxfp4-tickets/routes/database.json"
STRIDE=4406400
PAGE=4096
WINDOW=2<<20
ROUTE_SHA="5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4"
PATCH_SHA="30f91cc4eedfc72581e5a2636f18962aebbf1d4dd03dd1dcd4a44967060ad5e8"
TREE="11e80c39abf53cbac7f4c3d58182b8d29a5aca07ebe3141b8091dc4214b6c7ae"


def need(ok,message):
    if not ok:raise ValueError(message)


def sha(b):
    return sha256(b).hexdigest()


def hashes(path):
    rows={}
    for line in path.read_text().splitlines():
        h,s=line.split("  ",1)
        need(re.fullmatch("[0-9a-f]{64}",h) and s not in rows and not Path(s).is_absolute()
             and ".." not in Path(s).parts,"Invalid manifest")
        rows[s]=h
    return rows


def counts(original):
    need(sha(original)==ROUTE_SHA,"Different input trace")
    doc=json.loads(original)
    need((doc["layers"],doc["experts"],doc["top_k"],doc["steps"])==(24,32,4,64),"Different model")
    out=list(doc["prefill"])
    need(len(out)==24 and len(doc["masks"])==64,"Missing graph")
    for step in doc["masks"]:
        need(len(step)==24,"Missing layer")
        for entry in step:
            bits=int(entry,16)
            need(bits.bit_count()==4 and bits<2**32,"Invalid expert mask")
            out.append([int(x) for x in reversed(f"{bits:032b}")])
    return out


def spans(row):
    first=None
    for i,active in enumerate(row+[0]):
        if active and first is None:first=i
        if first is not None and not active:
            yield first,i-first
            first=None


def evaluate(rows):
    need(len(rows)==1560,"Incomplete fixture")
    wide=ids=runs=single=probes=advised=0
    for index,row in enumerate(rows):
        n=32 if index<23 else 1
        need(len(row)==32 and sum(row)==4*n and all(type(x)is int and 0<=x<=n for x in row),"Bad counts")
        active=sum(x>0 for x in row)
        qualifies=n==32 and active>=16
        wide+=qualifies
        if qualifies:ids+=active
        layer=index%24
        for first,count in spans(row):
            if qualifies:runs+=1
            for skew in (0,4095):
                first_byte=first*STRIDE+skew
                length=(count*STRIDE+first_byte%PAGE+WINDOW-1)//WINDOW
                if qualifies and not skew:single+=length
                for plane in range(3):
                    base=(layer*4+plane+1)<<28
                    address=base+(first_byte//PAGE)*PAGE
                    # Both gate/up orders. Warm never advises, cold always
                    # advises, mixed has a deterministic period of seven.
                    first_key=address//PAGE+address//WINDOW
                    periods,extra=divmod(length,7)
                    mixed=3*periods+sum((first_key+j*513)%7<3 for j in range(extra))
                    probes+=2*3*length
                    advised+=2*(length+mixed)
    need((wide,ids,runs,single)==(23,569,143,1291),"Changed prefill coverage")
    return dict(routes=len(rows),cases=12*len(rows),probes=probes,advised=advised,
                wide=wide,down=single,ids=ids,runs=runs,payload=ids*STRIDE)


def transcript(data,stats):
    guards=("off","off","observe","off","off","off","off","off","off")
    text="".join(f"PASS setting {g} and rejection checks\n" for g in guards)
    text+=("PASS {routes} routes, {cases} cases, {probes} probes and {advised} advised ranges per policy, "
           "{wide} wide layers moving {down} down probes in cold prefill\n").format(**stats)
    need(data==text.encode(),"Unexpected native transcript")


def object_id(kind,data):
    return sha(kind+b" "+str(len(data)).encode()+b"\0"+data)


def tree(repo,path,updates):
    key=prepare.BASE+(":"+path if path else "")
    data=sp.check_output(["git","-C",repo,"ls-tree","-z",key])
    names={}
    for entry in data.rstrip(b"\0").split(b"\0"):
        head,name=entry.split(b"\t",1)
        mode,kind,oid=head.split()
        need(len(oid)==64,"SHA-256 Git history required")
        names[name.decode()]=(mode.lstrip(b"0"),oid.decode())
    names.update(updates)
    ordered=sorted(names,key=lambda name:name+("/" if names[name][0]==b"40000" else ""))
    body=b"".join(names[k][0]+b" "+k.encode()+b"\0"+bytes.fromhex(names[k][1]) for k in ordered)
    return object_id(b"tree",body)


def apply_diff(data,original):
    # Replay the known Git unified text format in memory. No index or
    # path is supplied to Git for patch application.
    new={}
    for block in data.decode().split("diff --git ")[1:]:
        lines=block.splitlines(keepends=True)
        a,b=lines[0].split()
        name=a[2:]
        need(a.startswith("a/") and b=="b/"+name and name in original and name not in new,name)
        src=original[name].decode().splitlines(keepends=True)
        j=0
        out=[]
        positions=[i for i,s in enumerate(lines) if s.startswith("@@ ")]
        need(positions,"Missing hunks "+name)
        for i,k in zip(positions,positions[1:]+[len(lines)]):
            m=re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@",lines[i])
            need(m,"Unknown hunk")
            start=max(0,int(m[1])-1)
            need(j<=start,"Hunk order")
            out.extend(src[j:start])
            before=len(out)
            need(before==int(m[3])-1,"Destination offset")
            j=start
            for s in lines[i+1:k]:
                need(s[0] in " +-","Invalid line")
                if s[0]!="+":need(j<len(src) and src[j]==s[1:],"Wrong hunk input")
                if s[0]!="+":j+=1
                if s[0]!="-":out.append(s[1:])
            need(j-start==int(m[2] or 1) and len(out)-before==int(m[4] or 1),"Wrong hunk size")
        out.extend(src[j:])
        new[name]="".join(out).encode()
    return new


def history(repo,metadata):
    changed={}
    before={}
    expected={}
    for name in prepare.NAMES:
        path="src/desktop/"+name
        data=b""
        if name!="down_advice.hpp":
            data=sp.check_output(["git","-C",repo,"show",prepare.BASE+":"+path])
            need(sha(data)==metadata["before"][path],"Preimage "+path)
        after=prepare.edit(name,data.decode()).encode()
        before[path]=data
        expected[path]=after
        need(sha(after)==metadata["after"][path],"Postimage "+path)
        changed[name]=(b"100644",object_id(b"blob",after))
    for file in (HERE/"candidate.patch.gz",HERE/"raw/release.patch.gz"):
        need(apply_diff(gzip.decompress(file.read_bytes()),before)==expected,"Patch mismatch "+file.name)
    desktop=tree(repo,"src/desktop",changed)
    src=tree(repo,"src",{"desktop":(b"40000",desktop)})
    need(tree(repo,"",{"src":(b"40000",src)})==TREE,"Wrong candidate Git tree")


def audit(repo,fresh=None,unpack=None,check_history=False):
    d=HERE/"raw"
    src=hashes(d/"files.sha256")
    need(set(src)==set("trace.sh trace.cpp prepare.py routes.py down_advice.hpp candidate.patch candidate.json".split()),
         "Fixture inputs")
    sealed=hashes(HERE/"SHA256SUMS")
    for name,h in sealed.items():need(sha((HERE/name).read_bytes())==h,"Archive drift "+name)
    material={k:(gzip.decompress((HERE/(k+".gz")).read_bytes()) if k=="candidate.patch"
                 else (HERE/k).read_bytes()) for k in src}
    need({k:sha(v) for k,v in material.items()}==src,"Changed test or candidate")
    metadata=json.loads(material["candidate.json"])
    need(prepare.BASE==metadata["base"]==(d/"base").read_text().strip(),"Base revision")
    need(metadata["patch"]==src["candidate.patch"]==PATCH_SHA,"Candidate patch")
    need((d/"tree").read_text().strip()==TREE,"Tree receipt")
    need(hashes(d/"inputs.sha256")[TRACE]==ROUTE_SHA,"Route identity")
    outputs=hashes(d/"outputs.sha256")
    need(set(outputs)=={"counts","trace","result.log","headers/down_advice.hpp",
                        "headers/raw_demand.hpp","headers/rows.h"},"Output inventory")
    for name,h in outputs.items():
        if name.startswith("headers/"):
            need(metadata["after"]["src/desktop/"+Path(name).name]==h,"Header receipt "+name)
    rows=counts((repo/TRACE).read_bytes())
    canonical="".join(" ".join(map(str,row))+"\n" for row in rows).encode()
    need(sha(canonical)==outputs["counts"],"Input bytes")
    stats=evaluate(rows)
    data=(d/"result.log").read_bytes()
    need(sha(data)==outputs["result.log"],"Recorded log")
    transcript(data,stats)
    if check_history:history(repo,metadata)
    if unpack is not None:
        unpack.mkdir()
        for name,body in material.items():(unpack/name).write_bytes(body)
    if fresh is not None:
        for key in ("inputs.sha256","files.sha256"):
            need(hashes(fresh/key)==hashes(d/key),"Changed replay inputs")
        again=hashes(fresh/"outputs.sha256")
        need(set(again)==set(outputs),"Replay inventory")
        for name,h in again.items():
            need(sha((fresh/name).read_bytes())==h,"Replay digest "+name)
            if name!="trace":need(outputs[name]==h,"Replay drift "+name)
        print("Fresh binary SHA-256",again["trace"])
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--history",action="store_true",help="Verify Git source and reconstructed candidate tree")
    p.add_argument("--unpack",type=Path,help="Restore caller-owned sources to a new directory")
    p.add_argument("--fresh",type=Path,help="Verify outputs of a fresh replay")
    a=p.parse_args()
    print("Verified",json.dumps(audit(a.repo,a.fresh,a.unpack,a.history),sort_keys=True))


if __name__=="__main__":main()
