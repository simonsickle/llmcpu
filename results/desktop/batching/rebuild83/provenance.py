"""Model-free reconstruction of the Linux server and both launcher overlays."""
import ast
from functools import lru_cache
from gzip import compress,decompress
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
DRIVER=HERE/"driver"
SOURCE=HERE/"source"
BASE="7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd"
PRIOR="3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474"
NATIVE="fafb62ba0e149e5f260ef5bf1e1c4a25ee1f67dc666dedd7cc1553f9f6484fea"
TREE="d5d495c70f78e3f411852187be527e37e6ab7d08d516053ea5c6b8b07bfc18ee"
SERVER="dba980426bf9ea3aeba0930abbb4a97bb899dad6e189789e3ef53c2bf306b513"
CHECKER="7eac66db6792b2fe5423736db8595a42632e7126c6a1f46103dcc5af83df0135"
DRIVERS={
    "contract.py":"1bc7ba8ca6307b0db8dbc8e62d8548af1813930443fa599cbb933aedc2e62ce9",
    "observe.py":"9371ccb74099eacd84cdc439851a7bae9e17e4a8cbe5809c774fbe27f5286dee",
    "replay.py":"308aa4c4b49275609b0b4582a47eb763fefddef0f8b8dcac09c1cf355a4abcd0",
    "verify.py":"991a205f964ed762b793580500f085c8f9a9eadf64c2209563c76f70bef7d545",
    "audit83.py":"2c4399e8f249b3405c110610c824e8d9548cf4da58fdf6116f92b9b2324fef21",
    "pickup.jsonl":"ac9986247a9d5606b03087cc50f721eb6d3f4fb695343feb24962d8b6341e25d",
}
for k,h in DRIVERS.items():
    if sha256((DRIVER/k).read_bytes()).hexdigest()!=h:
        raise ValueError("Changed driver "+k)
sys.path.insert(0,str(DRIVER))
import contract as c
import verify
from contract import eq,need,read,encode,sha

need(Path(c.__file__).resolve()==DRIVER/"contract.py" and Path(verify.__file__).resolve()==DRIVER/"verify.py",
     "Incorrect modules")
ARTIFACTS={
    "native-author.patch":("slot76/bundle76/author.patch","2fe60d1de44f9cbf8c04a4ccade0bff64f0a94129625ad11ad4bb92a0949cf31"),
    "native.patch":("slot76/bundle76/release.patch","4c8bf6007a401caada758c589f48f8d35b9344554c1478664152a8f8b2c4dced"),
    "chat-author.patch":("slot83/bundle83/author.patch",c.CHAT_PATCH),
    "chat.patch":("slot83/bundle83/overlay.patch","35a50ab3cde25214443726fe812fdc4a9e9a4e49c8627b92ca7c57a64d4717a9"),
    "release.patch":("slot83/bundle83/release.patch","a547b9ea0e02a09463c588a54efb01e7bba491c42ab94ce9c32c86d49792ad94"),
    "build.sh":("slot82/bundle.sh","3025ba82c38ac66be15553c04993d655271b5f69eff24ffb6ec4f5ac6b644b33"),
    "stage.sh":("slot83/overlay.sh","95d963594d6a983baf37499ba9ff75abea11a607d29c773ba34c588ffe5cfd5c"),
    "profiles.sh":("slot83/profiles.sh","9229925e2151bc5eaee3d0ebf80c5284a9aa636d8e5a6c2f4e12c5315415ec62"),
    "pilot.sh":("slot83/pilot.sh","a4c387a6132b3b6a84e630132dd1f24ec5af26974155408b01525af64ca9b9e7"),
    "series.inc":("slot83/bundlecase.sh","c193433d0d21112d1577536c4fdb11e77865be0162bf74d959f9fa8ad225f94a"),
}
LOGS={
    "slot83/profiles.log":"7419b12186ba2e489b22d83c80c1fbc7af29dc9049326da7b1b9f4f93c99ee26",
    "slot70/kvrelease69/binaries.sha256":"10f7eb52eced3de1099a7603567677a7f0812639d66210e272a0f51cfd23cf48",
    "slot67/kvserver68/binaries.sha256":"a596672860633c7c4fa50aca02fcf6f20e490ce3353ff48b11fe41c18ee80869",
    "slot76/bundle76/python.log":"c7748cb77ee56cec54edd8ac82a1005662ab3770ff2198c82d7f2e4f4cf60778",
    "slot83/bundle83/python.log":"4f729445fd93c4b361536c55df3138f7a381f3edbac6484ee045bd5661070061",
    "slot83/bundle83/native.log":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "slot83/bundle83/audit.log":"5a38cc2b924c60f40f694d8ea8bab49dc0eeb6f6666bda2e5ae07d3cfde37f9b",
    "slot83/bundle83/tests.log":"761c57dc82af06f7589ca5eb0f65838ef950ed0c1a7495f482eb09b32ea29e67",
    **{"slot82/bundle76/"+key:value for key,value in {
        "binaries.sha256":"3ae6afcc550e8ff74d90a310cbea8b24d42d5a1bee99ae392a0424488863ac74",
        "checker.sha256":"b6280017ae1b8397e806bfb699a99802cb299cc70f02273e320ad52219ec935f",
        "version.log":"54e4587877d89b2c0fd9b0aabed8187af92a40904eb71e79a1bf6304af07e1bc",
        "compile.log":"3d5bc0dac2b47d10c84167e23bea6d86801dbad89a29d91ed7cc25c3db425282",
        "compare.log":"371be5a7ffddf2c6b86803adabd3d8941aa4b9f51a68c95e69104b5ec50c47a5",
        "audit.log":"01b63aee8179cf6f4d74240b5bbcffece431097e531432fa3a8180c3bd772315",
        "strings.log":"1290013852623844d61702bf5e8b72e91a28c9daf154b40171a2d2b234fd1203",
        "windows.log":"bed0c5673ec35fc8c3e47a270aabbac9b1e488f312d8b96bfd2dc01036949525",
        "credit.log":"8f2b345a9c21dab51e5a2d9990d35b5b0678f30c8461a7f7182a39ab353919e5",
        "blocks.log":"9f9ac3858967d48f6bb06523f76bce5a054998a782bb7adf71cf62e99986d5c6",
        "ungrouped.log":"daaab06e29b657cdf7f09a6aaa90a9c57cde443a5c1fedb1c4e6d3cee8b3a84d",
        "wide.log":"f73e5264ed92ee93ef7a1cb32b6654ef1fdcf3d69c9446fbab1f2310a5b4bcc3",
        "restricted.log":"ca0ffabd476479cb7005969653b53b6d6e1605b6988b22070606c767481293f3",
    }.items()},
}
ORIGINS={"slot76/bundle76/base":BASE,"slot76/bundle76/tree":NATIVE,
         "slot83/bundle83/base":BASE,"slot83/bundle83/previous":NATIVE,"slot83/bundle83/tree":TREE}


def require_digest(data,h,label):
    need(sha(data)==h,"SHA-256 "+label)
    return data


def script_pins():
    # Recover the original native pins from the exact recorded driver, without
    # starting an executable or requiring its original source tree.
    nodes=ast.parse((DRIVER/"replay.py").read_text()).body
    values={n.targets[0].id:ast.literal_eval(n.value) for n in nodes if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ("NATIVE","POLICY")}
    result={}
    for role in ("prior","bundle"):
        scripts={"scripts/"+k+".py":v for k,v in c.SCRIPTS[role].items()}
        native={"src/desktop/"+k:v for k,v in (values["NATIVE"]|values["POLICY"][role]).items()}
        result[role]=scripts|native|(c.CHAT_TESTS if role=="bundle" else {})
    return result


PINS=script_pins()


def object_id(kind,data):
    return sha256(kind+b" "+str(len(data)).encode()+b"\0"+data).digest()


def changes(data):
    text=data.decode()
    result={}
    sections=re.split(r"(?m)^diff --git ",text)
    git=len(sections)>1
    if not git:
        sections=re.split(r"(?m)(?=^--- a/)",text)
    need(not sections[0],"patch prefix")
    for part in sections[1:]:
        head,*hunks=re.split(r"(?m)^@@ ",part)
        lines=head.splitlines()
        need(hunks and lines[-1].startswith("+++ b/"),"missing hunk")
        name=lines[-1][6:]
        need(re.fullmatch(r"(scripts|src/desktop|tests|examples)/[A-Za-z0-9_.-]+",name)
             and name not in result and name.split("/")[-1] not in (".",".."),"patch path")
        new=lines[-2]=="--- /dev/null"
        need(new or lines[-2]=="--- a/"+name,name+" before path")
        index=None
        if git:
            need(lines[0]==f"a/{name} b/{name}","Git filenames")
            rest=lines[1:-2]
            if new:
                need(rest and rest.pop(0)=="new file mode 100644","new mode")
            if rest:
                m=re.fullmatch(r"index ([a-f0-9]+)\.\.([a-f0-9]+)(?: 100644)?",rest[0])
                need(len(rest)==1 and m,"Git mode")
                index=m.groups()
        result[name]=(new,hunks,index)
    need(result,"empty patch")
    return result


def apply(tree,data):
    out=tree.copy()
    for name,(new,hunks,index) in changes(data).items():
        need(new==(name not in tree),"incorrect preimage "+name)
        original=tree.get(name,"")
        old=original.splitlines(True)
        result=[]
        p=0
        for hunk in hunks:
            header,*rows=hunk.splitlines(True)
            match=re.fullmatch(r"-(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*\n",header)
            need(match and all(r[0] in " +-" for r in rows),"bad hunk "+name)
            a,n,b,m=[int(v or 1) for v in match.groups()]
            a=max(0,a-1)
            need(a>=p and len(result)+a-p==b-1,"shifted hunk "+name)
            pre=[s[1:] for s in rows if s[0]!="+"]
            post=[s[1:] for s in rows if s[0]!="-"]
            need((len(pre),len(post))==(n,m) and old[a:a+n]==pre,"preimage "+name)
            result+=old[p:a]+post
            p=a+n
        out[name]="".join(result+old[p:])
        if index:
            before="0"*64 if new else object_id(b"blob",original.encode()).hex()
            after=object_id(b"blob",out[name].encode()).hex()
            need(before.startswith(index[0]) and after.startswith(index[1]),"Git blob IDs "+name)
    return out


def raw_receipts(source):
    origins={k:source(k).decode() for k in (*ORIGINS,*LOGS)}
    for k,h in ORIGINS.items():
        need(origins[k]==h+"\n","origin "+k)
    for k,h in LOGS.items():
        require_digest(origins[k].encode(),h,k)
    need(origins["slot67/kvserver68/binaries.sha256"].startswith(c.PRIOR+"  ") and
         origins["slot70/kvrelease69/binaries.sha256"].startswith(c.PRIOR+"  ") and
         origins["slot82/bundle76/binaries.sha256"]==SERVER+"  build/bundle76/llama-server\n" and
         origins["slot82/bundle76/checker.sha256"].startswith(CHECKER+"  "),"binary identity")
    for mode,count in (("ungrouped",0),("wide",12),("restricted",0)):
        need(f"Paired KV matched all 33 chunks, {count} used AVX-512." in
             origins["slot82/bundle76/"+mode+".log"],"missing attention guard "+mode)
    return origins


def validate(artifacts,logs,before):
    need(set(artifacts)==set(ARTIFACTS),"missing patch")
    for name,(_,h) in ARTIFACTS.items():
        require_digest(artifacts[name],h,name)
    eq(raw_receipts(lambda k:logs[k].encode()),logs,"unexpected receipts")
    native=apply(before,artifacts["native.patch"])
    eq(apply(before,artifacts["native-author.patch"]),native,"native source order")
    final=apply(before,artifacts["release.patch"])
    eq(apply(native,artifacts["chat.patch"]),final,"staged overlay")
    eq(apply(native,artifacts["chat-author.patch"]),final,"authored overlay")
    edited={k for k in final if native.get(k)!=final[k]}
    need(edited==set(c.CHAT_TESTS)|{"scripts/batch_prompts.py","scripts/oss_answer.py"},"overlay scope")
    need(all(v==final[k] for k,v in native.items() if k.startswith("src/")),"native code changed")
    need(set(before)==set(PINS["prior"])|{k for k,(new,_,_) in changes(artifacts["release.patch"]).items()
                                          if not new},"preimage set")
    for role,source in (("prior",before),("bundle",final)):
        for k,h in PINS[role].items():
            require_digest(source[k].encode(),h,k)
    digests=lambda files:{k:sha(v.encode()) for k,v in sorted(files.items())}
    info=dict(prior=PRIOR,base=BASE,native_tree=NATIVE,tree=TREE,server=SERVER,prior_server=c.PRIOR,
              checker=CHECKER,drivers=DRIVERS,artifacts={k:h for k,(_,h) in ARTIFACTS.items()},
              receipts=digests(logs),base_files=digests(before),native_files=digests(native),
              final_files=digests(final),chat_changes=sorted(edited))
    return info,(before,native,final)


def put(path,data):
    if path.exists():
        need(path.read_bytes()==data,"refuse changed file "+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


def zipped(raw):
    return compress(raw,compresslevel=6,mtime=0)


def materialize(private):
    need((private/"slot82/bundle76/frozen").is_file(),"incomplete native build")
    logs=raw_receipts(lambda k:(private/k).read_bytes())
    artifacts={name:(private/file).read_bytes() for name,(file,_) in ARTIFACTS.items()}
    names=set(PINS["prior"])|{k for k,(new,_,_) in changes(artifacts["release.patch"]).items() if not new}
    before={k:(private/"index-check/kvrelease69"/k).read_bytes().decode() for k in names}
    info,trees=validate(artifacts,logs,before)
    for tree,tag in zip(trees,("kvrelease69","bundle76","bundle83"),strict=True):
        check_files(private/"index-check"/tag,tree,True)
    for name,data in artifacts.items():
        put(SOURCE/(name+".gz"),zipped(data))
    for name,obj in (("preimages",before),("receipts",logs)):
        put(SOURCE/(name+".json.gz"),zipped(encode(obj)))
    put(HERE/"build.json",(json.dumps(info,indent=2,sort_keys=True)+"\n").encode())


def check_files(root,tree,export=False):
    for name,body in tree.items():
        f=root/name
        if export and name.startswith("examples/") and not f.exists():
            continue
        need(f.read_bytes()==body.encode(),"source mismatch "+str(f))


@lru_cache(maxsize=1)
def source():
    artifacts={key:decompress((SOURCE/(key+".gz")).read_bytes()) for key in ARTIFACTS}
    before,logs=(read(decompress((SOURCE/(name+".json.gz")).read_bytes())) for name in ("preimages","receipts"))
    info,trees=validate(artifacts,logs,before)
    eq(read((HERE/"build.json").read_bytes()),info,"build manifest")
    return info,trees,logs


def tree_id(files):
    root={}
    for name,value in files.items():
        node=root
        *dirs,leaf=name.split(b"/")
        for part in dirs:
            node=node.setdefault(part,{})
        node[leaf]=value
    def fold(node):
        parts=[]
        for name,value in sorted(node.items(),key=lambda kv:kv[0]+(b"/" if isinstance(kv[1],dict) else b"")):
            mode,oid=(b"40000",fold(value)) if isinstance(value,dict) else value
            parts.append(mode+b" "+name+b"\0"+oid)
        return object_id(b"tree",b"".join(parts))
    return fold(root).hex()


def history(repo,trees):
    def git(*args):
        return subprocess.check_output(["git","-C",str(repo),*args])
    need(git("rev-parse","--show-object-format").strip()==b"sha256","SHA-256 checkout required")
    def listing(rev):
        files={}
        for row in git("ls-tree","-rz",rev).rstrip(b"\0").split(b"\0"):
            head,name=row.split(b"\t",1)
            mode,kind,h=head.split()
            need(kind in (b"blob",b"commit") and len(h)==64,"unexpected Git object")
            files[name]=mode,bytes.fromhex(h.decode())
        need(tree_id(files)==git("rev-parse",rev+"^{tree}").decode().strip(),"Git tree "+rev[:12])
        return files
    files=listing(BASE)
    for inventory,values in ((files,trees[0]),(listing(PRIOR),{k:trees[0][k] for k in PINS["prior"]})):
        for name,s in values.items():
            need(inventory[name.encode()][1]==object_id(b"blob",s.encode()),"Git preimage "+name)
    for tree,target in zip(trees[1:],(NATIVE,TREE),strict=True):
        updated=files.copy()
        for k,s in tree.items():
            key=k.encode()
            updated[key]=files.get(key,(b"100644",None))[0],object_id(b"blob",s.encode())
        eq(tree_id(updated),target,"incorrect staged tree")
    print("HISTORY",NATIVE,TREE)
