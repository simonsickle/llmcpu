"""Audit GPT-OSS 20B chat rewinds from prompt IDs, score digests, line clocks and compiled code."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"rewind.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","guard")]
import build
import native
import rewind as r
from build import digest

CHANGED = {"scripts/local.py","scripts/batch_prompts.py","tests/test_prefix_oss.py",
           build.HEADER,build.RULE,build.CONTEXT}
ROOT = build.ROOT
WRITER = ROOT/"results/desktop/batching/prefix-blocks/dense/partial/collect.py"
BASE = "1e4f4b0b2d56db651453a28d8126416de8f02ec4f53ad16c7b63d16cc8ab74a8"
PARENT = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
CASES = ("check","avx2","time")
ARMS = ("plain","extend")
ORDER = ARMS+ARMS[::-1]+ARMS[::-1]+ARMS
METRICS = dict(first="First answer",document="First directory question",followups="Two follow-ups",
               queue="All answers from launch",whole="Whole command including shutdown")
HEX = "[a-f0-9]{64}"


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Share the archive writer and the independent history replay of both patches.
archive = ModuleType("rewind_archive")
archive.__file__ = str(WRITER)
with patch.dict(sys.modules,{"partial":r}):
    helper = WRITER.read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Changed archive helper")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").exists() else HERE.parent/"guard"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",link="base.txt",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","build.py","patch.py","native.py",
                 "extended.inc","rewind.py","test_rewind.py")
archive.CASES = CASES


def check_build(data,files,base,parent,code,delta):
    info = json.loads(data)
    need(data==build.encode(info) and info["options"]==build.OPTIONS and info["base"]==base and
         info["parent"]==parent and info["source"]==code and info["patch"]==delta and
         info["server"]==files[r.BINARY],"Different build or server")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()) and
         re.fullmatch(HEX,info["database"]),"Build tools or compiler database")
    need(info["headers"]=={k:files[k] for k in build.pages.HEADERS} and
         info["inputs"]=={k:files[k] for k in (build.HEADER,build.RULE,build.CONTEXT)} and
         set(info["units"])==set(build.UNITS),"Compiled dependencies")
    for name,obj in ({"memory":info}|info["units"]).items():
        flags = obj["command"].split()
        need(all(re.fullmatch(HEX,obj[k]) for k in ("upstream","unit","object")) and
             {"-O3","-DNDEBUG","-c","-o"}<=set(flags) and
             not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for k in flags),
             "Compiler settings or object digests")
        unit = flags[flags.index("-c")+1]
        need(unit==f"$ROOT/build/linux/desktop-{name}.cpp" or
             name=="context" and "/Unity/" in unit and unit.endswith(".cxx"),"Wrong translation unit")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,
         "Unexpected source revision")
    base = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and set(before)==set(after)==CHANGED and parent|after==code and
         all(parent[k]==before[k]!=after[k] for k in CHANGED),"Different source or patch targets")
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Different launch manifest")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGED)],"Patch files")
    need(meta["native.log"]==native.expected(),"Unexpected native evidence")
    ids = (base,digest(meta["parent.sha256"]),digest(meta["source.sha256"]),digest(delta))
    check_build(meta["build.json"],files,*ids)
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,*ids)==meta["build.json"],"Changed build")
    if history:
        data = sp.check_output(["git","archive",base,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                               cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            original = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==original,"Historical source changed")
        archive.replay_patch(base,before,after,delta)
    return dict(base=base,parent=ids[1],source=ids[2],patch=ids[3],launch=digest(pins),driver=files[r.DRIVER],
                server=files[r.BINARY],build=digest(meta["build.json"]),native=digest(meta["native.log"]))


def timings(launches):
    """Pair complete commands in launch order before calculating ratios."""
    need(tuple(x["arm"] for x in launches)==ORDER,"Expected AB BA BA AB")
    clocks = []
    for launch in launches:
        saved = launch["clocks"]
        t = saved["line_ns"]
        end = saved["whole_ns"]
        need(len(t)==4 and all(type(i) is int for i in [*t,end]) and
             0<t[0]<t[1]<t[2]<t[3]<end,"Unexpected line clocks")
        clocks.append(dict(first=t[0],document=t[1]-t[0],followups=t[3]-t[1],queue=t[3],whole=end))
    result = {}
    for field in METRICS:
        pairs = [{ORDER[i]:clocks[i][field], ORDER[i+1]:clocks[i+1][field]} for i in range(0,8,2)]
        a,b = ([p[arm] for p in pairs] for arm in ARMS)
        ratios = [x/y for x,y in zip(a,b,strict=True)]
        result[field] = dict(plain_s=median(a)/1e9,extend_s=median(b)/1e9,paired=median(ratios),
                             plain_first=median(ratios[::3]),extend_first=median(ratios[1:3]),
                             wins=sum(x>y for x,y in zip(a,b,strict=True)),ratios=ratios)
    return result


def inspect(doc,proof=None):
    """Reconstruct both rollback distances from prompt IDs and the generated history."""
    timed = doc["phase"]=="time"
    launches = doc["launches"]
    s = doc["summary"]
    ref = (proof if timed else doc)["launches"][0]
    prompts = [[part["id"] for part in x["pieces"]] for x in ref["inputs"]]
    lengths = list(map(len,prompts))
    need(lengths==[85,767,767,767],"Changed chat token lengths")
    need(tuple(x["arm"] for x in launches)==(ORDER if timed else ARMS),"Wrong launch sequence")
    total = sum(row["generated"] for row in ref["rows"])
    for launch in launches:
        need(launch["mode"]=="reuse" and not launch["dense"] and not launch["reads"] and
             launch["date"]==ref["date"]==s["date"] and launch["stdout"]==ref["stdout"],"Wrong profile or answers")
        rows = launch["rows"]
        cuts,distances,events = [0],[],[]
        for i in range(1,4):
            before,now = prompts[i-1:i+1]
            common = next((j for j,(x,y) in enumerate(zip(before,now)) if x!=y),min(len(before),len(now)))
            # Retain one terminal prompt token on both sides of every rollback.
            cut = min(common,len(before)-1,len(now)-1)//256*256
            if cut:
                prior_cells = len(before)+rows[i-1]["generated"]-1
                undo = prior_cells-cut
                need(cut==512 and 257<=undo<=384 and prior_cells<=2048,"Missing extended rewind")
                distances.append(undo)
                if launch["arm"]=="plain":
                    cut = 0
            cuts.append(cut)
            events.append(f"llmcpu prefix blocks {common} {len(before)} {len(now)} {cut}")
        need(len(distances)==2 and events==launch["prefix"],"Prefix dispatch or cache boundaries")
        need(cuts==([0,0,512,512] if launch["arm"]=="extend" else [0]*4),"Unexpected hit pattern")
        for expected,row,n,cut in zip(ref["rows"],rows,lengths,cuts,strict=True):
            need([row["prompt_tokens"],row["evaluated"],row["cached"]]==[n,n-cut,cut],"Changed work")
            need(1<=row["generated"]<=96 and row["stop"]=="eos" and
                 len(row["scores"])==(0 if timed else row["generated"]),"Different score trace")
            for field in ("answer","generated","output_sha256","prompt_sha256","text_sha256"):
                need(row[field]==expected[field],"Different "+field)
            need(timed or row["scores"]==expected["scores"],"Different FP32 vocabulary scores")
        need([row["answer"].strip() for row in rows]==["4","2","5","7"],"Incorrect final answer")
    if timed:
        need(s["pairs"]==4 and s["metrics"]==timings(launches),"Paired times disagree")
    else:
        need(s["fresh"]==sum(lengths) and s["reused"]==sum(lengths)-1024 and
             s["generated"]==total and s["fp32"]==201088*total and s["answers"]==["4","2","5","7"]
             and s["cached"]==[0,0,512,512] and s["rewinds"]==distances,"Unexpected summary")


def cross_cpu(automatic,avx2):
    a,b = (d["launches"][0] for d in (automatic,avx2))
    need(a["inputs"]==b["inputs"],"Different chat inputs across CPU paths")
    keys = {"histories":("generated","output_sha256","text_sha256"),"vectors":("scores",)}
    return {name:sum(all(x[k]==y[k] for k in fields) for x,y in zip(a["rows"],b["rows"],strict=True))
            for name,fields in keys.items()}


def name(key,ext):
    return f"ring195-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and keys==list(CASES[:len(keys)]) and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Missing diagnostic, transcript or unexpected record")
    captures = {}
    proof = None
    for key in keys:
        deps = []
        if key=="time":
            deps = [raw[name(k,"json")] for k in CASES[:2]]
            need(r.gate(*deps,pins),"Extended rewind did not run in both checks")
        doc = r.validate(raw[name(key,"json")],pins,*deps)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Phase or transcript mismatch")
        inspect(doc,proof)
        if key=="check":
            proof = doc
        captures[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                             summary=doc["summary"])
        if key=="avx2":
            captures[key]["comparison"] = cross_cpu(proof,doc)
        if key=="time":
            captures[key]["initial_pages"] = [x["resident"] for x in doc["launches"]]
    return captures


def report(records):
    lines = ["# GPT-OSS 20B chat after a longer rewind","",
             "[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)","",
             "Both commands reuse complete prompt blocks. A limits rewinds to 256 cells. "
             "B allows up to 384 when the retained prefix ends on a 512-cell boundary. "
             "Each check compares final answers, generated IDs and vocabulary scores within one CPU path.","",
             "| Check | Log | Evaluated A | Evaluated B | Reused B | Rewind distances | Generated IDs | FP32 per setting |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k,label in (("check","Automatic"),("avx2","AVX2")):
        if k not in records:
            continue
        s = records[k]["summary"]
        distances = ", ".join(map(str,s["rewinds"]))
        lines.append(f"| [{label}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | {s['fresh']:,} | "
                     f"{s['reused']:,} | {sum(s['cached']):,} | {distances} | {s['generated']} | {s['fp32']:,} |")
    lines += ["","Both settings returned 4, 2, 5 and 7 in order. A reused no tokens. "
              "B reused 512 tokens on each of the last two questions."]
    if "avx2" in records:
        matched = records["avx2"]["comparison"]
        lines += ["",f"Across CPU paths, generated IDs and text matched for {matched['histories']}/4 questions. "
                  f"Full sequences of vocabulary score hashes matched for {matched['vectors']}/4."]
    if "time" in records:
        s = records["time"]["summary"]
        residency = records["time"]["initial_pages"]
        lines += ["","## Four paired launches per setting","",
                  "[Original timings](raw/ring195-time.json.gz) · [Log](raw/ring195-time.log.gz)","",
                  "Times are medians in seconds. Ratios are medians of A divided by B within each pair. "
                  "Above one favors B. The last two columns split pairs by launch order. "
                  "The first answer includes startup. The next two intervals start after the preceding reply. "
                  "Model file pages can remain in memory between launches. "
                  f"Initial GGUF residency ranged from {min(residency)/262144:.2f} to {max(residency)/262144:.2f} GiB.","",
                  "| Interval | A s | B s | A/B | B wins | A first | B first |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k,label in METRICS.items():
            m = s["metrics"][k]
            lines.append(f"| {label} | {m['plain_s']:.3f} | {m['extend_s']:.3f} | {m['paired']:.3f}× | "
                         f"{m['wins']}/4 | {m['plain_first']:.3f}× | {m['extend_first']:.3f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


if __name__=="__main__":
    archive.main(sys.argv[1:],HERE)
