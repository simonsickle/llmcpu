"""Recover the two mapped Qwen2.5 chat queues and verify their replies offline."""
from argparse import ArgumentParser
import ast
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

CASES = ("balanced","mixed")
MODEL = "qwen2.5-1.5b"
GGUF = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
WIDTH = 151936
Q4 = "results/desktop/avx512/q4-decode/"
BATCH = "results/desktop/batching/"
LONG = Q4+"four/gemv.py"
SHORT = BATCH+"eight/gaps/four/study/work.py"
CHECK = Q4+"two/streams/serve/raw/dual213-check.json.gz"
AVX2 = Q4+"two/streams/serve/raw/dual213-avx2.json.gz"
SHARED = "results/desktop/avx2/q4-shared/two/raw/narrow219-"
NATURAL = BATCH+"qwen25/raw/batch46-natural-mapped-q25.json"
PINS = {
    LONG:"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b",
    SHORT:"e709db81ea3d3e9adca3b148e4ee9ddb00069bef4aec4cdeda8b9d6e124fc32b",
    CHECK:"35ee5ceddaef98db20c428b3a8c447672248a50e186705f3b25ce47f3c1c5c4e",
    AVX2:"5afee491077f9f4cf6b83009392520f221601e797346536ec6fb4412352becde",
    SHARED+"check.json.gz":"769f31cd70d571af2c4353e1a5c774611a77b81de3a6453ec36791d53f6efe4d",
    SHARED+"vl.json.gz":"d4ab785089ea5e556dde9845e81d0a7003d57042971270a6237b674b4d5683c1",
    SHARED+"wide.json.gz":"e7a98cee90d779ed41d9e1109fd423bdf644f9b149fb23711e18cf9695439320",
    NATURAL:"2614ed15c72b2aac9aff1fcca01e0afb8ed5b7c0ffd9df71883cde64b7a937fd",
}
HERE = Path(__file__).resolve().parent
ROOT = next(root for root in (HERE,*HERE.parents,Path.cwd()) if (root/CHECK).is_file())


def need(ok,message):
    if not ok:
        raise ValueError(message)


def pinned(path):
    data=(ROOT/path).read_bytes()
    need(sha256(data).hexdigest()==PINS[path],"Changed chat reference "+path)
    return data


def literal(path,name):
    # Parse only the immutable question literals. No old launcher runs.
    tree=ast.parse(pinned(path),filename=path)
    value,=[node.value for node in tree.body if isinstance(node,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)]
    return ast.literal_eval(value)


def tasks(case):
    if case=="balanced":
        q=literal(LONG,"QUESTIONS")
        # The two-slot server trial ended the newsletter prompt after Tuesday.
        prompts=(("cache",q["cache"],64),("brief",q["brief"].split("\nWednesday:")[0],64))
    elif case=="mixed":
        # Archived copy of tests/slot_natural.py with its default cap resolved.
        prompts=literal(SHORT,"CHATS")
    else:
        raise ValueError("Unknown queue")
    return [dict(id=name,prompt=text,steps=n) for name,text,n in prompts]


def payload(case):
    return "".join(json.dumps(r,allow_nan=False)+"\n" for r in tasks(case)).encode()


def ids_hash(ids):
    need(type(ids) is list and ids and all(type(i) is int and 0<=i<WIDTH for i in ids),"Invalid token IDs")
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def manifest_hash(doc):
    return sha256((json.dumps(doc,separators=(",",":"),sort_keys=True,ensure_ascii=False)+"\n").encode()).hexdigest()


def scores_valid(values,n):
    return (type(values) is list and len(values)==n and
            all(type(v) is str and re.fullmatch("[0-9a-f]{64}",v) for v in values))


def balanced(queue):
    # Both prior experiments used capped generation with EOS suppressed.
    # Require the ordinary CLI to reach those same limits naturally.
    wide=json.loads(gzip.decompress(pinned(CHECK)))
    solo=wide["rows"][0]
    trace=wide["launches"]["solo"]["trace"]
    for path in (AVX2,SHARED+"check.json.gz",SHARED+"vl.json.gz",SHARED+"wide.json.gz"):
        other=json.loads(gzip.decompress(pinned(path)))
        control=other["rows"][0]
        need(solo["arm"]==control["arm"]=="solo" and solo["replies"]==control["replies"]
             and trace==other["launches"]["solo"]["trace"],"Different historical CPU control "+path)
    config=wide["config"]
    need(config["model"]==MODEL and config["model_sha256"]==GGUF and config["weights"]=="mapped"
         and config["width"]==WIDTH and config["ctx"]==256 and config["outputs"]==64,
         "Different balanced model or shape")
    need(manifest_hash({r["id"]:r["prompt"] for r in queue})==config["questions_sha256"]
         and manifest_hash({r["name"]:r["ids"] for r in solo["replies"]})==config["prompts_sha256"],
         "Different balanced prompts")
    events=iter(trace)
    rows=[]
    for r in solo["replies"]:
        m,n=r["prompt_n"],r["predicted_n"]
        need(len(r["ids"])==m and r["slot"]==0 and r["cache_n"]==0 and r["stop"]=="limit"
             and len(r["tokens"])==n==64,"Different balanced work")
        scores=[]
        for j,token in enumerate(r["tokens"]):
            prompt=int(j==0)
            pos=m-1+j
            view=f"llmcpu slots view 0 {m if prompt else 1} 0 {0 if prompt else pos} {prompt} 1 {m if prompt else 0}"
            need(next(events,None)==view,"Different balanced view")
            prefix=f"llmcpu slots scores 0 {pos} {prompt} {WIDTH} "
            score=next(events,"")
            need(score.startswith(prefix) and next(events,None)==f"llmcpu delivered {token}","Different balanced owner")
            scores.append(score[len(prefix):])
        rows.append(dict(case=r["name"],prompt_n=m,output_n=n,cap=64,stop=r["stop"],
                         input_sha256=ids_hash(r["ids"]),output_sha256=ids_hash(r["tokens"]),
                         text_sha256=sha256(r["text"].encode()).hexdigest(),scores_sha256=scores))
    need(next(events,None) is None,"Surplus balanced events")
    return rows


def mixed():
    # The original natural-stop audit retained digests, including the
    # sampled EOS and its entire pre-sampling score vector.
    d=json.loads(pinned(NATURAL))
    need(d["model"]==MODEL and d["gguf_sha256"]==[GGUF] and d["weights"]=="mapped"
         and d["natural"] is True and d["width"]==WIDTH and d["slot_ctx"]==256
         and d["fp32_scores_per_arm"]==48*WIDTH,"Different mixed model or shape")
    keys=("case","prompt_n","output_n","cap","stop","input_sha256","output_sha256","text_sha256","scores_sha256")
    def rows(arm):
        return [{key:r[key] for key in keys} for r in d["runs"][arm]["rows"]]
    solo=rows("solo")
    # Parallel completion order differs, but the input queue follows solo.
    need(sorted(rows("exact"),key=lambda r:r["case"])==sorted(solo,key=lambda r:r["case"]),
         "Different mixed controls")
    return solo


def reference(case):
    queue=tasks(case)
    rows=balanced(queue) if case=="balanced" else mixed()
    for task,row in zip(queue,rows,strict=True):
        need((task["id"],task["steps"])==(row["case"],row["cap"]) and
             row["prompt_n"]+row["cap"]+2<=256 and 1<=row["output_n"]<=row["cap"]
             and scores_valid(row["scores_sha256"],row["output_n"]),"Invalid historical turn")
    return rows


def verify_rows(case,rows):
    """Check the ordered JSONL response records from the unmodified command."""
    need(type(rows) is list,"Expected a list of replies")
    for row,ref in zip(rows,reference(case),strict=True):
        need(type(row) is dict and set(row)=={"id","response","stop","prompt_tokens","generated_tokens"}
             and row["id"]==ref["case"] and row["stop"]==ref["stop"]
             and type(row["prompt_tokens"]) is int and row["prompt_tokens"]==ref["prompt_n"]
             and type(row["generated_tokens"]) is int and row["generated_tokens"]==ref["output_n"]
             and type(row["response"]) is str and sha256(row["response"].encode()).hexdigest()==ref["text_sha256"],
             "Changed CLI answer, count, stop or order for "+ref["case"])


def verify_turns(case,turns,*,scores=True):
    """Verify ordered diagnostic token streams and optional archived FP32 hashes."""
    need(type(turns) is list and type(scores) is bool,"Invalid turn verification request")
    for row,ref in zip(turns,reference(case),strict=True):
        name=ref["case"]
        need(type(row) is dict and row.get("case")==name and ("ids" in row or "input_sha256" in row),
             "Missing or reordered diagnostic turn "+name)
        for key in ("prompt_n","output_n","cap","stop"):
            if key in row:
                need(type(row[key]) is type(ref[key]) and row[key]==ref[key],"Different "+key+" for "+name)
        if "ids" in row:
            need(ids_hash(row["ids"])==ref["input_sha256"],"Different input tokens for "+name)
        if "input_sha256" in row:
            need(row["input_sha256"]==ref["input_sha256"],"Different input digest for "+name)
        need(ids_hash(row.get("tokens"))==ref["output_sha256"],"Different output tokens for "+name)
        if scores or "scores_sha256" in row:
            values=row.get("scores_sha256")
            need(scores_valid(values,ref["output_n"]) and (not scores or values==ref["scores_sha256"]),
                 "Different score hashes for "+name)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("case",choices=CASES)
    sys.stdout.buffer.write(payload(p.parse_args().case))
