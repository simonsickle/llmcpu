"""Build four long and eight mixed Qwen2.5 chat requests from earlier CPU checks."""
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
FOUR = Q4+"four-inputs/serve/raw/quad233-"
TWO = BATCH+"qwen25/two/raw/serve230-"
CHECK = FOUR+"check.json.gz"
NATURAL = TWO+"check.json.gz"
PINS = {
    LONG:"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b",
    SHORT:"e709db81ea3d3e9adca3b148e4ee9ddb00069bef4aec4cdeda8b9d6e124fc32b",
    CHECK:"e7dbe7e0ae58d02fa631f3f36c91df6f477fe2f6ee9bf83dac5d42f41a4e5d7b",
    FOUR+"avx2.json.gz":"23e34e33ac37a05edae736c6971c6addc22ecd5058180f1327af83f2d20cb89d",
    FOUR+"vl.json.gz":"08cd3f6fa1e9dfd87d12a102ebcff122d13e98a035da9d034e4af70ac2b6cd7c",
    NATURAL:"a20d87873e0428cad7d297e4cd9a5411721bbbe78a849a9f1ead6b9ad8c3aaa4",
    TWO+"avx2.json.gz":"21973802920d56d7c983d5f576c8084130b1e8b8876bb67b1cd884f6ec9aaad4",
    TWO+"vl.json.gz":"656347f6d97a33a178ee9bd1a7125699022140dff78e3b328c8feb41b71b51ae",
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
    # Read the original chat strings without executing either benchmark.
    tree=ast.parse(pinned(path),filename=path)
    value,=[node.value for node in tree.body if isinstance(node,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)]
    return ast.literal_eval(value)


def tasks(case):
    short=literal(SHORT,"CHATS")
    if case=="balanced":
        q=literal(LONG,"QUESTIONS")
        # The four-client run ended the newsletter prompt after Tuesday.
        words={name:text for name,text,n in short}
        prompts=(("cache",q["cache"],64),("brief",q["brief"].split("\nWednesday:")[0],64),
                 ("count",words["count"],64),("plan",words["plan"],64))
    elif case=="mixed":
        prompts=short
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


def serial(queue,rows,trace):
    """Recover the entire FP32 digest sequence for each historical serial answer."""
    events=iter(trace)
    result=[]
    for task,row in zip(queue,rows,strict=True):
        answer,ids,tokens=row["answer"],row["ids"],row["tokens"]
        m,n=len(ids),len(tokens)
        cap,stop=task["steps"],answer["stop"]
        need(row["slot"]==0 and answer["id"]==task["id"] and answer["prompt_tokens"]==m and
             answer["generated_tokens"]==n and m+cap+2<=256 and 1<=n<=cap and
             (stop=="limit" and n==cap or stop=="eos" and tokens[-1]==151645),"Changed historical request")
        scores=[]
        for j,token in enumerate(tokens):
            prompt=int(j==0)
            pos=m-1+j
            view=f"llmcpu slots view 0 {m if prompt else 1} 0 {0 if prompt else pos} {prompt} 1 {m if prompt else 0}"
            need(next(events,None)==view,"Different serial input position")
            prefix=f"llmcpu slots scores 0 {pos} {prompt} {WIDTH} "
            score=next(events,"")
            need(score.startswith(prefix) and next(events,None)==f"llmcpu delivered {token}","Different serial owner")
            scores.append(score[len(prefix):])
        need(scores_valid(scores,n),"Invalid historical score digest")
        result.append(dict(case=task["id"],prompt_n=m,output_n=n,cap=cap,stop=stop,
                           input_sha256=ids_hash(ids),output_sha256=ids_hash(tokens),
                           text_sha256=sha256(answer["response"].encode()).hexdigest(),scores_sha256=scores))
    need(next(events,None) is None,"Surplus serial events")
    return result


def reference(case):
    """Prior results for comparison only. New runs may stop earlier with natural EOS."""
    queue=tasks(case)
    balanced=case=="balanced"
    prior=None
    for phase in ("check","avx2","vl"):
        path=(FOUR if balanced else TWO)+phase+".json.gz"
        d=json.loads(gzip.decompress(pinned(path)))
        c=d["config"]
        need(c["model"]==MODEL and c["model_sha256"]==GGUF and c["weights"]=="mapped" and
             c["width"]==WIDTH and c["ctx" if balanced else "context"]==256 and
             c["threads"]==3 and d["phase"]==phase,"Different historical settings")
        if balanced:
            # The original four-client diagnostic suppressed EOS for 64 steps.
            control=d["rows"][0]
            replies=control["replies"]
            need(control["arm"]=="solo" and c["outputs"]==64 and
                 all(r["cache_n"]==0 and r["stop"]=="limit" for r in replies),"Changed serial control")
            need(manifest_hash({r["id"]:r["prompt"] for r in queue})==c["questions_sha256"] and
                 manifest_hash({r["name"]:r["ids"] for r in replies})==c["prompts_sha256"],
                 "Different balanced prompts")
            rows=[dict(slot=r["slot"],ids=r["ids"],tokens=r["tokens"],
                       answer=dict(id=r["name"],response=r["text"],prompt_tokens=r["prompt_n"],
                                   generated_tokens=r["predicted_n"],stop=r["stop"])) for r in replies]
            trace=d["launches"]["solo"]["trace"]
        else:
            need(sha256(payload(case)).hexdigest()==c["stdin_sha256"][case],"Different mixed prompts")
            solo,=[e for e in d["launches"] if e["case"]==case and e["arm"]=="solo"]
            rows,trace=solo["rows"],solo["trace"]
        result=serial(queue,rows,trace)
        need(prior is None or result==prior,"Different historical CPU controls "+path)
        prior=result
    return prior


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("case",choices=CASES)
    sys.stdout.buffer.write(payload(p.parse_args().case))
