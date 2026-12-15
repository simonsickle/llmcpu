"""Reassemble raw JSON Lines and compare one, four and eight-slot command reports offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
SOURCE_PIN="9817a1ebe8cf14676aa72055759b4dab13693f3ad7f6166843d7fe7d5e8b1c7f"
MODELS={
    "qwen3-0.6b":("Qwen3-0.6B-Q8_0.gguf",639446688,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe":("granite-3.0-1b-a400m-instruct-Q4_K_M.gguf",821845024,"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
CPUS=[0,2,4]
LIMIT=7
SLOTS=(1,4,8)
FIELDS=["id","response","stop","prompt_tokens","generated_tokens"]
STOP=("limit","eos","word")
ENV=dict(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
# Near-duplicates, repeated IDs and repeated prompts are intentional.
LEDGER=("Branch\tCode\n"+"".join(f"Desk {i}\tA{i:02d}\n" for i in range(15))+
        "Read one desk code from the list.\nDesk ")
A=LEDGER+"14\t"
B=LEDGER+"13\t"
C="Café de Bogotá → ☕\nEspañol: "
D="Cafe\u0301 de Bogotá → ☕\nEspañol: "
E="海と空。東京で見た色は"
F="ألوان قوس قزح هي"
JOBS=(
    (7,A,12),("7",B,1),("same","1",1),(None,C,8),
    ("same",E,5),(-4,F,9),("ç","x = \"line\\nnext\"\nprint(x)\n",4),("🟢",D,11),
    ("new",A,12),("7",B,1),(0,"1, 2, 3, 4,",3),("０","naïve\tfaçade\r\nDéjà vu → ",6),
    ("same",E,5),("🟢","서울의 오늘 날씨는 ",7),("Café",C,8),("Cafe\u0301",D,11),
    (None,B,1),("ر",F,9),(7,"1",1),("字","甲乙丙丁\n戊己庚",6),
    ("\\","Quoted text: \"🧭\"\n\tPath: C:\\data\\",None),("late",A,12),
    ("Café",C,8),("last",E,5),
)


def need(value,why):
    if not value:
        raise ValueError(why)


def digest(b):
    return sha256(b).hexdigest()


def load(b):
    def unique(pairs):
        obj=dict(pairs)
        need(len(obj)==len(pairs),"Duplicate JSON key")
        return obj
    def invalid(x):
        raise ValueError("Invalid JSON constant "+x)
    return json.loads(b.decode("utf-8"),object_pairs_hook=unique,parse_constant=invalid)


def encoded(doc):
    return (json.dumps(doc,indent=2,allow_nan=False)+"\n").encode()


def inputs():
    data=bytearray()
    rows=[]
    line=0
    for i,(key,prompt,steps) in enumerate(JOBS):
        if i in (2,15):
            data.extend(b" \t\r\n")
            line+=1
        line+=1
        request=dict(prompt=prompt)
        if key is not None:
            request["id"]=key
        if steps is not None:
            request["steps"]=steps
        data.extend(json.dumps(request,ensure_ascii=False,separators=(",",":")).encode())
        data.extend(b"\r\n" if i%3==1 else b"\n")
        rows.append((request.get("id",line),prompt,request.get("steps",LIMIT)))
    return bytes(data),rows


def sources():
    raw=(HERE/"source.json").read_bytes()
    need(digest(raw)==SOURCE_PIN,"Changed build manifest")
    return load(raw)


SOURCE=sources()
SERVER=SOURCE["binary_sha256"]


def metadata(alias,server=SERVER,guarded=False):
    need(alias in MODELS and type(guarded) is bool and type(server) is str
         and re.fullmatch("[a-f0-9]{64}",server),"Unknown model, guard or server")
    data,rows=inputs()
    file,size,gguf=MODELS[alias]
    return dict(format="raw60-1",alias=alias,model=file,model_bytes=size,model_sha256=gguf,
                server_sha256=server,source_sha256=SOURCE_PIN,guarded=guarded,
                drivers={k:digest((HERE/k).read_bytes()) for k in ("run.py","verify.py")},
                env=ENV,cpus=CPUS,stdin_sha256=digest(data),stdin_bytes=len(data),requests=len(rows))


def argv(alias,n):
    return ["-BS","-X","utf8","scripts/batch_prompts.py",alias,"--raw","--slots",str(n),
            "--ctx","256","--steps",str(LIMIT),"--weights","repack","--mask","0x15","--threads","3"]


def answers(records):
    _,expected=inputs()
    need(type(records) is list and len(records)==len(expected),"Missing or surplus JSON Lines")
    known={}
    for row,(key,text,cap) in zip(records,expected,strict=True):
        need(type(row) is dict and list(row)==FIELDS and type(row["id"]) is type(key) and row["id"]==key,
             "Wrong fields, order or ID")
        n,out,stop=row["prompt_tokens"],row["generated_tokens"],row["stop"]
        need(type(n) is int and 1<=n<=254-cap and type(out) is int and 1<=out<=cap,
             "Context or response length")
        need(stop in STOP and (stop!="limit" or out==cap) and type(row["response"]) is str,
             "Stop or reply type")
        visible=(n,out,stop,row["response"].encode("utf-8"))
        need(known.setdefault((text,cap),visible)==visible,"Repeated request changed")
    summary=dict(requests=len(records),repeats=len(records)-len(known),
                 prompt_tokens=sum(r["prompt_tokens"] for r in records),
                 generated_tokens=sum(r["generated_tokens"] for r in records),
                 stops={s:sum(r["stop"]==s for r in records) for s in STOP})
    return "".join(json.dumps(r,allow_nan=False)+"\n" for r in records).encode(),summary


def parse_stdout(body):
    rows=[load(line) for line in body.splitlines()]
    need(answers(rows)[0]==body,"Noncanonical command stdout")
    return rows


def capture(alias,slots,body):
    return dict(slots=slots,argv=argv(alias,slots),exit_code=0,stderr_bytes=0,
                stdout_bytes=len(body),stdout_sha256=digest(body))


def line(rec):
    return f'Slots {rec["slots"]} bytes {rec["stdout_bytes"]} sha256 {rec["stdout_sha256"]}'


def verify(body,server=SERVER,guarded=False):
    doc=load(body)
    alias=doc["meta"]["alias"]
    raw,summary=answers(doc["answers"])
    expected=dict(meta=metadata(alias,server,guarded),answers=doc["answers"],
                  commands=[capture(alias,n,raw) for n in SLOTS],summary=summary)
    need(encoded(expected)==body,"Report bytes, launch or output changed")
    return doc


def compare(a,b):
    need(a["meta"]["alias"]==b["meta"]["alias"] and answers(a["answers"])[0]==answers(b["answers"])[0],
         "Command differs from reference")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",nargs="+",type=Path)
    p.add_argument("--guarded",action="store_true")
    p.add_argument("--server-sha",default=SERVER)
    p.add_argument("--reference",type=Path,help="Compare a repeat with an original report")
    args=p.parse_args()
    for path in args.reports:
        doc=verify(path.read_bytes(),args.server_sha,args.guarded)
        if args.reference:
            compare(doc,verify(args.reference.read_bytes()))
        print(doc["meta"]["alias"],doc["summary"],doc["commands"][0]["stdout_sha256"])
