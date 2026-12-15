"""Public document questions and prompt boundaries for CPU prefix reuse."""
from hashlib import sha256
from pathlib import Path
import json

STEP = 256
WIDTH = {"qwen3-0.6b":151936, "qwen2.5-1.5b":151936, "qwen3-4b":151936, "granite-moe":49155}
GOLD = {
    "qwen3-0.6b":"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    "qwen2.5-1.5b":"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    "granite-moe":"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc",
    "qwen3-4b":"3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
}
SIZES = (255,256,257,258,511,512,513,514,769,769,768,771,300,301)
QUERIES = (("Amina","city"),("Clara","team"),("Vera","desk"),("Jacob","city"),
           ("Fatima","desk"),("Willem","team"),("Ingrid","city"),("Bruno","team"))
SOURCE = next(d/"results/desktop/document-alignment/staff.csv" for d in Path(__file__).resolve().parents
              if (d/"results/desktop/document-alignment/staff.csv").is_file())


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(ids):
    return sha256(json.dumps(ids,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def cut(common, before, after):
    return max(0, min(common,before-1,after-1)) // STEP * STEP


def common(left,right):
    return next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b), min(len(left),len(right)))


def documents():
    rows = SOURCE.read_text(encoding="utf-8").strip().splitlines()
    need(len(rows)==25 and rows[0]=="Name;City;Team;Desk","Changed fixture")
    items = [rows[0]]
    for branch in ("East","West","North"):
        for line in rows[1:]:
            person,other=line.split(";",1)
            items.append(f"{person} {branch};{other}")
    base = ("Answer the questions using this directory. Use a single field as the answer.\n" +
            "\n".join(items) + "\n\n")
    return [(name,base+f"What is the {field} for {name} East?\nAnswer") for name,field in QUERIES]


def prompts(client, scenario):
    def encode(text):
        return client.json("/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
    if scenario=="edges":
        base=encode(documents()[0][1]*2)
        need(len(base)>max(SIZES),"Too few edge tokens")
        return [(f"edge-{i}",base[:n]) for i,n in enumerate(SIZES)]
    return [(name,encode(text)) for name,text in documents()]
