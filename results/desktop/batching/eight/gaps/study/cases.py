"""Fixed, unequal GPT-style completion lengths and synchronized sparse slot assignments."""
import json
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARMS=("solo","pool8","gaps")
MODES=("stride","rows")
CPUS=[0,2,4]
MODELS={
    "qwen3-0.6b":(151936,639446688,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe":(49155,821845024,"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
# Each wave uses a barrier, followed by a wait for every response. In refill,
# slot 2 alone runs two consecutive requests as the other three continue.
SMOKE={"even3":(0,2,4),"irregular3":(0,2,5),"control":(2,3,6)}
FULL={**SMOKE,"edges":(0,7),"middle":(2,5),"step3":(1,4,7),
      "even4":(0,2,4,6),"odd4":(1,3,5,7),"irregular4":(0,1,4,7),
      "holes5":(1,2,4,5,7),"holes6":(0,1,2,4,5,7),"holes7":(0,1,2,4,5,6,7),
      "contiguous":tuple(range(8)),"boundary":(1,3,5),"refill":(0,2,5,7)}
SETS={"smoke":SMOKE,"full":FULL}


def need(condition,label):
    if not condition:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def digest(ids):
    return sha(json.dumps(ids,separators=(",",":"),allow_nan=False).encode())


def valid_ids(items,width):
    return type(items) is list and bool(items) and all(type(i) is int and 0<=i<width for i in items)


def waves(profile):
    probes=(2,) if profile=="smoke" else tuple(range(8))
    def checks(phase,slots):
        return [(f"{phase}-{slot}",slot,11,3) for slot in slots]
    result={"warm":checks("warm",probes)}
    index=0
    for name,slots in SETS[profile].items():
        wave=[]
        for j,slot in enumerate(slots):
            index+=1
            n=13+(index*7%19)
            cap=7 if profile=="smoke" else 7+(index*3%5)
            if name=="boundary":
                n,cap=249-3*j,5+3*j
            if name=="refill":
                n,cap=14+j,2 if slot==2 else 18+j
            wave.append((f"{name}-{slot}",slot,n,cap))
        if name=="refill":
            wave.append(("replacement",2,15,6))
        result[name]=wave
    result["reset"]=checks("reset",reversed(probes))
    return result


def specs(profile):
    return [(wave,*row) for wave,tasks in waves(profile).items() for row in tasks]


def materialize(source,length):
    need(len(source)>=2,"Tokenizer returned too few tokens")
    return source[:1]+(source[1:]*length)[:length-1]


def texts(profile):
    rows={}
    for index,(phase,name,_,_,_) in enumerate(specs(profile),1):
        text=("Compare the two fictional desk assignments and give one code." if phase in ("warm","reset") else
              f"Record {index:03d}. Desk {index+2} in Bogotá changed from A to B. Write the new code.\nAnswer:")
        rows[name]=text
    return rows


def inputs(profile,raw,width):
    expected=texts(profile)
    need(type(raw) is dict and set(raw)==set(expected),"Missing input tokenization")
    known={}
    result={}
    seen=set()
    for phase,key,slot,length,cap in specs(profile):
        ids=raw[key]
        need(valid_ids(ids,width) and length+cap+2<=256,"Input or budget")
        need(known.setdefault(expected[key],ids)==ids,"Control prompt changed")
        task=materialize(ids,length)
        if phase not in ("warm","reset"):
            need(tuple(task) not in seen,"Duplicate request input")
        seen.add(tuple(task))
        result[key]=task
    return result
