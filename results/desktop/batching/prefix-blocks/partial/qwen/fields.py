"""Chat retrieval on labeled directory records, with separate parity and factual accuracy checks."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re
import sys

import spec as p
from spec import eq,need,sha,original as g

PREFIX="<|im_start|>user\n"
SUFFIX="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
FRONT=[151644,872,198]
BACK=[151645,198,151644,77091,198,151667,271,151668,271]
SOURCE=g.STUDY.parents[1]/"document-alignment/staff.csv"
COLUMNS=("Name","City","Team","Desk")


def questions():
    raw=p.read(SOURCE,g.SOURCE["fixture_sha256"])
    rows=list(csv.DictReader(raw.decode().splitlines(),delimiter=";"))
    need(tuple(rows[0])==COLUMNS and len(rows)==24 and len({r["Name"] for r in rows})==24,"Directory data")
    # Preserve the same eight subjects, requested fields and order as the
    # initial raw and chat study. The question never includes a gold value.
    result=[]
    for i,(name,old,_) in enumerate(p.questions()):
        match=re.fullmatch(r"What is the (city|team|desk) for (\w+) East\?\nAnswer",old.split("\n\n")[1])
        need(match and match[2]==name,"Original question")
        field=match[1].title()
        group=rows[:13] if i<4 else rows
        record,=[r for r in group if r["Name"]==name]
        table="\n".join(json.dumps(r,ensure_ascii=False,separators=(",",":")) for r in group)
        body=("Look up one employee in the staff directory below. Each line is a JSON record. "
              "Match the Name exactly and copy the requested field from that record. "
              "Reply with only the value, without quotes or an explanation.\n\n"+table+
              f"\n\nName: {name}\nRequested field: {field}\nWhat is the {field} for {name}?")
        result.append(dict(name=name,field=field,expected=record[field],text=body))
    need(len({r["text"] for r in result})==8,"Duplicate requests")
    return result


def render(local,client):
    items=[]
    for i,q in enumerate(questions()):
        req=local.chat_template(client,local.user_turn([],q["text"]),False)
        eq(req,dict(messages=[dict(role="user",content=q["text"])],reasoning_effort="none"),"Template")
        body=client.json("/apply-template",req)["prompt"]
        pieces=client.json("/tokenize",dict(content=body,add_special=True,parse_special=True,with_pieces=True))["tokens"]
        items.append(dict(name=q["name"],ids=[t["id"] for t in pieces],pieces=pieces,rendered=body,reset=i==0))
    validate_inputs(items)
    return items


def validate_inputs(items):
    for i,(r,q) in enumerate(zip(items,questions(),strict=True)):
        need(set(r)=={"name","ids","pieces","rendered","reset"} and r["name"]==q["name"] and r["reset"] is (i==0),
             "Request owner")
        body=PREFIX+q["text"]+SUFFIX
        eq(r["rendered"],body,"Different question")
        ids=r["ids"]
        eq([t["id"] for t in r["pieces"]],ids,"Token pieces")
        need(len(FRONT)+len(BACK)<len(ids)<=2034 and ids[:3]==FRONT and ids[-9:]==BACK and
             all(type(x) is int and 0<=x<151643 for x in ids[3:-9]),"Prompt IDs")
        pieces=[t["piece"] for t in r["pieces"]]
        need(all(type(t) is str or (type(t) is list and all(type(x) is int and 0<=x<=255 for x in t))
                 for t in pieces),"Piece type")
        text=b"".join(t.encode() if type(t) is str else bytes(t) for t in pieces)
        need(text==body.encode(),"Tokenized text")
    need(len({tuple(c["ids"]) for c in items})==8,"Duplicate token arrays")


def metadata(binary,avx2):
    return dict(p.metadata("chat",binary,avx2),profile="fields",steps=12,staff_sha256=g.SOURCE["fixture_sha256"],
                fields_sha256=sha(Path(__file__).read_bytes()),runner_sha256=sha((p.HERE/"timing.py").read_bytes()),
                task_sha256=p.digest(questions()))


def grade(run):
    grades=[]
    for r,q in zip(run["rows"],questions(),strict=True):
        answer=r["answer"]["content"]
        gold=q["expected"]
        eq(r["name"],q["name"],"Wrong answer owner")
        grades.append(dict(name=q["name"],field=q["field"],gold=gold,exact=answer==gold,
                           trimmed=answer.strip()==gold,finished=r["answer"]["stop_type"]=="eos"))
    return dict(exact=sum(q["exact"] for q in grades),trimmed=sum(q["trimmed"] for q in grades),
                eos=sum(q["finished"] for q in grades),rows=grades)


def evaluate(doc,binary):
    m=doc["meta"]
    eq(m,metadata(binary,m["avx2"]),"Source or model")
    items=doc["inputs"]
    validate_inputs(items)
    outputs,credits,grades={},{},{}
    for run,role in zip(doc["runs"],p.ROLES,strict=True):
        outputs[role],credits[role]=p.launch(run,m,items,role)
        for row in run["rows"]:
            a=row["answer"]
            need((a["tokens"][-1] in (151643,151645))==(a["stop_type"]=="eos") and
                 not {151643,151645}.intersection(a["tokens"][:-1]),"Early EOS")
        grades[role]=grade(run)
    differences=[]
    for role in p.ROLES[1:]:
        for i,(x,y) in enumerate(zip(outputs["fresh"],outputs[role],strict=True)):
            if x!=y:
                history=p.prefix(x["tokens"],y["tokens"])
                changed=[k for k,(a,b) in enumerate(zip(x["scores"],y["scores"])) if a!=b]
                differences.append(dict(role=role,row=i,changed=changed,same_history=[k for k in changed if k<=history],
                                        ids=x["tokens"]!=y["tokens"],stop=x["stop"]!=y["stop"],
                                        text=x["text_sha256"]!=y["text_sha256"]))
    n=sum(len(row["scores"]) for row in outputs["fresh"])
    added=sum(credits["partial"])-sum(credits["blocks"])
    return dict(profile="fields",avx2=m["avx2"],passed=not differences,differences=differences,grades=grades,
                input_ids=sum(len(row["ids"]) for row in items),credit=credits,additional=added,
                outputs=n,fp32=n*p.MODEL["width"],eos=grades["fresh"]["eos"])


def proof(path,binary):
    raw=path.read_bytes()
    doc=p.parse(raw)
    need("invalid" not in doc,doc.get("invalid"))
    need(set(doc)=={"meta","inputs","runs","result"},"Fields proof")
    eq(doc["result"],evaluate(doc,binary),"Verdict")
    return doc,sha(raw)


def report(result):
    return dict(passed=result["passed"],additional=result["additional"],input_ids=result["input_ids"],
                credit=result["credit"],outputs=result["outputs"],fp32=result["fp32"],
                accuracy={role:{k:v for k,v in row.items() if k!="rows"} for role,row in result["grades"].items()})


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","check"))
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--server",type=Path)
    parser.add_argument("--server-sha",required=True)
    parser.add_argument("--avx2",action="store_true")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="run":
        import timing
        need(args.repo and args.server,"Supply --repo and --server")
        doc=dict(meta=metadata(args.server_sha,args.avx2),runs=[])
        with args.out.open("xb") as stream:
            try:
                timing.collect_runs(doc,doc,args,scored=True)
                doc["result"]=evaluate(doc,args.server_sha)
            except (Exception,SystemExit) as exc:
                doc["invalid"]=type(exc).__name__+" "+str(exc)[:240]
            finally:
                stream.write(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    doc,h=proof(args.out,args.server_sha)
    result=doc["result"]
    need(not args.avx2 or result["avx2"],"Missing AVX2")
    print("PASS" if result["passed"] else "REJECT",args.out,h,json.dumps(report(result),sort_keys=True))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("INVALID",str(exc)[:240],file=sys.stderr)
        sys.exit(2)
