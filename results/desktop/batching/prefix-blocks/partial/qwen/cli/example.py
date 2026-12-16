"""Print the public eight-question JSONL input, or grade a saved command response."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from evidence import fields,p,need


def fixture(profile,window):
    key=fields.questions()
    bodies=[row["text"] for row in key] if profile=="fields" else [text for _,text,_ in p.questions()]
    indices=[0,4,1,5,2,6,3,7] if window else list(range(8))
    return [(dict(id=key[i]["name"],prompt=bodies[i]),key[i]) for i in indices]


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("profile",choices=("raw","chat","fields"))
    parser.add_argument("--window",action="store_true",help="Interleave the two directories")
    parser.add_argument("--grade",type=Path,help="Instead of printing requests, check an existing JSONL answer file")
    args=parser.parse_args()
    requests=fixture(args.profile,args.window)
    if not args.grade:
        for item,_ in requests:
            print(json.dumps(item,allow_nan=False))
        return
    exact=trimmed=eos=0
    misses=[]
    lines=args.grade.read_bytes().splitlines()
    need(len(lines)==len(requests),"Expected one answer per input line")
    for line,(item,question) in zip(lines,requests,strict=True):
        answer=p.parse(line)
        need(answer["id"]==item["id"] and type(answer["response"]) is str and
             answer["stop"] in ("eos","limit","word"),"Expected the original order and CLI response fields")
        value=answer["response"]
        gold=question["expected"]
        exact+=value==gold
        trimmed+=value.strip()==gold
        eos+=answer["stop"]=="eos"
        if value!=gold:
            misses.append(dict(id=item["id"],field=question["field"],expected=gold))
    print(json.dumps(dict(questions=len(lines),exact=exact,trimmed=trimmed,eos=eos,misses=misses),indent=2))


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,KeyError,TypeError) as exc:
        sys.exit(str(exc))
