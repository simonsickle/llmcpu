"""Enumerate protected schedules independently with symbolic proper block prefixes."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import pairwise, permutations, product
from pathlib import Path
from types import SimpleNamespace
import sys

HERE=Path(__file__).resolve().parent
QUEUE=HERE/"candidate/scripts/batch_prompts.py"
PIN="51f52fabce5fa2bf7ad0305458c93b152b5768260952fb690b87132f82f8881c"


def inspect(rows, plans, bp):
    n=len(rows)
    ids=[tuple(row)+(99,) for row in rows]
    sets=[{tuple(k[:d]) for d in range(1,len(k)+1)} for k in rows]
    w=[[len(a&b) for b in sets] for a in sets]
    def score(seq):
        return sum(w[i][j] for i,j in pairwise(seq))
    def prior(seq):
        return set(seq[:seq.index(1)])
    fixed=[s for s in plans if s[-1]==n-1]
    fixed_best=max(map(score,fixed))
    allowed=set.intersection(*(prior(s) for s in fixed if score(s)==fixed_best))
    feasible=[s for s in plans if prior(s)<=allowed]
    best=max(map(score,feasible))
    old=tuple(bp.prefix_order(ids))
    new=tuple(bp.prefix_tail_order(ids))
    upper=max(map(score,plans))-max(0,w[0][-1]-w[0][1])
    if (old not in fixed or score(old)!=fixed_best or new not in feasible or
            score(new)!=best or best!=upper or score(new)<score(old) or not prior(new)<=prior(old)):
        raise ValueError("Credit or predecessor mismatch")
    # A subset alone does not specify a better route. Check prefill work
    # through row one as well, with varied positive extra per-row costs.
    def work(seq):
        visited=seq[:seq.index(1)+1]
        return sum(len(ids[i])+i%3 for i in visited)-score(visited)
    if work(new)>work(old):
        raise ValueError("More evaluated work through second row")
    return int(score(new)>fixed_best), int(len(prior(new))<len(prior(old)))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,choices=range(5))
    parser.add_argument("--nested",action="store_true")
    args=parser.parse_args()
    if sha256(QUEUE.read_bytes()).hexdigest()!=PIN:
        raise ValueError("Different candidate")
    sys.modules["local"]=SimpleNamespace(PREFIX_BLOCK=1)
    sys.path.insert(0,str(QUEUE.parent))
    import batch_prompts as bp
    keys=[(),(1,),(1,2),(1,3),(4,2)]
    if args.nested:
        cases=[((1,2),(),(1,),(1,3),(),(1,2)),
               ((1,2),(3,),(1,2,3),(3,2),(1,),(1,2,3),(3,1)),
               ((1,),(1,2),(1,3),(1,2),(1,3),(1,)),
               ((1,2,3),(1,2),(1,3),(4,),(1,3),(1,2,4),(1,2,3))]
    else:
        cases=product(keys if args.first is None else [keys[args.first]], keys,keys,keys)
    count=improved=earlier=0
    plans={}
    for rows in cases:
        n=len(rows)
        if n not in plans:
            plans[n]=[(0,*order) for order in permutations(range(1,n))]
        a,b=inspect(rows,plans[n],bp)
        count+=1
        improved+=a
        earlier+=b
    print("PASS",count,"queues",improved,"higher credit",earlier,"earlier second")


if __name__=="__main__":
    main()
