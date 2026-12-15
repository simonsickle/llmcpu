"""Enumerate every first-fixed order for one published tokenization, without inference."""
import argparse
from itertools import permutations
from types import SimpleNamespace
import sys

import protocol as p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias",choices=p.MODELS)
    args=parser.parse_args()
    prompts=p.reference(args.alias)[3]
    p.read(p.QUEUE,p.CANDIDATE)
    sys.modules["local"]=SimpleNamespace(PREFIX_BLOCK=256)
    sys.path.insert(0,str(p.QUEUE.parent))
    import batch_prompts as bp
    original=p.plan(args.alias,8)
    end=p.plan(args.alias,16)
    p.eq(bp.prefix_order(prompts),original["order"],"Different full-window order")
    p.eq(bp.prefix_tail_order(prompts),end["order"],"Different final-window order")
    # Count shared prefixes using sets of proper block boundaries. Keep
    # all 7! permutations independent from the candidate's comparisons.
    groups=[{tuple(ids[:j]) for j in range(256,len(ids),256)} for ids in prompts]
    w=[[256*len(a & b) for b in groups] for a in groups]
    frontier=[0]*9
    best=[]
    for rest in permutations(range(1,8)):
        order=(0,*rest)
        credit=sum(w[a][b] for a,b in zip(order,rest))
        second=order.index(1)+1
        frontier[second]=max(frontier[second],credit)
        if credit==end["maximum"]:
            best.append(order)
    p.eq(frontier[2:],[4608,4608,5376,5376,5376,5120,5120],"Different service frontier")
    p.need(len(best)==24 and all(o[-1]!=7 for o in best),"Unexpected maximizing schedules")
    def release(order):
        return [max(order.index(j) for j in range(i+1))+1 for i in range(8)]
    p.eq(min((release(o),list(o)) for o in best),(end["emitted_after"],end["order"]),"Earlier optimum")
    print(args.alias,"maximum hits at second-answer ranks 2 through 8",frontier[2:])
    print(len(best),"maximum-credit schedules, earliest delivery ranks",end["emitted_after"])
    print("Evaluated prompt tokens through each answer",original["prefill_through"],end["prefill_through"])


if __name__=="__main__":
    main()
