"""All 560 document orders, independently checking the second-answer restriction."""
from collections import Counter
from itertools import combinations,pairwise
from types import SimpleNamespace
import sys

import oracle as o


def rows():
    for x in combinations(range(8),3):
        for y in combinations([i for i in range(8) if i not in x],3):
            yield tuple(0 if i in x else 1 if i in y else 2 for i in range(8))


def main():
    if o.sha256(o.QUEUE.read_bytes()).hexdigest()!=o.PIN:
        raise ValueError("Changed candidate")
    # Four complete blocks shared within each edition. Editions zero
    # and one share one block. The terminal symbol is excluded.
    keys=((0,1,1,1,9),(0,2,2,2,9),(3,3,3,3,9))
    sys.modules["local"]=SimpleNamespace(PREFIX_BLOCK=1)
    sys.path.insert(0,str(o.QUEUE.parent))
    import batch_prompts as bp
    matrix=((4,1,0),(1,4,0),(0,0,4))
    groups=Counter()
    for seq in rows():
        tokens=[keys[i] for i in seq]
        old,new=bp.prefix_order(tokens),bp.prefix_tail_order(tokens)
        a,b=old.index(1),new.index(1)
        if not set(new[:b])<=set(old[:a]):
            raise ValueError("New predecessor")
        def hits(order):
            return sum(matrix[seq[i]][seq[j]] for i,j in pairwise(order))
        x,y=hits(old),hits(new)
        end=matrix[seq[0]][seq[-1]]
        h=matrix[seq[0]][seq[1]]
        if x!=21-end or y!=21-max(0,end-h):
            raise ValueError("Nonoptimal cache credit")
        groups[y-x,b<a]+=1
    total=sum(groups.values())
    gained=sum(d*n for (d,earlier),n in groups.items())
    advanced=sum(n for (d,earlier),n in groups.items() if earlier)
    if (total,gained,advanced)!=(560,260,100):
        raise ValueError("Unexpected aggregate")
    print(total,"layouts,",gained,"extra blocks,",advanced,"earlier second answers, no new predecessors")
    for (d,earlier),count in sorted(groups.items()):
        print(d*256,"extra IDs,","earlier" if earlier else "same rank",count)


if __name__=="__main__":
    main()
