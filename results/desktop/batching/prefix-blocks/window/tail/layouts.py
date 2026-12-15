"""Exact offline comparison for all 560 arrangements of the three directory editions."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, pairwise
from pathlib import Path
from types import SimpleNamespace
import json
import sys

from protect import protect

HERE = Path(__file__).resolve().parent
FILE = HERE/"candidate/scripts/batch_prompts.py"
SCRIPT = "ee3dce704a96e60d13be5241dc099bdfc93f67894e9581fba1e77ffd4e12a135"
# Group A and B share the first 256 IDs, C starts differently. Two
# requests from one edition share four nonterminal 256-token blocks.
COST = ((4,1,0), (1,4,0), (0,0,4))


def sequences():
    for x in combinations(range(8),3):
        for y in combinations([i for i in range(8) if i not in x],3):
            yield tuple(0 if i in x else 1 if i in y else 2 for i in range(8))


def credit(seq):
    return sum(COST[i][j] for i,j in pairwise(seq))


def main():
    if sha256(FILE.read_bytes()).hexdigest()!=SCRIPT:
        raise ValueError("Different planner")
    # Exercise the candidate planners with a small lookup table in place
    # of the token comparison. The fixture replay checks the real comparator.
    sys.path.insert(0,str(FILE.parent))
    sys.modules["local"]=SimpleNamespace(PREFIX_BLOCK=256)
    import batch_prompts as bp
    bp.reusable=lambda a,b: COST[a][b]
    # An arrangement can describe both the input stream and a service order.
    # Within one document label any row can be given the first available slot.
    bounds={}
    for order in sequences():
        value=credit(order)
        for k,second in enumerate(order[1:],2):
            for limit in range(k,9):
                key=order[0],second,limit
                bounds[key]=max(bounds.get(key,0),value)
    fixed=free=clipped=best=no_new=0
    earlier=Counter()
    breakdown=Counter()
    misses=0
    for rows in sequences():
        a=bp.prefix_order(rows)
        b=bp.prefix_tail_order(rows)
        fa=credit([rows[i] for i in a])
        fb=credit([rows[i] for i in b])
        k,l=a.index(1)+1,b.index(1)+1
        protected=fa if l>k else fb
        upper=bounds[rows[0],rows[1],k]
        for mode in (False,True):
            plan=protect(rows,a,bp.reusable,bp.prefix_tail_order,by_rank=mode)
            gained=credit([rows[i] for i in plan])
            if plan.index(1)+1>k or not fa<=gained<=upper or (mode and gained!=upper):
                raise ValueError("Protected bound")
            if not mode:
                if not set(plan[:plan.index(1)])<=set(a[:k-1]):
                    raise ValueError("New predecessor despite guard")
                no_new+=gained
            earlier[mode]+=plan.index(1)+1<k
        if (fb!=21 or fa!=21-COST[rows[0]][rows[-1]] or
                not fa<=protected<=upper<=fb or (fa==fb and l>k)):
            raise ValueError("Unexpected exact bound")
        misses+=protected<upper
        fixed+=fa
        free+=fb
        clipped+=protected
        best+=upper
        breakdown[256*(fb-fa),"earlier" if l<k else "later" if l>k else "same"]+=1
    print(json.dumps(dict(cases=sum(breakdown.values()),by_added_tokens={
        str(n):{kind:breakdown[n,kind] for kind in ("earlier","same","later")} for n in (0,256,1024)},
        possible_extra_blocks=free-fixed,no_later_second_fallback_blocks=clipped-fixed,
        no_later_second_optimum_blocks=best-fixed,suboptimal_fallback_cases=misses,
        no_new_predecessors_extra_blocks=no_new-fixed,no_new_predecessors_earlier=earlier[False],
        rank_bound_earlier=earlier[True]),indent=2))


if __name__=="__main__":
    main()
