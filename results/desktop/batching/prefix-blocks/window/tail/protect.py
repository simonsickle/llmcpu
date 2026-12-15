"""Optional offline scheduling constraints on the second response. Excluded from the measured candidate."""


def protect(prompts, fixed, credit, tail, by_rank=False):
    """Maximize total credit with a bound on work ahead of the second answer.

    The stronger default forbids any new predecessor of the second answer.
    The weaker rank constraint allows substitutions but limits their number.
    """
    if len(prompts) < 3:
        return list(range(len(prompts)))
    at = fixed.index(1)
    values = [0] + [credit(prompts[0], row) for row in prompts[1:]]
    if by_rank:
        # At most at-1 other rows can join row zero ahead of row one.
        cut = max(values[1], sorted(values[1:], reverse=True)[at-1])
    else:
        cut = max(values[i] for i in fixed[at:])
    # All compatible prefixes deeper than cut can be completed immediately.
    # Shallower first-only prefixes have an unavoidable second run.
    first = [0] + [i for i in range(1,len(values)) if values[i] > cut]
    rest = [i for i in range(1,len(values)) if values[i] <= cut]
    def visit(group):
        return [group[j] for j in tail([prompts[i] for i in group])]
    return visit(first) + visit(rest)
