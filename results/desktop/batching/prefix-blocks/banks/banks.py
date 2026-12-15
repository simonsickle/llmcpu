"""Online assignment. Only keep previously completed prompt IDs, never generated IDs."""
BLOCK = 256


def available(tokens):
    return max(0, len(tokens) - 1) // BLOCK * BLOCK


def shared(old, new):
    used = 0
    while used + BLOCK <= min(available(old), available(new)):
        if old[used:used + BLOCK] != new[used:used + BLOCK]:
            break
        used += BLOCK
    return used


class Banks:
    def __init__(self, count=3):
        self.previous = [[] for _ in range(count)]
        self.last = [-1] * count

    def select(self, ids):
        sizes = [available(p) for p in self.previous]
        hits = [shared(p, ids) for p in self.previous]
        winner = max(range(len(hits)), key=lambda i: (hits[i], -self.last[i]))
        # Preserve an older branch if only part of it matches and a
        # free bank is available. Reuse an existing complete match first.
        if not hits[winner] or hits[winner] < min(sizes[winner], available(ids)):
            free = [i for i, size in enumerate(sizes) if not size]
            if free:
                winner = min(free, key=self.last.__getitem__)
        return winner, hits[winner]

    def commit(self, slot, ids):
        self.previous[slot] = list(ids)
        self.last[slot] = 1 + max(self.last)


def queue(prompts, complete, count=3):
    """Ask for the next input only when the previous answer has been yielded."""
    state = Banks(count)
    for key, ids in prompts:
        slot, hits = state.select(ids)
        answer = complete(key, ids, slot, bool(state.previous[slot]), hits)
        state.commit(slot, ids)
        yield answer
