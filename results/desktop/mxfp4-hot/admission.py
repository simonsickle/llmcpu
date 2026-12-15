"""Offline counterfactual for one published 64-input singleton routing trace."""
from pathlib import Path

import audit
from audit import require

HERE = Path(__file__).resolve().parent
TRACE = "5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4"
BYTES = 2880 * (2880 // 32) * 17


def counts(events, capacity, threshold):
    """Projection-local singleton votes, ascending-ID ties and permanent assignments."""
    votes = [0] * 32
    frequency = [0] * 32
    slots = []
    hits = 0
    for mask in events:
        require(mask.bit_count() == 4 and 0 <= mask < 2**32, "Four selected IDs")
        hits += sum((mask >> e) & 1 for e in slots)
        for e in range(32):
            if mask & (1 << e):
                frequency[e] += 1
                if len(slots) < capacity and e not in slots:
                    votes[e] += 1
                    if votes[e] >= threshold:
                        slots.append(e)
            elif votes[e]:
                votes[e] -= 1
    # A clairvoyant fixed set can start building on the first use of each
    # selected expert. Each build costs one opportunity for subsequent reuse.
    bound = sum(max(n - 1, 0) for n in sorted(frequency, reverse=True)[:capacity])
    require(hits <= bound, "More than the fixed-set bound")
    return len(slots), hits, bound


def history():
    path = next(p / "results/desktop/mxfp4-tickets/routes/database.json" for p in HERE.parents
                if (p / "results/desktop/mxfp4-tickets/routes/database.json").is_file())
    require(audit.digest(path.read_bytes()) == TRACE, "Different routing history")
    doc = audit.load(path)
    require(doc["model_sha256"] == audit.GGUF and doc["steps"] == 64, "Wrong model or continuation")
    # Only the last prefill FFN was cropped to a single input.
    routes = [[int(mask, 16) for mask in column] for column in zip(*doc["masks"], strict=True)]
    last = doc["prefill"][-1]
    require(len(routes) == 24 and len(last) == 32 and all(n in (0,1) for n in last), "Final FFN")
    routes[-1].insert(0, sum(n << i for i,n in enumerate(last)))
    require(sum(map(len, routes)) == 1537, "Singleton layer count")
    return routes


def table():
    routes = history()
    events = 3 * 4 * sum(map(len, routes))
    out = ["| Slots | Threshold | Builds | Copies MiB | Reuses | Reuse fraction | Fixed-set upper bound |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for capacity in (1, 2):
        for threshold in (2, 4, 8, 16):
            runs = [counts(r, capacity, threshold) for r in routes]
            built, hits, bound = (3 * sum(col) for col in zip(*runs, strict=True))
            out.append(f"| {capacity} | {threshold} | {built} | {built*BYTES/2**20:.1f} "
                       f"| {hits:,} | {hits/events:.2%} | {bound/events:.2%} |")
    return out


if __name__ == "__main__":
    print("\n".join(table()))
