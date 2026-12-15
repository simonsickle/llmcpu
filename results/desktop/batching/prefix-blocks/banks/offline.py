"""Tiny offline checks for online order and a synthetic score transcript."""
from banks import Banks, queue, shared
from run import examples, inspect, verify


def exercise():
    old = list(range(1025))
    for n, expected in ((255,0), (256,0), (257,256), (512,256), (513,512), (1024,768), (1025,1024)):
        assert shared(old[:n],old) == shared(old,old[:n]) == expected
    assert shared(old, old[:511] + [10001] + old[512:]) == 256
    docs = [old, old[:256] + [777]*769, [888]*1025, [999]*1025]
    sequence = [0,1,2,0,1,2,0,1]
    read = []
    def source():
        for j, i in enumerate(sequence):
            read.append(j)
            yield i, docs[i]
    stream = queue(source(), lambda i, ids, slot, prior, count: (slot, prior, count))
    for j, expected in enumerate(sequence):
        assert next(stream) == (expected, j>=3, 1024 if j>=3 else 0)
        assert len(read) == j+1
    state = Banks()
    for i in (0,1,2,0):
        slot, _ = state.select(docs[i])
        state.commit(slot,docs[i])
    assert state.select(docs[3]) == (1,0)
    assert state.select(docs[2]) == (2,1024)


def fake():
    meta = dict(scenario="smoke", steps=1, width=151936)
    group = {}
    for arm in ("fresh","adjacent","banks"):
        rows, output = [], []
        multi = int(arm == "banks")
        for j, (key, text, n) in enumerate(examples("smoke")):
            i = j%3
            slot = i if multi else 0
            hit = 256 if multi and j == 3 else 0
            h = f"{j:064x}"
            rows.append(dict(key=key, ids=[125+i]*n, slot=slot, tokens=[212], scores=[h],
                             cache_n=hit, prompt_n=n-hit, text_sha256="f"*64))
            if hit:
                output.append("llmcpu prefix blocks 257 257 260 256")
            elif arm == "adjacent" and j:
                output.append(f"llmcpu prefix blocks 0 {n-1} {n} 0")
            output += [f"llmcpu slots view {multi} {n-hit} {slot} {hit} 1 1 {n-hit}",
                       f"llmcpu slots scores {slot} {n-1} 1 151936 {h}", "llmcpu delivered 212"]
        group[arm] = dict(rows=rows, trace=output, bank_bytes=224*2**20 if multi else 0)
        inspect(group[arm], meta, arm, True)
    verify(dict(meta=meta,scores=True,rounds=[group]))
    row = group["banks"]["rows"][-1]
    for key, bad in (("slot",1), ("tokens",[111]), ("cache_n",0), ("scores",["9"*64])):
        old = row[key]
        row[key] = bad
        try:
            inspect(group["banks"], meta, "banks", True)
        except ValueError:
            pass
        else:
            raise AssertionError(key)
        row[key] = old


if __name__ == "__main__":
    exercise()
    fake()
    print("PASS boundaries, no lookahead, LRU, synthetic score and four rejection checks")
