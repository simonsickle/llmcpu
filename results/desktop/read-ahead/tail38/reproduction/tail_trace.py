"""Validate the optional counters in the context of existing forecast evidence."""
TAG="llmcpu tail"
KEYS="probes recovered scores candidates selected ready".split()


def validate(lines,rows,enabled,limits):
    if not enabled:
        if any(line.startswith(TAG) for line in lines):
            raise ValueError("Unexpected tail probe in the look37 control")
        return []
    events=[s for s in lines if s.startswith(("llmcpu next plane","llmcpu next metadata",TAG,
                                              "llmcpu raw GGUF demand"))]
    if len(events)!=4*len(rows) or not rows:
        raise ValueError("Need one tail record in every predictor graph")
    result=[]
    for i,(g,cap) in enumerate(zip(rows,limits,strict=True)):
        event=events[i*4:i*4+4]
        if not (event[0].startswith("llmcpu next plane ") and event[1].startswith("llmcpu next metadata ")
                and event[2].startswith(TAG+" ") and event[3].startswith("llmcpu raw GGUF demand ")):
            raise ValueError("Unordered predictor records")
        parts=event[2].removeprefix(TAG+" ").split()
        if (len(parts)!=2*len(KEYS) or parts[::2]!=KEYS or
                any(not (s.isascii() and s.isdecimal()) for s in parts[1::2])):
            raise ValueError("Malformed tail record")
        x=dict(zip(KEYS,map(int,parts[1::2]),strict=True))
        # Both the original sentinel and added subset must independently fit.
        def valid(c):
            return (0<=c["ready"]<=c["selected"]<=c["candidates"]<=cap*c["scores"] and
                    0<=c["scores"]<=c["waiting"])
        t=dict(waiting=x["recovered"],**x)
        rest={k:g[k]-t[k] for k in ("waiting","scores","candidates","selected","ready")}
        if not (x["recovered"]<=x["probes"]<=g["cold"]-rest["waiting"] and valid(t) and valid(rest)):
            raise ValueError("Tail counters disagree with the full graph")
        result.append(x)
    return result
