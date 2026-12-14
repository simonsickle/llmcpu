"""Verify that a UTF-8 character split across tokens survives the native SSE stream."""
import argparse
from pathlib import Path

import local


def check(client):
    for char in ("\U0010fffd", "\U00020000", "🫗", "⛄", "Ж"):
        pieces = client.json("/tokenize", dict(content=char, with_pieces=True, add_special=False))["tokens"]
        if (len(pieces) > 1 and all(isinstance(t["piece"], list) for t in pieces) and
                b"".join(bytes(t["piece"]) for t in pieces) == char.encode()):
            break
    else:
        raise ValueError("Expected a tokenizer with UTF-8 byte fallback")
    request = dict(prompt="Return the requested character.", temperature=0, seed=1,
                   cache_prompt=False, return_tokens=True)
    # Force a lead byte and stop inside the character. No broken text
    # may reach the client, even though the token itself is available.
    first = pieces[0]["id"]
    tests = [dict(n_predict=1, logit_bias=[[first, 1000.0]]),
             dict(n_predict=len(pieces), grammar=f'root ::= "{char}"')]
    for i, case in enumerate(tests):
        events = [chunk for _, chunk in local.events(client, "/completion", dict(request, **case))]
        ids = [token for chunk in events for token in chunk["tokens"]]
        text = "".join(chunk["content"] for chunk in events)
        if not events[-1].get("stop") or events[-1]["timings"]["predicted_n"] != len(ids):
            raise ValueError(f"Missing stream IDs at U+{ord(char):04X}, {len(ids)} received")
        if i == 0:
            if ids != [first] or text:
                raise ValueError("Lead byte was dropped or exposed as partial text")
        else:
            reference = client.json("/completion", dict(request, **case, stream=False))
            if ids != reference["tokens"] or text != char or text != reference["content"] or len(ids) < 2:
                raise ValueError(f"Stream and non-stream disagree at U+{ord(char):04X}")
    return f"U+{ord(char):04X}, one incomplete token and {len(ids)} complete-response IDs verified"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--server", type=Path)
    p.add_argument("--threads", type=int)
    args = p.parse_args()
    for name in args.models:
        model = local.resolve_model(name)
        threads, mask = local.cpu_options(model, args.threads, None)
        with local.running(model, "cpu", threads, 1024, server=args.server, mask=mask, bench=True) as c:
            print(name, check(c), flush=True)
