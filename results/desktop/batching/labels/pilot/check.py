"""Replay the five-message pilot and reconstruct the earlier instruction."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = {"order": "Shipping and delivery", "bill": "Billing and payments", "route": "Address changes",
            "prefix": "Invoice", "quotes": 'Printer "help"'}
EARLY = r'''        prompt = ("Choose the best label for the following message. Return only one label exactly as written.\n"
                  + "\n".join("- " + c for c in choices) + "\n\nMessage: " + text)'''
LATER = r'''        prompt = ("Message: " + text + "\n\nWhich of the following labels best describes this message?\n"
                  + "\n".join("- " + c for c in choices) + "\n\nReply with the exact label and nothing else.")'''


def need(test):
    if not test:
        raise ValueError("Different input or classification record")


def cutoff(labels):
    # Independently find the first prefix length with no remaining tie.
    return next(n for n in range(1, 130) if len({label[:n] for label in labels}) == len(labels))


def grade(path, cases):
    lines = path.read_text().splitlines()
    need(len(lines) == 36)
    for i, model in enumerate(("qwen3-0.6b", "granite-moe", "qwen2.5-1.5b")):
        start = i * 12
        need(lines[start] == model + " full" and lines[start+6] == model + " short")
        correct = full = short = 0
        for j, item in enumerate(cases, 1):
            a, b = (json.loads(lines[start+j+n]) for n in (0, 6))
            labels = item["choices"]
            need(a["id"] == b["id"] == item["id"] and a["label"] == a["model_text"] == b["label"] in labels)
            need(a["stop"] == "eos" and a["prompt_tokens"] == b["prompt_tokens"] > 0)
            need(0 < b["generated_tokens"] <= a["generated_tokens"] <= max(map(len, labels)) + 1)
            if b["stop"] == "limit":
                need(b["generated_tokens"] == cutoff(labels) and b["model_text"])
                need([x for x in labels if x.startswith(b["model_text"])] == [a["label"]])
            else:
                need(b == a and b["generated_tokens"] <= cutoff(labels))
            correct += a["label"] == EXPECTED[item["id"]]
            full += a["generated_tokens"]
            short += b["generated_tokens"]
        print(path.stem, model, f"{correct}/5 intended", full, short)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save-first", type=Path)
    args = parser.parse_args()
    cases = [json.loads(s) for s in (HERE / "demo.jsonl").read_text().splitlines()]
    need([r["id"] for r in cases] == list(EXPECTED))
    src = (HERE / "message_first.py").read_bytes()
    need(sha256(src).hexdigest() == "d1259987d5d8bab4e2fd0e16fa0f725d29c97ce98cfc850a43abdc1d0bf1386c")
    need(src.count(LATER.encode()) == 1)
    old = src.replace(LATER.encode(), EARLY.encode())
    need(sha256(old).hexdigest() == "d3540f2556dacb38eb1d2dd98c191b1d1ddec200addefd39505a967813caf777")
    for name in ("labels_first", "message_first"):
        grade(HERE / (name + ".log"), cases)
    if args.save_first:
        with args.save_first.open("xb") as output:
            output.write(old)
