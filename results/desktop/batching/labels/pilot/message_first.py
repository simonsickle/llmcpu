"""Classify JSON Lines by stopping once a constrained answer has a unique label."""
import argparse
from contextlib import nullcontext
import itertools
import json
import os
import sys

import batch_prompts as batch
import local


CONTEXT = 512
MODELS = ("granite-moe", "qwen3-0.6b", "qwen2.5-1.5b")


def limits(choices):
    """Bound the number of decoded tokens needed to identify a literal label."""
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 32 or
            any(not isinstance(c, str) or not 1 <= len(c) <= 128 or not c.isascii() or
                not c.isprintable() or c != c.strip() for c in choices) or len(set(choices)) != len(choices)):
        raise ValueError("Supply 2 to 32 different printable ASCII labels of 1 to 128 characters without outer spaces.")
    # Strings sharing any prefix form an interval in sorted order.
    # Each nonempty piece advances by at least one byte. One more byte
    # than the longest tie distinguishes the labels. EOS also resolves
    # a tie when a short label is a prefix of a longer one.
    common = max(len(os.path.commonprefix(pair)) for pair in itertools.pairwise(sorted(choices)))
    return common + 1, max(map(len, choices)) + 1


def requests(lines):
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) - {"id", "prompt", "choices"}:
                raise ValueError("Expected prompt, choices and optional id.")
            key, text, choices = row.get("id", i), row.get("prompt"), row.get("choices")
            if type(key) not in (str, int) or not isinstance(text, str) or not text.strip():
                raise ValueError("Expected a nonempty prompt and string or integer id.")
            short, full = limits(choices)
        except ValueError as error:
            raise ValueError(f"Line {i}. {error}") from error
        prompt = ("Message: " + text + "\n\nWhich of the following labels best describes this message?\n"
                  + "\n".join("- " + c for c in choices) + "\n\nReply with the exact label and nothing else.")
        # Reserve enough space for the entire answer in both modes.
        yield batch.Request(i, key, prompt, full), choices, short


def choose(choices, content, stop, full):
    if isinstance(content, str) and content:
        if stop == "eos" and content in choices:
            return content
        if stop == "limit" and not full:
            remaining = [label for label in choices if label.startswith(content)]
            if len(remaining) == 1:
                return remaining[0]
    raise ValueError("The model did not return an unambiguous label.")


def classify(client, item, choices, short, *, full):
    ids = batch.prompt_ids(client, item, CONTEXT, False)
    steps = item.steps if full else short
    grammar = "root ::= " + " | ".join(json.dumps(c) for c in choices)
    request = dict(id_slot=0, prompt=ids, n_predict=steps, grammar=grammar, cache_prompt=False,
                   temperature=0, seed=1, ignore_eos=False)
    result = client.json("/completion", request)
    count, stop, text = result["tokens_predicted"], result["stop_type"], result["content"]
    settings, timing = result["generation_settings"], result["timings"]
    if (result["id_slot"] != 0 or result["index"] != 0 or not result["stop"] or result["truncated"] or
            type(count) is not int or not 1 <= count <= steps or (stop == "limit" and count != steps) or
            timing.get("cache_n", 0) != 0 or timing["prompt_n"] != len(ids) or timing["predicted_n"] != count or
            timing.get("draft_n", 0) or settings["grammar"] != grammar or settings["grammar_lazy"] or
            settings["temperature"] != 0 or settings["n_predict"] != steps or settings["ignore_eos"] or
            settings["stream"] or settings["backend_sampling"]):
        raise RuntimeError(f"Unexpected completion settings for line {item.line}.")
    try:
        label = choose(choices, text, stop, full)
    except ValueError as error:
        raise RuntimeError(f"Line {item.line}. {error}") from error
    return dict(id=item.key, label=label, model_text=text, stop=stop,
                prompt_tokens=len(ids), generated_tokens=count)


def run(args, lines):
    tasks = requests(lines)
    first = next(tasks, None)
    if first is None:
        return
    model = local.resolve_model(args.model)
    workers, mask = local.cpu_options(model, args.threads, args.mask)
    with local.running(model, "cpu", workers, CONTEXT, weights="mapped", mask=mask,
                       one_shot=True, independent_slots=1) as client:
        batch.verify_pool(client, 1, CONTEXT, model)
        for task in itertools.chain((first,), tasks):
            yield classify(client, *task, full=args.full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("input", nargs="?", default="-", help="JSON Lines file, or - for standard input.")
    parser.add_argument("--full", action="store_true", help="Generate through EOS for comparison.")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--mask")
    args = parser.parse_args()
    if args.threads is not None and not 1 <= args.threads <= 256:
        parser.error("Use 1 to 256 CPU workers.")
    try:
        if args.mask is not None:
            value = int(args.mask, 16)
            if value <= 0 or value.bit_length() > (64 if sys.platform == "win32" else 512):
                raise ValueError("Use a nonzero CPU mask within the platform limit.")
            args.mask = hex(value)
        with nullcontext(sys.stdin) if args.input == "-" else open(args.input, encoding="utf-8") as lines:
            for row in run(args, lines):
                print(json.dumps(row), flush=True)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
