"""Describe the four direct chat answers in a score-check capture."""
import argparse
import ast
from decimal import Decimal, InvalidOperation
import gzip
import json
from pathlib import Path
import re


TASKS = {"advice": "Bread advice", "python": "Python", "records": "Station records",
         "translation": "Spanish translation"}
HEIGHTS = {"LARK": 486, "ALTO": 1250, "BRIM": 328, "PINE": 961, "SAND": 13, "LAKE": 238}


def python_shape(text):
    """Parse the entire reply as source. Never run a generated function."""
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError):
        return False, False
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        return True, False
    fn = body[0]
    args = fn.args
    return True, (fn.name == "longest_word" and len(args.posonlyargs) + len(args.args) == 1 and
                  not args.kwonlyargs and args.vararg is None and args.kwarg is None)


def exact_records(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Repeated station key")
        return obj

    def reject(value):
        raise ValueError("Non-JSON number " + value)

    try:
        # Exact numeric equality without rounding near-misses to binary floats.
        obj = json.loads(text, object_pairs_hook=unique, parse_constant=reject,
                         parse_int=Decimal, parse_float=Decimal)
    except (ValueError, InvalidOperation, RecursionError):
        return False
    return isinstance(obj, dict) and all(type(v) is Decimal for v in obj.values()) and obj == HEIGHTS


def inspect(rows):
    """Record format observations independently of the timing decision."""
    result = {}
    for row in rows:
        name = row["name"]
        if name in ("warm", "reset"):
            continue
        if name not in TASKS or name in result:
            raise ValueError("Unknown or repeated chat")
        text, tokens, stop = row["text"], row["tokens"], row["stop"]
        if not (isinstance(text, str) and text.strip() and isinstance(tokens, list) and tokens
                and stop in ("eos", "limit")):
            raise ValueError("Malformed answer")
        info = dict(text=text, tokens=len(tokens), stop=stop)
        if name == "advice":
            info["words"] = len(text.split())
            info["endings"] = len(re.findall(r"[.!?]+(?=\s|$)", text))
        elif name == "python":
            info["parsed"], info["signature"] = python_shape(text)
        elif name == "records":
            info["exact"] = exact_records(text)
        elif name == "translation":
            numbers = re.findall(r"\d+(?::\d+)*", text)
            info["numbers"] = sorted(numbers) == ["09:30", "10:45", "214"]
        result[name] = info
    if result.keys() != TASKS.keys():
        raise ValueError("Missing chat")
    return result


def report(info):
    """Markdown for one CPU setting. Show the evidence even for failed checks."""
    def yes(value):
        return "yes" if value else "no"

    a, p, r, t = (info[k] for k in TASKS)
    details = [f"{a['words']} words, {a['endings']} punctuation endings",
               f"Parses as Python — {yes(p['parsed'])}. One longest_word function — {yes(p['signature'])}.",
               f"Exact numeric JSON object with unique keys — {yes(r['exact'])}.",
               f"Only 09:30, 10:45 and 214, once each — {yes(t['numbers'])}."]
    lines = ["| Chat | Output tokens | Stop | Observations |", "| --- | ---: | --- | --- |"]
    for (name, title), detail in zip(TASKS.items(), details, strict=True):
        row = info[name]
        lines.append(f"| {title} | {row['tokens']} | {row['stop']} | {detail} |")
    lines.extend(["",
        "These checks describe the direct answers and do not affect the timing decision. "
        "An eos stop includes the end token. A limit stop can leave an answer unfinished.",
        "",
        "Words are whitespace-separated. Endings count runs of periods, exclamation points or "
        "question marks before whitespace or the end of the reply. Abbreviations can count too. "
        "The Python check parses the entire reply and looks for one top-level synchronous "
        "function named longest_word with one positional parameter. No generated code runs. "
        "The translation check compares the numeric groups in any order. These tests cannot "
        "establish factual accuracy, function behavior or translation quality.",
        "",
        "The replies below omit trailing whitespace on each line. The capture preserves it."])
    for name, title in TASKS.items():
        text = info[name]["text"]
        fence = "~" * max(3, 1 + max(map(len, re.findall("~+", text)), default=0))
        lines.extend(["", "**" + title + "**", "", fence + "text"])
        lines.extend(line.rstrip() for line in text.splitlines())
        lines.append(fence)
    return lines


def capture(path):
    data = path.read_bytes()
    doc = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    if doc["phase"] not in ("check", "avx2"):
        raise ValueError("Use a score check capture")
    direct, = [run for run in doc["launches"] if run["arm"] == "x4"]
    return inspect(direct["rows"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path, help="follow260 diagnostic JSON or JSON.gz")
    print("\n".join(report(capture(cli.parse_args().capture))))
