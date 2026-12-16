"""Grade the two dense Qwen document queues against the text each model actually received."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

ARCHIVE = Path(__file__).resolve().parent / "prefix-blocks/dense/window"


def read(key):
    filename = "raw/group156-" + key + ".json.gz"
    hashes = dict(line.split("  ", 1)[::-1] for line in (ARCHIVE / "SHA256SUMS").read_text().splitlines())
    data = (ARCHIVE / filename).read_bytes()
    if sha256(data).hexdigest() != hashes[filename]:
        raise ValueError("Changed diagnostic archive")
    return json.loads(gzip.decompress(data))["launches"]


def field(row):
    table = row["template"].split("Name;City;Team;Desk\n")
    if len(table) != 2:
        raise ValueError("Expected one directory")
    records, question = table[1].split("\n\n", 1)
    request = re.match(r"What is the (city|team|desk) for (\w+ \w+)\?", question)
    if not request or request[2].split()[0] != row["answer"]["id"]:
        raise ValueError("Unrecognized request")
    entries = [item.split(";") for item in records.splitlines()]
    if len(entries) != 72 or any(len(item) != 4 for item in entries):
        raise ValueError("Expected 72 directory entries")
    entry, = (item for item in entries if item[0] == request[2])
    answer = entry[("name", "city", "team", "desk").index(request[1])]
    return request[2], request[1], answer


def check(model):
    launches = read(model + "-check")
    other = read(model + "-avx2")
    if len(launches) != 4 or len(other) != 4:
        raise ValueError("Missing diagnostic launch")
    answers = {}
    for a, b in zip(launches, other):
        key = (a["case"], a["arm"])
        if key in answers or any(a[name] != b[name] for name in ("case", "arm", "rows", "stdout")):
            raise ValueError("Duplicate launch or different CPU traces")
        rows = sorted(a["rows"], key=lambda row: row["index"])
        count = {"eight": 8, "tail": 4}[key[0]]
        if ([row["index"] for row in rows] != list(range(count)) or
                [row["answer"] for row in rows] != [json.loads(line) for line in a["stdout"].splitlines()]):
            raise ValueError("Incomplete answers or wrong delivery order")
        answers[key] = [(*field(row), row["answer"]["response"], row["answer"]["stop"]) for row in rows]
    for case in ("eight", "tail"):
        if answers[case, "plain"] != answers[case, "window"]:
            raise ValueError("Different answers after grouping")
        print(model, case)
        correct = 0
        for name, column, expected, actual, stop in answers[case, "plain"]:
            correct += actual == expected and stop == "eos"
            print(f"  {name} ({column})  {expected}  {actual!r}  {stop}")
        print(f"Exact fields {correct}/{len(answers[case, 'plain'])}")


if __name__ == "__main__":
    for model in ("q2", "q3"):
        check(model)
