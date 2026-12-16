"""Check field answers against the directory supplied to each model in grouped and online queue studies."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent / "prefix-blocks"


def read(archive, key):
    filename = "raw/" + key + ".json.gz"
    hashes = dict(line.split("  ", 1)[::-1] for line in (archive / "SHA256SUMS").read_text().splitlines())
    data = (archive / filename).read_bytes()
    if sha256(data).hexdigest() != hashes[filename]:
        raise ValueError("Changed diagnostic archive")
    return json.loads(gzip.decompress(data))["launches"]


def field(row, case):
    table = row["template"].split("Name;City;Team;Desk\n")
    if len(table) != 2:
        raise ValueError("Expected one directory")
    records, question = table[1].split("\n\n", 1)
    expected_name = r"[A-E] branch (\w+)" if case == "edges" else r"(\w+) \w+"
    request = re.match(r"What is the (city|team|desk) for (" + expected_name + r")\?", question)
    if not request or request[3] != row["answer"]["id"]:
        raise ValueError("Unrecognized request")
    entries = [item.split(";") for item in records.splitlines()]
    if len(entries) != (24 if case == "edges" else 72) or any(len(item) != 4 for item in entries):
        raise ValueError("Unexpected directory dimensions")
    entry, = (item for item in entries if item[0] == request[2])
    answer = entry[("name", "city", "team", "desk").index(request[1])]
    return request[2], request[1], answer


def check(folder, key, cases, arms):
    launches = read(ROOT / folder, key + "-check")
    other = read(ROOT / folder, key + "-avx2")
    if len(launches) != 4 or len(other) != 4:
        raise ValueError("Missing diagnostic launch")
    answers = {}
    for a, b in zip(launches, other, strict=True):
        case, arm = a["case"], a["arm"]
        if (case, arm) in answers or any(a[name] != b[name] for name in ("case", "arm", "rows", "stdout")):
            raise ValueError("Duplicate launch or different CPU traces")
        rows = sorted(a["rows"], key=lambda row: row["index"])
        if ([row["index"] for row in rows] != list(range(cases[case])) or
                [row["answer"] for row in rows] != [json.loads(line) for line in a["stdout"].splitlines()]):
            raise ValueError("Incomplete answers or wrong delivery order")
        answers[case, arm] = [(*field(row, case), row["answer"]["response"], row["answer"]["stop"])
                              for row in rows]
    for case in cases:
        result = answers[case, arms[0]]
        if result != answers[case, arms[1]]:
            raise ValueError("Different answers after changing reuse")
        print(key, case)
        correct = 0
        for name, column, expected, actual, stop in result:
            correct += actual == expected and stop == "eos"
            print(f"  {name} ({column})  {expected}  {actual!r}  {stop}")
        print(f"Exact fields {correct}/{len(result)}")


if __name__ == "__main__":
    for model in ("q2", "q3"):
        check("dense/window", "group156-" + model, {"eight": 8, "tail": 4}, ("plain", "window"))
        check("interleaved/dense", "desk208-" + model, {"eight": 8, "edges": 7}, ("one", "four"))
    for model in ("granite", "q3"):
        check("interleaved", "holds175-" + model, {"eight": 8, "edges": 7}, ("one", "four"))
