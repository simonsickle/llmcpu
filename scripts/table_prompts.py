"""Add selected CSV rows to JSON Lines questions for batch_prompts.py."""
import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import re
import sys
import unicodedata


INSTRUCTION = "Use the following table to answer the question."
TOKEN = re.compile(r"\w+|[^\s\w]")


def folded(text):
    return unicodedata.normalize("NFC", text.strip().casefold())


def word(char):
    return char.isalnum() or char == "_" or unicodedata.category(char).startswith("M")


def records(lines, delimiter):
    # Let the CSV parser find record boundaries, including quoted newlines.
    # Keep the source spelling, quotes and line endings for the model.
    parts = []

    def remember():
        for line in lines:
            parts.append(line)
            yield line

    if len(delimiter) != 1 or delimiter in '"\r\n\0':
        raise ValueError("Use one CSV delimiter other than a quote, newline or NUL.")
    reader = csv.reader(remember(), delimiter=delimiter, strict=True)
    try:
        for row in reader:
            raw = "".join(parts)
            parts.clear()
            if row:
                yield reader.line_num, row, raw
    except csv.Error as error:
        raise ValueError(f"Invalid CSV at line {reader.line_num}. {error}") from error


class Table:
    """Index complete key phrases once. A key of None includes the whole table."""

    @classmethod
    def from_file(cls, path, *, key, delimiter=","):
        with Path(path).open(encoding="utf-8-sig", newline="") as lines:
            return cls(lines, key=key, delimiter=delimiter)

    def __init__(self, lines, *, key, delimiter=","):
        rows = records(lines, delimiter)
        _, names, self.header = next(rows, (0, [], ""))
        names = [folded(name) for name in names]
        if not names or not all(names) or len(set(names)) != len(names):
            raise ValueError("The CSV needs a header with distinct, nonempty column names.")
        if key is not None and folded(key) not in names:
            raise ValueError(f"No CSV column named {key!r}. Check --key and --delimiter.")
        column = names.index(folded(key)) if key is not None else None
        self.rows = []
        self.positions = {}
        self.lengths = {}
        for line, row, raw in rows:
            if len(row) != len(names):
                raise ValueError(f"CSV line {line} has {len(row)} fields. Expected {len(names)}.")
            if column is not None:
                value = folded(row[column])
                if not value:
                    raise ValueError(f"CSV line {line} has an empty key.")
                self.positions.setdefault(value, []).append(len(self.rows))
                first = TOKEN.match(value)[0]
                self.lengths.setdefault(first, set()).add(len(value))
            self.rows.append(raw)
        if not self.rows:
            raise ValueError("The CSV must contain at least one data row.")
        self.full = self.context(range(len(self.rows))) if column is None else None

    def context(self, indices):
        return (self.header + "".join(self.rows[i] for i in indices)).rstrip("\r\n")

    def select(self, question):
        if self.full is not None:
            return self.full
        # Probe only the lengths of keys with this first token. Duplicate
        # mentions select each row once. Duplicate keys keep all their rows.
        text = folded(question)
        matches = set()
        for token in TOKEN.finditer(text):
            start = token.start()
            if start and word(text[start-1]):
                continue
            for length in self.lengths.get(token[0], ()):
                end = start + length
                if end > len(text) or end < len(text) and word(text[end]):
                    continue
                key = text[start:end]
                if key in self.positions:
                    matches.add(key)
        if not matches:
            raise ValueError("No complete CSV key found in the question.")
        return self.context(sorted(i for key in matches for i in self.positions[key]))


def prompts(lines, table, instruction=INSTRUCTION):
    """Yield one batch request per nonblank line, retaining physical line IDs."""
    for line, text in enumerate(lines, 1):
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        if line == 1:
            text = text.removeprefix("\ufeff")
        if not text.strip():
            continue
        try:
            item = json.loads(text)
            if not isinstance(item, dict) or set(item) - {"id", "prompt", "steps"}:
                raise ValueError("Expected prompt and optional id and steps.")
            if type(item.setdefault("id", line)) not in (int, str):
                raise ValueError("Expected a string or integer id.")
            if "steps" in item and (type(item["steps"]) is not int or item["steps"] < 1):
                raise ValueError("Expected a positive integer for steps.")
            question = item.get("prompt")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Expected a nonempty prompt string.")
            item["prompt"] = f"{instruction}\n{table.select(question)}\n\n{question}"
        except ValueError as error:
            raise ValueError(f"Question line {line}. {error}") from error
        yield item


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Use --key for lookups that name complete keys. Matching ignores case and outer spaces. "
        "All matching rows stay in CSV order. A missing match stops the command. "
        "Use --all-rows for totals, comparisons across the table or questions without a key. "
        "Inspect the output before piping it to the model. Changing the prompt can change the answer."))
    p.add_argument("table", type=Path, help="UTF-8 CSV with a header")
    p.add_argument("questions", nargs="?", default="-", help="UTF-8 JSON Lines file (default stdin)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--key", help="Select rows by values of this column in the question")
    mode.add_argument("--all-rows", action="store_true", help="Include the entire table in each prompt")
    p.add_argument("--delimiter", default=",", help="CSV field separator (default comma)")
    p.add_argument("--instruction", default=INSTRUCTION, help="Instruction to place before each table")
    args = p.parse_args()
    try:
        table = Table.from_file(args.table, key=args.key, delimiter=args.delimiter)
        source = nullcontext(sys.stdin.buffer) if args.questions == "-" else open(args.questions, "rb")
        with source as lines:
            for item in prompts(lines, table, args.instruction):
                print(json.dumps(item), flush=True)
    except (ValueError, OSError) as error:
        p.exit(1, f"{p.prog} failed. {error}\n")


if __name__ == "__main__":
    main()
