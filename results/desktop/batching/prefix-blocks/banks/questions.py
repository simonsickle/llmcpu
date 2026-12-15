"""Three fictional directories interleaved in a fixed queue."""
from pathlib import Path

STAFF = Path("results/desktop/document-alignment/staff.csv")
SOURCE = next(d / STAFF for d in Path(__file__).resolve().parents if (d / STAFF).is_file())

# The first two editions share a section. The third is independent.
EDITIONS = (("East", "West", "Central"), ("East", "South", "Lake"), ("Coast", "North", "Hill"))
QUESTIONS = ((0, "Amina", "city"), (1, "Clara", "team"), (2, "Vera", "desk"),
             (0, "Jacob", "city"), (1, "Fatima", "desk"), (2, "Willem", "team"),
             (0, "Ingrid", "city"), (1, "Bruno", "team"))


def documents():
    rows = SOURCE.read_text(encoding="utf-8").splitlines()
    if len(rows) != 25 or rows[0] != "Name;City;Team;Desk":
        raise ValueError("Check the staff directory")
    docs = []
    for branches in EDITIONS:
        lines = [rows[0]]
        for branch in branches:
            for row in rows[1:]:
                name, rest = row.split(";", 1)
                lines.append(f"{name} {branch};{rest}")
        docs.append("Answer the question using this directory. Use a single field as the answer.\n"
                    + "\n".join(lines) + "\n\n")
    return [(name, docs[i] + f"What is the {field} for {name} {EDITIONS[i][1]}?\nAnswer")
            for i, name, field in QUESTIONS]
