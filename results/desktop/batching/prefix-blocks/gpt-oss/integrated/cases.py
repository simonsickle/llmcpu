"""Public GPT-OSS prefix fixtures. No inference needed to reconstruct captured inputs."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot"))
import audit as a

PILOT = {"quick": "2b4c972d09570bc00471b393ed020a7c849405ee2b7c542b261bd0be338f1a57",
         "aligned": "07f2e0a666b6df7f45f654fc27191c4e293ca5d7fef408ca580e0d0992058086"}
TEXT = ("directory", "chat", "final")
SCENARIOS = (*PILOT, "edges", "limits", *TEXT)


@lru_cache(None)
def control(name):
    filename = "quick" if name == "quick" else "long"
    raw = (HERE.parent / "pilot/raw" / (filename + ".json")).read_bytes()
    a.need(sha256(raw).hexdigest() == PILOT[name], "Changed original control")
    return a.parse(raw)


def page(staff, n):
    raw = staff.read_bytes()
    a.need(sha256(raw).hexdigest() == a.STAFF, "Directory differs")
    head, *rows = raw.decode().splitlines()
    entries = [r.replace(";", " " + branch + ";", 1) for branch in ("East", "West") for r in rows]
    return head + "\n" + "\n".join(entries[:n]) + "\n"


def texts(name, staff):
    if name == "directory":
        prefix = "Use the following fictional directory. Answer with one field.\n" + page(staff, 42)
        questions = (
            "City for Amina East?\nAnswer",
            "Desk for Bruno East? Use the letter and number exactly as written in the directory.\nAnswer",
            "Team for Clara East? Find the matching name and office in the first column, then return the team field from that same row.\nAnswer",
            "Which city is listed for Jacob East? Several entries repeat the same first name across two offices. "
            "Only consider the East office, keep the original spelling, and omit the name, desk number and team from the answer.\nAnswer",
            "Look up the desk for Fatima East. Each row includes a name and branch, a city, a team and a desk number. "
            "Use the entry for the specified branch, even if the same name appears at a different branch. "
            "Give the complete desk identifier, including its initial letter, exactly once. "
            "Omit any additional labels or commentary.\nAnswer",
        )
    elif name in ("chat", "final"):
        prefix = ("Answer the arithmetic question with just the integer. Ignore this fictional directory.\n"
                  + page(staff, 20) + "\nQuestion: ")
        questions = ("1 + 1 = ?", "3 + 2 = ?", "9 - 2 = ?")
    else:
        return []
    return [prefix + q for q in questions]


def capture(local, client, scenario, staff):
    result = []
    for text in texts(scenario, staff):
        rendered = text
        if scenario != "directory":
            chat = local.chat_template(client, local.user_turn([], text), scenario == "final")
            rendered = client.json("/apply-template", chat)["prompt"]
        pieces = client.json("/tokenize", dict(content=rendered, add_special=True,
                                                 parse_special=True, with_pieces=True))["tokens"]
        result.append(dict(rendered=rendered, pieces=pieces))
    return result


def check_texts(name, data, staff):
    prompts, vocab = [], {}
    for row, source in zip(data, texts(name, staff), strict=True):
        a.keys(row, "rendered pieces")
        text = row["rendered"]
        if name == "directory":
            a.need(source == text, "Wrong source text")
        else:
            a.need(text.count(source) == 1 and "<|start|>user" in text and "<|start|>assistant" in text,
                   "Missing question or GPT-OSS chat template")
        ids = []
        for item in row["pieces"]:
            a.keys(item, "id piece")
            t, p = item["id"], item["piece"]
            a.need(a.valid_token(t) and (isinstance(p, str) or isinstance(p, list)), "Token type")
            b = p.encode() if type(p) is str else bytes(p)
            a.need(vocab.setdefault(t, b) == b, "Inconsistent tokenizer")
            ids.append(t)
        # Special tokens may render as empty strings in /tokenize. In that
        # case also require all ordinary question bytes in the token stream.
        joined = b"".join(vocab[i] for i in ids)
        a.need(joined == text.encode() or (name != "directory" and source.encode() in joined),
               "Mismatched byte pieces")
        prompts.append(ids)
    return prompts


def plans(name, data, staff, prior=()):
    """Return (input IDs, prediction limit, ignore EOS). Only edge 1 uses earlier output."""
    if name in TEXT:
        prompts = check_texts(name, data, staff)
        if name == "directory":
            a.need(all(528 <= len(p) <= 624 for p in prompts) and len({len(p) for p in prompts}) == len(prompts),
                   ["Expected natural unequal suffixes", list(map(len, prompts))])
            return [(p, 8, True) for p in prompts]
        return [(p, 96, False) for p in prompts]
    a.need(not data, "Unexpected text inputs")
    ref = control("quick" if name == "quick" else "aligned")
    table = ref["tokenization"]
    boundary = ref["meta"]["boundary"]
    prompts = a.inputs(table, staff, boundary)
    if name in PILOT:
        return [(p, 4, True) for p in prompts]
    page_ids = [p["id"] for p in table[0]]
    if name == "edges":
        # The next input deliberately contains all three KV-resident answer
        # tokens. The first prompt itself has no complete nonterminal block.
        steps = [4, 4, 1, 1, 4, 4, 2, 1]
        ids = [page_ids[:n] for n in (255, 255, 256, 257, 258, 258, 257, 256)]
        ids[1] += list(prior) + prompts[0][boundary:]
        return [(p, s, True) for p, s in zip(ids, steps)]
    a.need(name == "limits", "Unknown case")
    output = []
    for distance, p in zip((255, 256, 257), prompts):
        n = boundary + distance - 3 - len(p)
        output.append((p[:-1] + page_ids[:n] + p[-1:], 4, True))
    # A >256 rewind misses. Then a single generated ID leaves a distance of
    # one. End with an unrelated prompt that must reset the physical head.
    output.extend([(prompts[0][:769], 1, True), (prompts[1], 4, True), (page_ids[41:341], 4, True)])
    return output
